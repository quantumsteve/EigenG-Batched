#include <metal_stdlib>
using namespace metal;

// Staged complex Hermitian solver: Householder tridiagonalization to a real
// tridiagonal matrix (with recorded phases), real QL (eigen_ql_staged), then
// back transformation of the real eigenvectors.

struct params_t { uint nm; uint n; };
inline float2 mul2(float2 a,float2 b){return float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
inline float2 conj2(float2 a){return float2(a.x,-a.y);}

constant uint COMPLEX_STAGED_THREADS = 256;
constant uint COMPLEX_STAGED_MAX_N = 512;

inline float reduce_sum(threadgroup float *reduction, uint lane, float value)
{
  reduction[lane] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = COMPLEX_STAGED_THREADS / 2; stride != 0; stride >>= 1) {
    if (lane < stride) reduction[lane] += reduction[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float total = reduction[0];
  // Every lane must read the total before the next reduction overwrites it.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline float reduce_max(threadgroup float *reduction, uint lane, float value)
{
  reduction[lane] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = COMPLEX_STAGED_THREADS / 2; stride != 0; stride >>= 1) {
    if (lane < stride)
      reduction[lane] = max(reduction[lane], reduction[lane + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float total = reduction[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// Reduces columns n-1 .. 1 of the upper triangle, right to left. For column
// col, the reflector H = I - beta u u^H (beta real, length col) maps
// a(0:col-1, col) to alpha e_{col-1}, alpha = -|x| x_{col-1}/|x_{col-1}|.
// The leading col x col block is updated as A -= u w^H + w u^H with
// p = beta A u and w = p - (beta/2) Re(u^H p) u. e(col-1) = |alpha|; the
// phases alpha/|alpha| are recorded for the back transformation. The stored
// reflector is normalized to u_{col-1} = 1 and its norm is computed with
// power-of-two rescaling, so badly scaled inputs neither underflow nor
// overflow.
kernel void eigen_complex_householder_staged(
    device float2 *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    device float2 *reflectors [[buffer(3)]],
    device float *betas [[buffer(4)]],
    device float2 *alphas [[buffer(5)]],
    constant params_t &params [[buffer(6)]],
    uint lane [[thread_position_in_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  constexpr uint THREADS = COMPLEX_STAGED_THREADS;
  const uint n = params.n, nm = params.nm;
  a += size_t(batch) * nm * n;
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  reflectors += size_t(batch) * n * n;
  betas += size_t(batch) * n;
  alphas += size_t(batch) * n;
  threadgroup float reduction[THREADS];
  threadgroup float2 u[COMPLEX_STAGED_MAX_N];
  threadgroup float2 w[COMPLEX_STAGED_MAX_N];
  threadgroup float shared_beta;
  threadgroup float2 shared_inverse;

  for (uint i = lane; i < n; i += THREADS) a[i + size_t(i) * nm].y = 0.0f;
  threadgroup_barrier(mem_flags::mem_device);

  for (uint col = n - 1; col >= 1; --col) {
    const uint len = col;
    device float2 *stored = reflectors + size_t(col - 1) * n;
    float local = 0.0f;
    for (uint r = lane; r < len; r += THREADS) {
      const float2 x = a[r + size_t(col) * nm];
      u[r] = x;
      local += dot(x, x);
    }
    float norm2 = reduce_sum(reduction, lane, local);
    // |x|^2 underflows or overflows for badly scaled columns: rescale x by a
    // power of two near 1/max|x_r| and recompute. Uniform: every lane read
    // the same total.
    float scale = 1.0f;
    if (!(norm2 >= 0x1p-100f && norm2 <= 0x1p100f)) {
      float largest = 0.0f;
      for (uint r = lane; r < len; r += THREADS)
        largest = max(largest, max(abs(u[r].x), abs(u[r].y)));
      largest = reduce_max(reduction, lane, largest);
      norm2 = 0.0f;
      if (largest > 0.0f) {
        int exponent;
        frexp(largest, exponent);
        scale = ldexp(1.0f, clamp(-exponent, -125, 125));
        local = 0.0f;
        for (uint r = lane; r < len; r += THREADS) {
          const float2 x = u[r] * scale;
          u[r] = x;
          local += dot(x, x);
        }
        norm2 = reduce_sum(reduction, lane, local);
      }
    }
    if (norm2 == 0.0f) {  // an already-zero column needs no reflector
      if (lane == 0) {
        betas[col - 1] = 0.0f;
        e[col - 1] = 0.0f;
        alphas[col - 1] = float2(1.0f, 0.0f);
      }
      for (uint r = lane; r < len; r += THREADS) stored[r] = float2(0.0f);
      continue;
    }
    // In scaled units, u = x - alpha e_{len-1} with alpha = -|x| phase and
    // phase = x_{len-1}/|x_{len-1}|, so u_{len-1} = phase (|x_{len-1}| + |x|).
    // The stored reflector is v = u / u_{len-1} (v_{len-1} = 1), with
    // beta = 2 / |v|^2 = 2 / (1 + (|x|^2 - |x_{len-1}|^2) / (|x_{len-1}| + |x|)^2).
    if (lane == 0) {
      const float norm = sqrt(norm2);
      const float2 pivot = u[len - 1];
      const float last = length(pivot);
      float2 phase = float2(1.0f, 0.0f);
      if (last != 0.0f) phase = pivot / last;
      const float denominator = last + norm;
      const float tail = max(norm2 - last * last, 0.0f);
      shared_beta = 2.0f / (1.0f + tail / (denominator * denominator));
      shared_inverse = conj2(phase) / denominator;
      e[col - 1] = norm / scale;
      alphas[col - 1] = -phase;  // only the phase of alpha is used
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = shared_beta;
    const float2 inverse = shared_inverse;
    for (uint r = lane; r < len; r += THREADS) {
      float2 value = mul2(u[r], inverse);
      if (r == len - 1) value = float2(1.0f, 0.0f);
      u[r] = value;
      stored[r] = value;
    }
    if (lane == 0) betas[col - 1] = beta;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // w = p = beta A u over the leading len x len Hermitian block.
    for (uint i = lane; i < len; i += THREADS) {
      float2 sum = 0.0f;
      for (uint j = 0; j < len; ++j) {
        const float2 aij = i <= j ? a[i + size_t(j) * nm]
                                  : conj2(a[j + size_t(i) * nm]);
        sum += mul2(aij, u[j]);
      }
      w[i] = beta * sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Re(u^H p) = sum of dot(u_i, p_i).
    local = 0.0f;
    for (uint i = lane; i < len; i += THREADS) local += dot(u[i], w[i]);
    const float correction = 0.5f * beta * reduce_sum(reduction, lane, local);
    for (uint i = lane; i < len; i += THREADS) w[i] -= correction * u[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Upper triangle of A -= u w^H + w u^H; the diagonal stays real.
    for (uint i = lane; i < len; i += THREADS) {
      const float2 ui = u[i], wi = w[i];
      a[i + size_t(i) * nm].x -= 2.0f * dot(ui, wi);
      for (uint j = i + 1; j < len; ++j) {
        a[i + size_t(j) * nm] -=
            mul2(ui, conj2(w[j])) + mul2(wi, conj2(u[j]));
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  for (uint i = lane; i < n; i += THREADS) d[i] = a[i + size_t(i) * nm].x;
  if (lane == 0) e[n - 1] = 0.0f;
}

// Eigenvectors of A are Q D Z: Z the real (sorted) tridiagonal eigenvectors,
// D = diag(phase_i) with phase_i = prod_{k<i} conj(alpha_k/|alpha_k|), and
// Q = H_{n-1} ... H_1. Starting from Y = D Z, the reflectors are applied
// directly, H_1 first, without forming Q.
//
// Each simdgroup owns one eigenvector column and keeps it in registers for
// the whole reflector sequence: lane l holds rows l, l+32, ... (N <= 512,
// simdgroup width 32). Columns are independent, so the grid is
// (ceil(n / simdgroups per threadgroup), L) and no barrier is needed after
// the phases.
constant uint BACKTRANSFORM_SIMD_WIDTH = 32;
constant uint BACKTRANSFORM_ROWS_PER_LANE =
    COMPLEX_STAGED_MAX_N / BACKTRANSFORM_SIMD_WIDTH;

kernel void eigen_complex_backtransform_staged(
    device const float2 *reflectors [[buffer(0)]],
    device const float *betas [[buffer(1)]],
    device const float *real_z [[buffer(2)]],
    device const float2 *alphas [[buffer(3)]],
    device float2 *result [[buffer(4)]],
    constant params_t &params [[buffer(5)]],
    uint2 position [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]])
{
  const uint n = params.n;
  const uint lane = position.x;
  const uint batch = group.y;
  reflectors += size_t(batch) * n * n;
  betas += size_t(batch) * n;
  real_z += size_t(batch) * n * n;
  alphas += size_t(batch) * n;
  result += size_t(batch) * n * n;
  threadgroup float2 phase[COMPLEX_STAGED_MAX_N];

  if (lane == 0) {
    float2 running = float2(1.0f, 0.0f);
    phase[0] = running;
    for (uint i = 1; i < n; ++i) {
      const float2 alpha = alphas[i - 1];
      running = mul2(running, conj2(alpha / length(alpha)));
      phase[i] = running;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint eig = group.x * simd_groups + simd_group;
  if (eig >= n) return;  // after the only barrier
  constexpr uint W = BACKTRANSFORM_SIMD_WIDTH;
  const uint slots = (n + W - 1) / W;
  float2 y[BACKTRANSFORM_ROWS_PER_LANE];
#pragma unroll
  for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
    const uint k = simd_lane + W * t;
    y[t] = (t < slots && k < n) ? phase[k] * real_z[k + size_t(eig) * n]
                                : float2(0.0f);
  }
  for (uint col = 1; col < n; ++col) {
    const float beta = betas[col - 1];
    if (beta == 0.0f) continue;  // uniform across the simdgroup
    device const float2 *u = reflectors + size_t(col - 1) * n;
    float2 projection = 0.0f;
#pragma unroll
    for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
      const uint k = simd_lane + W * t;
      if (t < slots && k < col) projection += mul2(conj2(u[k]), y[t]);
    }
    projection = beta * simd_sum(projection);
#pragma unroll
    for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
      const uint k = simd_lane + W * t;
      if (t < slots && k < col) y[t] -= mul2(u[k], projection);
    }
  }
#pragma unroll
  for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
    const uint k = simd_lane + W * t;
    if (t < slots && k < n) result[k + size_t(eig) * n] = y[t];
  }
}
