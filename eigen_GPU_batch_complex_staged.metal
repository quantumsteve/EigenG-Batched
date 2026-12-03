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
// directly, H_1 first, without forming Q. Reflector c (column c+1) is
// u_c = reflectors(0:c, c), H = I - beta_c u_c u_c^H, nonzero in rows <= c.
//
// The reflectors are applied in blocks of four, c = 4b .. 4b+3 (the last
// block padded with identities), u_{4b} first. For one column y, with
// s_q = u_q^H y and G_qp = u_q^H u_p,
//   t_0 = beta_0 s_0,  t_q = beta_q (s_q - sum_{p<q} G_qp t_p),
//   y <- y - sum_q t_q u_q,
// so a block needs one simd_sum of two float4 (real and imaginary parts of
// s) instead of four dependent reductions. Each threadgroup first computes
// the phases and every block's G into threadgroup memory. Then each
// simdgroup owns J columns, kept in registers for the whole sequence (lane
// l holds rows l, l+32, ...), and each reflector element loaded serves all
// J. A block touches rows <= 4b+3 only, so later row slots are skipped.
// J is 8 for n <= 128 and 4 above (fewer registers per column); the host's
// complex_backtransform_group_count mirrors this. The grid is
// (ceil(n / (simdgroups per threadgroup * J)), L).
constant uint BACKTRANSFORM_SIMD_WIDTH = 32;
constant uint COMPLEX_BACKTRANSFORM_BLOCK = 4;
constant uint COMPLEX_BACKTRANSFORM_MAX_BLOCKS =
    COMPLEX_STAGED_MAX_N / COMPLEX_BACKTRANSFORM_BLOCK;

struct complex_backtransform_block {
  float4 beta;  // beta_0 .. beta_3 (0 for padding and zero reflectors)
  float4 g0;    // G_10, G_20 (complex: x, y pairs)
  float4 g1;    // G_30, G_21
  float4 g2;    // G_31, G_32
};

// Row r of reflectors 4b .. 4b+3, split into real and imaginary parts: zero
// below each reflector (rows > c) and for padding reflectors (c > n-2).
inline void complex_backtransform_load(device const float2 *reflectors,
                                       uint n, uint c0, uint r,
                                       thread float4 &re, thread float4 &im)
{
  re = 0.0f;
  im = 0.0f;
  if (r >= n) return;
  const uint last = n - 2;
  for (uint q = 0; q < COMPLEX_BACKTRANSFORM_BLOCK; ++q) {
    const uint c = c0 + q;
    if (c <= last && r <= c) {
      const float2 value = reflectors[r + size_t(c) * n];
      re[q] = value.x;
      im[q] = value.y;
    }
  }
}

template <uint S, uint J>
inline void complex_backtransform_columns(
    device const float2 *reflectors, device const float *real_z,
    device float2 *result,
    threadgroup const complex_backtransform_block *blocks,
    threadgroup const float2 *phase, uint n, uint first_col, uint simd_lane)
{
  constexpr uint W = BACKTRANSFORM_SIMD_WIDTH;
  float2 y[J][S];
#pragma unroll
  for (uint j = 0; j < J; ++j) {
    const uint col = first_col + j;
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      const uint k = simd_lane + W * t;
      y[j][t] = (col < n && k < n) ? phase[k] * real_z[k + size_t(col) * n]
                                   : float2(0.0f);
    }
  }
  const uint block_count = (n - 1 + COMPLEX_BACKTRANSFORM_BLOCK - 1) /
                           COMPLEX_BACKTRANSFORM_BLOCK;
  for (uint b = 0; b < block_count; ++b) {
    const complex_backtransform_block c = blocks[b];
    if (all(c.beta == 0.0f)) continue;  // uniform across the simdgroup
    const uint c0 = b * COMPLEX_BACKTRANSFORM_BLOCK;
    const uint top = c0 + COMPLEX_BACKTRANSFORM_BLOCK - 1;  // last row used
    float4 s_re[J], s_im[J];
#pragma unroll
    for (uint j = 0; j < J; ++j) {
      s_re[j] = 0.0f;
      s_im[j] = 0.0f;
    }
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      if (W * t > top) break;  // uniform
      float4 u_re, u_im;
      complex_backtransform_load(reflectors, n, c0, simd_lane + W * t,
                                 u_re, u_im);
#pragma unroll
      for (uint j = 0; j < J; ++j) {
        // conj(u) y
        s_re[j] += u_re * y[j][t].x + u_im * y[j][t].y;
        s_im[j] += u_re * y[j][t].y - u_im * y[j][t].x;
      }
    }
#pragma unroll
    for (uint j = 0; j < J; ++j) {
      const float4 sr = simd_sum(s_re[j]);
      const float4 si = simd_sum(s_im[j]);
      // t_q = beta_q (s_q - sum_{p<q} G_qp t_p), complex.
      const float2 t0 = c.beta.x * float2(sr.x, si.x);
      const float2 t1 =
          c.beta.y * (float2(sr.y, si.y) - mul2(c.g0.xy, t0));
      const float2 t2 =
          c.beta.z * (float2(sr.z, si.z) - mul2(c.g0.zw, t0) -
                      mul2(c.g1.zw, t1));
      const float2 t3 =
          c.beta.w * (float2(sr.w, si.w) - mul2(c.g1.xy, t0) -
                      mul2(c.g2.xy, t1) - mul2(c.g2.zw, t2));
      s_re[j] = float4(t0.x, t1.x, t2.x, t3.x);
      s_im[j] = float4(t0.y, t1.y, t2.y, t3.y);
    }
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      if (W * t > top) break;  // uniform
      float4 u_re, u_im;
      complex_backtransform_load(reflectors, n, c0, simd_lane + W * t,
                                 u_re, u_im);
#pragma unroll
      for (uint j = 0; j < J; ++j) {
        // y -= sum_q u_q t_q
        y[j][t].x -= dot(u_re, s_re[j]) - dot(u_im, s_im[j]);
        y[j][t].y -= dot(u_re, s_im[j]) + dot(u_im, s_re[j]);
      }
    }
  }
#pragma unroll
  for (uint j = 0; j < J; ++j) {
    const uint col = first_col + j;
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      const uint k = simd_lane + W * t;
      if (col < n && k < n) result[k + size_t(col) * n] = y[j][t];
    }
  }
}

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
  constexpr uint W = BACKTRANSFORM_SIMD_WIDTH;
  const uint n = params.n;
  const uint lane = position.x;
  const uint batch = group.y;
  reflectors += size_t(batch) * n * n;
  betas += size_t(batch) * n;
  real_z += size_t(batch) * n * n;
  alphas += size_t(batch) * n;
  result += size_t(batch) * n * n;
  threadgroup float2 phase[COMPLEX_STAGED_MAX_N];
  threadgroup complex_backtransform_block
      blocks[COMPLEX_BACKTRANSFORM_MAX_BLOCKS];

  if (lane == 0) {
    float2 running = float2(1.0f, 0.0f);
    phase[0] = running;
    for (uint i = 1; i < n; ++i) {
      const float2 alpha = alphas[i - 1];
      running = mul2(running, conj2(alpha / length(alpha)));
      phase[i] = running;
    }
  }
  const uint block_count =
      n < 2 ? 0
            : (n - 1 + COMPLEX_BACKTRANSFORM_BLOCK - 1) /
                  COMPLEX_BACKTRANSFORM_BLOCK;
  for (uint b = simd_group; b < block_count; b += simd_groups) {
    const uint c0 = b * COMPLEX_BACKTRANSFORM_BLOCK;
    const uint top = min(c0 + COMPLEX_BACKTRANSFORM_BLOCK - 1, n - 1);
    // G_qp = u_q^H u_p for p < q: (1,0) (2,0) (3,0) (2,1) (3,1) (3,2).
    float4 g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    for (uint r = simd_lane; r <= top; r += W) {
      float4 re, im;
      complex_backtransform_load(reflectors, n, c0, r, re, im);
      const float2 u0 = float2(re.x, im.x), u1 = float2(re.y, im.y);
      const float2 u2 = float2(re.z, im.z), u3 = float2(re.w, im.w);
      g0 += float4(mul2(conj2(u1), u0), mul2(conj2(u2), u0));
      g1 += float4(mul2(conj2(u3), u0), mul2(conj2(u2), u1));
      g2 += float4(mul2(conj2(u3), u1), mul2(conj2(u3), u2));
    }
    g0 = simd_sum(g0);
    g1 = simd_sum(g1);
    g2 = simd_sum(g2);
    if (simd_lane == 0) {
      float4 beta = 0.0f;
      for (uint q = 0; q < COMPLEX_BACKTRANSFORM_BLOCK; ++q)
        if (c0 + q <= n - 2) beta[q] = betas[c0 + q];
      blocks[b].beta = beta;
      blocks[b].g0 = g0;
      blocks[b].g1 = g1;
      blocks[b].g2 = g2;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint simdgroup_index = group.x * simd_groups + simd_group;
  const uint slots = (n + W - 1) / W;
  // Early returns come after the only barrier.
  if (slots <= 1) {
    if (simdgroup_index * 8 >= n) return;
    complex_backtransform_columns<1, 8>(reflectors, real_z, result, blocks,
                                        phase, n, simdgroup_index * 8,
                                        simd_lane);
  } else if (slots <= 2) {
    if (simdgroup_index * 8 >= n) return;
    complex_backtransform_columns<2, 8>(reflectors, real_z, result, blocks,
                                        phase, n, simdgroup_index * 8,
                                        simd_lane);
  } else if (slots <= 4) {
    if (simdgroup_index * 8 >= n) return;
    complex_backtransform_columns<4, 8>(reflectors, real_z, result, blocks,
                                        phase, n, simdgroup_index * 8,
                                        simd_lane);
  } else if (slots <= 8) {
    if (simdgroup_index * 4 >= n) return;
    complex_backtransform_columns<8, 4>(reflectors, real_z, result, blocks,
                                        phase, n, simdgroup_index * 4,
                                        simd_lane);
  } else {
    if (simdgroup_index * 4 >= n) return;
    complex_backtransform_columns<16, 4>(reflectors, real_z, result, blocks,
                                         phase, n, simdgroup_index * 4,
                                         simd_lane);
  }
}
