#include <metal_stdlib>
using namespace metal;

// Staged complex Hermitian solver: Householder tridiagonalization to a real
// tridiagonal matrix (with recorded phases), real QL (eigen_ql_staged), then
// back transformation of the real eigenvectors.

struct params_t { uint nm; uint n; };
inline float2 mul2(float2 a,float2 b){return float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
inline float2 conj2(float2 a){return float2(a.x,-a.y);}

constant uint COMPLEX_STAGED_MAX_N = 512;

// Sum over the threadgroup; every thread gets the total. scratch needs one
// float per simdgroup.
static float complex_group_sum(float value, threadgroup float *scratch,
                               uint simd_lane, uint simd_group,
                               uint simd_groups)
{
  value = simd_sum(value);
  if (simd_lane == 0) scratch[simd_group] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = simd_lane < simd_groups ? scratch[simd_lane] : 0.0f;
  total = simd_sum(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is reused
  return total;
}

// Maximum over the threadgroup; every thread gets it.
static float complex_group_max(float value, threadgroup float *scratch,
                               uint simd_lane, uint simd_group,
                               uint simd_groups)
{
  value = simd_max(value);
  if (simd_lane == 0) scratch[simd_group] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = simd_lane < simd_groups ? scratch[simd_lane] : 0.0f;
  total = simd_max(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is reused
  return total;
}

constant uint COMPLEX_HOUSEHOLDER_ROW_SLOTS = COMPLEX_STAGED_MAX_N / 32;

// Rows of per-simdgroup partial sums: 8 for n <= 256, 2 above, so that the
// threadgroup buffer stays within 32 KB at n = 512. The host's
// complex_householder_shared_bytes mirrors this.
inline uint complex_householder_partials(uint n) { return n <= 256 ? 8 : 2; }

// Reduces columns n-1 .. 1 of the upper triangle, right to left. For column
// col, the reflector H = I - beta u u^H (beta real, length len = col) maps
// x = a(0:len-1, col) to alpha e_{len-1}, alpha = -|x| x_{len-1}/|x_{len-1}|.
// The leading len x len block B is updated as B -= u w^H + w u^H with
// p = beta B u and w = p - (beta/2) Re(u^H p) u. e(col-1) = |alpha|; the
// phases alpha/|alpha| are recorded for the back transformation. The stored
// reflector is normalized to u_{len-1} = 1 and |x| is computed in
// power-of-two-scaled units, so badly scaled inputs neither underflow nor
// overflow.
//
// As in the real eigen_householder_staged, the update is applied lazily:
// one pass over the upper triangle of B both applies the previous step's
// update and accumulates this step's B u, so B is read and written once
// per step. Consecutive blocks share their origin, so the previous u and w
// use the same indices. Simdgroups take columns j of B in turn, lanes take
// rows i <= j (coalesced). The lanes' dot product gives
// sum_{i<=j} conj(B(i,j)) u_i of (B u)_j, and each lane accumulates
// B(i,j) u_j into (B u)_i, i < j, in registers; per-simdgroup partial sums
// are combined in threadgroup memory. The pass also keeps column len-1 of
// B, from which the next x and d(len-1) follow without reading it back.
// The diagonal is real: its imaginary part is ignored.
//
// Requires n <= COMPLEX_STAGED_MAX_N, a simdgroup width of 32 and
// threadgroup buffer 0 of (10 + 2 complex_householder_partials(n)) n floats.
kernel void eigen_complex_householder_staged(
    device float2 *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    device float2 *reflectors [[buffer(3)]],
    device float *betas [[buffer(4)]],
    device float2 *alphas [[buffer(5)]],
    constant params_t &params [[buffer(6)]],
    threadgroup float2 *shared [[threadgroup(0)]],
    uint lane [[thread_position_in_threadgroup]],
    uint thread_count [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint n = params.n, nm = params.nm;
  a += size_t(batch) * nm * n;
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  reflectors += size_t(batch) * n * n;
  betas += size_t(batch) * n;
  alphas += size_t(batch) * n;
  threadgroup float scratch[32];

  if (n == 1) {
    if (lane == 0) {
      d[0] = a[0].x;
      e[0] = 0.0f;
    }
    return;
  }

  // u of the current and previous steps alternate between two buffers
  // (indexed by col & 1); u holds x until the reflector is formed. w is
  // read (previous step) during the pass and written (this step) after it.
  threadgroup float2 *u_buffer = shared;            // [2][n]
  threadgroup float2 *w = shared + 2 * n;           // [n]
  threadgroup float2 *captured = shared + 3 * n;    // column len-1 of B
  threadgroup float2 *column_dot = shared + 4 * n;  // [n]
  threadgroup float2 *partial = shared + 5 * n;     // [partials][n]
  const uint partial_rows = min(simd_groups, complex_householder_partials(n));

  for (uint i = lane; i + 1 < n; i += thread_count)
    u_buffer[((n - 1) & 1) * n + i] = a[i + size_t(n - 1) * nm];
  if (lane == 0) d[n - 1] = a[(n - 1) + size_t(n - 1) * nm].x;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint col = n - 1; col >= 2; --col) {
    const uint len = col;
    const uint current = col & 1;
    threadgroup float2 *u = u_buffer + current * n;
    threadgroup float2 *u_previous = u_buffer + (current ^ 1) * n;
    device float2 *stored = reflectors + size_t(col - 1) * n;

    // Reflector from x, in units x scale (scale an exact power of two, 1
    // unless |x|^2 is outside [2^-100, 2^100]). With phase = x_p/|x_p|
    // (p = len-1), u = x - alpha e_p has u_p = phase (|x_p| + |x|); the
    // stored reflector is u / u_p and beta = 2 / |u / u_p|^2.
    float local = 0.0f;
    for (uint r = lane; r < len; r += thread_count) local += dot(u[r], u[r]);
    float norm2 = complex_group_sum(local, scratch, simd_lane, simd_group,
                                    simd_groups);
    float scale = 1.0f;
    if (!(norm2 >= 0x1p-100f && norm2 <= 0x1p100f)) {
      // Rare (uniform) path: zero, tiny, huge or non-finite x.
      local = 0.0f;
      for (uint r = lane; r < len; r += thread_count)
        local = max(local, max(abs(u[r].x), abs(u[r].y)));
      const float largest = complex_group_max(local, scratch, simd_lane,
                                              simd_group, simd_groups);
      if (largest > 0.0f && isfinite(largest)) {
        int exponent;
        frexp(largest, exponent);
        scale = ldexp(1.0f, clamp(-exponent, -125, 125));
        local = 0.0f;
        for (uint r = lane; r < len; r += thread_count) {
          const float2 x = u[r] * scale;
          local += dot(x, x);
        }
        norm2 = complex_group_sum(local, scratch, simd_lane, simd_group,
                                  simd_groups);
      } else if (largest == 0.0f) {
        norm2 = 0.0f;
      }
    }
    const bool zero_reflector = norm2 == 0.0f;
    const float2 pivot = u[len - 1] * scale;
    const float norm = sqrt(norm2);
    const float last = length(pivot);
    float2 phase = float2(1.0f, 0.0f);
    if (last != 0.0f) phase = pivot / last;
    const float denominator = last + norm;
    const float tail = max(norm2 - last * last, 0.0f);
    const float beta = zero_reflector
        ? 0.0f : 2.0f / (1.0f + tail / (denominator * denominator));
    float2 factor = float2(0.0f);
    if (!zero_reflector) factor = conj2(phase) * (scale / denominator);
    if (lane == 0) {
      e[col - 1] = norm / scale;
      alphas[col - 1] = zero_reflector ? float2(1.0f, 0.0f) : -phase;
      betas[col - 1] = beta;
    }
    for (uint r = lane; r < len; r += thread_count) {
      // Written as an override (see eigen_householder_staged).
      float2 value = mul2(u[r], factor);
      if (r == len - 1) value = zero_reflector ? float2(0.0f) : float2(1.0f, 0.0f);
      u[r] = value;
      stored[r] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused pass over the upper triangle of B: apply the previous step's
    // update, accumulate B u, keep column len-1.
    float2 accumulated[COMPLEX_HOUSEHOLDER_ROW_SLOTS];
#pragma unroll
    for (uint t = 0; t < COMPLEX_HOUSEHOLDER_ROW_SLOTS; ++t)
      accumulated[t] = 0.0f;
    const bool update = col + 1 < n;
    for (uint j = simd_group; j < len; j += simd_groups) {
      device float2 *column = a + size_t(j) * nm;
      const float2 uj = u[j];
      float2 uj_previous = 0.0f, wj_previous = 0.0f;
      if (update) {
        uj_previous = u_previous[j];
        wj_previous = w[j];
      }
      float2 sum = 0.0f;
#pragma unroll
      for (uint t = 0; t < COMPLEX_HOUSEHOLDER_ROW_SLOTS; ++t) {
        const uint i = simd_lane + 32 * t;
        if (32 * t > j) break;  // uniform across the simdgroup
        if (i <= j) {
          float2 value = column[i];
          if (update) {
            value -= mul2(u_previous[i], conj2(wj_previous)) +
                     mul2(w[i], conj2(uj_previous));
          }
          if (i == j) value.y = 0.0f;
          if (update) column[i] = value;
          sum += mul2(conj2(value), u[i]);
          if (i < j) accumulated[t] += mul2(value, uj);
          if (j == len - 1) captured[i] = value;
        }
      }
      sum = float2(simd_sum(sum.x), simd_sum(sum.y));
      if (simd_lane == 0) column_dot[j] = sum;
    }
    // Simdgroup g adds into partial row g % partial_rows in round
    // g / partial_rows.
    const uint rounds = (simd_groups + partial_rows - 1) / partial_rows;
    for (uint round = 0; round < rounds; ++round) {
      if (simd_group / partial_rows == round) {
        threadgroup float2 *target = partial + (simd_group % partial_rows) * n;
#pragma unroll
        for (uint t = 0; t < COMPLEX_HOUSEHOLDER_ROW_SLOTS; ++t) {
          const uint i = simd_lane + 32 * t;
          if (i < len)
            target[i] = round == 0 ? accumulated[t]
                                   : target[i] + accumulated[t];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // p = beta B u, w = p - (beta/2) Re(u^H p) u (the previous w is no
    // longer needed).
    local = 0.0f;
    for (uint i = lane; i < len; i += thread_count) {
      float2 sum = column_dot[i];
      for (uint g = 0; g < partial_rows; ++g) sum += partial[g * n + i];
      const float2 p = beta * sum;
      w[i] = p;
      local += dot(u[i], p);
    }
    const float correction = 0.5f * beta * complex_group_sum(
        local, scratch, simd_lane, simd_group, simd_groups);
    for (uint i = lane; i < len; i += thread_count) w[i] -= correction * u[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Column len-1 after this step: its diagonal goes to d, the rest is the
    // next x (in the buffer of the previous u, no longer needed).
    const float2 u_last = u[len - 1];
    const float2 w_last = w[len - 1];
    for (uint i = lane; i + 1 < len; i += thread_count)
      u_previous[i] = captured[i] -
          (mul2(u[i], conj2(w_last)) + mul2(w[i], conj2(u_last)));
    if (lane == 0) d[len - 1] = captured[len - 1].x - 2.0f * dot(u_last, w_last);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (lane == 0) {
    // a(0,0): the last pass applied step 3's update; apply step 2's.
    float d0 = a[0].x;
    if (n >= 3) d0 -= 2.0f * dot(u_buffer[0], w[0]);
    d[0] = d0;
    // Column 1: a single element x, H = -1 (u = 1, beta = 2) maps it to
    // alpha = -x. |x| without overflow or underflow of x^2.
    const float2 x = u_buffer[n + 0];
    const float largest = max(abs(x.x), abs(x.y));
    float norm = 0.0f;
    if (largest > 0.0f) norm = largest * length(x / largest);
    if (norm == 0.0f) {
      e[0] = 0.0f;
      alphas[0] = float2(1.0f, 0.0f);
      betas[0] = 0.0f;
      reflectors[0] = float2(0.0f);
    } else {
      e[0] = norm;
      alphas[0] = -(x / largest) / (norm / largest);
      betas[0] = 2.0f;
      reflectors[0] = float2(1.0f, 0.0f);
    }
    e[n - 1] = 0.0f;
  }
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
