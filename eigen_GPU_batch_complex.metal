#include <metal_stdlib>

using namespace metal;

constant uint METAL_MAX_N = 512;

inline float2 cadd(float2 x, float2 y) { return x + y; }
inline float2 cmul(float2 x, float2 y)
{
  return float2(x.x * y.x - x.y * y.y,
                x.x * y.y + x.y * y.x);
}
inline float2 cscale(float2 x, float s) { return x * s; }
inline float2 cconj(float2 x) { return float2(x.x, -x.y); }

struct eigen_complex_params {
  uint L;
  uint nm;
  uint n;
  uint m;
  uint max_sweeps;
  float tolerance;
};

kernel void eigen_GPU_batch_CP_metal(
    device float2 *a_ [[buffer(0)]],
    device float *w_ [[buffer(1)]],
    device float2 *v_ [[buffer(2)]],
    constant eigen_complex_params &params [[buffer(3)]],
    device int *converged_ [[buffer(4)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (group_id >= params.L) return;
  constexpr uint THREADS = 64;
  const uint n = params.n;
  const uint nm = params.nm;
  threadgroup float reduction[THREADS];
  threadgroup int order[METAL_MAX_N];
  device float2 *a = a_ + size_t(group_id) * nm * n;
  device float2 *v = v_ + size_t(group_id) * n * n;
  device float *w = w_ + size_t(group_id) * params.m;

  for (uint index = lane; index < n * n; index += THREADS) {
    v[index] = ((index % n) == (index / n)) ?
        float2(1.0f, 0.0f) : float2(0.0f, 0.0f);
  }

  // Rotations are scale invariant, but |a_pq| = sqrt(x^2 + y^2) loses its
  // low bits when x^2 and y^2 fall into the flushed denormal range, and
  // overflows for large entries. Scale the upper triangle by a power of two
  // near 1/max|a_ij| and unscale the eigenvalues at the end.
  float local_largest = 0.0f;
  for (uint col = 0; col < n; ++col) {
    for (uint row = lane; row <= col; row += THREADS) {
      const float2 x = a[row + size_t(col) * nm];
      local_largest = max(local_largest, max(abs(x.x), abs(x.y)));
    }
  }
  reduction[lane] = local_largest;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
    if (lane < stride) {
      reduction[lane] = max(reduction[lane], reduction[lane + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float largest = reduction[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float matrix_scale = 1.0f;
  if (largest > 0.0f) {
    int exponent;
    frexp(largest, exponent);
    matrix_scale = ldexp(1.0f, clamp(-exponent, -125, 125));
  }
  for (uint col = 0; col < n; ++col) {
    for (uint row = lane; row <= col; row += THREADS) {
      a[row + size_t(col) * nm] *= matrix_scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  bool converged = false;
  // The test runs before each sweep and once more after the last one.
  for (uint sweep = 0; ; ++sweep) {
    float local_diagonal = 0.0f;
    for (uint i = lane; i < n; i += THREADS) {
      local_diagonal += abs(a[i + size_t(i) * nm].x);
    }
    reduction[lane] = local_diagonal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Relative to the matrix scale (no absolute floor); see the real kernel.
    const float scale = reduction[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float diagonal_mean = scale / float(n);
    // Converged when max|a_pq| <= tol scale, or when the sweep below would
    // skip every pair. Without the second test a pair could sit between the
    // two thresholds (skipped, yet not converged) and graded matrices ran to
    // max_sweeps.
    float local_max = 0.0f;
    float local_excess = 0.0f;
    for (uint col = 0; col < n; ++col) {
      const float acc = abs(a[col + size_t(col) * nm].x);
      for (uint row = lane; row < col; row += THREADS) {
        const float threshold = params.tolerance *
            (abs(a[row + size_t(row) * nm].x) + acc + diagonal_mean);
        const float magnitude = length(a[row + size_t(col) * nm]);
        local_max = max(local_max, magnitude);
        if (magnitude > threshold) local_excess = 1.0f;
      }
    }
    reduction[lane] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] = max(reduction[lane], reduction[lane + stride]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool small = reduction[0] <= params.tolerance * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduction[lane] = local_excess;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] = max(reduction[lane], reduction[lane + stride]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool any_rotation = reduction[0] != 0.0f;
    // Every lane must read the reductions before the next sweep rewrites them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (small || !any_rotation) {
      converged = true;
      break;
    }
    if (sweep == params.max_sweeps) break;

    for (uint q = 1; q < n; ++q) {
      for (uint p = 0; p < q; ++p) {
        const float2 apq = a[p + size_t(q) * nm];
        const float magnitude = length(apq);
        const float app = a[p + size_t(p) * nm].x;
        const float aqq = a[q + size_t(q) * nm].x;
        if (magnitude <= params.tolerance *
            (abs(app) + abs(aqq) + diagonal_mean)) continue;

        const float2 phase = cscale(apq, 1.0f / magnitude);
        const float tau = (aqq - app) / (2.0f * magnitude);
        const float t = copysign(1.0f, tau) /
            (abs(tau) + sqrt(1.0f + tau * tau));
        const float c = 1.0f / sqrt(1.0f + t * t);
        const float s = t * c;

        // Every lane has read a_pp, a_qq and a_pq above; lane 0 may only
        // overwrite them after that. The k loop below does not touch them.
        threadgroup_barrier(mem_flags::mem_none);
        if (lane == 0) {
          a[p + size_t(p) * nm] = float2(
              c*c*app - 2.0f*c*s*magnitude + s*s*aqq, 0.0f);
          a[q + size_t(q) * nm] = float2(
              s*s*app + 2.0f*c*s*magnitude + c*c*aqq, 0.0f);
          a[p + size_t(q) * nm] = float2(0.0f, 0.0f);
        }

        for (uint k = lane; k < n; k += THREADS) {
          if (k != p && k != q) {
            const float2 akp = (k < p) ?
                a[k + size_t(p) * nm] :
                cconj(a[p + size_t(k) * nm]);
            const float2 akq = (k < q) ?
                a[k + size_t(q) * nm] :
                cconj(a[q + size_t(k) * nm]);
            const float2 new_kp = cadd(cscale(akp, c),
                cscale(cmul(cconj(phase), akq), -s));
            const float2 new_kq = cadd(
                cscale(cmul(phase, akp), s), cscale(akq, c));
            if (k < p) {
              a[k + size_t(p) * nm] = new_kp;
            } else {
              a[p + size_t(k) * nm] = cconj(new_kp);
            }
            if (k < q) {
              a[k + size_t(q) * nm] = new_kq;
            } else {
              a[q + size_t(k) * nm] = cconj(new_kq);
            }
          }
          const float2 vkp = v[k + size_t(p) * n];
          const float2 vkq = v[k + size_t(q) * n];
          v[k + size_t(p) * n] = cadd(cscale(vkp, c),
              cscale(cmul(cconj(phase), vkq), -s));
          v[k + size_t(q) * n] = cadd(
              cscale(cmul(phase, vkp), s), cscale(vkq, c));
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
    }
  }

  if (lane == 0) {
    converged_[group_id] = converged ? 1 : 0;
    for (uint i = 0; i < n; ++i) order[i] = int(i);
    for (uint i = 0; i < n; ++i) {
      uint best = i;
      for (uint j = i + 1; j < n; ++j) {
        if (a[uint(order[j]) + size_t(uint(order[j])) * nm].x <
            a[uint(order[best]) + size_t(uint(order[best])) * nm].x) {
          best = j;
        }
      }
      const int temporary = order[i];
      order[i] = order[best];
      order[best] = temporary;
    }
    for (uint i = 0; i < params.m; ++i) {
      const uint diagonal = uint(order[i]);
      w[i] = a[diagonal + size_t(diagonal) * nm].x / matrix_scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint index = lane; index < n * params.m; index += THREADS) {
    const uint row = index % n;
    const uint col = index / n;
    a[row + size_t(col) * nm] =
        v[row + size_t(uint(order[col])) * n];
  }
}

