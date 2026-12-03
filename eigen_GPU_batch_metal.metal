#include <metal_stdlib>

using namespace metal;

struct eigen_params {
  uint L;
  uint nm;
  uint n;
  uint m;
  uint max_sweeps;
  float tolerance;
};

constant uint METAL_THREADS = 32;
constant uint METAL_MAX_N = 512;

// Cyclic Jacobi. Only the upper triangle of each matrix is referenced.
// converged_[batch] is set to 1 if the off-diagonal test passed within
// max_sweeps sweeps, else 0.
kernel void eigen_GPU_batch_FP_metal(
    device float *a_ [[buffer(0)]],
    device float *w_ [[buffer(1)]],
    device float *v_ [[buffer(2)]],
    constant eigen_params &params [[buffer(3)]],
    device int *converged_ [[buffer(4)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (group_id >= params.L) return;

  threadgroup float reduction[METAL_THREADS];
  threadgroup int order[METAL_MAX_N];

  const uint n = params.n;
  const uint nm = params.nm;
  const size_t matrix_offset = size_t(group_id) * size_t(nm) * n;
  const size_t vector_offset = size_t(group_id) * size_t(n) * n;
  device float *a = a_ + matrix_offset;
  device float *v = v_ + vector_offset;
  device float *w = w_ + size_t(group_id) * params.m;

  for (uint index = lane; index < n * n; index += METAL_THREADS) {
    const uint row = index % n;
    const uint col = index / n;
    v[index] = (row == col) ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_device);

  bool converged = false;
  // The test runs before each sweep and once more after the last one.
  for (uint sweep = 0; ; ++sweep) {
    float local_diagonal_norm = 0.0f;
    for (uint index = lane; index < n; index += METAL_THREADS) {
      local_diagonal_norm += abs(a[index + size_t(index) * nm]);
    }
    reduction[lane] = local_diagonal_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = METAL_THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] += reduction[lane + stride];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Relative to the matrix scale (no absolute floor), so that matrices
    // with a small norm are still diagonalized.
    const float scale = reduction[0];
    // Every lane must read reduction[0] before it is rewritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float diagonal_mean = scale / float(n);

    // Converged when max|a_pq| <= tol scale, or when the sweep below would
    // skip every pair. Without the second test a pair could sit between the
    // two thresholds (skipped, yet not converged) and graded matrices ran to
    // max_sweeps.
    float local_max = 0.0f;
    float local_rotation = 0.0f;
    for (uint col = 0; col < n; ++col) {
      const float acc = abs(a[col + size_t(col) * nm]);
      for (uint row = lane; row < col; row += METAL_THREADS) {
        const float threshold = params.tolerance *
            (abs(a[row + size_t(row) * nm]) + acc + diagonal_mean);
        const float apq = abs(a[row + size_t(col) * nm]);
        local_max = max(local_max, apq);
        if (apq > threshold) local_rotation = 1.0f;
      }
    }
    reduction[lane] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = METAL_THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] = max(reduction[lane], reduction[lane + stride]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool small = reduction[0] <= params.tolerance * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduction[lane] = local_rotation;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = METAL_THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] = max(reduction[lane], reduction[lane + stride]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool any_rotation = reduction[0] != 0.0f;
    // Every lane must read reduction[0] before the next sweep rewrites it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (small || !any_rotation) {
      converged = true;
      break;
    }
    if (sweep == params.max_sweeps) break;

    for (uint q = 1; q < n; ++q) {
      for (uint p = 0; p < q; ++p) {
        const float apq = a[p + size_t(q) * nm];
        const float app = a[p + size_t(p) * nm];
        const float aqq = a[q + size_t(q) * nm];
        const float threshold =
            params.tolerance * (abs(app) + abs(aqq) + diagonal_mean);

        if (abs(apq) > threshold) {
          const float tau = (aqq - app) / (2.0f * apq);
          const float t = copysign(1.0f, tau) /
                          (abs(tau) + sqrt(1.0f + tau * tau));
          const float c = 1.0f / sqrt(1.0f + t * t);
          const float s = t * c;

          // Every lane has read a_pp, a_qq and a_pq above; lane 0 may only
          // overwrite them after that. The k loop below does not touch them.
          threadgroup_barrier(mem_flags::mem_none);
          if (lane == 0) {
            a[p + size_t(p) * nm] = c * c * app - 2.0f * s * c * apq + s * s * aqq;
            a[q + size_t(q) * nm] = s * s * app + 2.0f * s * c * apq + c * c * aqq;
            a[p + size_t(q) * nm] = 0.0f;
          }

          for (uint k = lane; k < n; k += METAL_THREADS) {
            if (k != p && k != q) {
              // a(k,p) and a(k,q) are read from and written to the upper
              // triangle.
              device float *kp = k < p ? &a[k + size_t(p) * nm]
                                       : &a[p + size_t(k) * nm];
              device float *kq = k < q ? &a[k + size_t(q) * nm]
                                       : &a[q + size_t(k) * nm];
              const float akp = *kp;
              const float akq = *kq;
              *kp = c * akp - s * akq;
              *kq = s * akp + c * akq;
            }

            const float vkp = v[k + size_t(p) * n];
            const float vkq = v[k + size_t(q) * n];
            v[k + size_t(p) * n] = c * vkp - s * vkq;
            v[k + size_t(q) * n] = s * vkp + c * vkq;
          }
          threadgroup_barrier(mem_flags::mem_device);
        }
      }
    }
  }

  if (lane == 0) {
    converged_[group_id] = converged ? 1 : 0;
    for (uint i = 0; i < n; ++i) {
      order[i] = int(i);
    }
    for (uint i = 0; i < n; ++i) {
      uint best = i;
      for (uint j = i + 1; j < n; ++j) {
        const uint best_index = uint(order[best]);
        const uint candidate = uint(order[j]);
        if (a[candidate + size_t(candidate) * nm] <
            a[best_index + size_t(best_index) * nm]) {
          best = j;
        }
      }
      const int temporary = order[i];
      order[i] = order[best];
      order[best] = temporary;
    }
    for (uint i = 0; i < params.m; ++i) {
      const uint diagonal = uint(order[i]);
      w[i] = a[diagonal + size_t(diagonal) * nm];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint index = lane; index < n * params.m; index += METAL_THREADS) {
    const uint row = index % n;
    const uint col = index / n;
    a[row + size_t(col) * nm] = v[row + size_t(uint(order[col])) * n];
  }
}

kernel void eigen_GPU_batch_FP_large_metal(
    device float *a_ [[buffer(0)]],
    device float *w_ [[buffer(1)]],
    device float *work_ [[buffer(2)]],
    constant eigen_params &params [[buffer(3)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (group_id >= params.L) return;

  threadgroup float reduction[METAL_THREADS];
  threadgroup uint deflation_index;
  threadgroup float ql_shift;
  const uint n = params.n;
  const uint nm = params.nm;
  const size_t matrix_offset = size_t(group_id) * size_t(nm) * n;
  const size_t work_stride = size_t(n) * (n + 3);
  device float *a = a_ + matrix_offset;
  device float *w = w_ + size_t(group_id) * params.m;
  device float *workspace = work_ + size_t(group_id) * work_stride;
  device float *diagonal = workspace;
  device float *off_diagonal = diagonal + n;
  device float *reflector_scale = off_diagonal + n;
  device float *z = reflector_scale + n;

  for (uint index = lane; index < n * n; index += METAL_THREADS) {
    z[index] = ((index % n) == (index / n)) ? 1.0f : 0.0f;
  }

  for (uint k = 0; k + 2 < n; ++k) {
    const uint length = n - k - 1;
    float local_norm = 0.0f;
    for (uint i = lane; i < length; i += METAL_THREADS) {
      const float value = a[(k + 1 + i) + size_t(k) * nm];
      local_norm += value * value;
    }
    reduction[lane] = local_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = METAL_THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
      const float first = a[(k + 1) + size_t(k) * nm];
      const float alpha = -copysign(sqrt(reduction[0]), first);
      off_diagonal[k] = alpha;
      a[(k + 1) + size_t(k) * nm] = first - alpha;

      float sum = 0.0f;
      for (uint i = 0; i < length; ++i) {
        const float value = a[(k + 1 + i) + size_t(k) * nm];
        sum += value * value;
      }
      reflector_scale[k] = 2.0f / max(sum, FLT_MIN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = reflector_scale[k];
    float local_product = 0.0f;
    for (uint i = lane; i < length; i += METAL_THREADS) {
      const size_t row = k + 1 + i;
      float dot = 0.0f;
      for (uint j = 0; j < length; ++j) {
        dot += a[row + size_t(k + 1 + j) * nm] *
               a[(k + 1 + j) + size_t(k) * nm];
      }
      local_product = beta * dot;

      workspace[3 * n + i + 0] = local_product;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Re-use one matrix column of the Q workspace as p. A later pass restores
    // it to the identity eigenvector basis before QL.
    float projection = 0.0f;
    for (uint i = lane; i < length; i += METAL_THREADS) {
      const float vi = a[(k + 1 + i) + size_t(k) * nm];
      const float pi = workspace[3 * n + i];
      projection += vi * pi;
    }
    reduction[lane] = projection;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = METAL_THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float correction = 0.5f * beta * reduction[0];

    for (uint i = lane; i < length; i += METAL_THREADS) {
      workspace[3 * n + i] -= correction *
          a[(k + 1 + i) + size_t(k) * nm];
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint i = lane; i < length; i += METAL_THREADS) {
      const size_t row = k + 1 + i;
      const float vi = a[row + size_t(k) * nm];
      const float wi = workspace[3 * n + i];
      for (uint j = 0; j < length; ++j) {
        const float vj = a[(k + 1 + j) + size_t(k) * nm];
        const float wj = workspace[3 * n + j];
        a[row + size_t(k + 1 + j) * nm] -= vi * wj + wi * vj;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  if (lane < n) {
    diagonal[lane] = a[lane + size_t(lane) * nm];
  }
  if (lane == n - 2) {
    off_diagonal[n - 2] = a[(n - 1) + size_t(n - 2) * nm];
  }
  if (lane == n - 1) off_diagonal[n - 1] = 0.0f;
  threadgroup_barrier(mem_flags::mem_device);

  for (uint index = lane; index < n * n; index += METAL_THREADS) {
    z[index] = ((index % n) == (index / n)) ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_device);

  for (uint l = 0; l < n; ++l) {
    uint iterations = 0;
    while (iterations++ < 256) {
      uint m = l;
      if (lane == 0) {
        for (; m + 1 < n; ++m) {
          const float threshold = FLT_EPSILON *
              (abs(diagonal[m]) + abs(diagonal[m + 1]));
          if (abs(off_diagonal[m]) <= threshold) break;
        }
        deflation_index = m;
      }
      threadgroup_barrier(mem_flags::mem_device);
      m = deflation_index;
      if (m == l) break;

      if (lane == 0) {
        const float ratio = (diagonal[l + 1] - diagonal[l]) /
                            (2.0f * off_diagonal[l]);
        const float root = sqrt(ratio * ratio + 1.0f);
        ql_shift = diagonal[m] - diagonal[l] + off_diagonal[l] /
            (ratio + copysign(root, ratio));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float g_value = ql_shift;

      float sine = 1.0f;
      float cosine = 1.0f;
      float correction = 0.0f;
      for (int i = int(m) - 1; i >= int(l); --i) {
        const float f = sine * off_diagonal[i];
        const float b = cosine * off_diagonal[i];
        const float r = sqrt(f * f + g_value * g_value);
        if (lane == 0) off_diagonal[i + 1] = r;
        threadgroup_barrier(mem_flags::mem_device);
        if (r == 0.0f) break;
        sine = f / r;
        cosine = g_value / r;
        const float updated = diagonal[i + 1] - correction;
        const float rotation = (diagonal[i] - updated) * sine +
                               2.0f * cosine * b;
        if (lane == 0) diagonal[i + 1] = updated + sine * rotation;
        correction = sine * rotation;
        g_value = cosine * rotation - b;

        for (uint row = lane; row < n; row += METAL_THREADS) {
          const float left = z[row + size_t(i) * n];
          const float right = z[row + size_t(i + 1) * n];
          z[row + size_t(i + 1) * n] = sine * left + cosine * right;
          z[row + size_t(i) * n] = cosine * left - sine * right;
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
      if (lane == 0) {
        diagonal[l] -= correction;
        off_diagonal[l] = g_value;
        off_diagonal[m] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
  }

  for (int k = int(n) - 3; k >= 0; --k) {
    const float beta = reflector_scale[k];
    const uint length = n - uint(k) - 1;
    for (uint col = lane; col < n; col += METAL_THREADS) {
      float dot = 0.0f;
      for (uint i = 0; i < length; ++i) {
        dot += a[(uint(k) + 1 + i) + size_t(k) * nm] *
               z[(uint(k) + 1 + i) + size_t(col) * n];
      }
      dot *= beta;
      for (uint i = 0; i < length; ++i) {
        z[(uint(k) + 1 + i) + size_t(col) * n] -=
            a[(uint(k) + 1 + i) + size_t(k) * nm] * dot;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  threadgroup int order[METAL_MAX_N];
  if (lane == 0) {
    for (uint i = 0; i < n; ++i) order[i] = int(i);
    for (uint i = 0; i < n; ++i) {
      uint best = i;
      for (uint j = i + 1; j < n; ++j) {
        if (diagonal[uint(order[j])] < diagonal[uint(order[best])]) best = j;
      }
      const int temporary = order[i];
      order[i] = order[best];
      order[best] = temporary;
    }
    for (uint i = 0; i < params.m; ++i) {
      w[i] = diagonal[uint(order[i])];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint index = lane; index < n * params.m; index += METAL_THREADS) {
    const uint row = index % n;
    const uint col = index / n;
    a[row + size_t(col) * nm] = z[row + size_t(uint(order[col])) * n];
  }
}
