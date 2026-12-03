#include <metal_stdlib>

using namespace metal;

struct staged_matrix_params {
  uint nm;
  uint n;
};

struct staged_ql_params {
  uint n;
  uint max_iterations;
};

kernel void eigen_householder_staged(
    device float *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    constant staged_matrix_params &params [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  constexpr uint THREADS = 256;
  const uint n = params.n;
  const uint nm = params.nm;
  a += size_t(batch) * nm * n;
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  threadgroup float reduction[THREADS];
  threadgroup float v[513];
  threadgroup float p[513];
  threadgroup float state[1];

  for (uint k = 0; k + 2 < n; ++k) {
    const uint length = n - k - 1;
    float local_norm = 0.0f;
    for (uint i = lane; i < length; i += THREADS) {
      const uint row = k + 1 + i;
      const float value = a[k + size_t(row) * nm];
      v[i] = value;
      local_norm += value * value;
    }
    reduction[lane] = local_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool zero_reflector = (reduction[0] == 0.0f);
    if (lane == 0) {
      const float alpha = -copysign(sqrt(reduction[0]), v[0]);
      e[k] = alpha;
      if (!zero_reflector) v[0] -= alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (zero_reflector) {
      for (uint i = lane; i < length; i += THREADS) {
        a[k + 1 + i + size_t(k) * nm] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_device);
      continue;
    }

    local_norm = 0.0f;
    for (uint i = lane; i < length; i += THREADS) {
      local_norm += v[i] * v[i];
    }
    reduction[lane] = local_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) state[0] = 2.0f / reduction[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = state[0];

    for (uint i = lane; i < length; i += THREADS) {
      float value = 0.0f;
      for (uint j = 0; j < length; ++j) {
        const uint row = k + 1 + i;
        const uint col = k + 1 + j;
        value += a[min(row, col) + size_t(max(row, col)) * nm] * v[j];
      }
      p[i] = beta * value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_correction = 0.0f;
    for (uint i = lane; i < length; i += THREADS) {
      local_correction += v[i] * p[i];
    }
    reduction[lane] = local_correction;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
      if (lane < stride) reduction[lane] += reduction[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) state[0] = 0.5f * beta * reduction[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float correction = state[0];

    for (uint i = lane; i < length; i += THREADS) {
      p[i] -= correction * v[i];
      a[k + 1 + i + size_t(k) * nm] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = lane; row < length; row += THREADS) {
      for (uint col = row; col < length; ++col) {
        a[k + 1 + row + size_t(k + 1 + col) * nm] -=
            v[row] * p[col] + p[row] * v[col];
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  for (uint i = lane; i < n; i += THREADS) {
    d[i] = a[i + size_t(i) * nm];
  }
  if (lane == 0) {
    if (n > 1) e[n - 2] = a[n - 2 + size_t(n - 1) * nm];
    e[n - 1] = 0.0f;
  }
}

kernel void eigen_ql_staged(
    device float *d [[buffer(0)]],
    device float *e [[buffer(1)]],
    device float *z [[buffer(2)]],
    device int *error [[buffer(3)]],
    device ulong2 *statistics [[buffer(4)]],
    constant staged_ql_params &params [[buffer(5)]],
    uint lane [[thread_position_in_threadgroup]],
    uint thread_count [[threads_per_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint n = params.n;
  threadgroup float diagonal_update[513];
  threadgroup float off_diagonal_update[513];
  threadgroup float local_d[513];
  threadgroup float local_e[513];
  // Rotations of the current QL sweep, applied to z after the sweep.
  threadgroup float rotation_cosine[513];
  threadgroup float rotation_sine[513];
  threadgroup uint swap_with[513];
  // Counted in registers (identical on every lane), stored at the end.
  ulong iteration_count = 0;
  ulong rotation_count = 0;
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  z += size_t(batch) * n * n;
  error += batch;
  statistics += batch;

  for (uint index = lane; index < n; index += thread_count) {
    local_d[index] = d[index];
    local_e[index] = e[index];
  }
  for (uint index = lane; index < n * n; index += thread_count) {
    z[index] = (index % n == index / n) ? 1.0f : 0.0f;
  }
  if (lane == 0) {
    *error = 0;
    statistics->x = 0;
    statistics->y = 0;
  }
  threadgroup_barrier(mem_flags::mem_device);

  for (uint l = 0; l < n; ++l) {
    uint iteration = 0;
    while (iteration++ < params.max_iterations) {
      uint m = l;
      while (m + 1 < n) {
        const float threshold =
            FLT_EPSILON * (abs(local_d[m]) + abs(local_d[m + 1]));
        if (abs(local_e[m]) <= threshold) break;
        ++m;
      }
      if (m == l) break;
      ++iteration_count;

      const float ratio =
          (local_d[l + 1] - local_d[l]) / (2.0f * local_e[l]);
      float g = local_d[m] - local_d[l] + local_e[l] /
          (ratio + copysign(sqrt(1.0f + ratio * ratio), ratio));
      float sine = 1.0f;
      float cosine = 1.0f;
      float shift = 0.0f;
      bool completed = false;
      int update_start = int(l) + 1;
      for (int i = int(m) - 1; i >= int(l); --i) {
        ++rotation_count;
        const float f = sine * local_e[i];
        const float b = cosine * local_e[i];
        const float radius = sqrt(f * f + g * g);
        if (lane == 0) off_diagonal_update[i + 1] = radius;
        if (radius == 0.0f) {
          if (lane == 0)
            diagonal_update[i + 1] = local_d[i + 1] - shift;
          update_start = i + 1;
          completed = true;
          break;
        }
        sine = f / radius;
        cosine = g / radius;
        const float old_diagonal = local_d[i + 1] - shift;
        const float rotation =
            (local_d[i] - old_diagonal) * sine + 2.0f * cosine * b;
        shift = sine * rotation;
        if (lane == 0)
          diagonal_update[i + 1] = old_diagonal + shift;
        g = cosine * rotation - b;
        if (lane == 0) {
          rotation_cosine[i] = cosine;
          rotation_sine[i] = sine;
        }
      }
      // Apply rotations m-1 .. stop to columns stop .. m of z, one row per
      // lane, carrying the updated column in a register. A sweep that ended
      // at radius == 0 (index update_start - 1) applies no rotation there.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int stop = completed ? update_start : int(l);
      if (stop < int(m)) {
        for (uint row = lane; row < n; row += thread_count) {
          float carry = z[row + size_t(m) * n];
          for (int i = int(m) - 1; i >= stop; --i) {
            const float left = z[row + size_t(i) * n];
            const float cosine_i = rotation_cosine[i];
            const float sine_i = rotation_sine[i];
            z[row + size_t(i + 1) * n] = sine_i * left + cosine_i * carry;
            carry = cosine_i * left - sine_i * carry;
          }
          z[row + size_t(stop) * n] = carry;
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
      if (lane == 0) {
        for (int index = update_start; index <= int(m); ++index) {
          local_d[index] = diagonal_update[index];
          local_e[index] = off_diagonal_update[index];
        }
        if (completed) {
          local_e[m] = 0.0f;
        } else {
          local_d[l] -= shift;
          local_e[l] = g;
          local_e[m] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
    if (lane == 0 && iteration > params.max_iterations)
      *error = int(l) + 1;
    threadgroup_barrier(mem_flags::mem_device);
    if (*error != 0) {
      if (lane == 0) *statistics = ulong2(iteration_count, rotation_count);
      return;
    }
  }

  if (lane == 0) {
    *statistics = ulong2(iteration_count, rotation_count);
    // Selection sort of the eigenvalues; record the column swaps so that
    // all lanes can apply them to their rows of z.
    for (uint i = 0; i + 1 < n; ++i) {
      uint minimum = i;
      for (uint j = i + 1; j < n; ++j) {
        if (local_d[j] < local_d[minimum]) minimum = j;
      }
      swap_with[i] = minimum;
      const float value = local_d[i];
      local_d[i] = local_d[minimum];
      local_d[minimum] = value;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint row = lane; row < n; row += thread_count) {
    for (uint i = 0; i + 1 < n; ++i) {
      const uint other = swap_with[i];
      if (other == i) continue;
      const float column = z[row + size_t(i) * n];
      z[row + size_t(i) * n] = z[row + size_t(other) * n];
      z[row + size_t(other) * n] = column;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint index = lane; index < n; index += thread_count) {
    d[index] = local_d[index];
    e[index] = local_e[index];
  }
}

kernel void eigen_backtransform_staged(
    device const float *reflectors [[buffer(0)]],
    device float *z [[buffer(1)]],
    constant staged_matrix_params &params [[buffer(2)]],
    uint lane [[thread_position_in_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint nm = params.nm;
  const uint n = params.n;
  reflectors += size_t(batch) * nm * n;
  z += size_t(batch) * n * n;
  threadgroup float temporary[256];
  for (uint col = lane; col < n; col += 256) {
    for (int k = int(n) - 3; k >= 0; --k) {
      const uint length = n - uint(k) - 1;
      float norm_squared = 0.0f;
      for (uint i = 0; i < length; ++i) {
        const float value =
            reflectors[uint(k) + 1 + i + size_t(k) * nm];
        norm_squared += value * value;
      }
      if (norm_squared == 0.0f) continue;
      const float beta = 2.0f / norm_squared;
      float projection = 0.0f;
      for (uint i = 0; i < length; ++i) {
        projection +=
            reflectors[uint(k) + 1 + i + size_t(k) * nm] *
            z[uint(k) + 1 + i + size_t(col) * n];
      }
      projection *= beta;
      for (uint i = 0; i < length; ++i) {
        temporary[lane] =
            reflectors[uint(k) + 1 + i + size_t(k) * nm] * projection;
        z[uint(k) + 1 + i + size_t(col) * n] -= temporary[lane];
      }
    }
  }
}
