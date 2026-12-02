#include <metal_stdlib>

using namespace metal;

struct ql_params {
  uint n;
  uint max_iterations;
};

static inline void sort_eigenpairs(device float *d, device float *z, uint n)
{
  for (uint i = 0; i + 1 < n; ++i) {
    uint minimum = i;
    for (uint j = i + 1; j < n; ++j) {
      if (d[j] < d[minimum]) minimum = j;
    }
    if (minimum == i) continue;
    const float value = d[i];
    d[i] = d[minimum];
    d[minimum] = value;
    for (uint row = 0; row < n; ++row) {
      const float column = z[row + size_t(i) * n];
      z[row + size_t(i) * n] = z[row + size_t(minimum) * n];
      z[row + size_t(minimum) * n] = column;
    }
  }
}

kernel void eigen_ql_probe(
    device float *d [[buffer(0)]],
    device float *e [[buffer(1)]],
    device float *z [[buffer(2)]],
    device int *error [[buffer(3)]],
    device ulong2 *statistics [[buffer(4)]],
    constant ql_params &params [[buffer(5)]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (lane != 0) return;
  const uint n = params.n;
  for (uint index = 0; index < n * n; ++index) {
    z[index] = (index % n == index / n) ? 1.0f : 0.0f;
  }
  *error = 0;
  statistics->x = 0;
  statistics->y = 0;

  for (uint l = 0; l < n; ++l) {
    uint iteration = 0;
    while (iteration++ < params.max_iterations) {
      uint m = l;
      while (m + 1 < n) {
        const float threshold =
            FLT_EPSILON * (abs(d[m]) + abs(d[m + 1]));
        if (abs(e[m]) <= threshold) break;
        ++m;
      }
      if (m == l) break;

      const float ratio = (d[l + 1] - d[l]) / (2.0f * e[l]);
      float g = d[m] - d[l] + e[l] /
          (ratio + copysign(sqrt(1.0f + ratio * ratio), ratio));
      float sine = 1.0f;
      float cosine = 1.0f;
      float shift = 0.0f;
      bool completed = false;

      for (int i = int(m) - 1; i >= int(l); --i) {
        const float f = sine * e[i];
        const float b = cosine * e[i];
        e[i + 1] = sqrt(f * f + g * g);
        if (e[i + 1] == 0.0f) {
          d[i + 1] -= shift;
          e[m] = 0.0f;
          completed = true;
          break;
        }
        sine = f / e[i + 1];
        cosine = g / e[i + 1];
        g = d[i + 1] - shift;
        const float rotation = (d[i] - g) * sine + 2.0f * cosine * b;
        shift = sine * rotation;
        d[i + 1] = g + shift;
        g = cosine * rotation - b;
        for (uint row = 0; row < n; ++row) {
          const float left = z[row + size_t(i) * n];
          const float right = z[row + size_t(i + 1) * n];
          z[row + size_t(i + 1) * n] = sine * left + cosine * right;
          z[row + size_t(i) * n] = cosine * left - sine * right;
        }
      }
      if (!completed) {
        d[l] -= shift;
        e[l] = g;
        e[m] = 0.0f;
      }
    }
    if (iteration > params.max_iterations) {
      *error = int(l) + 1;
      return;
    }
  }
  sort_eigenpairs(d, z, n);
}

kernel void eigen_ql_parallel(
    device float *d [[buffer(0)]],
    device float *e [[buffer(1)]],
    device float *z [[buffer(2)]],
    device int *error [[buffer(3)]],
    device ulong2 *statistics [[buffer(4)]],
    constant ql_params &params [[buffer(5)]],
    uint lane [[thread_position_in_threadgroup]],
    uint thread_count [[threads_per_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint n = params.n;
  threadgroup float diagonal_update[513];
  threadgroup float off_diagonal_update[513];
  threadgroup float local_d[513];
  threadgroup float local_e[513];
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
      if (lane == 0) statistics->x++;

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
        if (lane == 0) statistics->y += 1;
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

        for (uint row = lane; row < n; row += thread_count) {
          const float left = z[row + size_t(i) * n];
          const float right = z[row + size_t(i + 1) * n];
          z[row + size_t(i + 1) * n] =
              sine * left + cosine * right;
          z[row + size_t(i) * n] =
              cosine * left - sine * right;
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
    if (lane == 0 && iteration > params.max_iterations) {
      *error = int(l) + 1;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (*error != 0) return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    for (uint i = 0; i + 1 < n; ++i) {
      uint minimum = i;
      for (uint j = i + 1; j < n; ++j) {
        if (local_d[j] < local_d[minimum]) minimum = j;
      }
      if (minimum == i) continue;
      const float value = local_d[i];
      local_d[i] = local_d[minimum];
      local_d[minimum] = value;
      for (uint row = 0; row < n; ++row) {
        const float column = z[row + size_t(i) * n];
        z[row + size_t(i) * n] = z[row + size_t(minimum) * n];
        z[row + size_t(minimum) * n] = column;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint index = lane; index < n; index += thread_count) {
    d[index] = local_d[index];
    e[index] = local_e[index];
  }
}
