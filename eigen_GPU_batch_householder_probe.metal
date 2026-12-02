#include <metal_stdlib>

using namespace metal;

struct probe_params {
  uint nm;
  uint n;
};

kernel void eigen_householder_probe(
    device float *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    device float *p [[buffer(3)]],
    constant probe_params &params [[buffer(4)]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (lane != 0) return;
  const uint n = params.n;
  const uint nm = params.nm;

  for (uint k = 0; k + 2 < n; ++k) {
    const uint length = n - k - 1;
    float norm_squared = 0.0f;
    for (uint i = 0; i < length; ++i) {
      const float x = a[k + 1 + i + size_t(k) * nm];
      norm_squared += x * x;
    }
    const float first = a[k + 1 + size_t(k) * nm];
    const float alpha = -copysign(sqrt(norm_squared), first);
    e[k] = alpha;
    a[k + 1 + size_t(k) * nm] = first - alpha;

    float vnorm = 0.0f;
    for (uint i = 0; i < length; ++i) {
      const float x = a[k + 1 + i + size_t(k) * nm];
      vnorm += x * x;
    }
    const float beta = 2.0f / vnorm;

    for (uint i = 0; i < length; ++i) {
      float value = 0.0f;
      for (uint j = 0; j < length; ++j) {
        value += a[k + 1 + i + size_t(k + 1 + j) * nm] *
                 a[k + 1 + j + size_t(k) * nm];
      }
      p[i] = beta * value;
    }

    float correction = 0.0f;
    for (uint i = 0; i < length; ++i) {
      correction += a[k + 1 + i + size_t(k) * nm] * p[i];
    }
    correction *= 0.5f * beta;
    for (uint i = 0; i < length; ++i) {
      p[i] -= correction * a[k + 1 + i + size_t(k) * nm];
    }

    for (uint i = 0; i < length; ++i) {
      for (uint j = 0; j < length; ++j) {
        a[k + 1 + i + size_t(k + 1 + j) * nm] -=
            a[k + 1 + i + size_t(k) * nm] * p[j] +
            p[i] * a[k + 1 + j + size_t(k) * nm];
      }
    }
  }

  for (uint i = 0; i < n; ++i) d[i] = a[i + size_t(i) * nm];
  if (n > 1) e[n - 2] = a[n - 1 + size_t(n - 2) * nm];
  e[n - 1] = 0.0f;
}

kernel void eigen_householder_parallel(
    device float *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    constant probe_params &params [[buffer(3)]],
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
        const float element =
            a[min(row, col) + size_t(max(row, col)) * nm];
        value += element * v[j];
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
