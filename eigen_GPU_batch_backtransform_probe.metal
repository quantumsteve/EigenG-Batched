#include <metal_stdlib>

using namespace metal;

struct backtransform_params {
  uint nm;
  uint n;
};

kernel void eigen_backtransform_probe(
    device const float *reflectors [[buffer(0)]],
    device float *z [[buffer(1)]],
    constant backtransform_params &params [[buffer(2)]],
    uint lane [[thread_position_in_threadgroup]])
{
  if (lane != 0) return;

  const uint nm = params.nm;
  const uint n = params.n;
  for (int k = int(n) - 3; k >= 0; --k) {
    const uint length = n - uint(k) - 1;
    float norm_squared = 0.0f;
    for (uint i = 0; i < length; ++i) {
      const float value =
          reflectors[uint(k) + 1 + i + size_t(k) * nm];
      norm_squared += value * value;
    }
    const float beta = 2.0f / norm_squared;

    for (uint col = 0; col < n; ++col) {
      float projection = 0.0f;
      for (uint i = 0; i < length; ++i) {
        projection +=
            reflectors[uint(k) + 1 + i + size_t(k) * nm] *
            z[uint(k) + 1 + i + size_t(col) * n];
      }
      projection *= beta;
      for (uint i = 0; i < length; ++i) {
        z[uint(k) + 1 + i + size_t(col) * n] -=
            reflectors[uint(k) + 1 + i + size_t(k) * nm] * projection;
      }
    }
  }
}

kernel void eigen_backtransform_parallel(
    device const float *reflectors [[buffer(0)]],
    device float *z [[buffer(1)]],
    constant backtransform_params &params [[buffer(2)]],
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
