#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "eigen_GPU_batch.h"

static void serial_householder(std::vector<float> &a, std::vector<float> &d,
                               std::vector<float> &e, int n, int nm)
{
  for (int k = 0; k < n - 2; ++k) {
    float norm_squared = 0.0f;
    const int length = n - k - 1;
    for (int i = 0; i < length; ++i) {
      const float x = a[k + 1 + i + static_cast<size_t>(k) * nm];
      norm_squared += x * x;
    }

    const float first = a[k + 1 + static_cast<size_t>(k) * nm];
    const float alpha = -std::copysign(std::sqrt(norm_squared), first);
    e[k] = alpha;
    if (length == 0) continue;
    a[k + 1 + static_cast<size_t>(k) * nm] = first - alpha;

    float vnorm = 0.0f;
    for (int i = 0; i < length; ++i) {
      const float x = a[k + 1 + i + static_cast<size_t>(k) * nm];
      vnorm += x * x;
    }
    const float beta = 2.0f / vnorm;

    std::vector<float> p(length);
    for (int i = 0; i < length; ++i) {
      float value = 0.0f;
      for (int j = 0; j < length; ++j) {
        value += a[k + 1 + i + static_cast<size_t>(k + 1 + j) * nm] *
                 a[k + 1 + j + static_cast<size_t>(k) * nm];
      }
      p[i] = beta * value;
    }

    float correction = 0.0f;
    for (int i = 0; i < length; ++i) {
      correction += a[k + 1 + i + static_cast<size_t>(k) * nm] * p[i];
    }
    correction *= 0.5f * beta;
    for (int i = 0; i < length; ++i) {
      p[i] -= correction * a[k + 1 + i + static_cast<size_t>(k) * nm];
    }

    for (int i = 0; i < length; ++i) {
      for (int j = 0; j < length; ++j) {
        a[k + 1 + i + static_cast<size_t>(k + 1 + j) * nm] -=
            a[k + 1 + i + static_cast<size_t>(k) * nm] * p[j] +
            p[i] * a[k + 1 + j + static_cast<size_t>(k) * nm];
      }
    }
  }

  for (int i = 0; i < n; ++i) d[i] = a[i + static_cast<size_t>(i) * nm];
  if (n > 1) e[n - 2] = a[n - 1 + static_cast<size_t>(n - 2) * nm];
  e[n - 1] = 0.0f;
}

static float maximum_difference(const std::vector<float> &a,
                                const std::vector<float> &b)
{
  float result = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return INFINITY;
    }
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

// Reflectors: v_k is stored below the diagonal in column k by both the
// serial and the parallel kernel, up to scale (the parallel kernel
// normalizes v_0 = 1), so each is divided by its first entry. (The parallel
// kernel leaves the trailing upper triangle partly updated, so that is not
// compared.)
static float maximum_reflector_difference(const std::vector<float> &a,
                                          const std::vector<float> &b,
                                          int nm, int n)
{
  float result = 0.0f;
  for (int col = 0; col + 2 < n; ++col) {
    const float a0 = a[col + 1 + static_cast<size_t>(col) * nm];
    const float b0 = b[col + 1 + static_cast<size_t>(col) * nm];
    if (a0 == 0.0f || b0 == 0.0f) {
      if (a0 != b0) return INFINITY;  // one zero reflector, one not
      continue;
    }
    for (int row = col + 1; row < n; ++row) {
      const float left = a[row + static_cast<size_t>(col) * nm] / a0;
      const float right = b[row + static_cast<size_t>(col) * nm] / b0;
      if (!std::isfinite(left) || !std::isfinite(right)) return INFINITY;
      result = std::max(result, std::abs(left - right));
    }
  }
  return result;
}

static float maximum_upper_difference(const std::vector<float> &a,
                                      const std::vector<float> &b,
                                      int nm, int n)
{
  float result = 0.0f;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row <= col; ++row) {
      const float left = a[row + static_cast<size_t>(col) * nm];
      const float right = b[row + static_cast<size_t>(col) * nm];
      if (!std::isfinite(left) || !std::isfinite(right)) return INFINITY;
      result = std::max(result, std::abs(left - right));
    }
  }
  return result;
}

static float tridiagonal_residual(const std::vector<float> &d,
                                  const std::vector<float> &e,
                                  const std::vector<float> &values,
                                  const std::vector<float> &vectors, int n)
{
  float maximum = 0.0f;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      float actual = d[row] * vectors[row + static_cast<size_t>(col) * n];
      if (row > 0) {
        actual += e[row - 1] *
                  vectors[row - 1 + static_cast<size_t>(col) * n];
      }
      if (row + 1 < n) {
        actual += e[row] *
                  vectors[row + 1 + static_cast<size_t>(col) * n];
      }
      const float expected =
          values[col] * vectors[row + static_cast<size_t>(col) * n];
      maximum = std::max(maximum, std::abs(actual - expected));
    }
  }
  return maximum;
}

static float orthogonality(const std::vector<float> &vectors, int n)
{
  float maximum = 0.0f;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      float value = 0.0f;
      for (int row = 0; row < n; ++row) {
        value += vectors[row + static_cast<size_t>(i) * n] *
                 vectors[row + static_cast<size_t>(j) * n];
      }
      maximum = std::max(maximum, std::abs(value - (i == j ? 1.0f : 0.0f)));
    }
  }
  return maximum;
}

static void serial_backtransform(const std::vector<float> &reflectors,
                                 std::vector<float> &vectors, int nm, int n)
{
  for (int k = n - 3; k >= 0; --k) {
    const int length = n - k - 1;
    float norm_squared = 0.0f;
    for (int i = 0; i < length; ++i) {
      const float value =
          reflectors[k + 1 + i + static_cast<size_t>(k) * nm];
      norm_squared += value * value;
    }
    const float beta = 2.0f / norm_squared;
    for (int col = 0; col < n; ++col) {
      float projection = 0.0f;
      for (int i = 0; i < length; ++i) {
        projection +=
            reflectors[k + 1 + i + static_cast<size_t>(k) * nm] *
            vectors[k + 1 + i + static_cast<size_t>(col) * n];
      }
      projection *= beta;
      for (int i = 0; i < length; ++i) {
        vectors[k + 1 + i + static_cast<size_t>(col) * n] -=
            reflectors[k + 1 + i + static_cast<size_t>(k) * nm] * projection;
      }
    }
  }
}

static float full_residual(const std::vector<float> &matrix,
                           const std::vector<float> &values,
                           const std::vector<float> &vectors, int nm, int n)
{
  float maximum = 0.0f;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      float actual = 0.0f;
      for (int k = 0; k < n; ++k) {
        actual += matrix[row + static_cast<size_t>(k) * nm] *
                  vectors[k + static_cast<size_t>(col) * n];
      }
      const float expected =
          values[col] * vectors[row + static_cast<size_t>(col) * n];
      maximum = std::max(maximum, std::abs(actual - expected));
    }
  }
  return maximum;
}

int main()
{
  constexpr int sizes[] = {3, 4, 8, 16, 32, 64, 128};
  for (int n : sizes) {
    const int nm = n + (n & 1);
    std::vector<float> input(static_cast<size_t>(nm) * n);
    std::mt19937 generator(800 + n);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row <= col; ++row) {
        const float value = distribution(generator);
        input[row + static_cast<size_t>(col) * nm] = value;
        input[col + static_cast<size_t>(row) * nm] = value;
      }
    }

    std::vector<float> cpu = input;
    std::vector<float> cpu_d(n);
    std::vector<float> cpu_e(n);
    serial_householder(cpu, cpu_d, cpu_e, n, nm);

    std::vector<float> gpu = input;
    std::vector<float> gpu_d(n);
    std::vector<float> gpu_e(n);
    int status = eigen_GPU_batch_householder_probe(
        nm, n, gpu.data(), gpu_d.data(), gpu_e.data());
    if (status != 0) {
      std::printf("N=%3d probe failed with status %d\n", n, status);
      return 1;
    }
    std::vector<float> parallel_gpu = input;
    std::vector<float> parallel_d(n);
    std::vector<float> parallel_e(n);
    const int parallel_status =
        eigen_GPU_batch_householder_parallel_probe(
            nm, n, parallel_gpu.data(), parallel_d.data(),
            parallel_e.data());
    float parallel_repeat_difference = 0.0f;
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::vector<float> repeated_a = input;
      std::vector<float> repeated_d(n);
      std::vector<float> repeated_e(n);
      const int repeated_status =
          eigen_GPU_batch_householder_parallel_probe(
              nm, n, repeated_a.data(), repeated_d.data(),
              repeated_e.data());
      if (repeated_status != 0) return repeated_status;
      parallel_repeat_difference = std::max(parallel_repeat_difference,
          maximum_upper_difference(parallel_gpu, repeated_a, nm, n));
      parallel_repeat_difference = std::max(parallel_repeat_difference,
          maximum_difference(parallel_d, repeated_d));
      parallel_repeat_difference = std::max(parallel_repeat_difference,
          maximum_difference(parallel_e, repeated_e));
    }

    float repeat_difference = 0.0f;
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::vector<float> repeated = input;
      std::vector<float> repeated_d(n);
      std::vector<float> repeated_e(n);
      const int repeated_status = eigen_GPU_batch_householder_probe(
          nm, n, repeated.data(), repeated_d.data(), repeated_e.data());
      if (repeated_status != 0) return repeated_status;
      repeat_difference = std::max(repeat_difference,
          maximum_difference(gpu, repeated));
      repeat_difference = std::max(repeat_difference,
          maximum_difference(gpu_d, repeated_d));
      repeat_difference = std::max(repeat_difference,
          maximum_difference(gpu_e, repeated_e));
    }

    const std::vector<float> tridiagonal_d = gpu_d;
    const std::vector<float> tridiagonal_e = gpu_e;
    std::vector<float> ql_d = tridiagonal_d;
    std::vector<float> ql_e = tridiagonal_e;
    std::vector<float> ql_z(static_cast<size_t>(n) * n);
    const int ql_status = eigen_GPU_batch_ql_probe(n, ql_d.data(),
                                                   ql_e.data(), ql_z.data());

    std::vector<float> lapack_d = tridiagonal_d;
    std::vector<float> lapack_e = tridiagonal_e;
    std::vector<float> lapack_z(static_cast<size_t>(n) * n);
    std::vector<float> lapack_work(std::max(1, 2 * n - 2));
    char jobz = 'V';
    int order = n;
    int leading_dimension = n;
    int lapack_info = 0;
    sstev_(&jobz, &order, lapack_d.data(), lapack_e.data(), lapack_z.data(),
           &leading_dimension, lapack_work.data(), &lapack_info);

    std::vector<float> cpu_back = ql_z;
    serial_backtransform(gpu, cpu_back, nm, n);
    std::vector<float> metal_back = ql_z;
    const int back_status = eigen_GPU_batch_backtransform_probe(
        nm, n, gpu.data(), metal_back.data());
    std::vector<float> parallel_back = ql_z;
    const int parallel_back_status =
        eigen_GPU_batch_backtransform_parallel_probe(
            nm, n, gpu.data(), parallel_back.data());
    float back_repeat_difference = 0.0f;
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::vector<float> repeated = ql_z;
      const int repeated_status = eigen_GPU_batch_backtransform_probe(
          nm, n, gpu.data(), repeated.data());
      if (repeated_status != 0) return repeated_status;
      back_repeat_difference = std::max(back_repeat_difference,
          maximum_difference(metal_back, repeated));
    }

    float ql_repeat_difference = 0.0f;
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::vector<float> repeated_d = tridiagonal_d;
      std::vector<float> repeated_e = tridiagonal_e;
      std::vector<float> repeated_z(static_cast<size_t>(n) * n);
      const int repeated_status = eigen_GPU_batch_ql_probe(
          n, repeated_d.data(), repeated_e.data(), repeated_z.data());
      if (repeated_status != 0) return repeated_status;
      ql_repeat_difference = std::max(ql_repeat_difference,
          maximum_difference(ql_d, repeated_d));
      ql_repeat_difference = std::max(ql_repeat_difference,
          maximum_difference(ql_z, repeated_z));
    }
    std::vector<float> parallel_ql_d = tridiagonal_d;
    std::vector<float> parallel_ql_e = tridiagonal_e;
    std::vector<float> parallel_ql_z(static_cast<size_t>(n) * n);
    const int parallel_ql_status = eigen_GPU_batch_ql_parallel_probe(
        n, parallel_ql_d.data(), parallel_ql_e.data(),
        parallel_ql_z.data());
    float parallel_ql_repeat_difference = 0.0f;
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::vector<float> repeated_d = tridiagonal_d;
      std::vector<float> repeated_e = tridiagonal_e;
      std::vector<float> repeated_z(static_cast<size_t>(n) * n);
      const int repeated_status = eigen_GPU_batch_ql_parallel_probe(
          n, repeated_d.data(), repeated_e.data(), repeated_z.data());
      if (repeated_status != 0) return repeated_status;
      parallel_ql_repeat_difference = std::max(
          parallel_ql_repeat_difference,
          maximum_difference(parallel_ql_d, repeated_d));
      parallel_ql_repeat_difference = std::max(
          parallel_ql_repeat_difference,
          maximum_difference(parallel_ql_z, repeated_z));
    }
    std::vector<float> parallel_pipeline_d = parallel_d;
    std::vector<float> parallel_pipeline_e = parallel_e;
    std::vector<float> parallel_pipeline_z(static_cast<size_t>(n) * n);
    const int parallel_pipeline_status = eigen_GPU_batch_ql_parallel_probe(
        n, parallel_pipeline_d.data(), parallel_pipeline_e.data(),
        parallel_pipeline_z.data());
    const int parallel_full_status = parallel_pipeline_status == 0 ?
        eigen_GPU_batch_backtransform_parallel_probe(
            nm, n, parallel_gpu.data(), parallel_pipeline_z.data()) : 1;

    std::printf("N=%3d d=%.3e e=%.3e matrix=%.3e repeat=%.3e "
                "parallel_d=%.3e parallel_e=%.3e parallel_reflectors=%.3e "
                "parallel_repeat=%.3e parallel_res=%.3e parallel_orth=%.3e "
                "ql=%.3e ql_res=%.3e ql_orth=%.3e ql_repeat=%.3e "
                "parallel_ql=%.3e parallel_ql_res=%.3e "
                "parallel_ql_orth=%.3e parallel_ql_repeat=%.3e "
                "back=%.3e back_res=%.3e back_orth=%.3e "
                "back_repeat=%.3e parallel_back=%.3e status=%d/%d/%d/%d\n", n,
                maximum_difference(cpu_d, gpu_d),
                maximum_difference(cpu_e, gpu_e),
                maximum_difference(cpu, gpu),
                repeat_difference,
                maximum_difference(gpu_d, parallel_d),
                maximum_difference(gpu_e, parallel_e),
                maximum_reflector_difference(gpu, parallel_gpu, nm, n),
                parallel_repeat_difference,
                full_residual(input, parallel_pipeline_d, parallel_pipeline_z,
                              nm, n),
                orthogonality(parallel_pipeline_z, n),
                ql_status == 0 && lapack_info == 0 ?
                    maximum_difference(lapack_d, ql_d) : INFINITY,
                tridiagonal_residual(tridiagonal_d, tridiagonal_e,
                                     ql_d, ql_z, n),
                orthogonality(ql_z, n),
                ql_repeat_difference,
                maximum_difference(ql_d, parallel_ql_d),
                tridiagonal_residual(tridiagonal_d, tridiagonal_e,
                                     parallel_ql_d, parallel_ql_z, n),
                orthogonality(parallel_ql_z, n),
                parallel_ql_repeat_difference,
                maximum_difference(cpu_back, metal_back),
                full_residual(input, ql_d, metal_back, nm, n),
                orthogonality(metal_back, n),
                back_repeat_difference,
                maximum_difference(metal_back, parallel_back),
                ql_status,
                lapack_info,
                back_status,
                parallel_back_status);
    if (parallel_ql_status != 0) return parallel_ql_status;
    if (parallel_full_status != 0) return parallel_full_status;
    if (parallel_status != 0) return parallel_status;
  }
  return 0;
}
