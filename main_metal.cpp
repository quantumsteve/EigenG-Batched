#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include "eigen_GPU_batch.h"

static float residual(const std::vector<float> &matrix,
                      const std::vector<float> &eigenvectors,
                      const std::vector<float> &eigenvalues,
                      int nm, int n)
{
  float maximum = 0.0f;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      float actual = 0.0f;
      for (int k = 0; k < n; ++k) {
        actual += matrix[row + static_cast<size_t>(k) * nm] *
                  eigenvectors[k + static_cast<size_t>(col) * nm];
      }
      const float expected =
          eigenvalues[col] * eigenvectors[row + static_cast<size_t>(col) * nm];
      maximum = std::max(maximum, std::abs(actual - expected));
    }
  }
  return maximum;
}

static float orthogonality(const std::vector<float> &vectors, int nm, int n)
{
  float maximum = 0.0f;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      float value = 0.0f;
      for (int k = 0; k < n; ++k) {
        value += vectors[k + static_cast<size_t>(i) * nm] *
                 vectors[k + static_cast<size_t>(j) * nm];
      }
      maximum = std::max(maximum, std::abs(value - (i == j ? 1.0f : 0.0f)));
    }
  }
  return maximum;
}

using complex = gpuFloatComplex;

static complex complex_multiply(complex x, complex y)
{
  return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
}

static complex complex_add(complex x, complex y)
{
  return {x.x + y.x, x.y + y.y};
}

static complex complex_conjugate(complex x)
{
  return {x.x, -x.y};
}

static float complex_magnitude(complex x)
{
  return std::hypot(x.x, x.y);
}

static float complex_residual(const std::vector<complex> &matrix,
                              const std::vector<complex> &vectors,
                              const std::vector<float> &values,
                              int nm, int n)
{
  float maximum = 0.0f;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      complex actual = {0.0f, 0.0f};
      for (int k = 0; k < n; ++k) {
        actual = complex_add(actual, complex_multiply(
            matrix[row + static_cast<size_t>(k) * nm],
            vectors[k + static_cast<size_t>(col) * nm]));
      }
      const complex expected = {
          values[col] * vectors[row + static_cast<size_t>(col) * nm].x,
          values[col] * vectors[row + static_cast<size_t>(col) * nm].y};
      actual.x -= expected.x;
      actual.y -= expected.y;
      maximum = std::max(maximum, complex_magnitude(actual));
    }
  }
  return maximum;
}

static float complex_orthogonality(const std::vector<complex> &vectors,
                                   int nm, int n)
{
  float maximum = 0.0f;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      complex value = {0.0f, 0.0f};
      for (int k = 0; k < n; ++k) {
        value = complex_add(value, complex_multiply(
            complex_conjugate(vectors[k + static_cast<size_t>(i) * nm]),
            vectors[k + static_cast<size_t>(j) * nm]));
      }
      value.x -= i == j ? 1.0f : 0.0f;
      maximum = std::max(maximum, complex_magnitude(value));
    }
  }
  return maximum;
}

static double metal_solve(int batch, int nm, int n,
                          const std::vector<float> &original)
{
  std::vector<float> matrix = original;
  std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
  size_t workspace_size = 0;
  eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(),
                     reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
  std::vector<float> workspace(workspace_size / sizeof(float));

  const auto start = std::chrono::steady_clock::now();
  eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(), eigenvalues.data(),
                     workspace.data(), nullptr);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       start).count();
}

static double staged_solve(int batch, int nm, int n,
                           const std::vector<float> &original)
{
  std::vector<float> matrix = original;
  std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
  const auto start = std::chrono::steady_clock::now();
  const int status =
      eigen_GPU_batch_FP_staged(batch, nm, n, n, matrix.data(),
                                eigenvalues.data());
  if (status != 0) return -1.0;
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       start).count();
}

static double jacobi_solve(int batch, int nm, int n,
                           const std::vector<float> &original)
{
  std::vector<float> matrix = original;
  std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
  size_t workspace_size = 0;
  eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(),
                     reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
  std::vector<float> workspace(workspace_size / sizeof(float));
  const auto start = std::chrono::steady_clock::now();
  setenv("EIGENG_METAL_CUTOFF", "513", 1);
  eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(), eigenvalues.data(),
                     workspace.data(), nullptr);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       start).count();
}

static std::vector<float> make_stress_matrix(int n, int nm,
                                             const std::string &kind,
                                             float scale)
{
  std::vector<float> matrix(static_cast<size_t>(nm) * n, 0.0f);
  std::vector<float> q(static_cast<size_t>(n) * n, 0.0f);
  std::mt19937 generator(7001);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  if (kind == "diagonal") {
    for (int i = 0; i < n; ++i) {
      matrix[i + static_cast<size_t>(i) * nm] =
          scale * static_cast<float>(i - n / 2);
    }
    return matrix;
  }

  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      q[row + static_cast<size_t>(col) * n] = distribution(generator);
    }
    for (int previous = 0; previous < col; ++previous) {
      float projection = 0.0f;
      for (int row = 0; row < n; ++row) {
        projection += q[row + static_cast<size_t>(col) * n] *
                      q[row + static_cast<size_t>(previous) * n];
      }
      for (int row = 0; row < n; ++row) {
        q[row + static_cast<size_t>(col) * n] -= projection *
            q[row + static_cast<size_t>(previous) * n];
      }
    }
    float norm = 0.0f;
    for (int row = 0; row < n; ++row) {
      const float value = q[row + static_cast<size_t>(col) * n];
      norm += value * value;
    }
    norm = std::sqrt(norm);
    for (int row = 0; row < n; ++row) {
      q[row + static_cast<size_t>(col) * n] /= norm;
    }
  }

  std::vector<float> eigenvalues(n);
  for (int i = 0; i < n; ++i) {
    if (kind == "repeated") {
      eigenvalues[i] = scale * static_cast<float>(i / 4);
    } else if (kind == "clustered") {
      eigenvalues[i] = scale *
          (1.0f + static_cast<float>(i) * 8.0f *
           std::numeric_limits<float>::epsilon());
    } else {
      eigenvalues[i] = scale * std::pow(10.0f,
          -6.0f * static_cast<float>(i) / std::max(1, n - 1));
    }
  }

  for (int col = 0; col < n; ++col) {
    for (int row = 0; row <= col; ++row) {
      float value = 0.0f;
      for (int k = 0; k < n; ++k) {
        value += q[row + static_cast<size_t>(k) * n] *
                 eigenvalues[k] *
                 q[col + static_cast<size_t>(k) * n];
      }
      matrix[row + static_cast<size_t>(col) * nm] = value;
      matrix[col + static_cast<size_t>(row) * nm] = value;
    }
  }
  return matrix;
}

// Runs solve(first, last) over contiguous chunks of [0, batch) on the CPU
// cores, about four chunks per core, as the library's Accelerate route does.
// Each call owns its LAPACK workspace. Returns false if any chunk fails.
static bool cpu_parallel(int batch,
                         const std::function<bool(int, int)> &solve)
{
  const int cores =
      std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int target = std::max(1, std::min(batch, 4 * cores));
  struct context {
    const std::function<bool(int, int)> *solve;
    int batch;
    int chunk;
    std::mutex lock;
    bool ok;
  } shared = {&solve, batch, (batch + target - 1) / target, {}, true};
  const int chunks = (batch + shared.chunk - 1) / shared.chunk;
  dispatch_apply_f(static_cast<size_t>(chunks), DISPATCH_APPLY_AUTO, &shared,
                   [](void *opaque, size_t k) {
    auto *c = static_cast<context *>(opaque);
    const int first = static_cast<int>(k) * c->chunk;
    if (!(*c->solve)(first, std::min(c->batch, first + c->chunk))) {
      std::lock_guard<std::mutex> guard(c->lock);
      c->ok = false;
    }
  });
  return shared.ok;
}

// Accelerate ssyev over the batch, on one core or (parallel) on all of them.
static double accelerate_solve(int batch, int nm, int n,
                               const std::vector<float> &original,
                               bool parallel = true)
{
  std::vector<float> matrix = original;
  std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
  char jobz = 'V';
  char uplo = 'U';
  int order = n;
  int leading_dimension = nm;
  int info = 0;
  int lwork_query = -1;
  float workspace_query = 0.0f;
  ssyev_(&jobz, &uplo, &order, matrix.data(), &leading_dimension,
         eigenvalues.data(), &workspace_query, &lwork_query, &info);
  if (info != 0) return -1.0;
  const int workspace_length =
      std::max(1, static_cast<int>(workspace_query));

  auto solve = [&](int first, int last) {
    std::vector<float> workspace(static_cast<size_t>(workspace_length));
    char job = jobz, triangle = uplo;
    int size = order, leading = leading_dimension;
    for (int id = first; id < last; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      int workspace_size = workspace_length;
      int solve_info = 0;
      ssyev_(&job, &triangle, &size, matrix.data() + offset, &leading,
             eigenvalues.data() + static_cast<size_t>(id) * n,
             workspace.data(), &workspace_size, &solve_info);
      if (solve_info != 0) return false;
    }
    return true;
  };
  const auto start = std::chrono::steady_clock::now();
  const bool ok = parallel ? cpu_parallel(batch, solve) : solve(0, batch);
  if (!ok) return -1.0;
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       start).count();
}

static int run_benchmark()
{
  struct benchmark_case {
    int n;
    int batch;
  };
  constexpr benchmark_case cases[] = {
      {4, 16384}, {8, 4096}, {16, 1024}, {32, 256},
      {64, 64},   {128, 16}, {256, 4},   {512, 1}};
  std::mt19937 generator(246813579);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  std::puts("float symmetric eigensolver benchmark (3 samples, best time)");
  for (const benchmark_case &test : cases) {
    const int nm = test.n + (test.n & 1);
    std::vector<float> original(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * test.n;
      for (int col = 0; col < test.n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          original[offset + row + static_cast<size_t>(col) * nm] = value;
          original[offset + col + static_cast<size_t>(row) * nm] = value;
        }
      }
    }

    metal_solve(test.batch, nm, test.n, original);
    accelerate_solve(test.batch, nm, test.n, original);

    double metal_best = 1.0e100;
    double serial_best = 1.0e100;
    double accelerate_best = 1.0e100;
    for (int sample = 0; sample < 3; ++sample) {
      metal_best = std::min(metal_best,
          metal_solve(test.batch, nm, test.n, original));
      serial_best = std::min(serial_best,
          accelerate_solve(test.batch, nm, test.n, original, false));
      accelerate_best = std::min(accelerate_best,
          accelerate_solve(test.batch, nm, test.n, original));
    }
    std::printf("N=%3d batch=%5d Metal=%.4fs Accelerate-1core=%.4fs "
                "Accelerate-all=%.4fs speedup=%.2fx\n",
                test.n, test.batch, metal_best, serial_best, accelerate_best,
                accelerate_best / metal_best);
  }
  return 0;
}

static int run_staged_benchmark()
{
  struct benchmark_case {
    int n;
    int batch;
  };
  constexpr benchmark_case cases[] = {
      {32, 16}, {32, 64}, {64, 8}, {64, 32},
      {128, 2}, {128, 8}, {256, 2}, {512, 1}};
  std::mt19937 generator(975318642);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  std::puts("staged Metal versus Accelerate (3 samples, best time)");
  for (const benchmark_case &test : cases) {
    const int nm = test.n + (test.n & 1);
    std::vector<float> input(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * test.n;
      for (int col = 0; col < test.n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] = value;
        }

      }
    }
    staged_solve(test.batch, nm, test.n, input);
    accelerate_solve(test.batch, nm, test.n, input);

    double staged_best = 1.0e100;
    double serial_best = 1.0e100;
    double accelerate_best = 1.0e100;
    for (int sample = 0; sample < 3; ++sample) {
      staged_best = std::min(staged_best,
          staged_solve(test.batch, nm, test.n, input));
      serial_best = std::min(serial_best,
          accelerate_solve(test.batch, nm, test.n, input, false));
      accelerate_best = std::min(accelerate_best,
          accelerate_solve(test.batch, nm, test.n, input));
    }
    std::printf("N=%3d batch=%2d Metal-staged=%.4fs Accelerate-1core=%.4fs "
                "Accelerate-all=%.4fs speedup=%.2fx\n",
                test.n, test.batch, staged_best, serial_best, accelerate_best,
                accelerate_best / staged_best);
  }
  return 0;
}

static int run_crossover_benchmark()
{
  struct benchmark_case {
    int n;
    int batch;
  };
  constexpr benchmark_case cases[] = {
      {32, 4},  {32, 16}, {32, 64}, {64, 2}, {64, 8},
      {64, 32}, {128, 1}, {128, 4}, {128, 8}};
  std::mt19937 generator(11235813);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  std::puts("Metal Jacobi / staged versus Accelerate");
  for (const benchmark_case &test : cases) {
    const int nm = test.n + (test.n & 1);
    std::vector<float> input(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * test.n;
      for (int col = 0; col < test.n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] = value;
        }

      }
    }

    staged_solve(test.batch, nm, test.n, input);
    if (test.n < 128) jacobi_solve(test.batch, nm, test.n, input);
    accelerate_solve(test.batch, nm, test.n, input);

    double staged_best = 1.0e100;
    double jacobi_best = 1.0e100;
    double accelerate_best = 1.0e100;
    for (int sample = 0; sample < 5; ++sample) {
      staged_best = std::min(staged_best,
          staged_solve(test.batch, nm, test.n, input));
      if (test.n < 128) {
        jacobi_best = std::min(jacobi_best,
            jacobi_solve(test.batch, nm, test.n, input));
      }
      accelerate_best = std::min(accelerate_best,
          accelerate_solve(test.batch, nm, test.n, input));
    }
    const double best_gpu = std::min(staged_best, jacobi_best);
    const std::string jacobi_text =
        test.n < 128 ? std::to_string(jacobi_best) + "s" : "n/a";
    std::printf("N=%3d L=%2d jacobi=%s staged=%.4fs Accelerate=%.4fs "
                "gpu/CPU=%.2fx\n",
                test.n, test.batch,
                jacobi_text.c_str(),
                staged_best, accelerate_best,
                accelerate_best / best_gpu);
  }
  return 0;
}

static int run_warmup_benchmark()
{
  struct benchmark_case {
    int n;
    int batch;
  };
  constexpr benchmark_case cases[] = {
      {8, 256}, {16, 128}, {32, 64}, {64, 32}};
  std::mt19937 generator(161803);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::puts("Jacobi cold first call versus warm repeated calls");
  for (const benchmark_case &test : cases) {
    const int nm = test.n + (test.n & 1);
    std::vector<float> input(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * test.n;
      for (int col = 0; col < test.n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] = value;
        }
      }
    }
    double cold = jacobi_solve(test.batch, nm, test.n, input);
    double warm = 1.0e100;
    for (int sample = 0; sample < 20; ++sample) {
      warm = std::min(warm, jacobi_solve(test.batch, nm, test.n, input));
    }
    std::printf("N=%3d L=%3d cold=%.6fs warm=%.6fs ratio=%.2fx\n",
                test.n, test.batch, cold, warm, cold / warm);
  }
  return 0;
}

static int run_stress_test()
{
  struct stress_case {
    const char *name;
    int n;
    int batch;
    int padding;
    float scale;
  };
  constexpr stress_case cases[] = {
      {"diagonal", 32, 64, 7, 1.0e-3f},
      {"repeated", 64, 32, 3, 1.0f},
      {"clustered", 64, 32, 5, 1.0f},
      {"ill-scaled", 128, 8, 1, 1.0e3f},
      {"repeated", 256, 4, 3, 1.0e-2f},
      {"clustered", 128, 8, 0, 1.0e-3f}};
  unsetenv("EIGENG_METAL_CUTOFF");
  unsetenv("EIGENG_METAL_MIN_BATCH");

  bool failed = false;
  for (const stress_case &test : cases) {
    const int nm = test.n + test.padding;
    std::vector<float> original =
        make_stress_matrix(test.n, nm, test.name, test.scale);
    std::vector<float> batch_input(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      std::copy(original.begin(), original.end(),
                batch_input.begin() +
                static_cast<size_t>(id) * nm * test.n);
    }

    std::vector<float> matrix = batch_input;
    std::vector<float> values(
        static_cast<size_t>(test.batch) * test.n);
    size_t workspace_size = 0;
    eigen_GPU_batch_FP(test.batch, nm, test.n, test.n, matrix.data(),
        reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
    std::vector<float> workspace(workspace_size / sizeof(float));
    eigen_GPU_batch_FP(test.batch, nm, test.n, test.n, matrix.data(),
                       values.data(), workspace.data(), nullptr);

    float maximum_residual = 0.0f;
    float maximum_orthogonality = 0.0f;
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset =
          static_cast<size_t>(id) * nm * test.n;
      const std::vector<float> input(
          batch_input.begin() + offset,
          batch_input.begin() + offset + nm * test.n);
      const std::vector<float> vectors(
          matrix.begin() + offset,
          matrix.begin() + offset + nm * test.n);
      const std::vector<float> eigenvalues(
          values.begin() + static_cast<size_t>(id) * test.n,
          values.begin() + static_cast<size_t>(id + 1) * test.n);
      maximum_residual = std::max(maximum_residual,
          residual(input, vectors, eigenvalues, nm, test.n));
      maximum_orthogonality = std::max(maximum_orthogonality,
          orthogonality(vectors, nm, test.n));
    }
    const float residual_tolerance =
        2.0e-2f * std::max(1.0f, test.scale) * test.n;
    const float orthogonality_tolerance = 2.0e-2f;
    const bool ok = std::isfinite(maximum_residual) &&
        std::isfinite(maximum_orthogonality) &&
        maximum_residual <= residual_tolerance &&
        maximum_orthogonality <= orthogonality_tolerance;
    std::printf("%-10s N=%3d L=%2d nm=%3d residual=%.3e "
                "orthogonality=%.3e %s\n",
                test.name, test.n, test.batch, nm,
                maximum_residual, maximum_orthogonality,
                ok ? "ok" : "FAIL");
    failed = failed || !ok;
  }
  return failed ? 1 : 0;
}

static std::vector<float> random_symmetric(std::mt19937 &generator, int batch,
                                           int nm, int n, float scale);
static bool check_real_batch(const std::vector<float> &original,
                             const std::vector<float> &vectors,
                             const std::vector<float> &values,
                             int batch, int nm, int n, int m,
                             bool verbose = true);

// Both sides of each automatic real-routing threshold, with full residual
// and orthogonality checks.
static int run_routing_test()
{
  struct route { int n; int batch; };
  constexpr route routes[] = {
      {7, 16384},   {8, 8192},   {8, 16384},  {9, 16384}, {10, 4095},
      {10, 4096},   {11, 4096},  {12, 2047},  {12, 2048}, {15, 2048},
      {16, 1023},
      {16, 1024},   {17, 1024},  {18, 2047},  {18, 2048}, {19, 2048},
      {20, 511},    {20, 512},   {31, 512},   {32, 255},  {32, 256},
      {63, 256},    {64, 255},   {64, 256},   {79, 256},  {80, 255},
      {111, 256},   {112, 511},  {112, 512},  {143, 512}, {144, 31},
      {144, 32},    {287, 32},   {288, 127},  {288, 128}, {320, 255},
      {320, 256},   {352, 256},
      {512, 64}};
  std::mt19937 generator(314159);
  for (const route &test : routes) {
    const int n = test.n, batch = test.batch, nm = n + (n & 1);
    const std::vector<float> original =
        random_symmetric(generator, batch, nm, n, 1.0f);
    std::vector<float> matrix = original;
    std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
    size_t workspace_size = 0;
    eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(),
        reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
    std::vector<float> workspace(workspace_size / sizeof(float));
    eigen_GPU_batch_FP(batch, nm, n, n, matrix.data(),
                       eigenvalues.data(), workspace.data(), nullptr);
    if (eigen_GPU_batch_last_status(nullptr) != EIGENG_SUCCESS ||
        !check_real_batch(original, matrix, eigenvalues, batch, nm, n, n,
                          true)) {
      std::printf("automatic route N=%3d L=%3d FAILED\n", n, batch);
      return 1;
    }
    std::printf("automatic route N=%3d L=%3d ok\n", n, batch);
  }
  return 0;
}

static int run_complex_test()
{
  constexpr int sizes[] = {1, 2, 3, 4, 8, 16, 32, 64, 128};
  std::mt19937 generator(3141592);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  bool failed = false;

  for (int n : sizes) {
    const int batch = n <= 32 ? 16 : (n <= 64 ? 4 : 1);
    const int nm = n + (n & 1) + 1;
    std::vector<complex> input(
        static_cast<size_t>(batch) * nm * n);
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row <= col; ++row) {
          complex value = {distribution(generator),
                           row == col ? 0.0f : distribution(generator)};
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] =
              complex_conjugate(value);
        }
      }
    }
    std::vector<complex> original = input;
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        input[offset + col + static_cast<size_t>(col) * nm].y = 17.0f;
        for (int row = col + 1; row < n; ++row) {
          input[offset + row + static_cast<size_t>(col) * nm] =
              {std::numeric_limits<float>::quiet_NaN(),
               std::numeric_limits<float>::quiet_NaN()};
        }
      }
    }
    std::vector<float> values(static_cast<size_t>(batch) * n);
    size_t workspace_size = 0;
    eigen_GPU_batch_CP(batch, nm, n, n, input.data(),
        reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
    std::vector<complex> workspace(
        workspace_size / sizeof(complex));
    if (std::getenv("EIGENG_COMPLEX_STAGED") != nullptr) {
      if (eigen_GPU_batch_CP_staged(
              batch,nm,n,n,input.data(),values.data()) != 0) return 2;
    } else {
      eigen_GPU_batch_CP(batch, nm, n, n, input.data(), values.data(),
                         workspace.data(), nullptr);
    }

    float maximum_residual = 0.0f;
    float maximum_orthogonality = 0.0f;
    for (int id = 0; id < batch; ++id) {
      const size_t matrix_offset =
          static_cast<size_t>(id) * nm * n;
      const std::vector<complex> matrix(
          original.begin() + matrix_offset,
          original.begin() + matrix_offset + nm * n);
      const std::vector<complex> vectors(
          input.begin() + matrix_offset,
          input.begin() + matrix_offset + nm * n);
      const std::vector<float> eigenvalues(
          values.begin() + static_cast<size_t>(id) * n,
          values.begin() + static_cast<size_t>(id + 1) * n);
      maximum_residual = std::max(maximum_residual,
          complex_residual(matrix, vectors, eigenvalues, nm, n));
      maximum_orthogonality = std::max(maximum_orthogonality,
          complex_orthogonality(vectors, nm, n));
      if (!std::is_sorted(eigenvalues.begin(), eigenvalues.end()))
        failed = true;
    }
    const float tolerance = 4.0e-3f * static_cast<float>(n);
    std::printf("complex N=%3d L=%2d residual=%.3e orthogonality=%.3e\n",
                n, batch, maximum_residual, maximum_orthogonality);
    failed = failed || !std::isfinite(maximum_residual) ||
        !std::isfinite(maximum_orthogonality) ||
        maximum_residual > tolerance ||
        maximum_orthogonality > tolerance;
  }
  return failed ? 1 : 0;
}

static int run_complex_benchmark()
{
  struct benchmark_case {
    int n;
    int batch;
  };
  constexpr benchmark_case cases[] = {
      {4, 1024}, {8, 512}, {16, 256}, {32, 64},
      {64, 16}, {128, 4}};
  std::mt19937 generator(8675309);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::puts("complex Hermitian Jacobi benchmark (5 samples, best time)");

  for (const benchmark_case &test : cases) {
    const int nm = test.n + (test.n & 1);
    std::vector<complex> input(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * test.n;
      for (int col = 0; col < test.n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const complex value = {
              distribution(generator),
              row == col ? 0.0f : distribution(generator)};
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] =
              complex_conjugate(value);
        }
      }
    }

    double best = 1.0e100;
    double staged_best = 1.0e100;
    for (int sample = 0; sample < 5; ++sample) {
      std::vector<complex> matrix = input;
      std::vector<float> values(
          static_cast<size_t>(test.batch) * test.n);
      size_t workspace_size = 0;
      eigen_GPU_batch_CP(test.batch, nm, test.n, test.n, matrix.data(),
          reinterpret_cast<float *>(&workspace_size), nullptr, nullptr);
      std::vector<complex> workspace(workspace_size / sizeof(complex));
      const auto start = std::chrono::steady_clock::now();
      eigen_GPU_batch_CP(test.batch, nm, test.n, test.n, matrix.data(),
                         values.data(), workspace.data(), nullptr);
      best = std::min(best,
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count());
      std::vector<complex> staged_matrix = input;
      std::vector<float> staged_values(
          static_cast<size_t>(test.batch) * test.n);
      const auto staged_start = std::chrono::steady_clock::now();
      if (eigen_GPU_batch_CP_staged(
              test.batch, nm, test.n, test.n, staged_matrix.data(),
              staged_values.data()) != 0) return 1;
      staged_best = std::min(staged_best,
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() -
              staged_start).count());
    }
    std::printf("N=%3d L=%4d Jacobi=%.6fs staged=%.6fs ratio=%.2fx\n",
                test.n, test.batch, best, staged_best,
                best / staged_best);
  }
  return 0;
}


// Matrix sizes for the crossover grids: a comma-separated list such as
// "12,20,40", or the default grid.
static std::vector<int> crossover_sizes(int argc, char **argv)
{
  if (argc < 3) return {4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256};
  std::vector<int> sizes;
  for (const char *p = argv[2]; *p != '\0';) {
    char *end = nullptr;
    const long n = std::strtol(p, &end, 10);
    if (end == p || n < 2 || n > 512) return {};
    sizes.push_back(static_cast<int>(n));
    p = *end == ',' ? end + 1 : end;
  }
  return sizes;
}

// Times complex Jacobi, staged Metal, Accelerate cheev and cheevd over an
// N x L grid
// (best of 5 after one warm-up call), to place the routing crossover.
static int run_complex_crossover_benchmark(const std::vector<int> &sizes)
{
  constexpr int batches[] = {1,   2,   4,    8,    16,   32,    64,  128,
                             256, 512, 1024, 2048, 4096, 8192, 16384};
  std::mt19937 generator(31415);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::puts("complex crossover: best of 5 (s); -1 = failed; winner last");
  for (const int n : sizes) {
    for (const int batch : batches) {
      // Keep each cell to about 2^33 L*N^3 (N=256 stops at L=512).
      if (static_cast<double>(batch) * n * n * n > 8.6e9) break;
      const int nm = n;
      std::vector<complex> input(static_cast<size_t>(batch) * nm * n);
      for (int id = 0; id < batch; ++id) {
        const size_t offset = static_cast<size_t>(id) * nm * n;
        for (int col = 0; col < n; ++col) {
          for (int row = 0; row <= col; ++row) {
            const complex value = {distribution(generator),
                                   row == col ? 0.0f : distribution(generator)};
            input[offset + row + static_cast<size_t>(col) * nm] = value;
            input[offset + col + static_cast<size_t>(row) * nm] =
                complex_conjugate(value);
          }
        }
      }
      auto time = [&](auto &&solve) {
        double best = 1.0e100;
        for (int sample = 0; sample < 6; ++sample) {
          std::vector<complex> matrix = input;
          std::vector<float> values(static_cast<size_t>(batch) * n);
          const auto start = std::chrono::steady_clock::now();
          if (!solve(matrix.data(), values.data())) return -1.0;
          const double elapsed = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count();
          if (sample > 0) best = std::min(best, elapsed);
        }
        return best;
      };
      const double jacobi = time([&](complex *a, float *w) {
        complex flag = {0, 0};
        setenv("EIGENG_COMPLEX_STAGED", "0", 1);
        eigen_GPU_batch_CP(batch, nm, n, n, a, w, &flag, nullptr);
        unsetenv("EIGENG_COMPLEX_STAGED");
        return eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS;
      });
      const double staged = time([&](complex *a, float *w) {
        return eigen_GPU_batch_CP_staged(batch, nm, n, n, a, w) ==
               EIGENG_SUCCESS;
      });
      // Accelerate: cheev, or cheevd (divide and conquer).
      auto lapack = [&](bool divide_and_conquer) {
        return time([&](complex *a, float *w) {
          char jobz = 'V', uplo = 'U';
          int order = n, lda = nm, info = 0, query = -1;
          __LAPACK_float_complex size_query;
          float real_query = 0.0f;
          int integer_query = 0;
          std::vector<float> rwork0(static_cast<size_t>(3 * n));
          if (divide_and_conquer)
            cheevd_(&jobz, &uplo, &order, nullptr, &lda, nullptr, &size_query,
                    &query, &real_query, &query, &integer_query, &query,
                    &info);
          else
            cheev_(&jobz, &uplo, &order, nullptr, &lda, nullptr, &size_query,
                   &query, rwork0.data(), &info);
          if (info != 0) return false;
          std::vector<__LAPACK_float_complex> work(static_cast<size_t>(
              std::max(1, static_cast<int>(reinterpret_cast<float *>(
                                               &size_query)[0]))));
          std::vector<float> rwork(static_cast<size_t>(
              divide_and_conquer ? std::max(1, static_cast<int>(real_query))
                                 : 3 * n));
          std::vector<int> iwork(static_cast<size_t>(
              divide_and_conquer ? std::max(1, integer_query) : 1));
          // Each chunk solves with its own copy of the workspaces.
          return cpu_parallel(batch, [&](int first, int last) {
            std::vector<__LAPACK_float_complex> chunk_work = work;
            std::vector<float> chunk_rwork = rwork;
            std::vector<int> chunk_iwork = iwork;
            char job = jobz, triangle = uplo;
            int size = order, leading = lda;
            for (int id = first; id < last; ++id) {
              int lwork = static_cast<int>(work.size());
              int lrwork = static_cast<int>(rwork.size());
              int liwork = static_cast<int>(iwork.size());
              int solve_info = 0;
              auto *matrix = reinterpret_cast<__LAPACK_float_complex *>(
                  a + static_cast<size_t>(id) * nm * n);
              float *values = w + static_cast<size_t>(id) * n;
              if (divide_and_conquer)
                cheevd_(&job, &triangle, &size, matrix, &leading, values,
                        chunk_work.data(), &lwork, chunk_rwork.data(), &lrwork,
                        chunk_iwork.data(), &liwork, &solve_info);
              else
                cheev_(&job, &triangle, &size, matrix, &leading, values,
                       chunk_work.data(), &lwork, chunk_rwork.data(),
                       &solve_info);
              if (solve_info != 0) return false;
            }
            return true;
          });
        });
      };
      const double cheev = lapack(false);
      const double cheevd = lapack(true);
      // A failed solve reports -1 and never wins.
      auto rank = [](double t) { return t < 0 ? 1.0e100 : t; };
      const double times[] = {jacobi, staged, cheev, cheevd};
      const char *names[] = {"jacobi", "staged", "cheev", "cheevd"};
      int winner = 0;
      for (int i = 1; i < 4; ++i)
        if (rank(times[i]) < rank(times[winner])) winner = i;
      std::printf("N=%3d L=%3d jacobi=%.6f staged=%.6f cheev=%.6f "
                  "cheevd=%.6f %s\n",
                  n, batch, jacobi, staged, cheev, cheevd, names[winner]);
    }
  }
  return 0;
}

// Times real Jacobi (N < 128 only), staged Metal, Accelerate ssyev and
// ssyevd over an N x L grid (best of 5 after one warm-up call), to place the
// routing crossover.
static int run_real_crossover_benchmark(const std::vector<int> &sizes)
{
  constexpr int batches[] = {1,   2,   4,    8,    16,   32,    64,  128,
                             256, 512, 1024, 2048, 4096, 8192, 16384};
  std::mt19937 generator(27182);
  std::puts("real crossover: best of 5 (s); -1 = not available");
  for (const int n : sizes) {
    for (const int batch : batches) {
      // Keep each cell to about 2^33 L*N^3 (N=256 stops at L=512).
      if (static_cast<double>(batch) * n * n * n > 8.6e9) break;
      const int nm = n;
      const std::vector<float> input =
          random_symmetric(generator, batch, nm, n, 1.0f);
      auto time = [&](auto &&solve) {
        double best = 1.0e100;
        for (int sample = 0; sample < 6; ++sample) {
          std::vector<float> matrix = input;
          std::vector<float> values(static_cast<size_t>(batch) * n);
          const auto start = std::chrono::steady_clock::now();
          if (!solve(matrix.data(), values.data())) return -1.0;
          const double elapsed = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count();
          if (sample > 0) best = std::min(best, elapsed);
        }
        return best;
      };
      const double jacobi = n >= 128 ? -1.0 : time([&](float *a, float *w) {
        float flag = 0.0f;
        // An explicit cutoff above 512 disables staged Metal; the
        // remaining route for N < 128 is then Metal Jacobi.
        setenv("EIGENG_METAL_CUTOFF", "513", 1);
        eigen_GPU_batch_FP(batch, nm, n, n, a, w, &flag, nullptr);
        unsetenv("EIGENG_METAL_CUTOFF");
        return eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS;
      });
      const double staged = time([&](float *a, float *w) {
        return eigen_GPU_batch_FP_staged(batch, nm, n, n, a, w) ==
               EIGENG_SUCCESS;
      });
      auto lapack = [&](bool divide_and_conquer) {
        return time([&](float *a, float *w) {
          char jobz = 'V', uplo = 'U';
          int order = n, lda = nm, info = 0, query = -1, iquery = -1;
          float size_query = 0.0f;
          int isize_query = 0;
          if (divide_and_conquer)
            ssyevd_(&jobz, &uplo, &order, a, &lda, w, &size_query, &query,
                    &isize_query, &iquery, &info);
          else
            ssyev_(&jobz, &uplo, &order, a, &lda, w, &size_query, &query,
                   &info);
          if (info != 0) return false;
          std::vector<float> work(static_cast<size_t>(
              std::max(1, static_cast<int>(size_query))));
          std::vector<int> iwork(static_cast<size_t>(std::max(1, isize_query)));
          // Each chunk solves with its own copy of the workspaces.
          return cpu_parallel(batch, [&](int first, int last) {
            std::vector<float> chunk_work = work;
            std::vector<int> chunk_iwork = iwork;
            char job = jobz, triangle = uplo;
            int size = order, leading = lda;
            int lwork = static_cast<int>(work.size());
            int liwork = static_cast<int>(iwork.size());
            for (int id = first; id < last; ++id) {
              int solve_info = 0;
              float *matrix = a + static_cast<size_t>(id) * nm * n;
              float *values = w + static_cast<size_t>(id) * n;
              if (divide_and_conquer)
                ssyevd_(&job, &triangle, &size, matrix, &leading, values,
                        chunk_work.data(), &lwork, chunk_iwork.data(), &liwork,
                        &solve_info);
              else
                ssyev_(&job, &triangle, &size, matrix, &leading, values,
                       chunk_work.data(), &lwork, &solve_info);
              if (solve_info != 0) return false;
            }
            return true;
          });
        });
      };
      const double syev = lapack(false);
      const double syevd = lapack(true);
      auto rank = [](double t) { return t < 0 ? 1.0e100 : t; };
      const double times[] = {jacobi, staged, syev, syevd};
      const char *names[] = {"jacobi", "staged", "ssyev", "ssyevd"};
      int winner = 0;
      for (int i = 1; i < 4; ++i)
        if (rank(times[i]) < rank(times[winner])) winner = i;
      std::printf("N=%3d L=%3d jacobi=%.6f staged=%.6f ssyev=%.6f "
                  "ssyevd=%.6f %s\n",
                  n, batch, jacobi, staged, syev, syevd, names[winner]);
    }
  }
  return 0;
}

static int run_complex_routing_test()
{
  struct route {
    int n;
    int batch;
  };
  // Both sides of each automatic-routing threshold.
  constexpr route routes[] = {
      {5, 16383},  {5, 16384}, {6, 8191},  {6, 8192},  {8, 2047},
      {8, 2048},   {12, 1023}, {12, 1024}, {16, 511},  {16, 512},
      {24, 255},   {24, 256},  {40, 127},  {40, 128},  {64, 63},
      {64, 64},    {128, 31},  {128, 32},  {256, 31},  {256, 32}};
  for (const route &test : routes) {
    const int nm = test.n + (test.n & 1);
    std::vector<complex> matrix(
        static_cast<size_t>(test.batch) * nm * test.n);
    for (int id = 0; id < test.batch; ++id) {
      const size_t offset =
          static_cast<size_t>(id) * nm * test.n;
      for (int i = 0; i < test.n; ++i) {
        matrix[offset + i + static_cast<size_t>(i) * nm] = {
            static_cast<float>(i + 1), 0.0f};
      }
    }
    std::vector<complex> input = matrix;
    std::vector<float> values(
        static_cast<size_t>(test.batch) * test.n);
    size_t workspace = 0;
    unsetenv("EIGENG_COMPLEX_STAGED");
    eigen_GPU_batch_CP(test.batch, nm, test.n, test.n, input.data(),
        reinterpret_cast<float *>(&workspace), nullptr, nullptr);
    std::vector<complex> work(workspace / sizeof(complex));
    eigen_GPU_batch_CP(test.batch, nm, test.n, test.n, input.data(),
                       values.data(), work.data(), nullptr);
    for (int id = 0; id < test.batch; ++id)
      for (int i = 0; i < test.n; ++i)
        if (std::abs(values[static_cast<size_t>(id) * test.n + i] -
                     static_cast<float>(i + 1)) > 1.0e-3f) return 1;
    std::printf("complex automatic route N=%3d L=%2d ok\n",
                test.n, test.batch);
  }
  return 0;
}

static int run_jacobi_tuning()
{
  std::puts("Jacobi tuning uses environment variables:");
  std::puts("  EIGENG_METAL_REAL_TOL / _SWEEPS");
  std::puts("  EIGENG_METAL_COMPLEX_TOL / _SWEEPS");
  std::puts("Run this target once per candidate and compare output/time.");
  setenv("EIGENG_METAL_CUTOFF", "513", 1);
  return run_complex_test();
}

static int run_async_pool_test()
{
  struct async_case {
    int n;
    int batch;
  };
  constexpr async_case cases[] = {{64, 32}, {128, 8}, {64, 32}};
  gpuJob_t jobs[3] = {};
  std::vector<std::vector<float>> matrices(3);
  std::vector<std::vector<float>> values(3);
  std::vector<std::vector<float>> originals(3);
  std::vector<int> leading_dimensions(3);
  std::mt19937 generator(271828);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  for (size_t index = 0; index < 3; ++index) {
    const int n = cases[index].n;
    const int batch = cases[index].batch;
    const int nm = n + (n & 1) + 1;
    leading_dimensions[index] = nm;
    matrices[index].resize(static_cast<size_t>(batch) * nm * n);
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          matrices[index][offset + row +
                          static_cast<size_t>(col) * nm] = value;
          matrices[index][offset + col +
                          static_cast<size_t>(row) * nm] = value;
        }
      }
    }
    originals[index] = matrices[index];
    values[index].resize(static_cast<size_t>(batch) * n);
    jobs[index] = eigen_GPU_batch_FP_staged_async(
        batch, nm, n, n, matrices[index].data(), values[index].data());
    if (jobs[index] == nullptr) return 1;
  }

  for (int index = 2; index >= 0; --index) {
    if (eigen_GPU_batch_wait(jobs[index]) != 0) return 2;
    const int n = cases[index].n;
    const int batch = cases[index].batch;
    const int nm = leading_dimensions[index];
    for (int id = 0; id < batch; ++id) {
      const size_t matrix_offset =
          static_cast<size_t>(id) * nm * n;
      const size_t value_offset = static_cast<size_t>(id) * n;
      const std::vector<float> original(
          originals[index].begin() + matrix_offset,
          originals[index].begin() + matrix_offset + nm * n);
      const std::vector<float> vectors(
          matrices[index].begin() + matrix_offset,
          matrices[index].begin() + matrix_offset + nm * n);
      const std::vector<float> eigenvalues(
          values[index].begin() + value_offset,
          values[index].begin() + value_offset + n);
      if (residual(original, vectors, eigenvalues, nm, n) >
              2.0e-2f * static_cast<float>(n) ||
          orthogonality(vectors, nm, n) > 2.0e-2f) return 3;
    }
    std::printf("concurrent staged job N=%3d L=%2d ok\n", n, batch);
  }
  return 0;
}

// Regression tests for specific bugs. Each case prints PASS/FAIL; the
// return value is the number of failing cases.
static std::vector<float> random_symmetric(std::mt19937 &generator, int batch,
                                           int nm, int n, float scale)
{
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::vector<float> a(static_cast<size_t>(batch) * nm * n, 0.0f);
  for (int id = 0; id < batch; ++id) {
    const size_t offset = static_cast<size_t>(id) * nm * n;
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row <= col; ++row) {
        const float value = scale * distribution(generator);
        a[offset + row + static_cast<size_t>(col) * nm] = value;
        a[offset + col + static_cast<size_t>(row) * nm] = value;
      }
    }
  }
  return a;
}

static float max_abs(const std::vector<float> &a, size_t offset, size_t count)
{
  float maximum = 0.0f;
  for (size_t i = 0; i < count; ++i)
    maximum = std::max(maximum, std::abs(a[offset + i]));
  return maximum;
}

// Checks every matrix of a real batch: finite results, ascending eigenvalues,
// residual and orthogonality relative to max|a_ij| of the original.
static bool check_real_batch(const std::vector<float> &original,
                             const std::vector<float> &vectors,
                             const std::vector<float> &values,
                             int batch, int nm, int n, int m,
                             bool verbose)
{
  const float epsilon = std::numeric_limits<float>::epsilon();
  for (int id = 0; id < batch; ++id) {
    const size_t offset = static_cast<size_t>(id) * nm * n;
    const float norm = max_abs(original, offset, static_cast<size_t>(nm) * n);
    float residual_max = 0.0f;
    float orthogonality_max = 0.0f;
    for (int col = 0; col < m; ++col) {
      const float lambda = values[static_cast<size_t>(id) * m + col];
      if (!std::isfinite(lambda)) return false;
      if (col > 0 && lambda < values[static_cast<size_t>(id) * m + col - 1])
        return false;
      for (int row = 0; row < n; ++row) {
        float actual = 0.0f;
        for (int k = 0; k < n; ++k)
          actual += original[offset + row + static_cast<size_t>(k) * nm] *
                    vectors[offset + k + static_cast<size_t>(col) * nm];
        const float v = vectors[offset + row + static_cast<size_t>(col) * nm];
        if (!std::isfinite(v)) return false;
        residual_max = std::max(residual_max, std::abs(actual - lambda * v));
      }
      for (int other = 0; other <= col; ++other) {
        float dot = 0.0f;
        for (int k = 0; k < n; ++k)
          dot += vectors[offset + k + static_cast<size_t>(col) * nm] *
                 vectors[offset + k + static_cast<size_t>(other) * nm];
        orthogonality_max = std::max(
            orthogonality_max, std::abs(dot - (other == col ? 1.0f : 0.0f)));
      }
    }
    if (residual_max > 64.0f * n * epsilon * norm ||
        orthogonality_max > 64.0f * n * epsilon) {
      if (verbose)
        std::printf("    matrix %d: residual/|A| = %g, orthogonality = %g\n",
                    id, norm > 0 ? residual_max / norm : residual_max,
                    orthogonality_max);
      return false;
    }
  }
  return true;
}

static bool check_complex_batch(const std::vector<complex> &original,
                                const std::vector<complex> &vectors,
                                const std::vector<float> &values,
                                int batch, int nm, int n)
{
  const float epsilon = std::numeric_limits<float>::epsilon();
  for (int id = 0; id < batch; ++id) {
    const size_t offset = static_cast<size_t>(id) * nm * n;
    float norm = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(nm) * n; ++i)
      norm = std::max(norm, complex_magnitude(original[offset + i]));
    for (size_t i = 0; i < static_cast<size_t>(nm) * n; ++i)
      if (!std::isfinite(vectors[offset + i].x) ||
          !std::isfinite(vectors[offset + i].y)) return false;
    const std::vector<complex> a(original.begin() + offset,
                                 original.begin() + offset + nm * n);
    const std::vector<complex> v(vectors.begin() + offset,
                                 vectors.begin() + offset + nm * n);
    const std::vector<float> w(values.begin() + static_cast<size_t>(id) * n,
                               values.begin() + static_cast<size_t>(id + 1) * n);
    for (int i = 1; i < n; ++i) if (w[i] < w[i - 1]) return false;
    const float r = complex_residual(a, v, w, nm, n);
    const float o = complex_orthogonality(v, nm, n);
    if (r > 64.0f * n * epsilon * norm || o > 64.0f * n * epsilon) {
      std::printf("    matrix %d: residual/|A| = %g, orthogonality = %g\n",
                  id, norm > 0 ? r / norm : r, o);
      return false;
    }
  }
  return true;
}

// Selects a real route for the duration of a scope through the
// EIGENG_METAL_CUTOFF override: 513 disables staged Metal (Jacobi below
// N=128, Accelerate from N=128); 1 sends every size to staged Metal.
// Set it before starting threads: setenv is not thread-safe.
struct real_route_override {
  explicit real_route_override(const char *cutoff)
  {
    setenv("EIGENG_METAL_CUTOFF", cutoff, 1);
  }
  ~real_route_override() { unsetenv("EIGENG_METAL_CUTOFF"); }
};

static int report(const char *name, bool ok)
{
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  return ok ? 0 : 1;
}

static int run_regression_test()
{
  // Automatic routing only; overrides would bypass the paths under test.
  unsetenv("EIGENG_METAL_CUTOFF");
  unsetenv("EIGENG_METAL_MIN_BATCH");
  unsetenv("EIGENG_COMPLEX_STAGED");
  std::mt19937 generator(20261203);
  float workspace_flag = 0.0f;  // any non-null wk selects the solve
  int failures = 0;

  // Staged Metal used to reject n<3 and leave a and w untouched.
  {
    const int n = 2, nm = 3, batch = 64;
    std::vector<float> a = random_symmetric(generator, batch, nm, n, 1.0f);
    const std::vector<float> original = a;
    std::vector<float> w(static_cast<size_t>(batch) * n, NAN);
    real_route_override staged("1");
    eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(), &workspace_flag,
                       nullptr);
    failures += report("real N=2 L=64 (staged route)",
                       check_real_batch(original, a, w, batch, nm, n, n));
  }

  // Jacobi stopped on an absolute threshold, so matrices with a small norm
  // were returned undiagonalized.
  for (const float scale : {1.0e-7f, 1.0e-12f}) {
    for (const int n : {8, 32}) {
      const int nm = n + 1, batch = 2;
      std::vector<float> a = random_symmetric(generator, batch, nm, n, scale);
      const std::vector<float> original = a;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      {
        real_route_override jacobi("513");
        eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(),
                           &workspace_flag, nullptr);
      }
      char name[96];
      std::snprintf(name, sizeof(name),
                    "real Jacobi N=%d scale=%g", n, scale);
      failures += report(name,
                         check_real_batch(original, a, w, batch, nm, n, n));
    }
  }
  {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const int n = 16, nm = 17, batch = 2;
    const float scale = 1.0e-9f;
    std::vector<complex> a(static_cast<size_t>(batch) * nm * n, {0, 0});
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row < col; ++row) {
          const complex value = {scale * distribution(generator),
                                 scale * distribution(generator)};
          a[offset + row + static_cast<size_t>(col) * nm] = value;
          a[offset + col + static_cast<size_t>(row) * nm] =
              complex_conjugate(value);
        }
        a[offset + col + static_cast<size_t>(col) * nm] =
            {scale * distribution(generator), 0.0f};
      }
    }
    const std::vector<complex> original = a;
    std::vector<float> w(static_cast<size_t>(batch) * n);
    complex complex_flag = {0, 0};
    setenv("EIGENG_COMPLEX_STAGED", "0", 1);  // force Jacobi
    eigen_GPU_batch_CP(batch, nm, n, n, a.data(), w.data(), &complex_flag,
                       nullptr);
    unsetenv("EIGENG_COMPLEX_STAGED");
    failures += report("complex Jacobi N=16 scale=1e-9",
                       check_complex_batch(original, a, w, batch, nm, n));
  }

  // Staged complex: a column that is already reduced gave alpha = 0 and
  // NaN eigenvectors. Diagonal matrices make every column zero; the
  // "partial" case is dense except for a decoupled last column, which is
  // the first column the right-to-left reduction sees.
  for (const bool diagonal : {true, false}) {
    for (const int n : {64, 96}) {
      const int nm = n, batch = n < 96 ? 16 : 4;  // both route to staged
      std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
      std::vector<complex> a(static_cast<size_t>(batch) * nm * n, {0, 0});
      for (int id = 0; id < batch; ++id) {
        const size_t offset = static_cast<size_t>(id) * nm * n;
        for (int col = 0; col < n; ++col) {
          a[offset + col + static_cast<size_t>(col) * nm] =
              {static_cast<float>(col % 7) - 3.0f, 0.0f};
          if (diagonal || col == n - 1) continue;
          for (int row = 0; row < col; ++row) {
            const complex value = {distribution(generator),
                                   distribution(generator)};
            a[offset + row + static_cast<size_t>(col) * nm] = value;
            a[offset + col + static_cast<size_t>(row) * nm] =
                complex_conjugate(value);
          }
        }
      }
      const std::vector<complex> original = a;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      complex complex_flag = {0, 0};
      eigen_GPU_batch_CP(batch, nm, n, n, a.data(), w.data(), &complex_flag,
                         nullptr);
      char name[96];
      std::snprintf(name, sizeof(name), "complex staged %s N=%d L=%d",
                    diagonal ? "diagonal" : "partial", n, batch);
      failures += report(name,
                         check_complex_batch(original, a, w, batch, nm, n));
    }
  }

  // Accelerate route (N>=128, small L) with m < n used to write n
  // eigenvalues per matrix into w, overflowing it.
  {
    const int n = 128, nm = 129, batch = 3, m = 5, guard = 64;
    std::vector<float> a = random_symmetric(generator, batch, nm, n, 1.0f);
    const std::vector<float> original = a;
    const float sentinel = 12345.0f;
    std::vector<float> w(static_cast<size_t>(batch) * m + guard, sentinel);
    eigen_GPU_batch_FP(batch, nm, n, m, a.data(), w.data(), &workspace_flag,
                       nullptr);
    bool ok = true;
    for (int i = 0; i < guard; ++i)
      ok = ok && w[static_cast<size_t>(batch) * m + i] == sentinel;
    ok = ok && check_real_batch(original, a, w, batch, nm, n, m);
    failures += report("Accelerate N=128 L=3 m=5 (no w overflow)", ok);
  }

  // A synchronous staged call made while asynchronous jobs hold the whole
  // buffer pool used to fail with status 1.
  {
    const int n = 64, nm = 64, batch = 32, held = 4;
    std::vector<std::vector<float>> a(held + 1), w(held + 1), original(held + 1);
    std::vector<gpuJob_t> jobs(held, nullptr);
    bool ok = true;
    for (int job = 0; job <= held; ++job) {
      a[job] = random_symmetric(generator, batch, nm, n, 1.0f);
      original[job] = a[job];
      w[job].resize(static_cast<size_t>(batch) * n);
    }
    for (int job = 0; job < held; ++job) {
      jobs[job] = eigen_GPU_batch_FP_staged_async(
          batch, nm, n, n, a[job].data(), w[job].data());
      ok = ok && jobs[job] != nullptr;
    }
    const int status = eigen_GPU_batch_FP_staged(
        batch, nm, n, n, a[held].data(), w[held].data());
    ok = ok && status == 0 &&
         check_real_batch(original[held], a[held], w[held], batch, nm, n, n);
    for (int job = 0; job < held; ++job) {
      if (jobs[job] == nullptr) continue;
      ok = ok && eigen_GPU_batch_wait(jobs[job]) == 0 &&
           check_real_batch(original[job], a[job], w[job], batch, nm, n, n);
    }
    failures += report("sync staged call with pool exhausted", ok);
  }

  // Staged paths with m < n must write exactly m eigenvalues per matrix.
  {
    const int n = 64, nm = 65, batch = 32, m = 10, guard = 64;
    std::vector<float> a = random_symmetric(generator, batch, nm, n, 1.0f);
    const std::vector<float> original = a;
    const float sentinel = 12345.0f;
    std::vector<float> w(static_cast<size_t>(batch) * m + guard, sentinel);
    eigen_GPU_batch_FP(batch, nm, n, m, a.data(), w.data(), &workspace_flag,
                       nullptr);
    bool ok = true;
    for (int i = 0; i < guard; ++i)
      ok = ok && w[static_cast<size_t>(batch) * m + i] == sentinel;
    ok = ok && check_real_batch(original, a, w, batch, nm, n, m);
    failures += report("real staged N=64 L=32 m=10 (no w overflow)", ok);
  }

  // Structured inputs for the staged Householder/QL path. Rank-one and
  // block-zero matrices leave noise-level tridiagonal blocks that a purely
  // relative QL split test never deflated (convergence failure, all ones
  // N=31 and N=512); 1e18 overflowed and 1e-18 underflowed |v|^2 and the
  // QL rotations.
  {
    struct structured {
      const char *name;
      int n;
      int batch;
      float scale;
      int kind;  // 0 random, 1 all ones, 2 rank one, 3 zero middle block
    };
    const structured cases[] = {
        {"all ones", 31, 4, 1.0f, 1},     {"all ones", 512, 1, 1.0f, 1},
        {"rank one", 65, 4, 1.0f, 2},     {"zero middle block", 96, 2, 1.0f, 3},
        {"scale 1e18", 129, 2, 1e18f, 0}, {"scale 1e18", 512, 1, 1e18f, 0},
        {"scale 1e-18", 129, 2, 1e-18f, 0}};
    for (const structured &test : cases) {
      const int n = test.n, nm = n + 1, batch = test.batch;
      std::vector<float> original =
          random_symmetric(generator, batch, nm, n, 1.0f);
      for (int id = 0; id < batch; ++id) {
        float *matrix = original.data() + static_cast<size_t>(id) * nm * n;
        std::vector<float> u(n);
        for (int i = 0; i < n; ++i) u[i] = matrix[i];  // first column
        for (int col = 0; col < n; ++col)
          for (int row = 0; row < n; ++row) {
            float &value = matrix[row + static_cast<size_t>(col) * nm];
            if (test.kind == 1) value = 1.0f;
            if (test.kind == 2) value = u[row] * u[col];
            if (test.kind == 3 && row != col && row >= n / 3 &&
                row < 2 * n / 3 && col >= n / 3 && col < 2 * n / 3)
              value = 0.0f;
            value *= test.scale;
          }
      }
      std::vector<float> a = original;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      const int status =
          eigen_GPU_batch_FP_staged(batch, nm, n, n, a.data(), w.data());
      char name[96];
      std::snprintf(name, sizeof(name), "real staged %s N=%d L=%d",
                    test.name, n, batch);
      failures += report(name, status == 0 &&
                                   check_real_batch(original, a, w, batch,
                                                    nm, n, n));
    }
  }

  // Badly scaled complex inputs. The staged Householder step formed
  // |x|^2 and 2/|u|^2 directly (1e-18 underflowed, 1e18 overflowed for
  // N >= 64 and N=512 did not converge); complex Jacobi lost |a_pq| to
  // flushed denormals at 1e-18, and its convergence test could disagree
  // with its rotation threshold (graded N=4 never converged).
  {
    struct scaled {
      const char *name;
      bool staged;
      int n;
      int batch;
      float scale;
      bool graded;
    };
    const scaled cases[] = {
        {"staged 1e-18", true, 33, 2, 1e-18f, false},
        {"staged 1e18", true, 129, 2, 1e18f, false},
        {"staged 1e18", true, 512, 1, 1e18f, false},
        {"Jacobi 1e-18", false, 16, 4, 1e-18f, false},
        {"Jacobi 1e18", false, 16, 4, 1e18f, false},
        {"Jacobi graded", false, 4, 256, 1.0f, true}};
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (const scaled &test : cases) {
      const int n = test.n, nm = n + 1, batch = test.batch;
      std::vector<complex> original(static_cast<size_t>(batch) * nm * n);
      for (int id = 0; id < batch; ++id) {
        const size_t offset = static_cast<size_t>(id) * nm * n;
        for (int col = 0; col < n; ++col)
          for (int row = 0; row <= col; ++row) {
            const float factor =
                test.graded ? std::pow(10.0f, -float((row + col) % 10))
                            : test.scale;
            const complex value = {
                factor * distribution(generator),
                row == col ? 0.0f : factor * distribution(generator)};
            original[offset + row + static_cast<size_t>(col) * nm] = value;
            original[offset + col + static_cast<size_t>(row) * nm] =
                complex_conjugate(value);
          }
      }
      std::vector<complex> a = original;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      int status;
      if (test.staged) {
        status = eigen_GPU_batch_CP_staged(batch, nm, n, n, a.data(),
                                           w.data());
      } else {
        complex flag = {0, 0};
        setenv("EIGENG_COMPLEX_STAGED", "0", 1);
        eigen_GPU_batch_CP(batch, nm, n, n, a.data(), w.data(), &flag,
                           nullptr);
        unsetenv("EIGENG_COMPLEX_STAGED");
        status = eigen_GPU_batch_last_status(nullptr);
      }
      char name[96];
      std::snprintf(name, sizeof(name), "complex %s N=%d L=%d", test.name,
                    n, batch);
      failures += report(name, status == EIGENG_SUCCESS &&
                                   check_complex_batch(original, a, w, batch,
                                                       nm, n));
    }
  }

  // Real Jacobi had the same mismatch between its convergence test and its
  // rotation threshold: graded matrices for N=3..64 ran to max_sweeps and
  // reported non-convergence.
  {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    setenv("EIGENG_METAL_CUTOFF", "513", 1);  // keep these on Jacobi
    for (const int n : {4, 16}) {
      const int nm = n, batch = 512;
      std::vector<float> original(static_cast<size_t>(batch) * nm * n);
      for (int id = 0; id < batch; ++id) {
        float *matrix = original.data() + static_cast<size_t>(id) * nm * n;
        for (int col = 0; col < n; ++col)
          for (int row = 0; row <= col; ++row) {
            const float value = distribution(generator) *
                                std::pow(10.0f, -float(row + col));
            matrix[row + static_cast<size_t>(col) * nm] = value;
            matrix[col + static_cast<size_t>(row) * nm] = value;
          }
      }
      std::vector<float> a = original;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      float flag = 0.0f;
      eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(), &flag, nullptr);
      char name[96];
      std::snprintf(name, sizeof(name), "real Jacobi graded N=%d L=%d", n,
                    batch);
      failures += report(name,
                         eigen_GPU_batch_last_status(nullptr) ==
                                 EIGENG_SUCCESS &&
                             check_real_batch(original, a, w, batch, nm, n,
                                              n));
    }
    unsetenv("EIGENG_METAL_CUTOFF");
  }

  // eigen_GPU_batch_CP_staged is public and must reject invalid arguments
  // instead of dispatching with them.
  {
    complex value[4] = {};
    float w[4] = {};
    constexpr int bad = EIGENG_ERROR_ARGUMENT;
    const bool ok =
        eigen_GPU_batch_CP_staged(0, 2, 2, 2, value, w) == bad &&
        eigen_GPU_batch_CP_staged(1, 1, 2, 2, value, w) == bad &&
        eigen_GPU_batch_CP_staged(1, 2, 2, 3, value, w) == bad &&
        eigen_GPU_batch_CP_staged(1, 600, 513, 513, value, w) == bad &&
        eigen_GPU_batch_CP_staged(1, 2, 2, 2, nullptr, w) == bad &&
        eigen_GPU_batch_CP_staged(1, 2, 2, 2, value, nullptr) == bad;
    failures += report("complex staged rejects invalid arguments", ok);
  }

  // Jacobi parameters (sweeps, tolerance) were cached with the buffers, so
  // a change of EIGENG_METAL_REAL_SWEEPS after the first call of a shape
  // was ignored. One sweep cannot converge N=24; the default must.
  {
    const int n = 24, nm = 25, batch = 3;
    const std::vector<float> input =
        random_symmetric(generator, batch, nm, n, 1.0f);
    std::vector<float> a = input;
    std::vector<float> w(static_cast<size_t>(batch) * n);
    real_route_override jacobi("513");
    setenv("EIGENG_METAL_REAL_SWEEPS", "1", 1);
    eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(), &workspace_flag,
                       nullptr);
    const bool one_sweep_inaccurate =
        !check_real_batch(input, a, w, batch, nm, n, n, false);
    int failed_matrix = -2;
    const bool one_sweep_reported =
        eigen_GPU_batch_last_status(&failed_matrix) ==
            EIGENG_ERROR_CONVERGENCE && failed_matrix == 0;
    unsetenv("EIGENG_METAL_REAL_SWEEPS");
    a = input;
    eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(), &workspace_flag,
                       nullptr);
    const bool default_reported =
        eigen_GPU_batch_last_status(&failed_matrix) == EIGENG_SUCCESS &&
        failed_matrix == -1;
    failures += report(
        "Jacobi parameters refreshed per call, convergence status",
        one_sweep_inaccurate && one_sweep_reported && default_reported &&
            check_real_batch(input, a, w, batch, nm, n, n));
  }

  // Concurrent calls: the Jacobi path shared one global buffer set without
  // a lock, and staged bundles were reshaped outside the pool mutex. Each
  // thread solves its own shape repeatedly; more threads than pool bundles
  // also exercises the temporary-bundle path.
  {
    struct shape { int n; int batch; };
    const shape jacobi_shapes[] = {{8, 4}, {16, 4}, {24, 2}, {32, 2}};
    const shape staged_shapes[] = {{16, 64}, {24, 64}, {32, 64}, {40, 32},
                                   {48, 32}, {64, 32}};
    for (const bool staged : {false, true}) {
      const shape *shapes = staged ? staged_shapes : jacobi_shapes;
      const int count = staged ? 6 : 4;
      std::vector<std::vector<float>> inputs(count);
      for (int t = 0; t < count; ++t)
        inputs[t] = random_symmetric(generator, shapes[t].batch,
                                     shapes[t].n + 1, shapes[t].n, 1.0f);
      std::vector<int> thread_ok(count, 1);
      // The Jacobi shapes would otherwise route to Accelerate.
      std::unique_ptr<real_route_override> jacobi;
      if (!staged) jacobi = std::make_unique<real_route_override>("513");
      std::vector<std::thread> threads;
      for (int t = 0; t < count; ++t) {
        threads.emplace_back([&, t] {
          const int n = shapes[t].n, nm = n + 1, batch = shapes[t].batch;
          float flag = 0.0f;
          for (int repeat = 0; repeat < 8 && thread_ok[t]; ++repeat) {
            std::vector<float> a = inputs[t];
            std::vector<float> w(static_cast<size_t>(batch) * n);
            if (staged) {
              if (eigen_GPU_batch_FP_staged(batch, nm, n, n, a.data(),
                                            w.data()) != 0) {
                thread_ok[t] = 0;
                break;
              }
            } else {
              eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(), &flag,
                                 nullptr);
            }
            thread_ok[t] =
                check_real_batch(inputs[t], a, w, batch, nm, n, n);
          }
        });
      }
      for (std::thread &thread : threads) thread.join();
      bool ok = true;
      for (int t = 0; t < count; ++t) ok = ok && thread_ok[t];
      failures += report(staged ? "concurrent staged calls, mixed shapes"
                                : "concurrent Jacobi calls, mixed shapes",
                         ok);
    }
  }

  // The complex Householder kernel copied work back into a without a
  // barrier. Repeated staged solves of one input must be bitwise identical
  // and accurate.
  for (const int n : {96, 128, 200}) {
    const int nm = n + 1, batch = 4;
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<complex> input(static_cast<size_t>(batch) * nm * n, {0, 0});
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row < col; ++row) {
          const complex value = {distribution(generator),
                                 distribution(generator)};
          input[offset + row + static_cast<size_t>(col) * nm] = value;
          input[offset + col + static_cast<size_t>(row) * nm] =
              complex_conjugate(value);
        }
        input[offset + col + static_cast<size_t>(col) * nm] =
            {distribution(generator), 0.0f};
      }
    }
    std::vector<complex> first;
    std::vector<float> first_w;
    bool ok = true;
    for (int repeat = 0; repeat < 10 && ok; ++repeat) {
      std::vector<complex> a = input;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      ok = eigen_GPU_batch_CP_staged(batch, nm, n, n, a.data(),
                                     w.data()) == 0;
      if (!ok) break;
      if (repeat == 0) {
        ok = check_complex_batch(input, a, w, batch, nm, n);
        first = a;
        first_w = w;
      } else {
        ok = std::memcmp(a.data(), first.data(),
                         a.size() * sizeof(complex)) == 0 &&
             std::memcmp(w.data(), first_w.data(),
                         w.size() * sizeof(float)) == 0;
        if (!ok) std::printf("    repeat %d differs from the first\n", repeat);
      }
    }
    char name[96];
    std::snprintf(name, sizeof(name),
                  "complex staged N=%d deterministic over 10 repeats", n);
    failures += report(name, ok);
  }

  // Every real route must reference only the upper triangle; real Jacobi
  // used to read the lower one. NaN in the lower triangle must not leak.
  {
    // cutoff: EIGENG_METAL_CUTOFF for the route, or null for automatic.
    struct route { const char *name; int n; int batch; const char *cutoff; };
    const route routes[] = {
        {"Jacobi", 16, 2, "513"},     {"Jacobi", 64, 2, "513"},
        {"staged", 2, 64, "1"},       {"staged", 32, 64, nullptr},
        {"staged", 128, 8, "1"},      {"ssyev", 16, 2, nullptr},
        {"ssyevd", 64, 2, nullptr},   {"ssyevd", 128, 2, nullptr},
        {"auto Jacobi", 4, 512, nullptr}};
    for (const route &test : routes) {
      const int n = test.n, nm = n + 1, batch = test.batch;
      const std::vector<float> original =
          random_symmetric(generator, batch, nm, n, 1.0f);
      std::vector<float> a = original;
      for (int id = 0; id < batch; ++id)
        for (int col = 0; col < n; ++col)
          for (int row = col + 1; row < nm; ++row)
            a[static_cast<size_t>(id) * nm * n + row +
              static_cast<size_t>(col) * nm] = NAN;
      std::vector<float> w(static_cast<size_t>(batch) * n);
      {
        std::unique_ptr<real_route_override> forced;
        if (test.cutoff != nullptr)
          forced = std::make_unique<real_route_override>(test.cutoff);
        eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(),
                           &workspace_flag, nullptr);
      }
      std::vector<float> reference = original;
      for (int id = 0; id < batch; ++id)  // padding rows are not part of A
        for (int col = 0; col < n; ++col)
          for (int row = n; row < nm; ++row) {
            reference[static_cast<size_t>(id) * nm * n + row +
                      static_cast<size_t>(col) * nm] = 0.0f;
            a[static_cast<size_t>(id) * nm * n + row +
              static_cast<size_t>(col) * nm] = 0.0f;
          }
      char name[96];
      std::snprintf(name, sizeof(name),
                    "real %s N=%d L=%d ignores NaN lower triangle",
                    test.name, n, batch);
      failures += report(
          name, eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS &&
                    check_real_batch(reference, a, w, batch, nm, n, n));
    }
  }

  // Status codes are distinct per cause and reported per thread.
  {
    float value[4] = {1, 0, 0, 1};
    float w[2] = {};
    bool ok = true;
    eigen_GPU_batch_FP(1, 1, 2, 2, value, w, &workspace_flag, nullptr);
    ok = ok && eigen_GPU_batch_last_status(nullptr) == EIGENG_ERROR_ARGUMENT;
    eigen_GPU_batch_FP(1, 2, 2, 2, value, w, &workspace_flag, nullptr);
    ok = ok && eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS;
    ok = ok && eigen_GPU_batch_FP_staged(1, 2, 1, 1, value, w) ==
                   EIGENG_ERROR_ARGUMENT;
    ok = ok && eigen_GPU_batch_FP_staged_async(0, 2, 2, 2, value, w) ==
                   nullptr &&
         eigen_GPU_batch_last_status(nullptr) == EIGENG_ERROR_ARGUMENT;
    ok = ok && eigen_GPU_batch_wait(nullptr) == EIGENG_ERROR_ARGUMENT;
    // Another thread's status is independent of this one's.
    int other = -1;
    std::thread([&] {
      eigen_GPU_batch_FP(1, 2, 2, 2, value, w, &workspace_flag, nullptr);
      other = eigen_GPU_batch_last_status(nullptr);
    }).join();
    ok = ok && other == EIGENG_SUCCESS &&
         eigen_GPU_batch_last_status(nullptr) == EIGENG_ERROR_ARGUMENT;
    failures += report("status codes for invalid arguments", ok);
  }
  {
    // Complex Jacobi with one sweep reports which matrix did not converge.
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const int n = 16, nm = 16, batch = 3;
    std::vector<complex> a(static_cast<size_t>(batch) * nm * n, {0, 0});
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row < col; ++row)
          a[offset + row + static_cast<size_t>(col) * nm] =
              {id == 0 ? 0.0f : distribution(generator),
               id == 0 ? 0.0f : distribution(generator)};
        a[offset + col + static_cast<size_t>(col) * nm] =
            {static_cast<float>(col), 0.0f};
      }
    }
    std::vector<float> w(static_cast<size_t>(batch) * n);
    complex complex_flag = {0, 0};
    setenv("EIGENG_METAL_COMPLEX_SWEEPS", "1", 1);
    setenv("EIGENG_COMPLEX_STAGED", "0", 1);  // force Jacobi
    eigen_GPU_batch_CP(batch, nm, n, n, a.data(), w.data(), &complex_flag,
                       nullptr);
    unsetenv("EIGENG_COMPLEX_STAGED");
    unsetenv("EIGENG_METAL_COMPLEX_SWEEPS");
    int failed_matrix = -2;
    // Matrix 0 is diagonal and converges at once; matrix 1 cannot in one
    // sweep.
    const int status = eigen_GPU_batch_last_status(&failed_matrix);
    failures += report("complex Jacobi convergence status names matrix 1",
                       status == EIGENG_ERROR_CONVERGENCE &&
                           failed_matrix == 1);
  }
  {
    // Asynchronous submission with the pool held reports BUSY.
    const int n = 48, nm = 48, batch = 32, held = 4;
    std::vector<std::vector<float>> a(held + 1), w(held + 1);
    std::vector<gpuJob_t> jobs(held, nullptr);
    bool ok = true;
    for (int job = 0; job <= held; ++job) {
      a[job] = random_symmetric(generator, batch, nm, n, 1.0f);
      w[job].resize(static_cast<size_t>(batch) * n);
    }
    for (int job = 0; job < held; ++job) {
      jobs[job] = eigen_GPU_batch_FP_staged_async(
          batch, nm, n, n, a[job].data(), w[job].data());
      ok = ok && jobs[job] != nullptr;
    }
    ok = ok && eigen_GPU_batch_FP_staged_async(
                   batch, nm, n, n, a[held].data(), w[held].data()) ==
                   nullptr &&
         eigen_GPU_batch_last_status(nullptr) == EIGENG_ERROR_BUSY;
    for (gpuJob_t job : jobs)
      if (job != nullptr)
        ok = eigen_GPU_batch_wait(job) == EIGENG_SUCCESS && ok;
    failures += report("async submission reports busy pool", ok);
  }

  // Jacobi rotations: lane 0 overwrote a_pp, a_qq, a_pq while lanes in the
  // other simdgroup could still be reading them (complex: 64 threads). The
  // race is nondeterministic and showed with many matrices in flight.
  {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    bool complex_ok = true;
    for (int repeat = 0; repeat < 3 && complex_ok; ++repeat) {
      for (const int n : {16, 32, 48}) {
        const int nm = n, batch = 64;
        std::vector<complex> a(static_cast<size_t>(batch) * nm * n);
        for (int id = 0; id < batch; ++id) {
          const size_t offset = static_cast<size_t>(id) * nm * n;
          for (int col = 0; col < n; ++col) {
            for (int row = 0; row <= col; ++row) {
              const complex value = {distribution(generator),
                                     row == col ? 0.0f
                                                : distribution(generator)};
              a[offset + row + static_cast<size_t>(col) * nm] = value;
              a[offset + col + static_cast<size_t>(row) * nm] =
                  complex_conjugate(value);
            }
          }
        }
        const std::vector<complex> original = a;
        std::vector<float> w(static_cast<size_t>(batch) * n);
        complex complex_flag = {0, 0};
        setenv("EIGENG_COMPLEX_STAGED", "0", 1);
        eigen_GPU_batch_CP(batch, nm, n, n, a.data(), w.data(), &complex_flag,
                           nullptr);
        unsetenv("EIGENG_COMPLEX_STAGED");
        complex_ok = complex_ok &&
                     eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS &&
                     check_complex_batch(original, a, w, batch, nm, n);
      }
    }
    failures += report("complex Jacobi L=64 N=16..48 (rotation race)",
                       complex_ok);
    bool real_ok = true;
    setenv("EIGENG_METAL_CUTOFF", "513", 1);  // keep these on Jacobi
    for (int repeat = 0; repeat < 3 && real_ok; ++repeat) {
      for (const int n : {16, 32, 64}) {
        const int nm = n, batch = 64;
        std::vector<float> a = random_symmetric(generator, batch, nm, n, 1.0f);
        const std::vector<float> original = a;
        std::vector<float> w(static_cast<size_t>(batch) * n);
        eigen_GPU_batch_FP(batch, nm, n, n, a.data(), w.data(),
                           &workspace_flag, nullptr);
        real_ok = real_ok &&
                  eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS &&
                  check_real_batch(original, a, w, batch, nm, n, n);
      }
    }
    unsetenv("EIGENG_METAL_CUTOFF");
    failures += report("real Jacobi L=64 N=16..64 (rotation race)", real_ok);
  }

  // Complex Accelerate route (small batches): upper triangle only, the
  // diagonal's imaginary part ignored, and exactly m eigenvalues per matrix.
  {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const int n = 24, nm = 25, batch = 3, m = 7, guard = 32;
    std::vector<complex> original(static_cast<size_t>(batch) * nm * n,
                                  {0, 0});
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row < col; ++row) {
          const complex value = {distribution(generator),
                                 distribution(generator)};
          original[offset + row + static_cast<size_t>(col) * nm] = value;
          original[offset + col + static_cast<size_t>(row) * nm] =
              complex_conjugate(value);
        }
        original[offset + col + static_cast<size_t>(col) * nm] =
            {distribution(generator), 0.0f};
      }
    }
    std::vector<complex> a = original;
    for (int id = 0; id < batch; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < n; ++col) {
        a[offset + col + static_cast<size_t>(col) * nm].y = NAN;
        for (int row = col + 1; row < nm; ++row)
          a[offset + row + static_cast<size_t>(col) * nm] = {NAN, NAN};
      }
    }
    const float sentinel = 12345.0f;
    std::vector<float> w(static_cast<size_t>(batch) * m + guard, sentinel);
    complex complex_flag = {0, 0};
    eigen_GPU_batch_CP(batch, nm, n, m, a.data(), w.data(), &complex_flag,
                       nullptr);
    bool ok = eigen_GPU_batch_last_status(nullptr) == EIGENG_SUCCESS;
    for (int i = 0; i < guard; ++i)
      ok = ok && w[static_cast<size_t>(batch) * m + i] == sentinel;
    // Compare the m eigenpairs with a full forced-staged solve.
    std::vector<complex> full = original;
    std::vector<float> full_w(static_cast<size_t>(batch) * n);
    ok = ok && eigen_GPU_batch_CP_staged(batch, nm, n, n, full.data(),
                                         full_w.data()) == EIGENG_SUCCESS;
    const float epsilon = std::numeric_limits<float>::epsilon();
    for (int id = 0; id < batch && ok; ++id) {
      const size_t offset = static_cast<size_t>(id) * nm * n;
      for (int col = 0; col < m; ++col) {
        const float lambda = w[static_cast<size_t>(id) * m + col];
        ok = ok && std::abs(lambda - full_w[static_cast<size_t>(id) * n + col])
                       <= 256.0f * n * epsilon;
        for (int row = 0; row < n && ok; ++row) {
          complex actual = {0.0f, 0.0f};
          for (int k = 0; k < n; ++k)
            actual = complex_add(actual, complex_multiply(
                original[offset + row + static_cast<size_t>(k) * nm],
                a[offset + k + static_cast<size_t>(col) * nm]));
          const complex v = a[offset + row + static_cast<size_t>(col) * nm];
          actual.x -= lambda * v.x;
          actual.y -= lambda * v.y;
          ok = std::isfinite(v.x) && std::isfinite(v.y) &&
               complex_magnitude(actual) <= 64.0f * n * epsilon;
        }
      }
    }
    failures += report("complex Accelerate N=24 L=3 m=7, NaN lower triangle",
                       ok);
  }

  std::printf("%d regression failure(s)\n", failures);
  return failures;
}

int main(int argc, char **argv)
{
  if (argc == 2 && std::string(argv[1]) == "test-regression")
    return run_regression_test();
  if (argc == 2 && std::string(argv[1]) == "bench") return run_benchmark();
  if (argc == 2 && std::string(argv[1]) == "bench-staged")
    return run_staged_benchmark();
  if (argc == 2 && std::string(argv[1]) == "bench-crossover")
    return run_crossover_benchmark();
  if (argc == 2 && std::string(argv[1]) == "test-routing")
    return run_routing_test();
  if (argc == 2 && std::string(argv[1]) == "test-async-pool")
    return run_async_pool_test();
  if (argc == 2 && std::string(argv[1]) == "bench-warm")
    return run_warmup_benchmark();
  if (argc == 2 && std::string(argv[1]) == "stress")
    return run_stress_test();
  if (argc == 2 && std::string(argv[1]) == "complex")
    return run_complex_test();
  if (argc == 2 && std::string(argv[1]) == "complex-staged")
    return [] {
      setenv("EIGENG_COMPLEX_STAGED","1",1);
      return run_complex_test();
    }();
  if (argc == 2 && std::string(argv[1]) == "tune-jacobi")
    return run_jacobi_tuning();
  if (argc == 2 && std::string(argv[1]) == "bench-complex")
    return run_complex_benchmark();
  if ((argc == 2 || argc == 3) && std::string(argv[1]) == "bench-real-crossover") {
    const std::vector<int> sizes = crossover_sizes(argc, argv);
    if (sizes.empty()) {
      std::fprintf(stderr, "sizes: comma-separated N in 2..512\n");
      return 1;
    }
    return run_real_crossover_benchmark(sizes);
  }
  if ((argc == 2 || argc == 3) && std::string(argv[1]) == "bench-complex-crossover") {
    const std::vector<int> sizes = crossover_sizes(argc, argv);
    if (sizes.empty()) {
      std::fprintf(stderr, "sizes: comma-separated N in 2..512\n");
      return 1;
    }
    return run_complex_crossover_benchmark(sizes);
  }
  if (argc == 2 && std::string(argv[1]) == "test-complex-routing")
    return run_complex_routing_test();
  const bool staged = argc == 2 && std::string(argv[1]) == "staged";
  const bool async = argc == 2 && std::string(argv[1]) == "async";

  constexpr int sizes[] = {1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512};
  bool failed = false;
  std::mt19937 generator(1234567);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

  for (int n : sizes) {
    const int nm = n + (n & 1);
    const int batch = staged ?
        (n <= 32 ? 16 : (n <= 64 ? 8 :
                         (n <= 128 ? 8 : (n <= 256 ? 2 : 1)))) :
        (n <= 32 ? 16 : (n <= 64 ? 4 : 1));
    std::vector<float> input(static_cast<size_t>(batch) * nm * n);
    for (int id = 0; id < batch; ++id) {
      for (int col = 0; col < n; ++col) {
        for (int row = 0; row <= col; ++row) {
          const float value = distribution(generator);
          input[static_cast<size_t>(id) * nm * n + row +
                static_cast<size_t>(col) * nm] = value;
          input[static_cast<size_t>(id) * nm * n + col +
                static_cast<size_t>(row) * nm] = value;
        }
      }
    }

    std::vector<float> original = input;
    std::vector<float> eigenvalues(static_cast<size_t>(batch) * n);
    size_t workspace = 0;
    eigen_GPU_batch_FP(batch, nm, n, n, input.data(),
                       reinterpret_cast<float *>(&workspace), nullptr, nullptr);
    std::vector<float> work(workspace / sizeof(float));
    if ((staged || async) && n >= 3) {
      gpuJob_t job = async ?
          eigen_GPU_batch_FP_staged_async(
              batch, nm, n, n, input.data(), eigenvalues.data()) :
          nullptr;
      if (async) {
        volatile float overlap = 0.0f;
        for (int value = 0; value < 100000; ++value) overlap += value;
        if (job == nullptr || eigen_GPU_batch_wait(job) != 0) return 1;
      } else if (eigen_GPU_batch_FP_staged(
                     batch, nm, n, n, input.data(),
                     eigenvalues.data()) != 0) {
        return 1;
      }
    } else {
      eigen_GPU_batch_FP(batch, nm, n, n, input.data(), eigenvalues.data(),
                         work.data(), nullptr);
    }

    float batch_residual = 0.0f;
    float batch_orthogonality = 0.0f;
    for (int id = 0; id < batch; ++id) {
      const size_t start = static_cast<size_t>(id) * nm * n;
      const std::vector<float> matrix(
          original.begin() + start, original.begin() + start + nm * n);
      const std::vector<float> vectors(
          input.begin() + start, input.begin() + start + nm * n);
      const std::vector<float> values(
          eigenvalues.begin() + id * n,
          eigenvalues.begin() + (id + 1) * n);
      const bool finite_input = std::all_of(input.begin() + start,
          input.begin() + start + nm * n, [](float value) {
            return std::isfinite(value);
          });
      const bool finite_values =
          std::all_of(values.begin(), values.end(), [](float value) {
            return std::isfinite(value);
          });
      if (!finite_input || !finite_values) {
        std::fprintf(stderr,
                     "non-finite output for N=%d batch element=%d\n", n, id);
        failed = true;
      }
      const float item_residual =
          residual(matrix, vectors, values, nm, n);
      const float item_orthogonality = orthogonality(vectors, nm, n);
      if (!std::is_sorted(values.begin(), values.end())) {
        failed = true;
      }
      batch_residual = std::max(batch_residual, item_residual);
      batch_orthogonality =
          std::max(batch_orthogonality, item_orthogonality);
    }

    const float tolerance = 2.0e-3f * static_cast<float>(n);
    std::printf("N=%3d batch=%2d residual=%.3e orthogonality=%.3e\n",
                n, batch, batch_residual, batch_orthogonality);
    if (batch_residual > tolerance || batch_orthogonality > tolerance) {
      failed = true;
    }
  }

  return failed ? 1 : 0;
}
