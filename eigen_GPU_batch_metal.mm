#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "eigen_GPU_batch.h"

namespace {

struct eigen_params {
  uint32_t L;
  uint32_t nm;
  uint32_t n;
  uint32_t m;
  uint32_t max_sweeps;
  float tolerance;
};

static id<MTLDevice> device;
static id<MTLCommandQueue> command_queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLComputePipelineState> complex_pipeline;
static id<MTLComputePipelineState> complex_reflector_probe_pipeline;
static id<MTLComputePipelineState> complex_householder_pipeline;
static id<MTLComputePipelineState> complex_backtransform_pipeline;
static id<MTLComputePipelineState> householder_probe_pipeline;
static id<MTLComputePipelineState> householder_parallel_pipeline;
static id<MTLComputePipelineState> ql_probe_pipeline;
static id<MTLComputePipelineState> ql_parallel_pipeline;
static id<MTLComputePipelineState> backtransform_probe_pipeline;
static id<MTLComputePipelineState> backtransform_parallel_pipeline;
static std::once_flag metal_init_flag;
static NSError *metal_error;

float jacobi_tolerance(const char *name, const float default_multiplier)
{
  const char *value = std::getenv(name);
  if (value == nullptr) return default_multiplier * __FLT_EPSILON__;
  char *end = nullptr;
  const double multiplier = std::strtod(value, &end);
  if (end == value || *end != '\0' || multiplier <= 0.0) {
    return default_multiplier * __FLT_EPSILON__;
  }
  return static_cast<float>(multiplier) * __FLT_EPSILON__;
}

uint32_t jacobi_sweeps(const char *name, const uint32_t default_sweeps = 32)
{
  const char *value = std::getenv(name);
  if (value == nullptr) return default_sweeps;
  char *end = nullptr;
  const long sweeps = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || sweeps < 1 || sweeps > 1024)
    return default_sweeps;
  return static_cast<uint32_t>(sweeps);
}

struct staged_buffer_bundle {
  int L = 0;
  int nm = 0;
  int n = 0;
  bool in_use = false;
  id<MTLBuffer> matrix;
  id<MTLBuffer> diagonal;
  id<MTLBuffer> off_diagonal;
  id<MTLBuffer> vectors;
  id<MTLBuffer> ql_errors;
  id<MTLBuffer> ql_statistics;
  id<MTLBuffer> matrix_parameters;
  id<MTLBuffer> ql_parameters;
};

struct complex_staged_bundle {
  int L = 0;
  int nm = 0;
  int n = 0;
  bool in_use = false;
  id<MTLBuffer> matrix;      // L * nm * n complex: input, then reduced
  id<MTLBuffer> diagonal;    // L * n
  id<MTLBuffer> off_diagonal;
  id<MTLBuffer> reflectors;  // L * n * n complex
  id<MTLBuffer> betas;       // L * n
  id<MTLBuffer> alphas;      // L * n complex
  id<MTLBuffer> real_vectors;  // L * n * n: QL eigenvectors
  id<MTLBuffer> vectors;     // L * n * n complex: result
  id<MTLBuffer> ql_errors;
  id<MTLBuffer> ql_statistics;
  id<MTLBuffer> matrix_parameters;
  id<MTLBuffer> ql_parameters;
};

// Up to POOL_SIZE reusable buffer bundles. Bundles of the requested shape
// are reused; otherwise a free bundle is reset to that shape.
template <class Bundle> struct bundle_pool {
  static constexpr size_t POOL_SIZE = 4;
  std::mutex mutex;
  std::vector<std::unique_ptr<Bundle>> bundles;
};

static bundle_pool<staged_buffer_bundle> staged_pool;
static bundle_pool<complex_staged_bundle> complex_staged_pool;

// Returns a pooled bundle marked in_use, or null when all are in use. Its
// shape fields are already set to (L, nm, n); its Metal buffers are nil
// unless the bundle already had exactly that shape. Shape fields of pooled
// bundles are only written here, under the mutex.
template <class Bundle>
Bundle *acquire_bundle(bundle_pool<Bundle> &pool, const int L, const int nm,
                       const int n)
{
  std::lock_guard<std::mutex> lock(pool.mutex);
  for (const auto &bundle : pool.bundles) {
    if (!bundle->in_use && bundle->L == L && bundle->nm == nm &&
        bundle->n == n) {
      bundle->in_use = true;
      return bundle.get();
    }
  }
  Bundle *selected = nullptr;
  if (pool.bundles.size() < bundle_pool<Bundle>::POOL_SIZE) {
    pool.bundles.push_back(std::make_unique<Bundle>());
    selected = pool.bundles.back().get();
  } else {
    for (const auto &bundle : pool.bundles) {
      if (!bundle->in_use) {
        selected = bundle.get();
        break;
      }
    }
  }
  if (selected == nullptr) return nullptr;
  *selected = Bundle{};
  selected->in_use = true;
  selected->L = L;
  selected->nm = nm;
  selected->n = n;
  return selected;
}

template <class Bundle>
void release_bundle(bundle_pool<Bundle> &pool, Bundle *bundle)
{
  std::lock_guard<std::mutex> lock(pool.mutex);
  bundle->in_use = false;
}

struct staged_job {
  id<MTLCommandBuffer> command;
  staged_buffer_bundle *buffers;
  int L;
  int nm;
  int n;
  int m;
  float *a;
  float *w;
  // Set when the pool was exhausted and this job owns a temporary bundle
  // (buffers points to it); such a bundle is freed rather than released.
  std::unique_ptr<staged_buffer_bundle> transient;
};

void release_job_buffers(staged_job *job)
{
  if (job->transient == nullptr) release_bundle(staged_pool, job->buffers);
}

struct jacobi_buffer_bundle {
  int L = 0;
  int nm = 0;
  int n = 0;
  int m = 0;
  id<MTLBuffer> matrix;
  id<MTLBuffer> eigenvalues;
  id<MTLBuffer> workspace;
  id<MTLBuffer> parameters;
  id<MTLBuffer> converged;
};

static jacobi_buffer_bundle jacobi_buffers;
static std::mutex jacobi_mutex;
// Complex Jacobi keeps its own bundle (complex elements, its own kernel), so
// alternating real and complex calls of one shape do not reallocate.
static jacobi_buffer_bundle complex_jacobi_buffers;
static std::mutex complex_jacobi_mutex;

thread_local int last_status = EIGENG_SUCCESS;
thread_local int last_matrix = -1;

// Records the outcome of a public call on the calling thread and returns it.
int set_status(const int status, const int matrix = -1)
{
  last_status = status;
  last_matrix = status == EIGENG_ERROR_CONVERGENCE ? matrix : -1;
  return status;
}

// Solves matrices [0, L) on the CPU cores: the batch is split into
// contiguous chunks (about four per core, so the slower efficiency cores do
// not hold up the end) that GCD runs concurrently. solve(first, last) owns
// its workspace, stops at its first failure and returns {index, info}, or
// {-1, 0} on success. Returns the failure with the lowest matrix index.
struct accelerate_failure {
  int matrix;
  int info;
};

template <class Solve>
accelerate_failure accelerate_parallel(const int L, const Solve &solve)
{
  const int cores =
      std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int target_chunks = std::max(1, std::min(L, 4 * cores));
  const int chunk = (L + target_chunks - 1) / target_chunks;
  const int chunks = (L + chunk - 1) / chunk;
  if (chunks == 1) return solve(0, L);
  std::mutex failure_mutex;
  accelerate_failure failure = {-1, 0};
  // Blocks copy what they capture: share the solver, lock and result by
  // pointer.
  const Solve *const solver = &solve;
  std::mutex *const lock_pointer = &failure_mutex;
  accelerate_failure *const failure_pointer = &failure;
  dispatch_apply(static_cast<size_t>(chunks), DISPATCH_APPLY_AUTO,
                 ^(size_t k) {
    const int first = static_cast<int>(k) * chunk;
    const accelerate_failure result =
        (*solver)(first, std::min(L, first + chunk));
    if (result.matrix < 0) return;
    std::lock_guard<std::mutex> lock(*lock_pointer);
    if (failure_pointer->matrix < 0 ||
        result.matrix < failure_pointer->matrix)
      *failure_pointer = result;
  });
  return failure;
}

NSError *make_error(const NSInteger code, NSString *message)
{
  return [NSError errorWithDomain:@"EigenGMetal"
                             code:code
                         userInfo:@{NSLocalizedDescriptionKey: message}];
}

id<MTLComputePipelineState>
make_pipeline(id<MTLLibrary> library, NSString *name,
              NSError *__strong *error_slot)
{
  id<MTLFunction> function = [library newFunctionWithName:name];
  if (function == nil) {
    *error_slot = make_error(
        2, [NSString stringWithFormat:@"Metal kernel %@ was not found", name]);
    return nil;
  }
  NSError *error = nil;
  id<MTLComputePipelineState> state =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (state == nil) *error_slot = error;
  return state;
}

// Directory of the production metallib, used to find the probe metallib.
static NSString *library_directory;

void initialize_metal()
{
  device = MTLCreateSystemDefaultDevice();
  if (device == nil) {
    metal_error = make_error(1, @"No Metal device is available");
    return;
  }

  NSString *library_path =
      [[[NSProcessInfo processInfo] environment] objectForKey:@"EIGENG_METAL_LIB"];
  if (library_path == nil) {
    NSString *executable_directory =
        [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    library_path = [executable_directory
        stringByAppendingPathComponent:@"eigen_GPU_batch_metal.metallib"];
    if (![[NSFileManager defaultManager] fileExistsAtPath:library_path]) {
      library_path = @"eigen_GPU_batch_metal.metallib";
    }
  }
  library_directory = [library_path stringByDeletingLastPathComponent];

  NSURL *library_url = [NSURL fileURLWithPath:library_path];
  NSError *error = nil;
  id<MTLLibrary> library = [device newLibraryWithURL:library_url
                                                error:&error];
  if (library == nil) {
    metal_error = error;
    return;
  }

  // Production kernels only; the probe kernels are loaded on first use from
  // a separate metallib (see initialize_probes).
  for (auto [name, target] : {
      std::pair{@"eigen_GPU_batch_FP_metal", &pipeline},
      std::pair{@"eigen_GPU_batch_CP_metal", &complex_pipeline},
      std::pair{@"eigen_householder_staged", &householder_parallel_pipeline},
      std::pair{@"eigen_ql_staged", &ql_parallel_pipeline},
      std::pair{@"eigen_backtransform_staged",
                &backtransform_parallel_pipeline},
      std::pair{@"eigen_complex_householder_staged",
                &complex_householder_pipeline},
      std::pair{@"eigen_complex_backtransform_staged",
                &complex_backtransform_pipeline}}) {
    *target = make_pipeline(library, name, &metal_error);
    if (*target == nil) return;
  }
  command_queue = [device newCommandQueue];
  if (command_queue == nil) {
    metal_error = make_error(3, @"Could not create a Metal command queue");
  }
}

bool report_metal_error()
{
  if (pipeline != nil && complex_pipeline != nil &&
      complex_householder_pipeline != nil &&
      complex_backtransform_pipeline != nil &&
      householder_parallel_pipeline != nil &&
      ql_parallel_pipeline != nil &&
      backtransform_parallel_pipeline != nil &&
      command_queue != nil) return false;
  const char *message = metal_error == nil
      ? "Metal initialization failed"
      : [[metal_error localizedDescription] UTF8String];
  std::fprintf(stderr, "EigenG Metal error: %s\n", message);
  return true;
}

static std::once_flag probe_init_flag;
static NSError *probe_error;

// The probe kernels live in eigen_GPU_batch_metal_probes.metallib, next to
// the production metallib unless EIGENG_METAL_PROBE_LIB names it.
void initialize_probes()
{
  NSString *path = [[[NSProcessInfo processInfo] environment]
      objectForKey:@"EIGENG_METAL_PROBE_LIB"];
  if (path == nil) {
    path = [library_directory
        stringByAppendingPathComponent:@"eigen_GPU_batch_metal_probes.metallib"];
  }
  NSError *error = nil;
  id<MTLLibrary> library =
      [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
  if (library == nil) {
    probe_error = error;
    return;
  }
  for (auto [name, target] : {
      std::pair{@"eigen_complex_reflector_probe",
                &complex_reflector_probe_pipeline},
      std::pair{@"eigen_householder_probe", &householder_probe_pipeline},
      std::pair{@"eigen_ql_probe", &ql_probe_pipeline},
      std::pair{@"eigen_backtransform_probe",
                &backtransform_probe_pipeline}}) {
    *target = make_pipeline(library, name, &probe_error);
    if (*target == nil) return;
  }
}

// Initializes the production kernels and the probe kernels; reports an
// error and returns true if either is unavailable.
bool report_probe_error()
{
  std::call_once(metal_init_flag, initialize_metal);
  if (report_metal_error()) return true;
  std::call_once(probe_init_flag, initialize_probes);
  if (complex_reflector_probe_pipeline != nil &&
      householder_probe_pipeline != nil && ql_probe_pipeline != nil &&
      backtransform_probe_pipeline != nil) return false;
  const char *message = probe_error == nil
      ? "Metal probe initialization failed"
      : [[probe_error localizedDescription] UTF8String];
  std::fprintf(stderr, "EigenG Metal probe error: %s\n", message);
  return true;
}

extern "C" int
eigen_GPU_batch_householder_probe(const int nm, const int n, float *a,
                                  float *d, float *e)
{
  if (report_probe_error()) return 1;
  struct {
    uint32_t nm;
    uint32_t n;
  } params = {static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};

  id<MTLBuffer> matrix = [device
      newBufferWithBytes:a
                  length:sizeof(float) * static_cast<size_t>(nm) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> diagonal = [device newBufferWithLength:sizeof(float) * n
                                              options:MTLResourceStorageModeShared];
  id<MTLBuffer> off_diagonal = [device
      newBufferWithLength:sizeof(float) * n
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> temporary = [device newBufferWithLength:sizeof(float) * n
                                               options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameters = [device newBufferWithBytes:&params
                                                 length:sizeof(params)
                                                options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:householder_probe_pipeline];
  [encoder setBuffer:matrix offset:0 atIndex:0];
  [encoder setBuffer:diagonal offset:0 atIndex:1];
  [encoder setBuffer:off_diagonal offset:0 atIndex:2];
  [encoder setBuffer:temporary offset:0 atIndex:3];
  [encoder setBuffer:parameters offset:0 atIndex:4];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  std::copy(static_cast<float *>([matrix contents]),
            static_cast<float *>([matrix contents]) +
                static_cast<size_t>(nm) * n, a);
  std::copy(static_cast<float *>([diagonal contents]),
            static_cast<float *>([diagonal contents]) + n, d);
  std::copy(static_cast<float *>([off_diagonal contents]),
            static_cast<float *>([off_diagonal contents]) + n, e);
  return 0;
}

extern "C" int
eigen_GPU_batch_complex_reflector_probe(
    const int nm, const int n, gpuFloatComplex *a, float *d, float *e,
    gpuFloatComplex *reflectors, float *betas)
{
  if (report_probe_error()) return 1;
  struct { uint32_t nm; uint32_t n; } params = {
      static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};
  id<MTLBuffer> matrix = [device
      newBufferWithBytes:a
                  length:sizeof(gpuFloatComplex) * static_cast<size_t>(nm) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> diagonal = [device newBufferWithLength:sizeof(float)*n
                                             options:MTLResourceStorageModeShared];
  id<MTLBuffer> off_diagonal = [device newBufferWithLength:sizeof(float)*n
                                                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> reflector_buffer = [device
      newBufferWithLength:sizeof(gpuFloatComplex)*static_cast<size_t>(n)*n
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> beta_buffer = [device newBufferWithLength:sizeof(float)*n
                                                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> temporary = [device
      newBufferWithLength:sizeof(gpuFloatComplex)*n
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameters = [device newBufferWithBytes:&params
                                                 length:sizeof(params)
                                                options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:complex_reflector_probe_pipeline];
  [encoder setBuffer:matrix offset:0 atIndex:0];
  [encoder setBuffer:diagonal offset:0 atIndex:1];
  [encoder setBuffer:off_diagonal offset:0 atIndex:2];
  [encoder setBuffer:reflector_buffer offset:0 atIndex:3];
  [encoder setBuffer:beta_buffer offset:0 atIndex:4];
  [encoder setBuffer:temporary offset:0 atIndex:5];
  [encoder setBuffer:parameters offset:0 atIndex:6];
  [encoder dispatchThreadgroups:MTLSizeMake(1,1,1)
         threadsPerThreadgroup:MTLSizeMake(32,1,1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  std::copy(static_cast<float*>([diagonal contents]),
            static_cast<float*>([diagonal contents])+n,d);
  std::copy(static_cast<float*>([off_diagonal contents]),
            static_cast<float*>([off_diagonal contents])+n,e);
  std::copy(static_cast<gpuFloatComplex*>([reflector_buffer contents]),
            static_cast<gpuFloatComplex*>([reflector_buffer contents])+
                static_cast<size_t>(n)*n,reflectors);
  std::copy(static_cast<float*>([beta_buffer contents]),
            static_cast<float*>([beta_buffer contents])+n,
            betas);
  std::copy(static_cast<gpuFloatComplex*>([matrix contents]),
            static_cast<gpuFloatComplex*>([matrix contents])+
                static_cast<size_t>(nm)*n,a);
  return 0;
}

// Threads per matrix for the Householder kernels: about 8192 threads over
// the batch (8192 / L per matrix, a power of two), at least n and at most
// 8 n per matrix and within 32 .. 512. Large batches keep more matrices
// resident per core; small ones spread each matrix over more simdgroups.
// Measured on an M5 Pro (real, against the previous fixed 256/512):
// N=16/L=1024 0.19 ms against 0.63 ms, N=64/L=1024 2.4 against 3.4 ms,
// N=128/L=256 3.4 against 3.9 ms; the complex kernel behaves alike.
static NSUInteger householder_threads_for(
    const int n, const int L, id<MTLComputePipelineState> pipeline)
{
  auto floor_power_of_two = [](NSUInteger x) {
    NSUInteger p = 1;
    while (p * 2 <= x) p *= 2;
    return p;
  };
  const NSUInteger lower = std::max<NSUInteger>(
      32, floor_power_of_two(static_cast<NSUInteger>(std::max(n, 1))));
  const NSUInteger upper = std::min<NSUInteger>(
      512, std::max<NSUInteger>(
               32, floor_power_of_two(8 * static_cast<NSUInteger>(n))));
  const NSUInteger wanted = std::clamp(
      floor_power_of_two(std::max<NSUInteger>(
          1, 8192 / static_cast<NSUInteger>(L))),
      lower, upper);
  const NSUInteger limit = [pipeline maxTotalThreadsPerThreadgroup] / 32 * 32;
  return std::min(wanted, limit);
}

static NSUInteger householder_thread_count(const int n, const int L)
{
  return householder_threads_for(n, L, householder_parallel_pipeline);
}

static NSUInteger complex_householder_thread_count(const int n, const int L)
{
  return householder_threads_for(n, L, complex_householder_pipeline);
}

// Threadgroup buffer 0 of eigen_householder_staged: (6 + 8) n floats
// (HOUSEHOLDER_PARTIALS = 8 rows of partial sums), rounded up to 16 bytes.
static NSUInteger householder_shared_bytes(const int n)
{
  const NSUInteger bytes = 14 * sizeof(float) * static_cast<NSUInteger>(n);
  return (bytes + 15) / 16 * 16;
}


// Threadgroup buffer 0 of eigen_complex_householder_staged:
// (10 + 2 partials) n floats with partials = 8 for n <= 256 and 2 above
// (complex_householder_partials), rounded up to 16 bytes.
static NSUInteger complex_householder_shared_bytes(const int n)
{
  const NSUInteger partials = n <= 256 ? 8 : 2;
  const NSUInteger bytes =
      (10 + 2 * partials) * sizeof(float) * static_cast<NSUInteger>(n);
  return (bytes + 15) / 16 * 16;
}

extern "C" int
eigen_GPU_batch_householder_parallel_probe(const int nm, const int n,
                                           float *a, float *d, float *e)
{
  if (report_probe_error()) return 1;
  if (n < 1 || n > 512 || nm < n || a == nullptr || d == nullptr ||
      e == nullptr)
    return 2;  // eigen_householder_staged handles n <= 512
  struct {
    uint32_t nm;
    uint32_t n;
  } params = {static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};
  id<MTLBuffer> matrix = [device
      newBufferWithBytes:a
                  length:sizeof(float) * static_cast<size_t>(nm) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> diagonal = [device newBufferWithLength:sizeof(float) * n
                                              options:MTLResourceStorageModeShared];
  id<MTLBuffer> off_diagonal = [device newBufferWithLength:sizeof(float) * n
                                                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameters = [device newBufferWithBytes:&params
                                                 length:sizeof(params)
                                                options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:householder_parallel_pipeline];
  [encoder setBuffer:matrix offset:0 atIndex:0];
  [encoder setBuffer:diagonal offset:0 atIndex:1];
  [encoder setBuffer:off_diagonal offset:0 atIndex:2];
  [encoder setBuffer:parameters offset:0 atIndex:3];
  [encoder setThreadgroupMemoryLength:householder_shared_bytes(n) atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(householder_thread_count(n, 1), 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  std::copy(static_cast<float *>([matrix contents]),
            static_cast<float *>([matrix contents]) +
                static_cast<size_t>(nm) * n, a);
  std::copy(static_cast<float *>([diagonal contents]),
            static_cast<float *>([diagonal contents]) + n, d);
  std::copy(static_cast<float *>([off_diagonal contents]),
            static_cast<float *>([off_diagonal contents]) + n, e);
  return 0;
}

extern "C" int
eigen_GPU_batch_ql_probe(const int n, float *d, float *e, float *z)
{
  if (report_probe_error()) return 1;
  struct {
    uint32_t n;
    uint32_t max_iterations;
  } params = {static_cast<uint32_t>(n), 256};

  id<MTLBuffer> diagonal = [device
      newBufferWithBytes:d length:sizeof(float) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> off_diagonal = [device
      newBufferWithBytes:e length:sizeof(float) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> vectors = [device
      newBufferWithLength:sizeof(float) * static_cast<size_t>(n) * n
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> error_buffer = [device
      newBufferWithLength:sizeof(int)
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> statistics = [device
      newBufferWithLength:sizeof(uint64_t) * 2
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameter_buffer = [device
      newBufferWithBytes:&params length:sizeof(params)
                 options:MTLResourceStorageModeShared];

  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:ql_probe_pipeline];
  [encoder setBuffer:diagonal offset:0 atIndex:0];
  [encoder setBuffer:off_diagonal offset:0 atIndex:1];
  [encoder setBuffer:vectors offset:0 atIndex:2];
  [encoder setBuffer:error_buffer offset:0 atIndex:3];
  [encoder setBuffer:statistics offset:0 atIndex:4];
  [encoder setBuffer:parameter_buffer offset:0 atIndex:5];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;

  std::copy(static_cast<float *>([diagonal contents]),
            static_cast<float *>([diagonal contents]) + n, d);
  std::copy(static_cast<float *>([off_diagonal contents]),
            static_cast<float *>([off_diagonal contents]) + n, e);
  std::copy(static_cast<float *>([vectors contents]),
            static_cast<float *>([vectors contents]) +
                static_cast<size_t>(n) * n, z);
  return *static_cast<int *>([error_buffer contents]);
}

// Threads for eigen_ql_staged: one producer simdgroup plus one consumer
// thread per row of z where the pipeline allows it.
static NSUInteger ql_thread_count(const int n)
{
  const NSUInteger simd = [ql_parallel_pipeline threadExecutionWidth];
  const NSUInteger limit = [ql_parallel_pipeline maxTotalThreadsPerThreadgroup];
  NSUInteger threads = simd + static_cast<NSUInteger>(n);
  threads = (threads + simd - 1) / simd * simd;
  threads = std::max<NSUInteger>(threads, 2 * simd);
  return std::min(threads, limit / simd * simd);
}

// Parameters of eigen_ql_staged (staged_ql_params in the kernel).
struct ql_staged_parameters {
  uint32_t n;
  uint32_t max_iterations;
  uint32_t sweeps_per_pass;
};

// QL sweeps the kernel applies to z per pass (1 .. 4, QL_MAX_SWEEPS): the
// most that fit in threadgroup memory beside the kernel's static arrays.
// More sweeps per pass cut the traffic to z; on the M5 Pro this was never
// slower, and 1.8x faster for N=256 L=64. Each sweep takes 4 (n + 8)
// floats. EIGENG_QL_SWEEPS lowers the maximum, for tuning.
static uint32_t ql_sweeps_per_pass(const int n)
{
  uint32_t sweeps = 4;
  if (const char *value = std::getenv("EIGENG_QL_SWEEPS")) {
    const long requested = std::strtol(value, nullptr, 10);
    if (requested >= 1 && requested <= 4)
      sweeps = static_cast<uint32_t>(requested);
  }
  const NSUInteger limit = [device maxThreadgroupMemoryLength];
  const NSUInteger fixed = [ql_parallel_pipeline staticThreadgroupMemoryLength];
  const NSUInteger per_sweep =
      4 * sizeof(float) * (static_cast<NSUInteger>(n) + 8);
  while (sweeps > 1 && fixed + sweeps * per_sweep > limit) --sweeps;
  return sweeps;
}

static ql_staged_parameters ql_parameters_for(const int n)
{
  return {static_cast<uint32_t>(n), 256, ql_sweeps_per_pass(n)};
}

// Threadgroup buffer 0 of eigen_ql_staged: the double-buffered rotations,
// 4 sweeps_per_pass (n + 8) floats (n plus QL_PAD = 4 on each side),
// rounded up to Metal's 16-byte granularity.
// Threadgroups along x for eigen_backtransform_staged: 256 threads are 8
// simdgroups, each owning 8 columns of z for 64 < n <= 256 and 4 otherwise
// (the kernel picks the same count from its rows per lane).
static NSUInteger backtransform_group_count(const int n)
{
  const int columns_per_group = 8 * ((n > 64 && n <= 256) ? 8 : 4);
  return static_cast<NSUInteger>((n + columns_per_group - 1) /
                                 columns_per_group);
}

// Threadgroups along x for eigen_complex_backtransform_staged: 256 threads
// are 8 simdgroups, each owning 8 eigenvector columns for n <= 128 and 4
// above (the kernel picks the same count from its rows per lane).
static NSUInteger complex_backtransform_group_count(const int n)
{
  const int columns_per_group = 8 * (n <= 128 ? 8 : 4);
  return static_cast<NSUInteger>((n + columns_per_group - 1) /
                                 columns_per_group);
}

static NSUInteger ql_shared_bytes(const ql_staged_parameters &params)
{
  const NSUInteger bytes = 4 * params.sweeps_per_pass * sizeof(float) *
                           (static_cast<NSUInteger>(params.n) + 8);
  return (bytes + 15) / 16 * 16;
}

extern "C" int
eigen_GPU_batch_ql_parallel_probe(const int n, float *d, float *e, float *z)
{
  if (report_probe_error()) return 1;
  if (n < 1 || n > 512 || d == nullptr || e == nullptr || z == nullptr)
    return 2;  // eigen_ql_staged holds d and e in 512-entry arrays
  const ql_staged_parameters params = ql_parameters_for(n);

  id<MTLBuffer> diagonal = [device
      newBufferWithBytes:d length:sizeof(float) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> off_diagonal = [device
      newBufferWithBytes:e length:sizeof(float) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> vectors = [device
      newBufferWithLength:sizeof(float) * static_cast<size_t>(n) * n
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> error_buffer = [device newBufferWithLength:sizeof(int)
                                                   options:MTLResourceStorageModeShared];
  id<MTLBuffer> statistics = [device
      newBufferWithLength:sizeof(uint64_t) * 2
                  options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameter_buffer = [device
      newBufferWithBytes:&params length:sizeof(params)
                 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:ql_parallel_pipeline];
  [encoder setBuffer:diagonal offset:0 atIndex:0];
  [encoder setBuffer:off_diagonal offset:0 atIndex:1];
  [encoder setBuffer:vectors offset:0 atIndex:2];
  [encoder setBuffer:error_buffer offset:0 atIndex:3];
  [encoder setBuffer:statistics offset:0 atIndex:4];
  [encoder setBuffer:parameter_buffer offset:0 atIndex:5];
  const NSUInteger ql_threads = ql_thread_count(n);
  [encoder setThreadgroupMemoryLength:ql_shared_bytes(params) atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(ql_threads, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  if (std::getenv("EIGENG_METAL_PROFILE") != nullptr) {
    const uint64_t *counts =
        static_cast<const uint64_t *>([statistics contents]);
    std::fprintf(stderr,
                 "EIGENG_QL_STATS N=%d iterations=%llu rotations=%llu\n",
                 n, static_cast<unsigned long long>(counts[0]),
                 static_cast<unsigned long long>(counts[1]));
  }
  std::copy(static_cast<float *>([diagonal contents]),
            static_cast<float *>([diagonal contents]) + n, d);
  std::copy(static_cast<float *>([off_diagonal contents]),
            static_cast<float *>([off_diagonal contents]) + n, e);
  std::copy(static_cast<float *>([vectors contents]),
            static_cast<float *>([vectors contents]) +
                static_cast<size_t>(n) * n, z);
  return *static_cast<int *>([error_buffer contents]);
}

extern "C" int
eigen_GPU_batch_backtransform_probe(const int nm, const int n,
                                    const float *reflectors, float *z)
{
  if (report_probe_error()) return 1;
  struct {
    uint32_t nm;
    uint32_t n;
  } params = {static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};

  id<MTLBuffer> reflector_buffer = [device
      newBufferWithBytes:reflectors
                  length:sizeof(float) * static_cast<size_t>(nm) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> vector_buffer = [device
      newBufferWithBytes:z
                  length:sizeof(float) * static_cast<size_t>(n) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameter_buffer = [device
      newBufferWithBytes:&params length:sizeof(params)
                 options:MTLResourceStorageModeShared];

  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:backtransform_probe_pipeline];
  [encoder setBuffer:reflector_buffer offset:0 atIndex:0];
  [encoder setBuffer:vector_buffer offset:0 atIndex:1];
  [encoder setBuffer:parameter_buffer offset:0 atIndex:2];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  std::copy(static_cast<float *>([vector_buffer contents]),
            static_cast<float *>([vector_buffer contents]) +
                static_cast<size_t>(n) * n, z);
  return 0;
}

extern "C" int
eigen_GPU_batch_backtransform_parallel_probe(const int nm, const int n,
                                             const float *reflectors,
                                             float *z)
{
  if (report_probe_error()) return 1;
  struct {
    uint32_t nm;
    uint32_t n;
  } params = {static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};

  id<MTLBuffer> reflector_buffer = [device
      newBufferWithBytes:reflectors
                  length:sizeof(float) * static_cast<size_t>(nm) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> vector_buffer = [device
      newBufferWithBytes:z
                  length:sizeof(float) * static_cast<size_t>(n) * n
                 options:MTLResourceStorageModeShared];
  id<MTLBuffer> parameter_buffer = [device
      newBufferWithBytes:&params length:sizeof(params)
                 options:MTLResourceStorageModeShared];

  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:backtransform_parallel_pipeline];
  [encoder setBuffer:reflector_buffer offset:0 atIndex:0];
  [encoder setBuffer:vector_buffer offset:0 atIndex:1];
  [encoder setBuffer:parameter_buffer offset:0 atIndex:2];
  // Same grid as the staged solver.
  [encoder dispatchThreadgroups:MTLSizeMake(backtransform_group_count(n), 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) return 2;
  std::copy(static_cast<float *>([vector_buffer contents]),
            static_cast<float *>([vector_buffer contents]) +
                static_cast<size_t>(n) * n, z);
  return 0;
}

} // namespace

static staged_job *
submit_staged_job(const int L, const int nm, const int n,
                  const int m, float *a, float *w, const bool profile,
                  const bool allow_transient)
{
  if (L < 1 || nm < n || n < 2 || m < 1 || m > n || a == nullptr ||
      w == nullptr || n > 512) {
    set_status(EIGENG_ERROR_ARGUMENT);
    return nullptr;
  }
  std::call_once(metal_init_flag, initialize_metal);
  if (report_metal_error()) {
    set_status(EIGENG_ERROR_INIT);
    return nullptr;
  }

  struct {
    uint32_t nm;
    uint32_t n;
  } matrix_params = {
      static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};
  const ql_staged_parameters ql_params = ql_parameters_for(n);

  const size_t matrix_count = static_cast<size_t>(L) * nm * n;
  const size_t vector_count = static_cast<size_t>(L) * n * n;
  const size_t diagonal_count = static_cast<size_t>(L) * n;
  std::unique_ptr<staged_job> job(new staged_job{
      nil, acquire_bundle(staged_pool, L, nm, n), L, nm, n, m, a, w,
      nullptr});
  if (job->buffers == nullptr) {
    // Pool exhausted. Asynchronous callers get null (documented); a
    // synchronous call uses a temporary bundle instead of failing.
    if (!allow_transient) {
      set_status(EIGENG_ERROR_BUSY);
      return nullptr;
    }
    job->transient = std::make_unique<staged_buffer_bundle>();
    job->transient->in_use = true;
    job->transient->L = L;
    job->transient->nm = nm;
    job->transient->n = n;
    job->buffers = job->transient.get();
  }
  staged_buffer_bundle *buffers = job->buffers;
  if (buffers->matrix == nil) {
    buffers->matrix = [device
        newBufferWithLength:sizeof(float) * matrix_count
                   options:MTLResourceStorageModeShared];
    buffers->diagonal = [device
        newBufferWithLength:sizeof(float) * diagonal_count
                    options:MTLResourceStorageModeShared];
    buffers->off_diagonal = [device
        newBufferWithLength:sizeof(float) * diagonal_count
                    options:MTLResourceStorageModeShared];
    buffers->vectors = [device
        newBufferWithLength:sizeof(float) * vector_count
                    options:MTLResourceStorageModeShared];
    buffers->ql_errors = [device
        newBufferWithLength:sizeof(int) * L
                    options:MTLResourceStorageModeShared];
    buffers->ql_statistics = [device
        newBufferWithLength:sizeof(uint64_t) * static_cast<size_t>(L) * 2
                    options:MTLResourceStorageModeShared];
    buffers->matrix_parameters = [device
        newBufferWithBytes:&matrix_params length:sizeof(matrix_params)
                   options:MTLResourceStorageModeShared];
    buffers->ql_parameters = [device
        newBufferWithBytes:&ql_params length:sizeof(ql_params)
                   options:MTLResourceStorageModeShared];
  }
  id<MTLBuffer> matrix = buffers->matrix;
  id<MTLBuffer> diagonal = buffers->diagonal;
  id<MTLBuffer> off_diagonal = buffers->off_diagonal;
  id<MTLBuffer> vectors = buffers->vectors;
  id<MTLBuffer> ql_errors = buffers->ql_errors;
  id<MTLBuffer> ql_statistics = buffers->ql_statistics;
  id<MTLBuffer> matrix_parameters = buffers->matrix_parameters;
  id<MTLBuffer> ql_parameters = buffers->ql_parameters;
  if (matrix == nil || diagonal == nil || off_diagonal == nil ||
      vectors == nil || ql_errors == nil || ql_statistics == nil ||
      matrix_parameters == nil ||
      ql_parameters == nil) {
    buffers->matrix = nil;  // force reallocation by the next user
    release_job_buffers(job.get());
    set_status(EIGENG_ERROR_ALLOCATION);
    return nullptr;
  }
  std::copy(a, a + matrix_count,
            static_cast<float *>([matrix contents]));

  auto encode_householder = [&](id<MTLCommandBuffer> command) {
    command.label = @"Householder";
    id<MTLComputeCommandEncoder> householder =
        [command computeCommandEncoder];
    [householder setComputePipelineState:householder_parallel_pipeline];
    [householder setBuffer:matrix offset:0 atIndex:0];
    [householder setBuffer:diagonal offset:0 atIndex:1];
    [householder setBuffer:off_diagonal offset:0 atIndex:2];
    [householder setBuffer:matrix_parameters offset:0 atIndex:3];
    [householder setThreadgroupMemoryLength:householder_shared_bytes(n)
                                    atIndex:0];
    [householder dispatchThreadgroups:MTLSizeMake(L, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(householder_thread_count(n, L), 1, 1)];
    [householder endEncoding];
  };
  auto encode_ql = [&](id<MTLCommandBuffer> command) {
    command.label = @"QL";
    id<MTLComputeCommandEncoder> ql = [command computeCommandEncoder];
    [ql setComputePipelineState:ql_parallel_pipeline];
    [ql setBuffer:diagonal offset:0 atIndex:0];
    [ql setBuffer:off_diagonal offset:0 atIndex:1];
    [ql setBuffer:vectors offset:0 atIndex:2];
    [ql setBuffer:ql_errors offset:0 atIndex:3];
    [ql setBuffer:ql_statistics offset:0 atIndex:4];
    [ql setBytes:&ql_params length:sizeof(ql_params) atIndex:5];
    const NSUInteger ql_threads = ql_thread_count(n);
    [ql setThreadgroupMemoryLength:ql_shared_bytes(ql_params) atIndex:0];
    [ql dispatchThreadgroups:MTLSizeMake(L, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(ql_threads, 1, 1)];
    [ql endEncoding];
  };
  auto encode_backtransform = [&](id<MTLCommandBuffer> command) {
    command.label = @"Backtransform";
    id<MTLComputeCommandEncoder> backtransform =
        [command computeCommandEncoder];
    [backtransform setComputePipelineState:backtransform_parallel_pipeline];
    [backtransform setBuffer:matrix offset:0 atIndex:0];
    [backtransform setBuffer:vectors offset:0 atIndex:1];
    [backtransform setBuffer:matrix_parameters offset:0 atIndex:2];
    [backtransform dispatchThreadgroups:MTLSizeMake(backtransform_group_count(n), L, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [backtransform endEncoding];
  };

  if (profile) {
    id<MTLCommandBuffer> householder_command = [command_queue commandBuffer];
    encode_householder(householder_command);
    const auto householder_start = std::chrono::steady_clock::now();
    [householder_command commit];
    [householder_command waitUntilCompleted];
    std::fprintf(stderr,
        "EIGENG_PROFILE N=%d L=%d stage=householder gpu=%.6fs wall=%.6fs\n",
        n, L, householder_command.GPUEndTime -
                 householder_command.GPUStartTime,
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - householder_start).count());
    id<MTLCommandBuffer> ql_command = [command_queue commandBuffer];
    encode_ql(ql_command);
    const auto ql_start = std::chrono::steady_clock::now();
    [ql_command commit];
    [ql_command waitUntilCompleted];
    std::fprintf(stderr,
        "EIGENG_PROFILE N=%d L=%d stage=ql gpu=%.6fs wall=%.6fs\n",
        n, L, ql_command.GPUEndTime - ql_command.GPUStartTime,
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - ql_start).count());
    id<MTLCommandBuffer> backtransform_command = [command_queue commandBuffer];
    encode_backtransform(backtransform_command);
    const auto backtransform_start = std::chrono::steady_clock::now();
    [backtransform_command commit];
    [backtransform_command waitUntilCompleted];
    std::fprintf(stderr,
        "EIGENG_PROFILE N=%d L=%d stage=backtransform gpu=%.6fs wall=%.6fs\n",
        n, L, backtransform_command.GPUEndTime -
                 backtransform_command.GPUStartTime,
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            backtransform_start).count());
    job->command = backtransform_command;
    set_status(EIGENG_SUCCESS);
    return job.release();
  }

  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  encode_householder(command);
  encode_ql(command);
  encode_backtransform(command);
  [command commit];
  job->command = command;
  set_status(EIGENG_SUCCESS);
  return job.release();
}

extern "C" int
eigen_GPU_batch_wait(gpuJob_t opaque_job)
{
  if (opaque_job == nullptr) return set_status(EIGENG_ERROR_ARGUMENT);
  std::unique_ptr<staged_job> job(static_cast<staged_job *>(opaque_job));
  [job->command waitUntilCompleted];
  if ([job->command status] == MTLCommandBufferStatusError) {
    release_job_buffers(job.get());
    return set_status(EIGENG_ERROR_GPU);
  }

  const int *errors = static_cast<const int *>(
      [job->buffers->ql_errors contents]);
  for (int batch = 0; batch < job->L; ++batch) {
    if (errors[batch] != 0) {
      release_job_buffers(job.get());
      return set_status(EIGENG_ERROR_CONVERGENCE, batch);
    }
  }
  const float *d =
      static_cast<const float *>([job->buffers->diagonal contents]);
  const float *z =
      static_cast<const float *>([job->buffers->vectors contents]);
  for (int batch = 0; batch < job->L; ++batch) {
    for (int col = 0; col < job->m; ++col) {
      job->w[static_cast<size_t>(batch) * job->m + col] =
          d[static_cast<size_t>(batch) * job->n + col];
      for (int row = 0; row < job->n; ++row) {
        job->a[static_cast<size_t>(batch) * job->nm * job->n + row +
          static_cast<size_t>(col) * job->nm] =
            z[static_cast<size_t>(batch) * job->n * job->n + row +
              static_cast<size_t>(col) * job->n];
      }
    }
  }
  release_job_buffers(job.get());
  return set_status(EIGENG_SUCCESS);
}

extern "C" int
eigen_GPU_batch_last_status(int *matrix_index)
{
  if (matrix_index != nullptr) *matrix_index = last_matrix;
  return last_status;
}

extern "C" gpuJob_t
eigen_GPU_batch_FP_staged_async(const int L, const int nm, const int n,
                                const int m, float *a, float *w)
{
  return submit_staged_job(L, nm, n, m, a, w,
                           std::getenv("EIGENG_METAL_PROFILE") != nullptr,
                           false);
}

extern "C" int
eigen_GPU_batch_FP_staged(const int L, const int nm, const int n,
                          const int m, float *a, float *w)
{
  // A synchronous call uses a temporary buffer bundle rather than failing
  // when asynchronous jobs hold the whole pool.
  staged_job *job = submit_staged_job(
      L, nm, n, m, a, w, std::getenv("EIGENG_METAL_PROFILE") != nullptr,
      true);
  if (job == nullptr) return last_status;
  return eigen_GPU_batch_wait(job);
}

extern "C" void
eigen_GPU_batch_FP(const int L, const int nm, const int n, const int m,
                   float *a, float *w, float *wk, const gpuStream_t)
{
  if (wk == nullptr) {
    if (w != nullptr) {
      *reinterpret_cast<size_t *>(w) =
          sizeof(float) * static_cast<size_t>(L) *
          static_cast<size_t>(n) * (static_cast<size_t>(n) + 3);
    }
    set_status(EIGENG_SUCCESS);
    return;
  }

  if (L < 1 || nm < n || n < 1 || m < 1 || m > n || a == nullptr ||
      w == nullptr || n > 512) {
    set_status(EIGENG_ERROR_ARGUMENT);
    std::fprintf(stderr, "EigenG Metal error: invalid float batch arguments\n");
    return;
  }

  if (n == 1) {
    for (int batch = 0; batch < L; ++batch) {
      w[static_cast<size_t>(batch) * m] =
          a[static_cast<size_t>(batch) * nm];
      a[static_cast<size_t>(batch) * nm] = 1.0f;
    }
    set_status(EIGENG_SUCCESS);
    return;
  }

  const char *cutoff_text =
      std::getenv("EIGENG_METAL_CUTOFF");
  const char *minimum_batch_text =
      std::getenv("EIGENG_METAL_MIN_BATCH");
  bool automatic_policy = true;
  int staged_cutoff = 513;
  int staged_minimum_batch = 1;
  if (cutoff_text != nullptr) {
    char *end = nullptr;
    const long parsed = std::strtol(cutoff_text, &end, 10);
    if (end != cutoff_text && *end == '\0' && parsed >= 1 &&
        parsed <= 513) {
      staged_cutoff = static_cast<int>(parsed);
      automatic_policy = false;
    } else {
      set_status(EIGENG_ERROR_ARGUMENT);
      std::fprintf(stderr,
                   "EigenG Metal error: invalid EIGENG_METAL_CUTOFF '%s'\n",
                   cutoff_text);
      return;
    }
  }
  if (minimum_batch_text != nullptr) {
    char *end = nullptr;
    const long parsed = std::strtol(minimum_batch_text, &end, 10);
    if (end != minimum_batch_text && *end == '\0' && parsed >= 1) {
      staged_minimum_batch = static_cast<int>(
          std::min(parsed, static_cast<long>(INT32_MAX)));
      automatic_policy = false;
    } else {
      set_status(EIGENG_ERROR_ARGUMENT);
      std::fprintf(stderr,
                   "EigenG Metal error: invalid EIGENG_METAL_MIN_BATCH '%s'\n",
                   minimum_batch_text);
      return;
    }
  }
  // Automatic routing (measured on an M5 Pro with bench-real-crossover,
  // Accelerate running one matrix per core): staged Metal from the batch
  // at which it beats Accelerate at every larger batch measured, Accelerate
  // otherwise. Metal Jacobi never wins against all-core Accelerate
  // (N=4/L=16384: 0.70x), nor does Metal of any kind below N=8. Staged
  // wins from L=16384 at N=8..9 (N=8: 1.18x; 1.02x at L=8192), L=4096 at
  // N=10..11 (1.09x; 1.03x..1.06x at L=2048), L=2048 at
  // N=12 (1.11x; 1.00x at L=1024), L=1024 at N=16 (1.11x), L=2048 at
  // N=19 (1.39x; 0.93x at L=1024), L=512 at N=20..31, L=256 at N=32..111
  // (N=64: 0.99x at L=128, 1.15x at L=256), L=512 at N=112..143
  // (N=128/L=512: 1.01x), L=32 at N=144..287 (N=256/L=32: 1.17x), L=128 at
  // N=288..319 and L=256 at N=320..351. From N=352 Accelerate wins again at
  // every batch measured (N=384/L=128: 0.80x; N=512/L=64: 0.63x). N=9, 13..15,
  // 17..18, 21..31 and 33..111 are interpolated between measured sizes.
  // With EIGENG_METAL_CUTOFF or EIGENG_METAL_MIN_BATCH set, staged Metal is
  // used at or above the given size and batch, and Jacobi (N < 128) or
  // Accelerate (N >= 128) otherwise.
  enum class real_route { staged, jacobi, accelerate };
  real_route route;
  if (automatic_policy) {
    const int staged_batch =
        n < 8     ? INT32_MAX
        : n < 10  ? 16384
        : n < 12  ? 4096
        : n < 16  ? 2048
        : n < 18  ? 1024
        : n < 20  ? 2048
        : n < 32  ? 512
        : n < 112 ? 256
        : n < 144 ? 512
        : n < 288 ? 32
        : n < 320 ? 128
        : n < 352 ? 256
                  : INT32_MAX;
    route = L >= staged_batch ? real_route::staged : real_route::accelerate;
  } else if (n >= staged_cutoff && L >= staged_minimum_batch) {
    route = real_route::staged;
  } else {
    route = n < 128 ? real_route::jacobi : real_route::accelerate;
  }

  if (route == real_route::staged) {
    const int status =
        eigen_GPU_batch_FP_staged(L, nm, n, m, a, w);
    if (status != 0) {
      std::fprintf(stderr, "EigenG Metal staged solve error: %d\n", status);
    }
    return;
  }

  if (route == real_route::accelerate) {
    // ssyev is faster below N=32, ssyevd (divide and conquer) from N=32.
    const bool divide_and_conquer = n >= 32;
    char jobz = 'V';
    char uplo = 'U';
    int order = n;
    int leading_dimension = nm;
    int info = 0;
    int workspace_query = -1;
    int integer_workspace_query = -1;
    float workspace_size = 0.0f;
    int integer_workspace_size = 0;
    // ssyev(d) writes all n eigenvalues; w holds only m per matrix.
    std::vector<float> eigenvalues(static_cast<size_t>(n));
    if (divide_and_conquer) {
      ssyevd_(&jobz, &uplo, &order, a, &leading_dimension, eigenvalues.data(),
              &workspace_size, &workspace_query, &integer_workspace_size,
              &integer_workspace_query, &info);
    } else {
      ssyev_(&jobz, &uplo, &order, a, &leading_dimension, eigenvalues.data(),
             &workspace_size, &workspace_query, &info);
    }
    if (info != 0) {
      set_status(EIGENG_ERROR_ARGUMENT);
      std::fprintf(stderr, "EigenG Accelerate error: workspace query %d\n",
                   info);
      return;
    }
    const int lapack_workspace_length =
        std::max(1, static_cast<int>(workspace_size));
    const int integer_workspace_length = std::max(1, integer_workspace_size);
    const accelerate_failure failure = accelerate_parallel(
        L, [&](const int first, const int last) -> accelerate_failure {
          std::vector<float> lapack_workspace(
              static_cast<size_t>(lapack_workspace_length));
          std::vector<int> integer_workspace(
              static_cast<size_t>(integer_workspace_length));
          std::vector<float> values(static_cast<size_t>(n));
          char job = jobz;
          char triangle = uplo;
          int size = n;
          int leading = nm;
          for (int batch = first; batch < last; ++batch) {
            int lapack_size = lapack_workspace_length;
            int integer_size = integer_workspace_length;
            float *matrix = a + static_cast<size_t>(batch) * nm * n;
            int solve_info = 0;
            if (divide_and_conquer) {
              ssyevd_(&job, &triangle, &size, matrix, &leading,
                      values.data(), lapack_workspace.data(), &lapack_size,
                      integer_workspace.data(), &integer_size, &solve_info);
            } else {
              ssyev_(&job, &triangle, &size, matrix, &leading,
                     values.data(), lapack_workspace.data(), &lapack_size,
                     &solve_info);
            }
            if (solve_info != 0) return {batch, solve_info};
            std::copy(values.begin(), values.begin() + m,
                      w + static_cast<size_t>(batch) * m);
          }
          return {-1, 0};
        });
    if (failure.matrix >= 0) {
      // info > 0: the LAPACK iteration failed to converge.
      set_status(failure.info > 0 ? EIGENG_ERROR_CONVERGENCE
                                  : EIGENG_ERROR_ARGUMENT, failure.matrix);
      std::fprintf(stderr, "EigenG Accelerate error: solve %d\n",
                   failure.info);
      return;
    }
    set_status(EIGENG_SUCCESS);
    return;
  }

  std::call_once(metal_init_flag, initialize_metal);
  if (report_metal_error()) {
    set_status(EIGENG_ERROR_INIT);
    return;
  }

  const size_t matrix_size = sizeof(float) * static_cast<size_t>(L) * nm * n;
  const size_t eigenvalue_size =
      sizeof(float) * static_cast<size_t>(L) * m;
  const size_t vector_size =
      sizeof(float) * static_cast<size_t>(L) *
      static_cast<size_t>(n) * (static_cast<size_t>(n) + 3);
  eigen_params params = {
      static_cast<uint32_t>(L),
      static_cast<uint32_t>(nm),
      static_cast<uint32_t>(n),
      static_cast<uint32_t>(m),
      jacobi_sweeps("EIGENG_METAL_REAL_SWEEPS"),
      jacobi_tolerance("EIGENG_METAL_REAL_TOL", 8.0f)
  };
  std::lock_guard<std::mutex> jacobi_lock(jacobi_mutex);
  const bool reuse = jacobi_buffers.L == L && jacobi_buffers.nm == nm &&
                     jacobi_buffers.n == n && jacobi_buffers.m == m &&
                     jacobi_buffers.matrix != nil;
  if (!reuse) {
    jacobi_buffers = {};
    jacobi_buffers.L = L;
    jacobi_buffers.nm = nm;
    jacobi_buffers.n = n;
    jacobi_buffers.m = m;
    jacobi_buffers.matrix =
        [device newBufferWithLength:matrix_size
                            options:MTLResourceStorageModeShared];
    jacobi_buffers.eigenvalues =
        [device newBufferWithLength:eigenvalue_size
                            options:MTLResourceStorageModeShared];
    jacobi_buffers.workspace =
        [device newBufferWithLength:vector_size
                            options:MTLResourceStorageModeShared];
    jacobi_buffers.parameters =
        [device newBufferWithBytes:&params length:sizeof(params)
                            options:MTLResourceStorageModeShared];
    jacobi_buffers.converged =
        [device newBufferWithLength:sizeof(int) * static_cast<size_t>(L)
                            options:MTLResourceStorageModeShared];
  }
  id<MTLBuffer> matrix_buffer = jacobi_buffers.matrix;
  id<MTLBuffer> eigenvalue_buffer = jacobi_buffers.eigenvalues;
  id<MTLBuffer> vector_buffer = jacobi_buffers.workspace;
  id<MTLBuffer> parameter_buffer = jacobi_buffers.parameters;
  id<MTLBuffer> converged_buffer = jacobi_buffers.converged;
  if (matrix_buffer == nil || eigenvalue_buffer == nil ||
      vector_buffer == nil || parameter_buffer == nil ||
      converged_buffer == nil) {
    jacobi_buffers = {};
    set_status(EIGENG_ERROR_ALLOCATION);
    std::fprintf(stderr, "EigenG Metal error: could not allocate GPU buffers\n");
    return;
  }
  std::memcpy([parameter_buffer contents], &params, sizeof(params));

  std::copy(a, a + matrix_size / sizeof(float),
            static_cast<float *>([matrix_buffer contents]));

  id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:matrix_buffer offset:0 atIndex:0];
  [encoder setBuffer:eigenvalue_buffer offset:0 atIndex:1];
  [encoder setBuffer:vector_buffer offset:0 atIndex:2];
  [encoder setBuffer:parameter_buffer offset:0 atIndex:3];
  [encoder setBuffer:converged_buffer offset:0 atIndex:4];
  [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(L), 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [encoder endEncoding];
  [command_buffer commit];
  [command_buffer waitUntilCompleted];

  if ([command_buffer status] == MTLCommandBufferStatusError) {
    set_status(EIGENG_ERROR_GPU);
    std::fprintf(stderr, "EigenG Metal error: %s\n",
                 [[[command_buffer error] localizedDescription] UTF8String]);
    return;
  }

  std::copy(static_cast<const float *>([matrix_buffer contents]),
            static_cast<const float *>([matrix_buffer contents]) +
                matrix_size / sizeof(float),
            a);
  std::copy(static_cast<const float *>([eigenvalue_buffer contents]),
            static_cast<const float *>([eigenvalue_buffer contents]) +
                eigenvalue_size / sizeof(float),
            w);
  set_status(EIGENG_SUCCESS);
  const int *converged = static_cast<const int *>([converged_buffer contents]);
  for (int batch = 0; batch < L; ++batch) {
    if (converged[batch] == 0) {
      set_status(EIGENG_ERROR_CONVERGENCE, batch);
      break;
    }
  }
}

extern "C" void
eigen_GPU_batch_CP(const int L, const int nm, const int n, const int m,
                   gpuFloatComplex *a, float *w, gpuFloatComplex *wk,
                   const gpuStream_t)
{
  if (wk == nullptr) {
    if (w != nullptr) {
      *reinterpret_cast<size_t *>(w) =
          sizeof(gpuFloatComplex) * static_cast<size_t>(L) * n * n;
    }
    set_status(EIGENG_SUCCESS);
    return;
  }
  if (L < 1 || nm < n || n < 1 || m < 1 || m > n ||
      a == nullptr || w == nullptr || n > 512) {
    set_status(EIGENG_ERROR_ARGUMENT);
    std::fprintf(stderr, "EigenG Metal error: invalid complex batch\n");
    return;
  }
  if (n == 1) {
    for (int batch = 0; batch < L; ++batch) {
      const size_t offset = static_cast<size_t>(batch) * nm;
      w[static_cast<size_t>(batch) * m] = a[offset].x;
      a[offset] = {1.0f, 0.0f};
    }
    set_status(EIGENG_SUCCESS);
    return;
  }

  const char *complex_policy = std::getenv("EIGENG_COMPLEX_STAGED");
  const bool force_staged =
      complex_policy != nullptr &&
      (std::strcmp(complex_policy, "1") == 0 ||
       std::strcmp(complex_policy, "true") == 0);
  const bool force_jacobi =
      complex_policy != nullptr &&
      (std::strcmp(complex_policy, "0") == 0 ||
       std::strcmp(complex_policy, "false") == 0);
  // Automatic routing (measured on an M5 Pro with bench-complex-crossover,
  // Accelerate running one matrix per core): staged Metal from the batch
  // at which it beats Accelerate at every larger batch, Accelerate
  // otherwise. Metal Jacobi never wins against all-core Accelerate. Staged
  // wins from L=16384 at N=4 (1.02x), L=8192 at N=6..7, L=2048 at N=8..11,
  // L=1024 at N=12..15, L=512 at N=16..23, L=256 at N=24..39, L=128 at
  // N=40..63, L=64 at N=64..127 and L=32 from N=128 (N=128/L=32: 1.06x;
  // N=256/L=32: 1.29x; N=512/L=32: 1.37x; N=512 already wins from L=16).
  // EIGENG_COMPLEX_STAGED forces staged (1) or Jacobi (0).
  const int staged_batch = n < 6    ? 16384
                           : n < 8   ? 8192
                           : n < 12  ? 2048
                           : n < 16  ? 1024
                           : n < 24  ? 512
                           : n < 40  ? 256
                           : n < 64  ? 128
                           : n < 128 ? 64
                                     : 32;
  const bool use_staged =
      force_staged || (complex_policy == nullptr && L >= staged_batch);
  const bool use_jacobi = force_jacobi;
  if (use_staged && !force_jacobi) {
    const int status =
        eigen_GPU_batch_CP_staged(L, nm, n, m, a, w);
    if (status != 0) {
      std::fprintf(stderr,
                   "EigenG Metal staged complex solve error: %d\n", status);
    }
    return;
  }
  if (!use_jacobi) {
    // Upper triangle only; LAPACK ignores the imaginary part of the
    // diagonal. cheevd (divide and conquer) is 1.07x faster than cheev at
    // N=32 and 1.2x-1.5x from N=48 (one matrix per core, all batches);
    // cheev is 5%-10% faster below N=32.
    const bool divide_and_conquer = n >= 32;
    char jobz = 'V';
    char uplo = 'U';
    int order = n;
    int leading_dimension = nm;
    int info = 0;
    int query = -1;
    __LAPACK_float_complex workspace_size;
    float real_workspace_size = 0.0f;
    int integer_workspace_size = 0;
    std::vector<float> eigenvalues(static_cast<size_t>(n));
    std::vector<float> cheev_real_workspace(static_cast<size_t>(3 * n - 2));
    if (divide_and_conquer) {
      cheevd_(&jobz, &uplo, &order, reinterpret_cast<__LAPACK_float_complex *>(a),
              &leading_dimension, eigenvalues.data(), &workspace_size, &query,
              &real_workspace_size, &query, &integer_workspace_size, &query,
              &info);
    } else {
      cheev_(&jobz, &uplo, &order, reinterpret_cast<__LAPACK_float_complex *>(a),
             &leading_dimension, eigenvalues.data(), &workspace_size, &query,
             cheev_real_workspace.data(), &info);
    }
    if (info != 0) {
      set_status(EIGENG_ERROR_ARGUMENT);
      std::fprintf(stderr, "EigenG Accelerate error: workspace query %d\n",
                   info);
      return;
    }
    const int lapack_workspace_length = std::max(
        1, static_cast<int>(
               reinterpret_cast<const float *>(&workspace_size)[0]));
    const int real_workspace_length =
        divide_and_conquer ? std::max(1, static_cast<int>(real_workspace_size))
                           : std::max(1, 3 * n - 2);
    const int integer_workspace_length = std::max(1, integer_workspace_size);
    const accelerate_failure failure = accelerate_parallel(
        L, [&](const int first, const int last) -> accelerate_failure {
          std::vector<__LAPACK_float_complex> lapack_workspace(
              static_cast<size_t>(lapack_workspace_length));
          std::vector<float> real_workspace(
              static_cast<size_t>(real_workspace_length));
          std::vector<int> integer_workspace(
              static_cast<size_t>(integer_workspace_length));
          std::vector<float> values(static_cast<size_t>(n));
          char job = jobz;
          char triangle = uplo;
          int size = n;
          int leading = nm;
          for (int batch = first; batch < last; ++batch) {
            int lapack_size = lapack_workspace_length;
            int real_size = real_workspace_length;
            int integer_size = integer_workspace_length;
            auto *matrix = reinterpret_cast<__LAPACK_float_complex *>(
                a + static_cast<size_t>(batch) * nm * n);
            int solve_info = 0;
            if (divide_and_conquer) {
              cheevd_(&job, &triangle, &size, matrix, &leading,
                      values.data(), lapack_workspace.data(), &lapack_size,
                      real_workspace.data(), &real_size,
                      integer_workspace.data(), &integer_size, &solve_info);
            } else {
              cheev_(&job, &triangle, &size, matrix, &leading,
                     values.data(), lapack_workspace.data(), &lapack_size,
                     real_workspace.data(), &solve_info);
            }
            if (solve_info != 0) return {batch, solve_info};
            std::copy(values.begin(), values.begin() + m,
                      w + static_cast<size_t>(batch) * m);
          }
          return {-1, 0};
        });
    if (failure.matrix >= 0) {
      set_status(failure.info > 0 ? EIGENG_ERROR_CONVERGENCE
                                  : EIGENG_ERROR_ARGUMENT, failure.matrix);
      std::fprintf(stderr, "EigenG Accelerate error: solve %d\n",
                   failure.info);
      return;
    }
    set_status(EIGENG_SUCCESS);
    return;
  }

  std::call_once(metal_init_flag, initialize_metal);
  if (report_metal_error()) {
    set_status(EIGENG_ERROR_INIT);
    return;
  }
  const size_t matrix_size =
      sizeof(gpuFloatComplex) * static_cast<size_t>(L) * nm * n;
  const size_t eigenvalue_size =
      sizeof(float) * static_cast<size_t>(L) * m;
  const size_t vector_size =
      sizeof(gpuFloatComplex) * static_cast<size_t>(L) * n * n;
  struct {
    uint32_t L;
    uint32_t nm;
    uint32_t n;
    uint32_t m;
    uint32_t max_sweeps;
    float tolerance;
  } params = {
      static_cast<uint32_t>(L), static_cast<uint32_t>(nm),
      static_cast<uint32_t>(n), static_cast<uint32_t>(m),
      jacobi_sweeps("EIGENG_METAL_COMPLEX_SWEEPS"),
      jacobi_tolerance("EIGENG_METAL_COMPLEX_TOL", 4.0f)};
  std::lock_guard<std::mutex> jacobi_lock(complex_jacobi_mutex);
  jacobi_buffer_bundle &buffers = complex_jacobi_buffers;
  if (buffers.L != L || buffers.nm != nm || buffers.n != n ||
      buffers.m != m || buffers.matrix == nil) {
    buffers = {};
    buffers.L = L;
    buffers.nm = nm;
    buffers.n = n;
    buffers.m = m;
    buffers.matrix = [device newBufferWithLength:matrix_size
                                         options:MTLResourceStorageModeShared];
    buffers.eigenvalues =
        [device newBufferWithLength:eigenvalue_size
                            options:MTLResourceStorageModeShared];
    buffers.workspace = [device newBufferWithLength:vector_size
                                            options:MTLResourceStorageModeShared];
    buffers.parameters = [device newBufferWithLength:sizeof(params)
                                             options:MTLResourceStorageModeShared];
    buffers.converged =
        [device newBufferWithLength:sizeof(int) * static_cast<size_t>(L)
                            options:MTLResourceStorageModeShared];
  }
  id<MTLBuffer> matrix = buffers.matrix;
  id<MTLBuffer> eigenvalues = buffers.eigenvalues;
  id<MTLBuffer> vectors = buffers.workspace;
  id<MTLBuffer> parameters = buffers.parameters;
  id<MTLBuffer> converged_buffer = buffers.converged;
  if (matrix == nil || eigenvalues == nil || vectors == nil ||
      parameters == nil || converged_buffer == nil) {
    buffers = {};  // force reallocation by the next call
    set_status(EIGENG_ERROR_ALLOCATION);
    std::fprintf(stderr, "EigenG Metal error: could not allocate GPU buffers\n");
    return;
  }
  // Sweeps and tolerance are read from the environment on every call.
  std::memcpy([parameters contents], &params, sizeof(params));
  std::memcpy([matrix contents], a, matrix_size);

  id<MTLCommandBuffer> command = [command_queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:complex_pipeline];
  [encoder setBuffer:matrix offset:0 atIndex:0];
  [encoder setBuffer:eigenvalues offset:0 atIndex:1];
  [encoder setBuffer:vectors offset:0 atIndex:2];
  [encoder setBuffer:parameters offset:0 atIndex:3];
  [encoder setBuffer:converged_buffer offset:0 atIndex:4];
  [encoder dispatchThreadgroups:MTLSizeMake(L, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if ([command status] == MTLCommandBufferStatusError) {
    set_status(EIGENG_ERROR_GPU);
    std::fprintf(stderr, "EigenG Metal complex error: %s\n",
                 [[[command error] localizedDescription] UTF8String]);
    return;
  }
  std::copy(static_cast<const gpuFloatComplex *>([matrix contents]),
            static_cast<const gpuFloatComplex *>([matrix contents]) +
                matrix_size / sizeof(gpuFloatComplex),
            a);
  std::copy(static_cast<const float *>([eigenvalues contents]),
            static_cast<const float *>([eigenvalues contents]) +
                eigenvalue_size / sizeof(float),
            w);
  set_status(EIGENG_SUCCESS);
  const int *converged = static_cast<const int *>([converged_buffer contents]);
  for (int batch = 0; batch < L; ++batch) {
    if (converged[batch] == 0) {
      set_status(EIGENG_ERROR_CONVERGENCE, batch);
      break;
    }
  }
}

extern "C" int
eigen_GPU_batch_CP_staged(const int L, const int nm, const int n, const int m,
                          gpuFloatComplex *a, float *w)
{
  if (L < 1 || nm < n || n < 1 || m < 1 || m > n || a == nullptr ||
      w == nullptr || n > 512) return set_status(EIGENG_ERROR_ARGUMENT);
  std::call_once(metal_init_flag, initialize_metal);
  if (report_metal_error()) return set_status(EIGENG_ERROR_INIT);

  struct { uint32_t nm; uint32_t n; } matrix_params = {
      static_cast<uint32_t>(nm), static_cast<uint32_t>(n)};
  const ql_staged_parameters ql_params = ql_parameters_for(n);
  const size_t matrix_count = static_cast<size_t>(L) * nm * n;
  const size_t vector_count = static_cast<size_t>(L) * n * n;
  const size_t diagonal_count = static_cast<size_t>(L) * n;

  // Pooled buffers; a temporary bundle when all pooled ones are in use.
  std::unique_ptr<complex_staged_bundle> transient;
  complex_staged_bundle *buffers = acquire_bundle(complex_staged_pool, L, nm, n);
  if (buffers == nullptr) {
    transient = std::make_unique<complex_staged_bundle>();
    buffers = transient.get();
  }
  struct releaser {
    complex_staged_bundle *buffers;
    bool pooled;
    ~releaser() { if (pooled) release_bundle(complex_staged_pool, buffers); }
  } release_on_exit{buffers, transient == nullptr};

  auto shared = [](size_t bytes) {
    return [device newBufferWithLength:bytes
                               options:MTLResourceStorageModeShared];
  };
  if (buffers->matrix == nil) {
    buffers->matrix = shared(sizeof(gpuFloatComplex) * matrix_count);
    buffers->diagonal = shared(sizeof(float) * diagonal_count);
    buffers->off_diagonal = shared(sizeof(float) * diagonal_count);
    buffers->reflectors = shared(sizeof(gpuFloatComplex) * vector_count);
    buffers->betas = shared(sizeof(float) * diagonal_count);
    buffers->alphas = shared(sizeof(gpuFloatComplex) * diagonal_count);
    buffers->real_vectors = shared(sizeof(float) * vector_count);
    buffers->vectors = shared(sizeof(gpuFloatComplex) * vector_count);
    buffers->ql_errors = shared(sizeof(int) * static_cast<size_t>(L));
    buffers->ql_statistics =
        shared(sizeof(uint64_t) * static_cast<size_t>(L) * 2);
    buffers->matrix_parameters =
        [device newBufferWithBytes:&matrix_params length:sizeof(matrix_params)
                           options:MTLResourceStorageModeShared];
    buffers->ql_parameters =
        [device newBufferWithBytes:&ql_params length:sizeof(ql_params)
                           options:MTLResourceStorageModeShared];
  }
  if (buffers->matrix == nil || buffers->diagonal == nil ||
      buffers->off_diagonal == nil || buffers->reflectors == nil ||
      buffers->betas == nil || buffers->alphas == nil ||
      buffers->real_vectors == nil || buffers->vectors == nil ||
      buffers->ql_errors == nil || buffers->ql_statistics == nil ||
      buffers->matrix_parameters == nil || buffers->ql_parameters == nil) {
    buffers->matrix = nil;  // force reallocation by the next user
    return set_status(EIGENG_ERROR_ALLOCATION);
  }
  std::memcpy([buffers->matrix contents], a,
              sizeof(gpuFloatComplex) * matrix_count);

  auto encode_householder = [&](id<MTLCommandBuffer> command) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:complex_householder_pipeline];
    [encoder setBuffer:buffers->matrix offset:0 atIndex:0];
    [encoder setBuffer:buffers->diagonal offset:0 atIndex:1];
    [encoder setBuffer:buffers->off_diagonal offset:0 atIndex:2];
    [encoder setBuffer:buffers->reflectors offset:0 atIndex:3];
    [encoder setBuffer:buffers->betas offset:0 atIndex:4];
    [encoder setBuffer:buffers->alphas offset:0 atIndex:5];
    [encoder setBuffer:buffers->matrix_parameters offset:0 atIndex:6];
    [encoder setThreadgroupMemoryLength:complex_householder_shared_bytes(n)
                                atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(L, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(
                                      complex_householder_thread_count(n, L), 1, 1)];
    [encoder endEncoding];
  };
  auto encode_ql = [&](id<MTLCommandBuffer> command) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:ql_parallel_pipeline];
    [encoder setBuffer:buffers->diagonal offset:0 atIndex:0];
    [encoder setBuffer:buffers->off_diagonal offset:0 atIndex:1];
    [encoder setBuffer:buffers->real_vectors offset:0 atIndex:2];
    [encoder setBuffer:buffers->ql_errors offset:0 atIndex:3];
    [encoder setBuffer:buffers->ql_statistics offset:0 atIndex:4];
    [encoder setBytes:&ql_params length:sizeof(ql_params) atIndex:5];
    [encoder setThreadgroupMemoryLength:ql_shared_bytes(ql_params) atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(L, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(ql_thread_count(n), 1, 1)];
    [encoder endEncoding];
  };
  auto encode_backtransform = [&](id<MTLCommandBuffer> command) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:complex_backtransform_pipeline];
    [encoder setBuffer:buffers->reflectors offset:0 atIndex:0];
    [encoder setBuffer:buffers->betas offset:0 atIndex:1];
    [encoder setBuffer:buffers->real_vectors offset:0 atIndex:2];
    [encoder setBuffer:buffers->alphas offset:0 atIndex:3];
    [encoder setBuffer:buffers->vectors offset:0 atIndex:4];
    [encoder setBuffer:buffers->matrix_parameters offset:0 atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake(
                                      complex_backtransform_group_count(n), L, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];
  };

  if (std::getenv("EIGENG_METAL_PROFILE") != nullptr) {
    // One command buffer per stage, timed separately.
    const std::pair<const char *, std::function<void(id<MTLCommandBuffer>)>>
        stages[] = {{"householder", encode_householder},
                    {"ql", encode_ql},
                    {"backtransform", encode_backtransform}};
    for (const auto &[name, encode] : stages) {
      id<MTLCommandBuffer> command = [command_queue commandBuffer];
      encode(command);
      const auto start = std::chrono::steady_clock::now();
      [command commit];
      [command waitUntilCompleted];
      if ([command status] == MTLCommandBufferStatusError)
        return set_status(EIGENG_ERROR_GPU);
      std::fprintf(stderr,
          "EIGENG_PROFILE complex N=%d L=%d stage=%s gpu=%.6fs wall=%.6fs\n",
          n, L, name, command.GPUEndTime - command.GPUStartTime,
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count());
    }
  } else {
    id<MTLCommandBuffer> command = [command_queue commandBuffer];
    encode_householder(command);
    encode_ql(command);
    encode_backtransform(command);
    [command commit];
    [command waitUntilCompleted];
    if ([command status] == MTLCommandBufferStatusError)
      return set_status(EIGENG_ERROR_GPU);
  }

  const int *ql_errors = static_cast<const int *>([buffers->ql_errors contents]);
  for (int batch = 0; batch < L; ++batch)
    if (ql_errors[batch] != 0)
      return set_status(EIGENG_ERROR_CONVERGENCE, batch);
  const float *d = static_cast<const float *>([buffers->diagonal contents]);
  const gpuFloatComplex *z =
      static_cast<const gpuFloatComplex *>([buffers->vectors contents]);
  for (int batch = 0; batch < L; ++batch) {
    for (int col = 0; col < m; ++col) {
      w[static_cast<size_t>(batch) * m + col] =
          d[static_cast<size_t>(batch) * n + col];
      std::memcpy(a + static_cast<size_t>(batch) * nm * n +
                      static_cast<size_t>(col) * nm,
                  z + static_cast<size_t>(batch) * n * n +
                      static_cast<size_t>(col) * n,
                  sizeof(gpuFloatComplex) * n);
    }
  }
  return set_status(EIGENG_SUCCESS);
}
