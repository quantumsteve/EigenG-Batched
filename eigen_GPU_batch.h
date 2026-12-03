#ifndef __HEADER_EIGEN_GPU_BATCH_H__
#define __HEADER_EIGEN_GPU_BATCH_H__

#include <stdio.h>

#if defined(__NVCC__)
#include <cuda.h>
#include <cuda_runtime.h>
#endif
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#if defined(__METAL__)
#include <stddef.h>
#endif

#if defined(__NVCC__)
#include <cuComplex.h>
typedef cuComplex       gpuFloatComplex;
typedef cuDoubleComplex gpuDoubleComplex;
#endif
#if defined(__HIPCC__)
#include <hip/hip_complex.h>
typedef hipFloatComplex  gpuFloatComplex;
typedef hipDoubleComplex gpuDoubleComplex;
#endif
#if defined(__METAL__)
typedef struct {
  float x;
  float y;
} gpuFloatComplex;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#include "gpu_arch.h"

//
// if wk == NULL && n > 1 then ((size_t)w)[0] returns the length of
// work buffer required in the batch operation with an accordance to
// the matrix size and GPU architecture.
//

#if !defined(__METAL__)
void
eigen_GPU_batch_DP(const int L, const int nm, const int n, const int m, double * a, double * w, double *wk, const gpuStream_t stream);
#endif

void
eigen_GPU_batch_FP(const int L, const int nm, const int n, const int m, float * a, float * w, float *wk, const gpuStream_t stream);

void
eigen_GPU_batch_CP(const int L, const int nm, const int n, const int m, gpuFloatComplex * a, float * w, gpuFloatComplex *wk, const gpuStream_t stream);

#if defined(__METAL__)
int
eigen_GPU_batch_FP_staged(const int L, const int nm, const int n,
                          const int m, float * a, float * w);

int
eigen_GPU_batch_CP_staged(const int L, const int nm, const int n,
                          const int m, gpuFloatComplex * a, float * w);

typedef void * gpuJob_t;

gpuJob_t
eigen_GPU_batch_FP_staged_async(const int L, const int nm, const int n,
                                const int m, float * a, float * w);

int
eigen_GPU_batch_wait(gpuJob_t job);
#endif

#if defined(EIGENG_METAL_PROBES)
int
eigen_GPU_batch_complex_reflector_probe(
    const int nm, const int n, gpuFloatComplex *a, float *d, float *e,
    gpuFloatComplex *reflectors, float *betas);

int
eigen_GPU_batch_CP_staged(const int L, const int nm, const int n,
                          const int m, gpuFloatComplex *a, float *w);

int
eigen_GPU_batch_householder_probe(const int nm, const int n, float * a,
                                  float * d, float * e);

int
eigen_GPU_batch_householder_parallel_probe(const int nm, const int n,
                                           float * a, float * d, float * e);

int
eigen_GPU_batch_ql_probe(const int n, float * d, float * e, float * z);

int
eigen_GPU_batch_ql_parallel_probe(const int n, float * d, float * e,
                                  float * z);

int
eigen_GPU_batch_backtransform_probe(const int nm, const int n,
                                    const float * reflectors, float * z);

int
eigen_GPU_batch_backtransform_parallel_probe(const int nm, const int n,
                                             const float * reflectors,
                                             float * z);
#endif

#if !defined(__METAL__)
//
// Complex Hermitian (upper triangle of a is referenced).  w holds real
// eigenvalues.
// wk == NULL query works as above, with ((size_t)w)[0] as the result.
//
void
eigen_GPU_batch_ZP(const int L, const int nm, const int n, const int m, gpuDoubleComplex * a, double * w, gpuDoubleComplex *wk, const gpuStream_t stream);

#endif

#ifdef __cplusplus
}
#endif

#endif

