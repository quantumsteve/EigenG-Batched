#include <metal_stdlib>

using namespace metal;

struct staged_matrix_params {
  uint nm;
  uint n;
};

struct staged_ql_params {
  uint n;
  uint max_iterations;
  uint sweeps_per_pass;  // eigen_ql_staged: 1 .. QL_MAX_SWEEPS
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

// Implicit QL on the tridiagonal (d, e), accumulating eigenvectors in z.
//
// The scalar QL recurrence is serial, so simdgroup 0 (the producer) runs
// it: its lanes search for the next negligible e together, then run the
// sweep redundantly in lockstep, updating d and e in place and recording
// its Givens rotations. The producer records up to params.sweeps_per_pass sweeps per
// pass. The other simdgroups (the consumers) meanwhile apply the previous
// pass to their rows of z: passes are double-buffered, so the two overlap
// with one threadgroup barrier per pass. Each consumer thread owns fixed
// rows of z for the whole loop.
//
// A consumer applies all sweeps of a pass in one sweep over its row,
// holding a window of QL_MAX_SWEEPS + 1 columns in registers: at window
// position j, sweep k applies its rotation j + k. Sweep k's rotation i
// needs sweep k-1 to have finished with columns i and i+1, which it has
// after its rotation i-1, applied just before at the same j. So z is read
// and written once per pass rather than once per sweep.
//
// Requires at least two simdgroups per threadgroup, sweeps_per_pass in
// 1 .. QL_MAX_SWEEPS, n <= QL_MAX_N, and threadgroup buffer 0 of
// 4 sweeps_per_pass (n + 2 QL_PAD) floats.
constant uint QL_MAX_SWEEPS = 4;
constant uint QL_MAX_N = 512;
constant uint QL_PAD = QL_MAX_SWEEPS;  // see ql_apply_pass
constant uint QL_UNROLL = 8;

// Applies one pass of K sweeps to rows row_start, row_start + row_step, ...
// of z (see eigen_ql_staged). Sweep k's rotation i is at cosines[k * stride
// + i], sines likewise; indices -(K-1) .. n+K-2 are valid and outside the
// sweep's rotations hold the identity, so every rotation is applied
// unconditionally. Window positions run from top down to bottom.
template <int K>
static void ql_apply_pass(device float *z, const uint n, const uint row_start,
                          const uint row_step,
                          threadgroup const float *cosines,
                          threadgroup const float *sines, const uint stride,
                          const int top, const int bottom)
{
  for (uint row = row_start; row < n; row += row_step) {
    device float *z_row = z + row;
    // x[t] holds column j + t at window position j.
    float x[K + 1];
#pragma unroll
    for (int t = 1; t <= K; ++t) {
      const int column = top + t;
      x[t] = column < int(n) ? z_row[size_t(column) * n] : 0.0f;
    }
    for (int j = top; j >= bottom;) {
      const int steps = min(int(QL_UNROLL), j - bottom + 1);
      // The loads do not depend on the rotations: issue them together.
      float ahead[QL_UNROLL];
#pragma unroll
      for (int u = 0; u < int(QL_UNROLL); ++u) {
        const int column = j - u;
        ahead[u] = (u < steps && column >= 0)
            ? z_row[size_t(column) * n] : 0.0f;
      }
#pragma unroll
      for (int u = 0; u < int(QL_UNROLL); ++u) {
        if (u >= steps) break;
        const int position = j - u;
        x[0] = ahead[u];
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int i = position + k;
          const float c = cosines[int(k * stride) + i];
          const float s = sines[int(k * stride) + i];
          const float lower = x[k];
          const float upper = x[k + 1];
          x[k] = c * lower - s * upper;
          x[k + 1] = s * lower + c * upper;
        }
        // Column position + K is final: no later rotation touches it.
        const int done = position + K;
        if (done < int(n)) z_row[size_t(done) * n] = x[K];
#pragma unroll
        for (int t = K; t > 0; --t) x[t] = x[t - 1];
      }
      j -= steps;
    }
    // x[1 .. K] hold columns bottom .. bottom + K - 1.
#pragma unroll
    for (int t = 1; t <= K; ++t) {
      const int column = bottom + t - 1;
      if (column >= 0 && column < int(n)) z_row[size_t(column) * n] = x[t];
    }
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
    uint simd_width [[threads_per_simdgroup]],
    threadgroup float *shared [[threadgroup(0)]],
    uint batch [[threadgroup_position_in_grid]])
{
  constexpr int K = int(QL_MAX_SWEEPS);
  const uint n = params.n;
  const uint per_pass = clamp(params.sweeps_per_pass, 1u, QL_MAX_SWEEPS);
  // d and e get their own arrays: kept apart from the rotations, the
  // producer's loads need not wait for its rotation stores.
  threadgroup float local_d[QL_MAX_N];
  threadgroup float local_e[QL_MAX_N];
  // shared: cosines then sines, each [2][per_pass][stride]; sweep k of
  // buffer b at offset (b * per_pass + k) * stride, with rotation i at
  // QL_PAD + i so that indices down to -QL_PAD stay inside.
  const uint stride = n + 2 * QL_PAD;
  threadgroup float *rotation_cosine = shared;
  threadgroup float *rotation_sine = rotation_cosine + 2 * per_pass * stride;
  // Sweep descriptors per buffer: sweep k's rotations m-1 .. stop act on
  // columns stop .. m of z; stop >= m means no rotations.
  threadgroup int sweep_stop[2][QL_MAX_SWEEPS];
  threadgroup int sweep_m[2][QL_MAX_SWEEPS];
  threadgroup int sweep_count[2];
  // 0 running, 1 converged, l+2 failed at l. Double-buffered like the
  // rotations, so that the producer's next write cannot race the reads
  // that follow this iteration's barrier.
  threadgroup int finished_flag[2];
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  z += size_t(batch) * n * n;
  error += batch;
  statistics += batch;

  const bool producer_group = (lane < simd_width);  // simdgroup 0
  const bool producer = (lane == 0);
  const bool consumer = !producer_group;
  const uint consumer_lane = lane - simd_width;
  const uint consumer_count = thread_count - simd_width;

  for (uint index = lane; index < n; index += thread_count) {
    local_d[index] = d[index];
    local_e[index] = e[index];
  }
  if (consumer) {
    for (uint row = consumer_lane; row < n; row += consumer_count)
      for (uint col = 0; col < n; ++col)
        z[row + size_t(col) * n] = (row == col) ? 1.0f : 0.0f;
  }
  if (producer) {
    finished_flag[0] = 0;
    finished_flag[1] = 0;
    sweep_count[1] = 0;  // nothing to apply before the first pass
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Producer state, uniform across simdgroup 0.
  uint l = 0;
  uint iteration = 0;
  int finished = 0;
  ulong iteration_count = 0;
  ulong rotation_count = 0;

  int status = 0;
  for (uint pass = 0;; ++pass) {
    const uint produce = pass & 1;
    if (producer_group) {
      // Record up to per_pass sweeps; sweep k of the pass goes to slot k.
      uint k = 0;
      while (k < per_pass && finished == 0) {
        if (l >= n) {
          finished = 1;
          break;
        }
        // First m >= l with a negligible e[m] (m = n-1 if none), 32 at a
        // time across simdgroup 0.
        uint m = n - 1;
        for (uint base = l; base + 1 < n; base += simd_width) {
          const uint index = base + lane;
          bool split = true;
          if (index + 1 < n) {
            const float threshold = FLT_EPSILON *
                (abs(local_d[index]) + abs(local_d[index + 1]));
            split = abs(local_e[index]) <= threshold;
          }
          const uint found = simd_min(split ? index : 0xffffffffu);
          if (found != 0xffffffffu) {
            m = min(found, n - 1);
            break;
          }
        }
        if (m == l) {
          ++l;
          iteration = 0;
          continue;
        }
        if (iteration == params.max_iterations) {
          finished = int(l) + 2;
          break;
        }
        ++iteration;
        ++iteration_count;

        // One implicit QL sweep, rotations m-1 .. l. Every lane of
        // simdgroup 0 runs it on the same values and stores the same
        // values, so control flow stays uniform (a lane-0-only sweep inside
        // this loop ran about 20% slower). The next step's d[i-1] and
        // e[i-1] are loaded ahead of this step's stores; they are not
        // written before step i-1 reads them.
        threadgroup float *cosines =
            rotation_cosine + (produce * per_pass + k) * stride;
        threadgroup float *sines =
            rotation_sine + (produce * per_pass + k) * stride;
        // Identity everywhere first; the sweep overwrites its rotations.
        for (uint index = lane; index < stride; index += simd_width) {
          cosines[index] = 1.0f;
          sines[index] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cosines += QL_PAD;
        sines += QL_PAD;
        const float ratio =
            (local_d[l + 1] - local_d[l]) / (2.0f * local_e[l]);
        float g = local_d[m] - local_d[l] + local_e[l] /
            (ratio + copysign(sqrt(1.0f + ratio * ratio), ratio));
        float sine = 1.0f;
        float cosine = 1.0f;
        float shift = 0.0f;
        int stop = int(l);
        bool completed = false;
        float d_upper = local_d[m];        // d[i+1]
        float d_current = local_d[m - 1];  // d[i]
        float e_current = local_e[m - 1];  // e[i]
        for (int i = int(m) - 1; i >= int(l); --i) {
          const int next = max(i - 1, 0);
          const float d_next = local_d[next];
          const float e_next = local_e[next];
          ++rotation_count;
          const float f = sine * e_current;
          const float b = cosine * e_current;
          const float radius_squared = f * f + g * g;
          if (radius_squared == 0.0f) {
            local_e[i + 1] = 0.0f;
            local_d[i + 1] = d_upper - shift;
            stop = i + 1;
            completed = true;
            break;
          }
          const float inverse_radius = rsqrt(radius_squared);
          local_e[i + 1] = radius_squared * inverse_radius;
          sine = f * inverse_radius;
          cosine = g * inverse_radius;
          const float old_diagonal = d_upper - shift;
          const float rotation =
              (d_current - old_diagonal) * sine + 2.0f * cosine * b;
          shift = sine * rotation;
          local_d[i + 1] = old_diagonal + shift;
          g = cosine * rotation - b;
          cosines[i] = cosine;
          sines[i] = sine;
          d_upper = d_current;
          d_current = d_next;
          e_current = e_next;
        }
        if (!completed) {
          local_d[l] = d_upper - shift;
          local_e[l] = g;
        }
        local_e[m] = 0.0f;
        sweep_stop[produce][k] = stop;
        sweep_m[produce][k] = int(m);
        ++k;
        // The updates of d and e are read by other lanes in the search.
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (producer) {
        sweep_count[produce] = int(k);
        // Stop only after a pass with no sweeps, so the consumers apply
        // every recorded one first.
        finished_flag[produce] = k != 0 ? 0 : finished;
      }
    } else if (consumer) {
      const uint apply = produce ^ 1;
      const int count = sweep_count[apply];
      int top = -K;  // window positions top .. bottom
      int bottom = int(n);
      for (int k = 0; k < count; ++k) {
        const int stop = sweep_stop[apply][k];
        const int m = sweep_m[apply][k];
        if (stop < m) {
          top = max(top, m - 1 - k);
          bottom = min(bottom, stop - k);
        }
      }
      threadgroup const float *cosines =
          rotation_cosine + apply * per_pass * stride + QL_PAD;
      threadgroup const float *sines =
          rotation_sine + apply * per_pass * stride + QL_PAD;
      if (top >= bottom) {
        switch (count) {
          case 1:
            ql_apply_pass<1>(z, n, consumer_lane, consumer_count, cosines,
                             sines, stride, top, bottom);
            break;
          case 2:
            ql_apply_pass<2>(z, n, consumer_lane, consumer_count, cosines,
                             sines, stride, top, bottom);
            break;
          case 3:
            ql_apply_pass<3>(z, n, consumer_lane, consumer_count, cosines,
                             sines, stride, top, bottom);
            break;
          default:
            ql_apply_pass<4>(z, n, consumer_lane, consumer_count, cosines,
                             sines, stride, top, bottom);
            break;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    status = finished_flag[produce];
    if (status != 0) break;
  }

  if (producer) {
    *error = status == 1 ? 0 : status - 1;
    *statistics = ulong2(iteration_count, rotation_count);
  }
  if (status != 1) return;  // uniform: every thread read the same value

  // The rotation buffers are free once the loop ends.
  threadgroup uint *swap_with =
      reinterpret_cast<threadgroup uint *>(rotation_cosine);
  if (producer) {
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
  // Rows of z change owner here, so order the consumers' device writes.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint row = lane; row < n; row += thread_count) {
    for (uint i = 0; i + 1 < n; ++i) {
      const uint other = swap_with[i];
      if (other == i) continue;
      const float column = z[row + size_t(i) * n];
      z[row + size_t(i) * n] = z[row + size_t(other) * n];
      z[row + size_t(other) * n] = column;
    }
  }
  for (uint index = lane; index < n; index += thread_count) {
    d[index] = local_d[index];
    e[index] = local_e[index];
  }
}

// Back transformation z <- Q z with Q = H_0 H_1 ... H_{n-3}, applied
// H_{n-3} first. Reflector k is v = reflectors(k+1:n-1, k) (written by
// eigen_householder_staged), H_k = I - beta_k v v^T, beta_k = 2 / |v|^2;
// a zero v is the identity.
//
// Each threadgroup first computes all beta_k into threadgroup memory. Then
// each simdgroup owns one column of z and keeps it in registers for the
// whole reflector sequence: lane l holds rows l, l+32, ... (N <= 512,
// simdgroup width 32). The grid is (ceil(n / simdgroups per threadgroup), L).
constant uint BACKTRANSFORM_SIMD_WIDTH = 32;
constant uint BACKTRANSFORM_MAX_N = 512;
constant uint BACKTRANSFORM_ROWS_PER_LANE =
    BACKTRANSFORM_MAX_N / BACKTRANSFORM_SIMD_WIDTH;

kernel void eigen_backtransform_staged(
    device const float *reflectors [[buffer(0)]],
    device float *z [[buffer(1)]],
    constant staged_matrix_params &params [[buffer(2)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]])
{
  constexpr uint W = BACKTRANSFORM_SIMD_WIDTH;
  const uint nm = params.nm;
  const uint n = params.n;
  const uint batch = group.y;
  reflectors += size_t(batch) * nm * n;
  z += size_t(batch) * n * n;
  threadgroup float beta[BACKTRANSFORM_MAX_N];

  for (uint k = simd_group; k + 2 < n; k += simd_groups) {
    float norm_squared = 0.0f;
    for (uint r = k + 1 + simd_lane; r < n; r += W) {
      const float value = reflectors[r + size_t(k) * nm];
      norm_squared += value * value;
    }
    norm_squared = simd_sum(norm_squared);
    if (simd_lane == 0)
      beta[k] = norm_squared == 0.0f ? 0.0f : 2.0f / norm_squared;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = group.x * simd_groups + simd_group;
  if (col >= n) return;  // after the only barrier
  const uint slots = (n + W - 1) / W;
  float y[BACKTRANSFORM_ROWS_PER_LANE];
#pragma unroll
  for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
    const uint r = simd_lane + W * t;
    y[t] = (t < slots && r < n) ? z[r + size_t(col) * n] : 0.0f;
  }
  for (int k = int(n) - 3; k >= 0; --k) {
    const float b = beta[k];
    if (b == 0.0f) continue;  // uniform across the simdgroup
    device const float *v = reflectors + size_t(k) * nm;  // rows k+1 .. n-1
    float projection = 0.0f;
#pragma unroll
    for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
      const uint r = simd_lane + W * t;
      if (t < slots && r > uint(k) && r < n) projection += v[r] * y[t];
    }
    projection = b * simd_sum(projection);
#pragma unroll
    for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
      const uint r = simd_lane + W * t;
      if (t < slots && r > uint(k) && r < n) y[t] -= v[r] * projection;
    }
  }
#pragma unroll
  for (uint t = 0; t < BACKTRANSFORM_ROWS_PER_LANE; ++t) {
    const uint r = simd_lane + W * t;
    if (t < slots && r < n) z[r + size_t(col) * n] = y[t];
  }
}
