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

// Sum over the threadgroup; every thread gets the total. scratch needs one
// float per simdgroup.
static float householder_group_sum(float value, threadgroup float *scratch,
                                   uint simd_lane, uint simd_group,
                                   uint simd_groups)
{
  value = simd_sum(value);
  if (simd_lane == 0) scratch[simd_group] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = simd_lane < simd_groups ? scratch[simd_lane] : 0.0f;
  total = simd_sum(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is reused
  return total;
}

// Maximum over the threadgroup; every thread gets it.
static float householder_group_max(float value, threadgroup float *scratch,
                                   uint simd_lane, uint simd_group,
                                   uint simd_groups)
{
  value = simd_max(value);
  if (simd_lane == 0) scratch[simd_group] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = simd_lane < simd_groups ? scratch[simd_lane] : 0.0f;
  total = simd_max(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is reused
  return total;
}

constant uint HOUSEHOLDER_MAX_N = 512;
constant uint HOUSEHOLDER_ROW_SLOTS = HOUSEHOLDER_MAX_N / 32;
constant uint HOUSEHOLDER_PARTIALS = 8;

// Householder tridiagonalization of the upper triangle of A (one
// threadgroup per matrix): reflector k is H_k = I - beta_k v v^T acting on
// indices k+1 .. n-1, with v stored in a(k+1:n-1, k); d and e receive the
// tridiagonal matrix. v is normalized to v_0 = 1 (so |v_i| <= 1), which
// keeps |v|^2, here and in the back transformation, clear of underflow
// and overflow whatever the scale of A.
//
// Step k forms v from x = A(k, k+1:n-1), then p = beta A v and
// w = p - (beta/2)(v.p) v over the trailing block B = A(k+1:, k+1:), and
// the update is B -= v w^T + w v^T. The update is applied lazily: one pass
// over B both applies step k-1's update and accumulates step k's A v, so
// the trailing triangle is read and written once per step. Simdgroups take
// columns of B in turn, lanes take rows (coalesced). For column j, the
// lanes' dot product gives sum_{i<=j} B(i,j) v_i of (A v)_j, and each lane
// accumulates B(i,j) v_j into (A v)_i, i < j, in registers; per-simdgroup
// partial sums are combined in threadgroup memory, eight rows at a time.
// The pass also keeps row
// k+1 of B, from which the next x follows without reading it back.
//
// Requires n <= HOUSEHOLDER_MAX_N, a simdgroup width of 32 and threadgroup
// buffer 0 of (6 + min(simdgroups, 8)) n floats.
kernel void eigen_householder_staged(
    device float *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    constant staged_matrix_params &params [[buffer(3)]],
    threadgroup float *shared [[threadgroup(0)]],
    uint lane [[thread_position_in_threadgroup]],
    uint thread_count [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint n = params.n;
  const uint nm = params.nm;
  a += size_t(batch) * nm * n;
  d += size_t(batch) * n;
  e += size_t(batch) * n;
  threadgroup float scratch[32];
  threadgroup float first[1];

  if (n <= 2) {
    if (lane == 0) {
      for (uint i = 0; i < n; ++i) d[i] = a[i + size_t(i) * nm];
      if (n == 2) e[0] = a[size_t(nm)];
      e[n - 1] = 0.0f;
    }
    return;
  }

  // v and w of the current and previous steps alternate between two
  // buffers; v holds x until the reflector is formed.
  threadgroup float *v_buffer = shared;           // [2][n]
  threadgroup float *w_buffer = shared + 2 * n;   // [2][n]
  threadgroup float *row = shared + 4 * n;        // row k+1 of B
  threadgroup float *column_dot = shared + 5 * n;
  threadgroup float *partial = shared + 6 * n;    // [8][n]

  for (uint i = lane; i + 1 < n; i += thread_count)
    v_buffer[i] = a[size_t(1 + i) * nm];  // x = A(0, 1:n-1)
  if (lane == 0) d[0] = a[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 0; k + 2 < n; ++k) {
    const uint current = k & 1;
    threadgroup float *v = v_buffer + current * n;
    threadgroup float *w = w_buffer + current * n;
    threadgroup float *v_previous = v_buffer + (current ^ 1) * n;
    threadgroup float *w_previous = w_buffer + (current ^ 1) * n;
    const uint length = n - k - 1;

    // Reflector from x, in units u = scale x (scale an exact power of two,
    // 1 unless |x|^2 is outside [2^-100, 2^100]): alpha = -sign(u0) |u|,
    // v = (u - alpha e_1) / (u0 - alpha), so v_0 = 1 and
    // |v|^2 = 1 + (|u|^2 - u0^2) / (u0 - alpha)^2.
    if (lane == 0) first[0] = v[0];
    float local = 0.0f;
    for (uint i = lane; i < length; i += thread_count) local += v[i] * v[i];
    float norm_squared = householder_group_sum(
        local, scratch, simd_lane, simd_group, simd_groups);
    float scale = 1.0f;
    if (!(norm_squared >= 0x1p-100f && norm_squared <= 0x1p100f)) {
      // Rare (uniform) path: zero, tiny, huge or non-finite x.
      local = 0.0f;
      for (uint i = lane; i < length; i += thread_count)
        local = max(local, abs(v[i]));
      const float maximum = householder_group_max(
          local, scratch, simd_lane, simd_group, simd_groups);
      if (maximum > 0.0f && isfinite(maximum)) {
        int exponent;
        frexp(maximum, exponent);
        exponent = clamp(exponent, -125, 125);  // keep scale normal
        scale = ldexp(1.0f, -exponent);
        local = 0.0f;
        for (uint i = lane; i < length; i += thread_count) {
          const float u = v[i] * scale;
          local += u * u;
        }
        norm_squared = householder_group_sum(
            local, scratch, simd_lane, simd_group, simd_groups);
      } else if (maximum == 0.0f) {
        norm_squared = 0.0f;
      }
    }
    const float u0 = first[0] * scale;
    const bool zero_reflector = norm_squared == 0.0f;
    const float alpha = -copysign(sqrt(norm_squared), u0);
    const float v0 = u0 - alpha;  // |v0| >= |u_i|
    const float tail = max(norm_squared - u0 * u0, 0.0f);
    const float beta = zero_reflector
        ? 0.0f : 2.0f / (1.0f + tail / (v0 * v0));
    const float factor = zero_reflector ? 0.0f : scale / v0;
    if (lane == 0) e[k] = alpha / scale;
    for (uint i = lane; i < length; i += thread_count) {
      // Written as an override: a single select here crashed the Metal
      // GPU compiler service (macOS 26, M5 Pro).
      float value = v[i] * factor;
      if (i == 0) value = zero_reflector ? 0.0f : 1.0f;
      v[i] = value;
      a[k + 1 + i + size_t(k) * nm] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused pass over B: apply step k-1's update (B was indexed from k
    // then, hence the + 1), accumulate A v.
    float accumulated[HOUSEHOLDER_ROW_SLOTS];
#pragma unroll
    for (uint t = 0; t < HOUSEHOLDER_ROW_SLOTS; ++t) accumulated[t] = 0.0f;
    const bool update = k > 0;
    for (uint j = simd_group; j < length; j += simd_groups) {
      device float *column = a + (k + 1) + size_t(k + 1 + j) * nm;
      const float vj = v[j];
      const float vj_previous = update ? v_previous[j + 1] : 0.0f;
      const float wj_previous = update ? w_previous[j + 1] : 0.0f;
      float dot = 0.0f;
#pragma unroll
      for (uint t = 0; t < HOUSEHOLDER_ROW_SLOTS; ++t) {
        const uint i = simd_lane + 32 * t;
        if (32 * t > j) break;  // uniform across the simdgroup
        if (i <= j) {
          float value = column[i];
          if (update) {
            value -= v_previous[i + 1] * wj_previous +
                     w_previous[i + 1] * vj_previous;
            column[i] = value;
          }
          dot += value * v[i];
          if (i < j) accumulated[t] += value * vj;
          if (i == 0) row[j] = value;
        }
      }
      dot = simd_sum(dot);
      if (simd_lane == 0) column_dot[j] = dot;
    }
    // HOUSEHOLDER_PARTIALS rows of partial sums: simdgroup g adds into row
    // g % HOUSEHOLDER_PARTIALS in round g / HOUSEHOLDER_PARTIALS.
    const uint partial_rows = min(simd_groups, HOUSEHOLDER_PARTIALS);
    const uint rounds = (simd_groups + partial_rows - 1) / partial_rows;
    for (uint round = 0; round < rounds; ++round) {
      if (simd_group / partial_rows == round) {
        threadgroup float *target = partial + (simd_group % partial_rows) * n;
#pragma unroll
        for (uint t = 0; t < HOUSEHOLDER_ROW_SLOTS; ++t) {
          const uint i = simd_lane + 32 * t;
          if (i < length)
            target[i] = round == 0 ? accumulated[t]
                                   : target[i] + accumulated[t];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // p = beta A v, w = p - (beta/2)(v.p) v.
    local = 0.0f;
    for (uint i = lane; i < length; i += thread_count) {
      float sum = column_dot[i];
      for (uint g = 0; g < partial_rows; ++g) sum += partial[g * n + i];
      const float p = beta * sum;
      w[i] = p;
      local += v[i] * p;
    }
    const float correction = 0.5f * beta * householder_group_sum(
        local, scratch, simd_lane, simd_group, simd_groups);
    for (uint i = lane; i < length; i += thread_count) w[i] -= correction * v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Row k+1 after step k: the diagonal goes to d, the rest is the next
    // x (in the buffer of the previous v, no longer needed).
    const float v_first = v[0];
    const float w_first = w[0];
    for (uint i = lane; i + 1 < length; i += thread_count)
      v_previous[i] = row[i + 1] - (v_first * w[i + 1] + w_first * v[i + 1]);
    if (lane == 0) d[k + 1] = row[0] - 2.0f * v_first * w_first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step n-3's update reaches A(n-1, n-1) here; its row n-2 is the last x.
  threadgroup_barrier(mem_flags::mem_device);
  if (lane == 0) {
    const uint last = (n - 3) & 1;
    threadgroup const float *v = v_buffer + last * n;
    threadgroup const float *w = w_buffer + last * n;
    d[n - 1] = a[(n - 1) + size_t(n - 1) * nm] - 2.0f * v[1] * w[1];
    e[n - 2] = v_buffer[(last ^ 1) * n];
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
  threadgroup float unscale_shared[1];  // undoes the scaling below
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

  // Scale T by a power of two near 1 / max_i (|d_i| + |e_i|) (exact), so
  // that the squares in the recurrence neither overflow nor underflow, and
  // also split where |e_m| <= eps |T| (a backward-stable perturbation): a
  // purely relative test never splits off noise-level blocks, whose
  // squares flush to zero and stall the sweep.
  float split_floor = 0.0f;
  if (producer_group) {
    float local = 0.0f;
    for (uint i = lane; i < n; i += simd_width)
      local = max(local, abs(local_d[i]) + abs(local_e[i]));
    const float norm = simd_max(local);
    float unscale = 1.0f;
    if (norm > 0.0f && isfinite(norm)) {
      int exponent;
      frexp(norm, exponent);
      exponent = clamp(exponent, -125, 125);  // keep scale normal
      const float scale = ldexp(1.0f, -exponent);
      unscale = ldexp(1.0f, exponent);
      for (uint i = lane; i < n; i += simd_width) {
        local_d[i] *= scale;
        local_e[i] *= scale;
      }
      split_floor = FLT_EPSILON * (norm * scale);
    }
    if (producer) unscale_shared[0] = unscale;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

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
            split = abs(local_e[index]) <= max(threshold, split_floor);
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
  const float unscale = unscale_shared[0];
  for (uint index = lane; index < n; index += thread_count) {
    d[index] = local_d[index] * unscale;
    e[index] = local_e[index] * unscale;
  }
}

// Back transformation z <- Q z with Q = H_0 H_1 ... H_{n-3}, applied
// H_{n-3} first. Reflector k is v = reflectors(k+1:n-1, k) (written by
// eigen_householder_staged), H_k = I - beta_k v v^T, beta_k = 2 / |v|^2;
// a zero v is the identity.
//
// The reflectors are applied in blocks of four, k = 4b .. 4b+3 (the last
// block padded with identities). For one column y, with s_q = v_q . y and
// G_pq = v_p . v_q, applying H_{4b+3}, ..., H_{4b} in turn is
//   t_3 = beta_3 s_3,  t_q = beta_q (s_q - sum_{p>q} G_pq t_p),
//   y <- y - sum_q t_q v_q,
// so a block needs one simd_sum of a float4 instead of four dependent
// reductions. Each threadgroup first computes beta and G of every block
// into threadgroup memory. Then each simdgroup owns J columns of z, kept in
// registers for the whole sequence (lane l holds rows l, l+32, ...), and
// each reflector element loaded serves all J of them. A block touches rows
// > 4b only, so earlier row slots are skipped. J is 8 for
// 64 < n <= 256 and 4 otherwise (more registers spill at n > 256; fewer
// columns per threadgroup measured faster at n <= 64); the host's
// backtransform_group_count mirrors this. The grid is
// (ceil(n / (simdgroups per threadgroup * J)), L).
constant uint BACKTRANSFORM_SIMD_WIDTH = 32;
constant uint BACKTRANSFORM_MAX_N = 512;
constant uint BACKTRANSFORM_BLOCK = 4;
constant uint BACKTRANSFORM_MAX_BLOCKS =
    BACKTRANSFORM_MAX_N / BACKTRANSFORM_BLOCK;

struct backtransform_block {
  float4 beta;   // beta_0 .. beta_3 (0 for padding and zero reflectors)
  float4 g0;     // G_01, G_02, G_03, G_12
  float4 g1;     // G_13, G_23, -, -
};

// Row r of reflectors 4b .. 4b+3: zero above each reflector (rows <= k) and
// for padding reflectors (k > n-3). Requires n >= 3.
inline float4 backtransform_load(device const float *reflectors, uint nm,
                                 uint n, uint k0, uint r)
{
  float4 v = 0.0f;
  if (r < n) {
    const uint last = n - 3;
    if (r > k0 && k0 <= last) v.x = reflectors[r + size_t(k0) * nm];
    if (r > k0 + 1 && k0 + 1 <= last)
      v.y = reflectors[r + size_t(k0 + 1) * nm];
    if (r > k0 + 2 && k0 + 2 <= last)
      v.z = reflectors[r + size_t(k0 + 2) * nm];
    if (r > k0 + 3 && k0 + 3 <= last)
      v.w = reflectors[r + size_t(k0 + 3) * nm];
  }
  return v;
}

// S = rows per lane rounded up to a power of two (n <= 32 S); J = columns.
template <uint S, uint J>
inline void backtransform_columns(device const float *reflectors,
                                  device float *z,
                                  threadgroup const backtransform_block *blocks,
                                  uint nm, uint n, uint first_col,
                                  uint simd_lane)
{
  constexpr uint W = BACKTRANSFORM_SIMD_WIDTH;
  float y[J][S];
#pragma unroll
  for (uint j = 0; j < J; ++j) {
    const uint col = first_col + j;
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      const uint r = simd_lane + W * t;
      y[j][t] = (col < n && r < n) ? z[r + size_t(col) * n] : 0.0f;
    }
  }
  const uint block_count = (n - 2 + BACKTRANSFORM_BLOCK - 1) /
                           BACKTRANSFORM_BLOCK;
  for (int b = int(block_count) - 1; b >= 0; --b) {
    const backtransform_block c = blocks[b];
    if (all(c.beta == 0.0f)) continue;  // uniform across the simdgroup
    const uint k0 = uint(b) * BACKTRANSFORM_BLOCK;
    float4 s[J];
#pragma unroll
    for (uint j = 0; j < J; ++j) s[j] = 0.0f;
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      if (W * t + W <= k0 + 1) continue;  // rows <= k0: zero (uniform)
      const float4 v =
          backtransform_load(reflectors, nm, n, k0, simd_lane + W * t);
#pragma unroll
      for (uint j = 0; j < J; ++j) s[j] += v * y[j][t];
    }
#pragma unroll
    for (uint j = 0; j < J; ++j) {
      const float4 sum = simd_sum(s[j]);
      float4 coefficient;
      coefficient.w = c.beta.w * sum.w;
      coefficient.z = c.beta.z * (sum.z - c.g1.y * coefficient.w);
      coefficient.y = c.beta.y *
          (sum.y - c.g1.x * coefficient.w - c.g0.w * coefficient.z);
      coefficient.x = c.beta.x *
          (sum.x - c.g0.z * coefficient.w - c.g0.y * coefficient.z -
           c.g0.x * coefficient.y);
      s[j] = coefficient;
    }
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      if (W * t + W <= k0 + 1) continue;  // rows <= k0: zero (uniform)
      const float4 v =
          backtransform_load(reflectors, nm, n, k0, simd_lane + W * t);
#pragma unroll
      for (uint j = 0; j < J; ++j) y[j][t] -= dot(v, s[j]);
    }
  }
#pragma unroll
  for (uint j = 0; j < J; ++j) {
    const uint col = first_col + j;
#pragma unroll
    for (uint t = 0; t < S; ++t) {
      const uint r = simd_lane + W * t;
      if (col < n && r < n) z[r + size_t(col) * n] = y[j][t];
    }
  }
}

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
  if (n < 3) return;  // no reflectors: z is already the result (uniform)
  reflectors += size_t(batch) * nm * n;
  z += size_t(batch) * n * n;
  threadgroup backtransform_block blocks[BACKTRANSFORM_MAX_BLOCKS];

  const uint block_count = (n - 2 + BACKTRANSFORM_BLOCK - 1) /
                           BACKTRANSFORM_BLOCK;
  for (uint b = simd_group; b < block_count; b += simd_groups) {
    const uint k0 = b * BACKTRANSFORM_BLOCK;
    float4 norm = 0.0f, g0 = 0.0f, g1 = 0.0f;
    for (uint r = k0 + 1 + simd_lane; r < n; r += W) {
      const float4 v = backtransform_load(reflectors, nm, n, k0, r);
      norm += v * v;
      g0 += float4(v.x * v.y, v.x * v.z, v.x * v.w, v.y * v.z);
      g1 += float4(v.y * v.w, v.z * v.w, 0.0f, 0.0f);
    }
    norm = simd_sum(norm);
    g0 = simd_sum(g0);
    g1 = simd_sum(g1);
    if (simd_lane == 0) {
      blocks[b].beta = select(2.0f / norm, float4(0.0f), norm == 0.0f);
      blocks[b].g0 = g0;
      blocks[b].g1 = g1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint simdgroup_index = group.x * simd_groups + simd_group;
  const uint slots = (n + W - 1) / W;
  // Early returns come after the only barrier.
  if (slots <= 1) {
    if (simdgroup_index * 4 >= n) return;
    backtransform_columns<1, 4>(reflectors, z, blocks, nm, n,
                                simdgroup_index * 4, simd_lane);
  } else if (slots <= 2) {
    if (simdgroup_index * 4 >= n) return;
    backtransform_columns<2, 4>(reflectors, z, blocks, nm, n,
                                simdgroup_index * 4, simd_lane);
  } else if (slots <= 4) {
    if (simdgroup_index * 8 >= n) return;
    backtransform_columns<4, 8>(reflectors, z, blocks, nm, n,
                                simdgroup_index * 8, simd_lane);
  } else if (slots <= 8) {
    if (simdgroup_index * 8 >= n) return;
    backtransform_columns<8, 8>(reflectors, z, blocks, nm, n,
                                simdgroup_index * 8, simd_lane);
  } else {
    if (simdgroup_index * 4 >= n) return;
    backtransform_columns<16, 4>(reflectors, z, blocks, nm, n,
                                 simdgroup_index * 4, simd_lane);
  }
}
