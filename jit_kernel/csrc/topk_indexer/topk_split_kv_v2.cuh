#pragma once

// ---------------------------------------------------------------------------
// v2 multi-cluster split-radix top-K (CUDA/Hopper+, exact).
//
// v1 (`fast_topk_split_kv_cuda_tl`) devotes a single cluster (<= 8 CTAs on
// GB10, <= 16 on H100) to one row.  v2 uses the whole device for the coarse
// histogram and then collapses the radix refinement back into one 8-CTA NoC
// cluster:
//
//   GB10 (48 SM) -> 6 clusters x 8 = 48 blocks
//   H100 (114 SM) -> 14 clusters x 8 = 112 blocks (2 SM idle)
//   H800 (132 SM) -> 16 clusters x 8 = 128 blocks (4 SM idle)
//
// Phase A has two front-ends:
//   * sampled (default, TOPK_V2_SAMPLE=1): a 4096-point 24-bit threshold is
//     computed redundantly per block; one warp-aggregated candidate scan
//     follows.  No full histogram, no cluster reduce, no grid.sync.
//   * full histogram (TOPK_V2_SAMPLE=0): the original path below, kept as the
//     exact reference/fallback.
//
// Full-histogram Phase A (`topk_hist_phase_v2`, cooperative, clusterDim {1,8,1}):
//   * every block scans its 1/(num_splits) chunk -> 256-bin local histogram
//   * existing cluster NoC reduce (`cluster.sync()` +
//     `cluster.map_shared_rank(&s_histogram[0], r)`), rank 0 broadcast
//   * *only* cluster rank 0 publishes its 256-bin cluster histogram
//   * grid.sync(); cluster 0 sums the num_clusters cluster totals, computes the radix
//     prefix/threshold/remainder and broadcasts them through g_scratch
//   * every block turns its retained local histogram into
//     count(> threshold) and its threshold-bin candidate count; global
//     offsets via one grid.sync()
//   * one extraction scan writes the above-threshold indices straight into
//     the output and the threshold-bin candidates into a bounded global slab
//     (at most 8 * SMEM_INPUT_SIZE entries).
//   Only num_clusters * 256 cluster totals ever touch global scratch, never the
//   per-block histograms.
//
// Phase B (head cluster only, fused):
//   After the candidate write every non-head block increments an arrival
//   counter and exits.  Cluster 0 spins on that counter, then runs every
//   remaining radix round and the exact merge cluster-locally: no grid.sync,
//   only `cluster.sync()` + the existing `parallel_reduce_histogram` NoC
//   reduce/broadcast (and `radix_prefix_sum`).  Monotonic float32 keys make
//   heavy ties exact (maxdiff=0, unique=K) without the legacy insertion merge.
//
// Both phases live in one cooperative kernel (phase A uses grid.sync only for
// the first-round cluster-histogram/threshold/offset reduce); once the head
// cluster starts refining, the other blocks are already done.
// ---------------------------------------------------------------------------

#if ENABLE_HOPPER

#ifndef SAMPLE_TOPK
#define SAMPLE_TOPK 0
#endif

// Optional rank-0 refinement sub-stage print.  Off by default because the
// second printf on the critical path can add ~50 us to the SM0 trace and hide
// the true refine cost.  Enable with FLASH_FLOAT_TOPK_TRACE_REFINE=1.
#if defined(TOPK_TRACE) && TOPK_TRACE && defined(TOPK_TRACE_REFINE) && TOPK_TRACE_REFINE
#define TOPK_TRACE_REFINE_ON 1
#else
#define TOPK_TRACE_REFINE_ON 0
#endif

// Sampled front-end: replace the full-row 256-bin histogram with a
// 4096-point sampled threshold, then collect every candidate above it and
// refine exactly.  On by default for v2; FLASH_FLOAT_TOPK_V2_SAMPLE=0 keeps
// the full-histogram reference path.
#ifndef TOPK_V2_SAMPLE
#define TOPK_V2_SAMPLE 1
#endif

namespace topk_split_kv_v2 {

constexpr int kClusterSize = 8;
constexpr int kSampleBlocks = 128;
constexpr int kBlockFloats = 32;
constexpr int kSampleFloats = kSampleBlocks * kBlockFloats;
// One-shot profiling samples the first four split blocks (head-cluster ranks
// 0..3) so the host can render an SM0-SM3 total plus an SM0/SM1 stage
// breakdown.  The split index is deterministic across launches; a physical
// %smid sample is not.
constexpr int kTraceSms = 4;
constexpr int kCandidateCap = kClusterSize * static_cast<int>(SMEM_INPUT_SIZE);
// Per-block coarse-bin cache: one byte per scanned element.  24 KiB covers a
// full 1M-row block chunk on GB10 (L/48) and every H100/H800 chunk, so the
// extraction scan does not re-read the input to recompute int(x).
constexpr int kCoarseBinCache = 24576;

// Per-row scratch (int32 units):
//   [0, num_clusters * RADIX)             cluster histograms
//   [.., +8)                              meta: [threshold, remainder, total]
//   [.., +num_splits)                     count(bin > threshold) per block
//   [.., +num_splits)                     published candidate count per block
//   [.., +kCandidateCap)                  candidate values (float bits)
//   [.., +kCandidateCap)                  candidate original indices
__host__ __device__ __forceinline__ int row_scratch_ints(int num_splits) {
  const int num_clusters = num_splits / kClusterSize;
  return num_clusters * RADIX + 8 + 2 * num_splits + 2 * kCandidateCap;
}

// The NoC half of the v1 histogram reduction: 8-block cluster reduce into
// rank 0, which publishes the 256-bin cluster total to g_scratch.  The
// cross-cluster sum is *not* part of this primitive (round 0 only).
template <bool SkipSecondClusterSync>
__device__ __forceinline__ void cluster_reduce_histogram(
    int* s_histogram /*src and dest*/,
    int* g_cluster_hist /*num_clusters x RADIX*/,
    const int& tx,
    const int& cluster_id,
    const int& cluster_rank,
    const int& BLOCK_SIZE) {
  auto cluster = cooperative_groups::this_cluster();

  cluster.sync();

  if (cluster_rank == 0) {
    for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
      int total = s_histogram[bin];

#pragma unroll
      for (int r = 1; r < kClusterSize; ++r) {
        int* other_hist = cluster.map_shared_rank<int>(&s_histogram[0], r);
        total += other_hist[bin];
      }

      s_histogram[bin] = total;
      g_cluster_hist[cluster_id * RADIX + bin] = total;
    }
  }

  if (!SkipSecondClusterSync) {
    cluster.sync();
  }
}

// Sum the num_clusters cluster totals (round 0 only).  Called by cluster 0 / rank 0.
__device__ __forceinline__ void sum_cluster_histograms(
    int* s_histogram /*dest*/,
    const int* g_cluster_hist,
    const int& tx,
    const int& num_clusters,
    const int& BLOCK_SIZE) {
  for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
    int total = 0;
    for (int c = 0; c < num_clusters; ++c) {
      total += g_cluster_hist[c * RADIX + bin];
    }
    s_histogram[bin] = total;
  }
  __syncthreads();
}

// Per-block element counts derived from the retained local histogram (no
// rescan): count(bin > threshold) and the published threshold-bin candidate
// count.  Global prefix sum through g_scratch (v2 replacement for the
// cluster-only `local_calc_block_offset`).
__device__ __forceinline__ void local_calc_block_offset(
    int* s_block_count_ptr /*dest*/,
    int* s_block_offset_ptr /*dest*/,
    int* s_publish_count_ptr /*dest*/,
    int* s_last_block_offset_ptr /*dest*/,
    int* g_counts_above /*num_splits*/,
    int* g_counts_cand /*num_splits*/,
    const int* s_local_hist,
    const int& tx,
    const int& lane_id,
    const int& split_idx,
    const int& threshold_bin,
    const int& BLOCK_SIZE) {
  int local_count = 0;
  for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
    if (bin > threshold_bin) {
      local_count += s_local_hist[bin];
    }
  }
  __syncwarp();

  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local_count += __shfl_down_sync(FULL_MASK, local_count, offset);
  }
  __syncthreads();

  if (lane_id == 0) {
    atomicAdd(s_block_count_ptr, local_count);
  }
  __syncthreads();

  if (tx == 0) {
    const int candidates = s_local_hist[threshold_bin];
    g_counts_above[split_idx] = *s_block_count_ptr;
    g_counts_cand[split_idx] = MIN(candidates, static_cast<int>(SMEM_INPUT_SIZE));
  }
  cooperative_groups::this_grid().sync();

  if (tx == 0) {
    int above_offset = 0;
    int cand_offset = 0;
    for (int i = 0; i < split_idx; ++i) {
      above_offset += g_counts_above[i];
      cand_offset += g_counts_cand[i];
    }
    *s_block_offset_ptr = above_offset;
    *s_publish_count_ptr = g_counts_cand[split_idx];
    // Candidate slab prefix, clamped to the one-cluster refine budget.
    *s_last_block_offset_ptr = MIN(cand_offset, kCandidateCap);
  }
  __syncthreads();
}

// Forward declaration: phase B is called by the head cluster at the end of
// phase A (defined below, after the phase-A body).
template <int TopK>
__device__ void refine_slab_cluster_noC(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    const int* g_counts_cand,
    int* g_meta,
    int num_splits,
    int total_loaded,
    int remainder);

// Small-slab refinement: one CTA owns the whole candidate slab.  For the
// ~2.25*K threshold-bin candidates this is faster than the 8-CTA NoC
// all-gather because it removes every cluster.sync and DSMEM read.
template <int TopK>
__device__ void refine_slab_single_cta(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    int threshold_bin,
    int total_loaded,
    int remainder,
    int* s_hist_part);

// Replicated-select / parallel-emit refinement for the 8-CTA head cluster.
// Every CTA computes the same exact threshold from the whole candidate slab;
// each CTA then counts and emits a disjoint slice.  One cluster.sync exchanges
// the eight per-CTA output counts.
template <int TopK, bool SampledRefine = false>
__device__ void refine_slab_parallel(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    int threshold_bin,
    int tau_hi24,
    int total_loaded,
    int remainder,
    int* s_hist_part,
    int* g_meta,
    int rank,
    int kClusters,
    int kBlock);

#if defined(TOPK_TRACE) && TOPK_TRACE
__device__ __forceinline__ void report_v2_stage_trace(
    unsigned int sm_id, int head, const unsigned long long* tt) {
  printf("[v2trace] sm=%u head=%d hist=%.2f cluster=%.2f thr=%.2f off=%.2f "
         "scan=%.2f wait=%.2f refine=%.2f total=%.2f us\n",
         sm_id, head, (tt[1] - tt[0]) / 1000.0, (tt[2] - tt[1]) / 1000.0,
         (tt[3] - tt[2]) / 1000.0, (tt[4] - tt[3]) / 1000.0,
         (tt[5] - tt[4]) / 1000.0, (tt[7] - tt[5]) / 1000.0,
         (tt[6] - tt[7]) / 1000.0, (tt[6] - tt[0]) / 1000.0);
}
#endif

// Binary search on a descending 256-bin suffix sum.
__device__ __forceinline__ int sample_find_bin(const int* suffix, int target) {
  int lo = 0, hi = RADIX;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (suffix[mid] > target) lo = mid + 1;
    else hi = mid;
  }
  const int b = lo - 1;
  if (b >= 0 && b < RADIX && suffix[b] > target && suffix[b + 1] <= target) {
    return b;
  }
  return -1;
}

// Every block computes the same 24-bit monotone-key threshold from the same
// 4096-point sample.  Re-reading the sample at each level avoids a 16 KiB
// sample-key buffer and any inter-block communication.
template <int BLOCK_SIZE>
__device__ __forceinline__ int sample_threshold_24(
    const float* base, int length, int topk,
    int tx, int warp, int lane, int nwarps,
    int* s_hist, int* s_suffix) {
  const int sample_step =
      MAX(4, (length / kSampleBlocks / kBlockFloats) * kBlockFloats);

  // Level 1: top 8 bits of the monotone key.
  for (int i = tx; i < RADIX; i += BLOCK_SIZE) s_hist[i] = 0;
  __syncthreads();
  for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks; b += nwarps * 4) {
    const int p = b * sample_step + (lane & 7) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned int key =
          topk_common::ordered_float(base[p + j]);
      topk_common::hist_inc(&s_hist[key >> 24]);
    }
  }
  __syncthreads();
  if (warp == 0) topk_common::warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();

  const int target = MAX(1, static_cast<int>(
      (long long)kSampleFloats * topk * 9 / (4LL * length)));
  int b0 = (target >= s_suffix[0]) ? 0 : sample_find_bin(s_suffix, target);
  if (b0 < 0) b0 = 0;
  const int above = s_suffix[b0 + 1];

  // Level 2: next 8 bits inside the level-1 bin.
  for (int i = tx; i < RADIX; i += BLOCK_SIZE) s_hist[i] = 0;
  __syncthreads();
  for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks; b += nwarps * 4) {
    const int p = b * sample_step + (lane & 7) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned int key =
          topk_common::ordered_float(base[p + j]);
      if (static_cast<int>(key >> 24) == b0) {
        topk_common::hist_inc(&s_hist[(key >> 16) & 0xFF]);
      }
    }
  }
  __syncthreads();
  if (warp == 0) topk_common::warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();

  const int rem = target - above;
  int b1 = (rem <= 0 || rem >= s_suffix[0])
               ? 0
               : sample_find_bin(s_suffix, rem);
  if (b1 < 0) b1 = 0;
  const int tau_hi16 = (b0 << 8) | b1;
  const int rem16 = rem - s_suffix[b1 + 1];

  // Level 3: next 8 bits inside the level-2 bin.
  for (int i = tx; i < RADIX; i += BLOCK_SIZE) s_hist[i] = 0;
  __syncthreads();
  if (tau_hi16 != 0) {
    for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks;
         b += nwarps * 4) {
      const int p = b * sample_step + (lane & 7) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned int key =
            topk_common::ordered_float(base[p + j]);
        if (static_cast<int>(key >> 16) == tau_hi16) {
          topk_common::hist_inc(&s_hist[(key >> 8) & 0xFF]);
        }
      }
    }
  }
  __syncthreads();
  if (warp == 0) topk_common::warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();

  int b2 = 0;
  if (tau_hi16 != 0 && rem16 > 0) {
    b2 = (rem16 - 1 >= s_suffix[0])
             ? 0
             : sample_find_bin(s_suffix, rem16 - 1);
    if (b2 < 0) b2 = 0;
  }
  return (tau_hi16 << 8) | b2;
}

// Exact single-CTA full-row fallback for an invalid sampled candidate window.
// This is the slow safety net; the normal sampled path never enters it.
__device__ __forceinline__ void fallback_full_row_single_cta(
    const float* __restrict__ rp, int* __restrict__ out,
    int L, int K, int* s_hist, int* s_suffix,
    int* s_prefix, int* s_remaining, int* s_out_pos, int* s_tie_pos) {
  const int tid = threadIdx.x;
  unsigned int prefix = 0;
  int remaining = K;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = tid; i < RADIX; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();

    const unsigned int match_shift =
        (pass == 0) ? 32u : static_cast<unsigned int>(shift + 8);
    for (int i = tid; i < L; i += blockDim.x) {
      const unsigned int key = topk_common::ordered_float(rp[i]);
      if (pass == 0 || ((key >> match_shift) == (prefix >> match_shift))) {
        topk_common::hist_inc(&s_hist[(key >> shift) & 0xFF]);
      }
    }
    __syncthreads();

    if (tid < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_hist, s_suffix, tid);
    }
    __syncthreads();

    if (tid == 0) {
      int b = sample_find_bin(s_suffix, remaining - 1);
      if (b < 0) b = 0;
      const int next = remaining - s_suffix[b + 1];
      if (next <= 0) {
        prefix |= static_cast<unsigned int>(b) << shift;
        if (shift > 0) prefix |= (1u << shift) - 1u;
        remaining = 0;
      } else {
        prefix |= static_cast<unsigned int>(b) << shift;
        remaining = next;
      }
      *s_prefix = static_cast<int>(prefix);
      *s_remaining = remaining;
    }
    __syncthreads();

    prefix = static_cast<unsigned int>(*s_prefix);
    remaining = *s_remaining;
    if (remaining == 0) break;
  }

  if (tid == 0) {
    *s_out_pos = 0;
    *s_tie_pos = 0;
  }
  __syncthreads();

  for (int i = tid; i < L; i += blockDim.x) {
    const unsigned int key = topk_common::ordered_float(rp[i]);
    if (key > prefix) {
      const int pos = atomicAdd(s_out_pos, 1);
      if (pos < K) out[pos] = i;
    } else if (key == prefix && remaining > 0) {
      const int tie = atomicAdd(s_tie_pos, 1);
      if (tie < remaining) {
        const int pos = atomicAdd(s_out_pos, 1);
        if (pos < K) out[pos] = i;
      }
    }
  }
  __syncthreads();
}

// Phase A: whole-device coarse histogram + candidate extraction.
template <int TopK, bool Harnessed = false, bool Sampled = false>
__device__ void fast_topk_hist_phase(
    const float* __restrict__ input,
    int* __restrict__ index,
    int row_start,
    int length,
    int topk = TopK,
    int* g_scratch = nullptr) {
  // We assume length > TopK here (host gate); otherwise the caller uses
  // naive_topk_cuda.
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;

  // Two warps share one partial: enough to remove inter-warp atomic
  // contention while leaving static-shared headroom for the fused refine.
  constexpr int kHistPartials = 8;

  // Coarse bins for the extraction scan (whole chunk prefix).
  alignas(128) __shared__ uint8_t bin_cache[topk_split_kv_v2::kCoarseBinCache];
  // Round-0 local coarse histogram, retained for the per-block count pass.
  alignas(128) __shared__ int s_local_hist[RADIX];
  // Per-warp sub-histograms: removes the inter-warp shared-atomic contention
  // on the 256 coarse bins (the scan is the round-0 hot path).
  alignas(128) __shared__ int s_hist_part[kHistPartials][RADIX];
  // Cluster/global histogram double buffer for the radix prefix scan.
  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];

  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ unsigned int s_num_input[2];
  alignas(128) __shared__ int s_block_count;
  alignas(128) __shared__ int s_block_offset;
  alignas(128) __shared__ int s_write_ptr;
  alignas(128) __shared__ int s_last_block_write_offset;
  alignas(128) __shared__ int s_publish_count;

  auto& s_histogram = s_histogram_buf[0];

#if defined(TOPK_TRACE) && TOPK_TRACE
  unsigned long long tt[8] = {0};
  const unsigned int trace_sm = blockIdx.y;
  const bool trace_this = (trace_sm < kTraceSms && threadIdx.x == 0);
  if (trace_this) tt[0] = TOPK_TRACE_NOW();
#endif

  const int tx = threadIdx.x;
  const int lane_id = threadIdx.x % WARP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int hist_slot = warp_id % kHistPartials;

  const int split_idx = blockIdx.y;
  const int num_splits = gridDim.y;
  const int num_clusters = num_splits / kClusterSize;

  auto cluster = cooperative_groups::this_cluster();
  const int cluster_id = split_idx / kClusterSize;
  const int cluster_rank = cluster.block_rank();

  // Row scratch layout (see topk_split_kv_v2::row_scratch_ints).
  int* g_cluster_hist = g_scratch;
  int* g_meta = g_cluster_hist + num_clusters * RADIX;
  int* g_counts_above = g_meta + 8;
  int* g_counts_cand = g_counts_above + num_splits;
  float* g_cand_val = reinterpret_cast<float*>(g_counts_cand + num_splits);
  int* g_cand_idx = reinterpret_cast<int*>(g_cand_val + kCandidateCap);

  if constexpr (Sampled) {
    // Sampled front-end: one 4096-point threshold per block (no histogram of
    // the full row, no cluster reduce, no threshold broadcast).
    const int tau_hi24 = sample_threshold_24<BLOCK_SIZE>(
        input + row_start, length, topk, tx, warp_id, lane_id,
        BLOCK_SIZE / WARP_SIZE, s_local_hist, s_histogram_buf[1]);
    const unsigned int tau_key =
        static_cast<unsigned int>(tau_hi24) << 8;
#if defined(TOPK_TRACE) && TOPK_TRACE
    if (trace_this) {
      tt[1] = TOPK_TRACE_NOW();
      tt[2] = tt[1];
      tt[3] = tt[1];
      tt[4] = tt[1];
    }
#endif

    const int chunk = (length + num_splits - 1) / num_splits;
    const int start_offset = split_idx * chunk;
    const int end_offset = MIN(start_offset + chunk, length);
    const int local_len = end_offset - start_offset;
    const float* local_base = input + row_start + start_offset;

    // Warp-aggregated append: one global atomic per warp per element slot,
    // not one per candidate.  Four adjacent elements per thread keep the
    // ballot loop warp-uniform.
    const int elems_per_iter = BLOCK_SIZE * 4;
    const int n_iters = (local_len + elems_per_iter - 1) / elems_per_iter;
    for (int it = 0; it < n_iters; ++it) {
      const int base = it * elems_per_iter + (tx << 2);
      float val[4];
      unsigned int key[4];
      bool cand[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int local_idx = base + j;
        const bool active = local_idx < local_len;
        val[j] = active ? local_base[local_idx] : 0.0f;
        key[j] = active ? topk_common::ordered_float(val[j]) : 0u;
        cand[j] = active && (key[j] >= tau_key);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned int mask = __ballot_sync(FULL_MASK, cand[j]);
        if (mask != 0) {
          const int leader = __ffs(mask) - 1;
          int pos_base = 0;
          if (lane_id == leader) {
            pos_base = atomicAdd(&g_meta[6], __popc(mask));
          }
          pos_base = __shfl_sync(FULL_MASK, pos_base, leader);
          if (cand[j]) {
            const int pos =
                pos_base + __popc(mask & ((1u << lane_id) - 1u));
            if (pos < kCandidateCap) {
              g_cand_val[pos] = val[j];
              g_cand_idx[pos] = start_offset + base + j;
            }
          }
        }
      }
    }
#if defined(TOPK_TRACE) && TOPK_TRACE
    if (trace_this) tt[5] = TOPK_TRACE_NOW();
#endif

    __threadfence();
    __syncthreads();
    if (tx == 0) {
      // Cluster-level arrival: eight blocks collapse into one global atomic.
      const int old = atomicAdd(&g_counts_above[cluster_id], 1);
      if (old == kClusterSize - 1) {
        atomicAdd(&g_meta[5], 1);
      }
    }

    if (cluster_id != 0) {
#if defined(TOPK_TRACE) && TOPK_TRACE
      if (trace_this) {
        tt[7] = tt[5];
        tt[6] = tt[5];
        report_v2_stage_trace(trace_sm, 0, tt);
      }
#endif
      return;
    }

    if (cluster_rank == 0 && tx == 0) {
      while (__ldcg(&g_meta[5]) < num_clusters) {
        __nanosleep(64);
      }
      g_meta[3] = 0;
      g_meta[4] = 0;
    }
    cluster.sync();
    __threadfence();
#if defined(TOPK_TRACE) && TOPK_TRACE
    if (trace_this) tt[7] = TOPK_TRACE_NOW();
#endif

    const int total_loaded = g_meta[6];
    if (total_loaded < topk || total_loaded > kCandidateCap) {
      if (cluster_rank == 0) {
        fallback_full_row_single_cta(
            input + row_start, index, length, topk,
            s_local_hist, s_histogram_buf[1],
            &s_block_count, &s_block_offset, &s_write_ptr,
            &s_last_block_write_offset);
      }
    } else {
      refine_slab_parallel<TopK, true>(
          g_cand_val, g_cand_idx, index, /*threshold_bin=*/0, tau_hi24,
          total_loaded, topk, &s_hist_part[0][0], g_meta,
          cluster_rank, kClusterSize, kThreadsPerBlock);
    }

    if (cluster_rank == 0 && tx == 0) {
      // Leave the scratch zeroed for the next launch; avoids a per-call
      // cudaMemsetAsync on the critical path.
      g_meta[5] = 0;
      g_meta[6] = 0;
      for (int c = 0; c < num_clusters; ++c) {
        g_counts_above[c] = 0;
      }
    }
#if defined(TOPK_TRACE) && TOPK_TRACE
    if (trace_this) {
      tt[6] = TOPK_TRACE_NOW();
      report_v2_stage_trace(trace_sm, 1, tt);
    }
#endif
    return;
  }

  // stage 1: local 8bit coarse histogram
  const int chunk = (length + num_splits - 1) / num_splits;
  const int start_offset = split_idx * chunk;
  const int end_offset = MIN(start_offset + chunk, length);

  if (tx == 0) {
    s_block_count = 0;
    s_write_ptr = 0;
    s_last_block_write_offset = 0;
    s_threshold_bin_id = 0;
    s_num_input[0] = 0;
    s_num_input[1] = 0;
  }
  for (int i = tx; i < kHistPartials * RADIX; i += BLOCK_SIZE) {
    s_hist_part[i / RADIX][i % RADIX] = 0;
  }
  __syncthreads();

  for (unsigned int idx = start_offset + tx; idx < end_offset; idx += BLOCK_SIZE) {
    const auto bin = topk_common::convert_to_uint8(input[idx + row_start]);
    const auto& _idx = idx - start_offset;
    if (_idx < topk_split_kv_v2::kCoarseBinCache) {
      bin_cache[_idx] = bin;
    }
    topk_common::hist_inc(&s_hist_part[hist_slot][bin]);
  }
  __syncthreads();

  // Collapse the per-warp partials into the block histogram (also retained
  // as the round-0 local histogram for the count pass below).
  for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
    int sum = 0;
#pragma unroll
    for (int h = 0; h < kHistPartials; ++h) {
      sum += s_hist_part[h][bin];
    }
    s_histogram[bin] = sum;
    s_local_hist[bin] = sum;
  }
  __syncthreads();
#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[1] = TOPK_TRACE_NOW();
#endif

  // stage 2 : NoC cluster reduce; only rank 0 publishes the cluster total.
  // The second cluster barrier is unnecessary: the following grid.sync()
  // orders rank 0's DSMEM reads before any block can overwrite its local
  // histogram (several grid.sync()s away).
  cluster_reduce_histogram<true>(
      s_histogram, g_cluster_hist, tx, cluster_id, cluster_rank, BLOCK_SIZE);
  cooperative_groups::this_grid().sync();
#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[2] = TOPK_TRACE_NOW();
#endif

  // stage 3 : cluster 0 reduces the nc cluster totals, computes the coarse
  // threshold/remainder and broadcasts them via g_scratch.
  if (cluster_id == 0 && cluster_rank == 0) {
    sum_cluster_histograms(s_histogram, g_cluster_hist, tx, num_clusters, BLOCK_SIZE);

    // One-wave inclusive suffix scan (existing topk_common primitive); it
    // writes suffix[RADIX] = 0, so no explicit bin-256 sentinel is needed.
    int* suffix = s_histogram_buf[1];
    if (tx < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_histogram, suffix, tx);
    }
    __syncthreads();

    if (tx < RADIX) {
      if (suffix[tx] > topk && suffix[tx + 1] <= topk) {
        ::atomicExch(&s_threshold_bin_id, tx);
      }
    }
    __syncthreads();

    if (tx == 0) {
      const int threshold_bin = s_threshold_bin_id;
      g_meta[0] = threshold_bin;
      g_meta[1] = topk - suffix[threshold_bin + 1];
      // count(== threshold) = suffix(threshold) - suffix(threshold + 1)
      g_meta[2] = suffix[threshold_bin] - suffix[threshold_bin + 1];
      // Arrival counter for the post-extraction head-cluster wait.
      g_meta[5] = 0;
    }
  }
  cooperative_groups::this_grid().sync();
#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[3] = TOPK_TRACE_NOW();
#endif

  const int threshold_bin = g_meta[0];
  const int global_remainder = g_meta[1];

  // stage 4: per-block counts from the retained local histogram + global
  // (cross-cluster) offsets.
  local_calc_block_offset(
      &s_block_count, &s_block_offset, &s_publish_count,
      &s_last_block_write_offset, g_counts_above, g_counts_cand,
      s_local_hist, tx, lane_id, split_idx, threshold_bin, BLOCK_SIZE);
#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[4] = TOPK_TRACE_NOW();
#endif

  // stage 5: one extraction scan.  Above-threshold elements go straight to
  // the output; threshold-bin candidates go to the global slab.  The coarse
  // bin is read from the shared cache (vectorized 4 bytes per thread).
  const int local_len = end_offset - start_offset;
  const int cached_len = MIN(local_len, topk_split_kv_v2::kCoarseBinCache);
  const int vec_end = cached_len & ~3;
  const int publish = s_publish_count;
  const bool want_candidates = (global_remainder != 0);


  for (int base = 4 * tx; base < vec_end; base += 4 * BLOCK_SIZE) {
    const unsigned int four =
        *reinterpret_cast<const unsigned int*>(&bin_cache[base]);
    const int idx0 = start_offset + base;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int bin = static_cast<int>((four >> (8 * j)) & 0xFFu);
      const int idx = idx0 + j;

      if (bin > threshold_bin) {
        const int local_pos = atomicAdd(&s_write_ptr, 1);
        const int global_pos = s_block_offset + local_pos;
        if (global_pos < topk) {
          index[global_pos] = idx;
        }
      } else if (want_candidates && bin == threshold_bin) {
        const unsigned int pos = ::atomicAdd(&s_num_input[0], 1);
        if (pos < static_cast<unsigned int>(publish)) {
          const int global_pos = s_last_block_write_offset + static_cast<int>(pos);
          if (global_pos < kCandidateCap) {
            g_cand_val[global_pos] = input[idx + row_start];
            g_cand_idx[global_pos] = idx;
          }
        }
      }
    }
  }

  for (int base = vec_end + tx; base < local_len; base += BLOCK_SIZE) {
    const int idx = start_offset + base;
    const int bin = (base < cached_len)
        ? static_cast<int>(bin_cache[base])
        : static_cast<int>(topk_common::convert_to_uint8(input[idx + row_start]));

    if (bin > threshold_bin) {
      const int local_pos = atomicAdd(&s_write_ptr, 1);
      const int global_pos = s_block_offset + local_pos;
      if (global_pos < topk) {
        index[global_pos] = idx;
      }
    } else if (want_candidates && bin == threshold_bin) {
      const unsigned int pos = ::atomicAdd(&s_num_input[0], 1);
      if (pos < static_cast<unsigned int>(publish)) {
        const int global_pos = s_last_block_write_offset + static_cast<int>(pos);
        if (global_pos < kCandidateCap) {
          g_cand_val[global_pos] = input[idx + row_start];
          g_cand_idx[global_pos] = idx;
        }
      }
    }
  }

#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[5] = TOPK_TRACE_NOW();
#endif

  // Candidate completion: every block publishes its writes, then all other
  // clusters exit.  Cluster 0 (the head cluster) waits for the arrival
  // counter and performs every remaining radix round cluster-locally
  // (cluster.sync + NoC only -- no grid.sync after this point).
  __threadfence();
  __syncthreads();
  if (tx == 0) {
    atomicAdd(&g_meta[5], 1);
  }

  if (cluster_id != 0) {
#if defined(TOPK_TRACE) && TOPK_TRACE
    if (trace_this) {
      tt[6] = TOPK_TRACE_NOW();
      tt[7] = tt[6];  // non-head blocks have no refine stage
      report_v2_stage_trace(trace_sm, 0, tt);
    }
#endif
    return;
  }

  // Only rank 0 polls the arrival counter; a single cluster.sync releases the
  // other ranks.  Eight independent spin loops on the same global word
  // contend with the producers' atomicAdd and stretch the tail.
  if (cluster_rank == 0 && tx == 0) {
    while (__ldcg(&g_meta[5]) < num_splits) {
      __nanosleep(64);
    }
    g_meta[3] = 0;  // output position for the parallel emit
    g_meta[4] = 0;  // tie position
  }
  cluster.sync();
  __threadfence();
#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) tt[7] = TOPK_TRACE_NOW();
#endif

  const int remainder = g_meta[1];
  if (remainder > 0) {
    // All eight head-cluster CTAs participate.  Replicating the small radix
    // select is cheaper than a DSMEM all-gather; the emit pass is split.
    int total_loaded = 0;
    for (int i = 0; i < num_splits; ++i) {
      total_loaded += g_counts_cand[i];
    }
    total_loaded = MIN(total_loaded, kCandidateCap);
    int* out_tail = index + (topk - remainder);
    if (total_loaded <= remainder) {
      if (cluster_rank == 0 && tx < remainder) {
        out_tail[tx] = (tx < total_loaded) ? g_cand_idx[tx] : -1;
      }
    } else {
      refine_slab_parallel<TopK>(
          g_cand_val, g_cand_idx, out_tail, g_meta[0], 0,
          total_loaded, remainder, &s_hist_part[0][0], g_meta,
          cluster_rank, kClusterSize, kThreadsPerBlock);
    }
  }

#if defined(TOPK_TRACE) && TOPK_TRACE
  if (trace_this) {
    tt[6] = TOPK_TRACE_NOW();
    report_v2_stage_trace(trace_sm, 1, tt);
  }
#endif
}

}  // namespace topk_split_kv_v2

// ---------------------------------------------------------------------------
// Phase A grid wrapper.
// ---------------------------------------------------------------------------
template <int TopK>
__global__ __launch_bounds__(kThreadsPerBlock) void topk_kernel_v2(
    const FastTopKParams params, int* g_scratch, bool use_split_kv) {
  const auto& [input, row_starts, indices, lengths, input_stride] = params;

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto indice = indices + bid * TopK;
  const auto score = input + bid * input_stride;

  if (length <= TopK) {
    return naive_topk_cuda(score, indice, length, TopK);
  }

  const int num_splits = gridDim.y;
  int* row_scratch =
      g_scratch + bid * static_cast<uint64_t>(topk_split_kv_v2::row_scratch_ints(num_splits));
  (void)use_split_kv;
  return topk_split_kv_v2::fast_topk_hist_phase<
      TopK, false, (TOPK_V2_SAMPLE != 0)>(
      score, indice, row_start, length, TopK, row_scratch);
}


// ---------------------------------------------------------------------------
// Phase B: the head 8-CTA cluster performs every remaining radix round and
// the exact merge.  It reuses the v1 NoC reduce primitive
// (`parallel_reduce_histogram`) and `radix_prefix_sum`, uses monotonic float
// keys for the final selection (heavy ties are exact), and never calls
// grid.sync().  All 8 blocks of cluster 0 execute the same cluster.sync
// sequence; every other cluster has already exited.
// ---------------------------------------------------------------------------
namespace topk_split_kv_v2 {

template <int TopK>
__device__ void refine_slab_cluster_noC(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    const int* g_counts_cand,
    int* g_meta,
    int num_splits,
    int total_loaded,
    int remainder) {
  alignas(128) __shared__ int s_histogram_buf[3][RADIX];
  alignas(128) __shared__ int s_suffix[RADIX + 1];
  alignas(128) __shared__ int s_threshold_bin;

  auto& s_gathered = s_histogram_buf[2];

  auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank();
  const int tid = threadIdx.x;
  const int kClusters = topk_split_kv_v2::kClusterSize;
  const int kBlock = kThreadsPerBlock;

#if TOPK_TRACE_REFINE_ON
  unsigned long long rt0 = 0, rt1 = 0;
  unsigned long long acc_hist = 0, acc_sync = 0, acc_gather = 0, acc_suffix = 0;
  const bool rprof = (rank == 0 && tid == 0);
  if (rprof) rt0 = TOPK_TRACE_NOW();
#endif

  if (total_loaded <= remainder) {
    // Defensive: every candidate is needed (the histogram invariant keeps
    // this unreachable for a valid first round).
    if (rank == 0) {
      for (int i = tid; i < remainder; i += blockDim.x) {
        out_tail[i] = (i < total_loaded) ? cand_idx[i] : -1;
      }
    }
    return;
  }

  // Radix-select the exact 32-bit monotonic key crossing.  `prefix` is the
  // resolved key prefix; after an early exact fill its low bits are set to the
  // top of the excluded bin so `key > prefix` selects the right set.
  const int threshold_bin = g_meta[0];
  const unsigned int lo_key =
      topk_common::ordered_float(static_cast<float>(threshold_bin));
  const unsigned int hi_key =
      topk_common::ordered_float(static_cast<float>(threshold_bin + 1)) - 1u;
  int start_byte = 0;
  while (start_byte < 4) {
    const int shift = 24 - 8 * start_byte;
    if (((lo_key >> shift) & 0xFFu) != ((hi_key >> shift) & 0xFFu)) {
      break;
    }
    ++start_byte;
  }
  unsigned int prefix = 0;
  if (start_byte > 0 && start_byte < 4) {
    prefix = lo_key & ~((1u << (32 - 8 * start_byte)) - 1u);
  }
  int remaining = remainder;

  for (int pass = start_byte; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const unsigned int match_shift = static_cast<unsigned int>(shift + 8);
#if TOPK_TRACE_REFINE_ON
    unsigned long long pass_t = 0;
    if (rprof) pass_t = TOPK_TRACE_NOW();
#endif

    // Alternate the local histogram buffer between passes; the cluster.sync
    // in pass p+1 already orders all pass-p reads before pass p+2 can
    // overwrite the buffer, so no end-of-pass barrier is needed.
    int* s_histogram = s_histogram_buf[pass & 1];
    for (int b = tid; b < RADIX; b += kThreadsPerBlock) {
      s_histogram[b] = 0;
    }
    if (tid == 0) {
      s_threshold_bin = 0;
    }
    __syncthreads();

    for (int i = rank * kBlock + tid; i < total_loaded;
         i += kClusters * kBlock) {
      const unsigned int key = topk_common::ordered_float(cand_val[i]);
      bool match = true;
      if (pass > start_byte) {
        match = ((key >> match_shift) == (prefix >> match_shift));
      }
      if (match) {
        topk_common::hist_inc(&s_histogram[(key >> shift) & 0xFF]);
      }
    }
    __syncthreads();

    // Existing cluster NoC all-gather (same pattern as
    // `topk_kernel_cluster_radix_noc<8>`): one cluster.sync, every block sums
    // all 8 DSMEM histograms locally.  No rank-0 broadcast round trip.
    cluster.sync();
#if TOPK_TRACE_REFINE_ON
    if (rprof) {
      const unsigned long long t = TOPK_TRACE_NOW();
      acc_hist += t - pass_t;
      pass_t = t;
    }
#endif
    // Reduce the eight local histograms into rank 0, then broadcast rank 0's
    // 256 bins through DSMEM.  This replaces the previous 8x redundant
    // all-gather (8 blocks x 8 ranks x 256 bins) with 7 x 256 reduce reads
    // plus 8 x 256 broadcast reads.
    if (rank == 0) {
      for (int b = tid; b < RADIX; b += kBlock) {
        int sum = s_histogram[b];
#pragma unroll
        for (int r = 1; r < kClusters; ++r) {
          int* other = cluster.map_shared_rank(&s_histogram[0], r);
          sum += other[b];
        }
        s_histogram[b] = sum;
      }
    }
    cluster.sync();
    int* head_hist = cluster.map_shared_rank(&s_histogram[0], 0);
    for (int b = tid; b < RADIX; b += kBlock) {
      s_gathered[b] = head_hist[b];
    }
    __syncthreads();
#if TOPK_TRACE_REFINE_ON
    if (rprof) {
      const unsigned long long t = TOPK_TRACE_NOW();
      acc_gather += t - pass_t;
      pass_t = t;
    }
#endif

    if (tid < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_gathered, s_suffix, tid);
    }
    __syncthreads();

    if (tid < RADIX) {
      if (s_suffix[tid] > remaining && s_suffix[tid + 1] <= remaining) {
        ::atomicExch(&s_threshold_bin, tid);
      }
    }
    __syncthreads();

#if TOPK_TRACE_REFINE_ON
    if (rprof) {
      const unsigned long long t = TOPK_TRACE_NOW();
      acc_suffix += t - pass_t;
    }
#endif
    const int bin = s_threshold_bin;
    const int next_remaining = remaining - s_suffix[bin + 1];
    prefix |= static_cast<unsigned int>(bin) << shift;

    if (next_remaining == 0) {
      // count(byte > bin) == remaining: exclude the whole bin.
      prefix |= (1u << shift) - 1u;
      remaining = 0;
      break;
    }
    remaining = next_remaining;
  }

  const unsigned int threshold_key = prefix;
  const int tie_quota = remaining;  // 0 when an early exact fill happened
#if TOPK_TRACE_REFINE_ON
  if (rprof) rt1 = TOPK_TRACE_NOW();
#endif

  if (tid == 0) {
    g_meta[3] = 0;  // output position
    g_meta[4] = 0;  // tie position
  }
  cluster.sync();

  const int lane = tid % WARP_SIZE;
  const int stride = kClusters * kBlock;
  const int n_iters = (total_loaded + stride - 1) / stride;
  for (int it = 0; it < n_iters; ++it) {
    const int i = it * stride + rank * kBlock + tid;
    const bool active = (i < total_loaded);
    const unsigned int key =
        active ? topk_common::ordered_float(cand_val[i]) : 0u;

    const bool gt = active && (key > threshold_key);
    const unsigned int gt_mask = __ballot_sync(FULL_MASK, gt);
    if (gt_mask != 0) {
      const int leader = __ffs(gt_mask) - 1;
      int base = 0;
      if (lane == leader) {
        base = atomicAdd(&g_meta[3], __popc(gt_mask));
      }
      base = __shfl_sync(FULL_MASK, base, leader);
      if (gt) {
        const int pos = base + __popc(gt_mask & ((1u << lane) - 1u));
        if (pos < TopK) {
          out_tail[pos] = cand_idx[i];
        }
      }
    }

    const bool eq = active && (key == threshold_key) && (tie_quota > 0);
    const unsigned int eq_mask = __ballot_sync(FULL_MASK, eq);
    if (eq_mask != 0) {
      const int leader = __ffs(eq_mask) - 1;
      int tie = 0;
      if (lane == leader) {
        tie = atomicAdd(&g_meta[4], __popc(eq_mask));
      }
      tie = __shfl_sync(FULL_MASK, tie, leader);
      if (eq) {
        const int my_tie = tie + __popc(eq_mask & ((1u << lane) - 1u));
        if (my_tie < tie_quota) {
          const int pos = atomicAdd(&g_meta[3], 1);
          if (pos < TopK) {
            out_tail[pos] = cand_idx[i];
          }
        }
      }
    }
  }
  cluster.sync();
#if TOPK_TRACE_REFINE_ON
  if (rprof) {
    const unsigned long long rt2 = TOPK_TRACE_NOW();
    printf("[v2traceB] start=%d select=%.2f (hist=%.2f sync=%.2f gather=%.2f suffix=%.2f) "
           "emit=%.2f total=%.2f rem=%d\n",
           start_byte, (rt1 - rt0) / 1000.0, acc_hist / 1000.0,
           acc_sync / 1000.0, acc_gather / 1000.0, acc_suffix / 1000.0,
           (rt2 - rt1) / 1000.0, (rt2 - rt0) / 1000.0, remainder);
  }
#endif
}


// ---------------------------------------------------------------------------
// Single-CTA exact refinement for the boundary candidate slab.
//
// The v2 candidate slab is only ~2.25*K entries.  A 512-thread CTA scans it
// in a handful of iterations; this is cheaper than the 8-CTA NoC reduce +
// broadcast because it removes every cluster.sync() and DSMEM gather.
// ---------------------------------------------------------------------------
template <int TopK>
__device__ void refine_slab_single_cta(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    int threshold_bin,
    int total_loaded,
    int remainder,
    int* s_hist_part) {
  // Reuse the phase-A per-warp partial buffer (8 x 256 ints).  Declaring a
  // second copy here would push the kernel over the 48-block cooperative
  // occupancy limit on GB10.
  constexpr int kPartials = 8;
  __shared__ int s_histogram_buf[2][RADIX];
  __shared__ int s_suffix[RADIX + 1];
  __shared__ int s_threshold_bin;
  __shared__ int s_out_pos;
  __shared__ int s_tie_pos;

  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;
  const int kBlock = kThreadsPerBlock;
#if TOPK_TRACE_REFINE_ON
  unsigned long long r0 = 0, r1 = 0, r2 = 0;
  const bool rprof = (tid == 0);
  if (rprof) r0 = TOPK_TRACE_NOW();
#endif

  // Reuse the exact 32-bit monotonic-key radix selection from the cluster
  // version.  `prefix` is the resolved key prefix; after an early exact fill
  // its low bits are set to exclude the whole threshold bin.
  const unsigned int lo_key =
      topk_common::ordered_float(static_cast<float>(threshold_bin));
  const unsigned int hi_key =
      topk_common::ordered_float(static_cast<float>(threshold_bin + 1)) - 1u;
  int start_byte = 0;
  while (start_byte < 4) {
    const int shift = 24 - 8 * start_byte;
    if (((lo_key >> shift) & 0xFFu) != ((hi_key >> shift) & 0xFFu)) {
      break;
    }
    ++start_byte;
  }
  unsigned int prefix = 0;
  if (start_byte > 0 && start_byte < 4) {
    prefix = lo_key & ~((1u << (32 - 8 * start_byte)) - 1u);
  }
  int remaining = remainder;

  for (int pass = start_byte; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const unsigned int match_shift = static_cast<unsigned int>(shift + 8);
    int* s_histogram = s_histogram_buf[pass & 1];
    for (int i = tid; i < kPartials * RADIX; i += kBlock) {
      s_hist_part[i] = 0;
    }
    if (tid == 0) {
      s_threshold_bin = 0;
    }
    __syncthreads();

    for (int i = tid; i < total_loaded; i += kBlock) {
      const unsigned int key = topk_common::ordered_float(cand_val[i]);
      const bool match =
          (pass == start_byte)
              ? true
              : ((key >> match_shift) == (prefix >> match_shift));
      if (match) {
        topk_common::hist_inc(
            &s_hist_part[(warp & (kPartials - 1)) * RADIX
                         + ((key >> shift) & 0xFF)]);
      }
    }
    __syncthreads();

    // Collapse the per-warp partials before the suffix scan, matching the
    // phase-A histogram pipeline and removing shared-atomic contention from
    // the small candidate slab.
    for (int b = tid; b < RADIX; b += kBlock) {
      int sum = 0;
#pragma unroll
      for (int h = 0; h < kPartials; ++h) {
        sum += s_hist_part[h * RADIX + b];
      }
      s_histogram[b] = sum;
    }
    __syncthreads();

    if (tid < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_histogram, s_suffix, tid);
    }
    __syncthreads();

    if (tid < RADIX) {
      if (s_suffix[tid] > remaining && s_suffix[tid + 1] <= remaining) {
        ::atomicExch(&s_threshold_bin, tid);
      }
    }
    __syncthreads();

    const int bin = s_threshold_bin;
    const int next_remaining = remaining - s_suffix[bin + 1];
    prefix |= static_cast<unsigned int>(bin) << shift;
    if (next_remaining == 0) {
      prefix |= (1u << shift) - 1u;
      remaining = 0;
      break;
    }
    remaining = next_remaining;
  }

#if TOPK_TRACE_REFINE_ON
  if (rprof) r1 = TOPK_TRACE_NOW();
#endif
  const unsigned int threshold_key = prefix;
  const int tie_quota = remaining;
  if (tid == 0) {
    s_out_pos = 0;
    s_tie_pos = 0;
  }
  __syncthreads();

  for (int base = 0; base < total_loaded; base += kBlock) {
    const int i = base + tid;
    const bool active = i < total_loaded;
    const unsigned int key =
        active ? topk_common::ordered_float(cand_val[i]) : 0u;

    const bool gt = active && (key > threshold_key);
    const unsigned int gt_mask = __ballot_sync(FULL_MASK, gt);
    if (gt_mask != 0) {
      const int leader = __ffs(gt_mask) - 1;
      int pos_base = 0;
      if (lane == leader) {
        pos_base = atomicAdd(&s_out_pos, __popc(gt_mask));
      }
      pos_base = __shfl_sync(FULL_MASK, pos_base, leader);
      if (gt) {
        const int pos =
            pos_base + __popc(gt_mask & ((1u << lane) - 1u));
        if (pos < remainder) {
          out_tail[pos] = cand_idx[i];
        }
      }
    }

    const bool eq = active && (key == threshold_key) && (tie_quota > 0);
    const unsigned int eq_mask = __ballot_sync(FULL_MASK, eq);
    if (eq_mask != 0) {
      const int leader = __ffs(eq_mask) - 1;
      int tie = 0;
      if (lane == leader) {
        tie = atomicAdd(&s_tie_pos, __popc(eq_mask));
      }
      tie = __shfl_sync(FULL_MASK, tie, leader);
      if (eq) {
        const int my_tie = tie + __popc(eq_mask & ((1u << lane) - 1u));
        if (my_tie < tie_quota) {
          const int pos = atomicAdd(&s_out_pos, 1);
          if (pos < remainder) {
            out_tail[pos] = cand_idx[i];
          }
        }
      }
    }
  }
  __syncthreads();
#if TOPK_TRACE_REFINE_ON
  if (rprof) {
    r2 = TOPK_TRACE_NOW();
    printf("[v2traceS] select=%.2f emit=%.2f total=%.2f rem=%d n=%d\n",
           (r1 - r0) / 1000.0, (r2 - r1) / 1000.0, (r2 - r0) / 1000.0,
           remainder, total_loaded);
  }
#endif
}


// ---------------------------------------------------------------------------
// Replicated-select / parallel-emit refinement.
//
// All eight head-cluster CTAs compute the same radix threshold from the whole
// candidate slab (the select is tiny, so replication is cheaper than a DSMEM
// gather).  Each CTA then owns a disjoint candidate slice.  A single
// cluster.sync exchanges the eight per-CTA gt/eq counts; each CTA derives its
// output offset and writes its slice.
// ---------------------------------------------------------------------------
template <int TopK, bool SampledRefine>
__device__ void refine_slab_parallel(
    const float* cand_val,
    const int* cand_idx,
    int* out_tail,
    int threshold_bin,
    int tau_hi24,
    int total_loaded,
    int remainder,
    int* s_hist_part,
    int* g_meta,
    int rank,
    int kClusters,
    int kBlock) {
  constexpr int kPartials = 8;
  __shared__ int s_histogram_buf[2][RADIX];
  __shared__ int s_suffix[RADIX + 1];
  __shared__ int s_threshold_bin;

  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;
#if TOPK_TRACE_REFINE_ON
  unsigned long long r0 = 0, r1 = 0, r2 = 0;
  const bool rprof = (rank == 0 && tid == 0);
  if (rprof) r0 = TOPK_TRACE_NOW();
#endif

  unsigned int threshold_key = 0;
  int tie_quota = 0;
  bool have_threshold = false;
  if constexpr (SampledRefine) {
    // Round 1: 24-bit delta histogram over the sampled candidates.
    int* s_histogram = s_histogram_buf[0];
    for (int b = tid; b < RADIX; b += kBlock) {
      s_histogram[b] = 0;
    }
    __syncthreads();
    for (int i = tid; i < total_loaded; i += kBlock) {
      const unsigned int key = topk_common::ordered_float(cand_val[i]);
      int d = static_cast<int>(key >> 8) - tau_hi24;
      if (d < 0) continue;
      if (d >= RADIX) d = RADIX - 1;
      topk_common::hist_inc(&s_histogram[d]);
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_histogram, s_suffix, tid);
    }
    __syncthreads();

    const int d_found = sample_find_bin(s_suffix, remainder - 1);
    if (d_found >= 0 && d_found < RADIX - 1) {
      const int prefix24 = tau_hi24 + d_found;
      const int rem = remainder - s_suffix[d_found + 1];

      // Round 2: low byte inside the crossing 24-bit prefix.
      for (int b = tid; b < RADIX; b += kBlock) {
        s_histogram[b] = 0;
      }
      __syncthreads();
      for (int i = tid; i < total_loaded; i += kBlock) {
        const unsigned int key = topk_common::ordered_float(cand_val[i]);
        if (static_cast<int>(key >> 8) == prefix24) {
          topk_common::hist_inc(&s_histogram[key & 0xFF]);
        }
      }
      __syncthreads();
      if (tid < WARP_SIZE) {
        topk_common::warp_suffix_sum_256(s_histogram, s_suffix, tid);
      }
      __syncthreads();

      const int b_found = sample_find_bin(s_suffix, rem - 1);
      if (b_found >= 0) {
        threshold_key =
            (static_cast<unsigned int>(prefix24) << 8) | b_found;
        tie_quota = rem - s_suffix[b_found + 1];
        have_threshold = true;
      }
    }
  }

  if (!have_threshold) {
    // Generic exact select: coarse-bin high bytes (full path) or all four
    // bytes (sampled delta window too wide).  Also the correctness backstop
    // for the sampled fast path.
    const unsigned int lo_key =
        topk_common::ordered_float(static_cast<float>(threshold_bin));
    const unsigned int hi_key =
        topk_common::ordered_float(static_cast<float>(threshold_bin + 1)) - 1u;
    int start_byte = 0;
    while (start_byte < 4) {
      const int shift = 24 - 8 * start_byte;
      if (((lo_key >> shift) & 0xFFu) != ((hi_key >> shift) & 0xFFu)) {
        break;
      }
      ++start_byte;
    }
    unsigned int prefix = 0;
    if (start_byte > 0 && start_byte < 4) {
      prefix = lo_key & ~((1u << (32 - 8 * start_byte)) - 1u);
    }
    int remaining = remainder;

    for (int pass = start_byte; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      const unsigned int match_shift = static_cast<unsigned int>(shift + 8);
      int* s_histogram = s_histogram_buf[pass & 1];
      for (int i = tid; i < kPartials * RADIX; i += kBlock) {
        s_hist_part[i] = 0;
      }
      if (tid == 0) {
        s_threshold_bin = 0;
      }
      __syncthreads();

      for (int i = tid; i < total_loaded; i += kBlock) {
        const unsigned int key = topk_common::ordered_float(cand_val[i]);
        const bool match =
            (pass == start_byte)
                ? true
                : ((key >> match_shift) == (prefix >> match_shift));
        if (match) {
          topk_common::hist_inc(
              &s_hist_part[(warp & (kPartials - 1)) * RADIX
                           + ((key >> shift) & 0xFF)]);
        }
      }
      __syncthreads();

      for (int b = tid; b < RADIX; b += kBlock) {
        int sum = 0;
#pragma unroll
        for (int h = 0; h < kPartials; ++h) {
          sum += s_hist_part[h * RADIX + b];
        }
        s_histogram[b] = sum;
      }
      __syncthreads();

      if (tid < WARP_SIZE) {
        topk_common::warp_suffix_sum_256(s_histogram, s_suffix, tid);
      }
      __syncthreads();

      if (tid < RADIX) {
        if (s_suffix[tid] > remaining && s_suffix[tid + 1] <= remaining) {
          ::atomicExch(&s_threshold_bin, tid);
        }
      }
      __syncthreads();

      const int bin = s_threshold_bin;
      const int next_remaining = remaining - s_suffix[bin + 1];
      prefix |= static_cast<unsigned int>(bin) << shift;
      if (next_remaining == 0) {
        prefix |= (1u << shift) - 1u;
        remaining = 0;
        break;
      }
      remaining = next_remaining;
    }
    threshold_key = prefix;
    tie_quota = remaining;
  }

#if TOPK_TRACE_REFINE_ON
  if (rprof) r1 = TOPK_TRACE_NOW();
#endif

  // Emit this CTA's disjoint slice with warp-aggregated global atomics.
  // rank 0 reset g_meta[3]/[4] before the arrival cluster.sync.
  const int slice_begin = rank * kBlock;
  const int stride = kClusters * kBlock;
  for (int base = slice_begin; base < total_loaded; base += stride) {
    const int i = base + tid;
    const bool active = i < total_loaded;
    const unsigned int key =
        active ? topk_common::ordered_float(cand_val[i]) : 0u;

    const bool gt = active && (key > threshold_key);
    const unsigned int gt_mask = __ballot_sync(FULL_MASK, gt);
    if (gt_mask != 0) {
      const int leader = __ffs(gt_mask) - 1;
      int base_pos = 0;
      if (lane == leader) {
        base_pos = atomicAdd(&g_meta[3], __popc(gt_mask));
      }
      base_pos = __shfl_sync(FULL_MASK, base_pos, leader);
      if (gt) {
        const int pos =
            base_pos + __popc(gt_mask & ((1u << lane) - 1u));
        if (pos < remainder) {
          out_tail[pos] = cand_idx[i];
        }
      }
    }

    const bool eq = active && (key == threshold_key) && (tie_quota > 0);
    const unsigned int eq_mask = __ballot_sync(FULL_MASK, eq);
    if (eq_mask != 0) {
      const int leader = __ffs(eq_mask) - 1;
      int tie = 0;
      if (lane == leader) {
        tie = atomicAdd(&g_meta[4], __popc(eq_mask));
      }
      tie = __shfl_sync(FULL_MASK, tie, leader);
      if (eq) {
        const int my_tie = tie + __popc(eq_mask & ((1u << lane) - 1u));
        if (my_tie < tie_quota) {
          const int pos = atomicAdd(&g_meta[3], 1);
          if (pos < remainder) {
            out_tail[pos] = cand_idx[i];
          }
        }
      }
    }
  }
  __syncthreads();

#if TOPK_TRACE_REFINE_ON
  if (rprof) {
    r2 = TOPK_TRACE_NOW();
    printf("[v2traceS] select=%.2f emit=%.2f total=%.2f rem=%d n=%d\n",
           (r1 - r0) / 1000.0, (r2 - r1) / 1000.0, (r2 - r0) / 1000.0,
           remainder, total_loaded);
  }
#endif
}

}  // namespace topk_split_kv_v2

#endif  // ENABLE_HOPPER
