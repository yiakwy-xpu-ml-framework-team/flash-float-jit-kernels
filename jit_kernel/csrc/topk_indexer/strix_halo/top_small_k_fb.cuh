// SPDX-License-Identifier: Apache-2.0
// Fused small-k top-k, one CTA per row: 1 <= B <= 32, 0 < L <= 200000,
// k in {512, 1024, 2048}.  One algorithm, one kernel symbol, one LDS budget.
//
// Algorithm (identical for every k; only the compile-time sizes differ):
//   1. one full-row histogram of the top 12 bits of the raw monotonic fp32 key
//      (`ordered_float(v) >> 20`, 4096 bins) in LDS.  No row max / sub / clamp
//      pass and no float->half conversion.
//   2. a 2-level threshold search over those bins (256 bucket sums -> the
//      one-wave 256-bin suffix scan -> a 16-bin suffix inside the bucket).
//   3. one full-row collect pass: everything above the threshold bin is emitted
//      into `out`, the boundary bucket is kept as packed
//      (ordered-key << 32 | index) uint64 candidates in LDS (2 * 3072 = 48 KiB
//      ping-pong) and, past that capacity, in the per-row global spill so the
//      selection stays exact for any distribution.
//   4. three residual rounds over the candidates - key bits 19..12 (radix 256),
//      11..4 (radix 256) and 3..0 (radix 16).  The next round's histogram is
//      accumulated by the current round's filter pass, and a round is skipped
//      entirely when the remaining slots cover every candidate (`rem >= nn`).
//      Exact 32-bit ties fill the last slots.
//   5. `Sorted`: the selected (value, index) pairs are ordered by an in-kernel
//      bitonic sort (TopK <= blockDim, i.e. k = 512/1024).  `Sorted == false`
//      compiles the sort out.  k=2048 sorted is not offered (2048 > blockDim).
//
// `if constexpr` appears only for the compile-time sizing (candidate values are
// uint64 for every k) and for the sorted/unsorted epilogue; there is no second
// algorithm and no k-specific body.
//
// The portable helpers live in `topk_common.cuh` (suffix scan, keys, bitonic
// sort) plus `naive_topk_cuda` for the L <= TopK identity selection.
//
// On gfx1151, top_small_k caches L keys in LDS (~144 KiB at L=16384), which
// exceeds the 64 KiB LDS budget, so this long-row sibling keeps LDS fixed at
// 48 KiB dynamic and spills only boundary candidates to HBM.  Long few-row
// k=2048 rows are declined by the host dispatcher and take the harnessed row
// split (strix_halo/topk_harnessed_fb.cuh) instead.
//
// Design alternatives that were implemented and measured on this box (the
// retired two-body version is kept out-of-tree as top_small_k_fb_ref.cuh):
//
//   stage        default here                      alternative measured
//   coarse key   12-bit int, 4096 bins, 3 rounds   8-bit fp16 top byte +
//                                                  256 bins + 4 rounds
//   histogram    1 x 4096 + plain LDS atomic       32 x 256 wave-private +
//                                                  cross-wave reduction
//   candidates   packed (key,index) u64 in LDS      u32 index in LDS and a
//               2 x 3072, overflow to g_row         score[idx] gather/round
//   overflow     g_row only when n > 3072          every candidate written to
//                                                  g_row unconditionally
//   sorted       in-kernel bitonic (k<=1024)       no sorted for k=2048
//
// The 12-bit path is the default: in the measured matrix it is 5-30% faster
// for k=512/1024 (median 1.05-1.06x, up to 1.42x on many-row/residual cases),
// neutral-to-faster for k=2048, and the packed candidates remove the random
// gather.  The 8-bit fp16 mapping was faster only on a few B=1/B=8 sorted
// rows (2-5%); not enough to justify a second body or a runtime split.
// The histogram comment in the body records why one 4096-bin copy beats the
// 32 wave-private 256-bin layout once the key is 12 bits.
//
// Shape note: on very short rows (B>1, L <= 4096) the 12-bit prologue (4096-bin
// init + 2-level 256+16 threshold) costs 8-11% more than the old 256-bin path;
// the per-element savings only take over as L grows (L >= 16384, and clearly at
// L >= 65536).  A B=1, L=1024 row is ~10 us and a 5-iteration burst can jitter
// 0.011-0.020 ms; use >=100 iterations for those rows.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <cstdint>
#include <stdexcept>

#include "hip_compat.cuh"
#include "topk_common.cuh"
#include "topk_trace_macros.h"

namespace amdgpu {

constexpr int kSmallKFbMaxL = 200000;
constexpr int kSmallKFbMaxB = 32;
constexpr int kSmallKFbThreads = 1024;
constexpr int kSmallKFbRadix = topk_common::kRadix;
constexpr int kSmallKFbWarpSize = topk_common::kWarpSize;

// Keep the algorithm's familiar names local to this namespace.
constexpr int RADIX = kSmallKFbRadix;
constexpr int WARP_SIZE = kSmallKFbWarpSize;

static_assert(kSmallKFbThreads % WARP_SIZE == 0, "CTA must be whole waves");

// 12-bit coarse key: sign + 8 exponent + 3 mantissa bits of the monotonic fp32
// key, kept as 4096 LDS bins (16 KiB, aliased with the candidate arena).
constexpr int kSmallKFbCoarseBins = 4096;
constexpr int kSmallKFbCoarseBuckets = 256;      // 4096 = 256 x 16
constexpr int kSmallKFbCoarseBucketWidth = 16;
// Residual rounds after the coarse key: bits 19..12, 11..4 (radix 256) and
// 3..0 (radix 16).
constexpr int kSmallKFbRefineRounds = 3;

static_assert(kSmallKFbCoarseBins ==
                  kSmallKFbCoarseBuckets * kSmallKFbCoarseBucketWidth,
              "");

// Candidate capacity per ping-pong LDS buffer.  n > cap (a boundary bucket
// wider than 3072) takes the exact global-spill path.  The old
// TOPK_2048_LDS_CAP name is kept as an alias for existing tuning scripts.
#ifndef TOPK_SMALLK_LDS_CAP

#ifdef TOPK_2048_LDS_CAP
#define TOPK_SMALLK_LDS_CAP TOPK_2048_LDS_CAP
#else
#define TOPK_SMALLK_LDS_CAP 3072
#endif // TOPK_2048_LDS_CAP

#endif // TOPK_SMALLK_LDS_CAP

constexpr int kSmallKFbLdsCap = TOPK_SMALLK_LDS_CAP;

static_assert(kSmallKFbCoarseBins * (int)sizeof(int) <=
                  2 * kSmallKFbLdsCap * (int)sizeof(uint64_t),
              "the histogram must alias the candidate arena");

constexpr size_t small_k_fb_smem_bytes() {
  const size_t cand = 2ull * kSmallKFbLdsCap * sizeof(uint64_t);  // 48 KiB
  const size_t hist = (size_t)kSmallKFbCoarseBins * sizeof(int);  // 16 KiB
  const size_t sortmax = (size_t)kSmallKFbThreads * sizeof(uint64_t);  // 8 KiB
  size_t m = cand > hist ? cand : hist;
  if (sortmax > m) m = sortmax;
  return m;
}

// Persistent candidate overflow buffer: grow-only, process-level global, sliced by row.
// Each entry is (ordered-key << 32) | index, so the large-bucket refinement
// reads this buffer coalesced instead of random gathering score[idx].  The buffer is allocated
// lazily on the first call and reused (grow-only) afterwards.  
// 
// HipMalloc is not capturable, so callers must warm this path before CUDA/HIP graph capture;
// allocation must never happen during capture.   
// 
// Each row uses 2 * width entries; row b owns the [b*2*width, (b+1)*2*width) slice.
inline uint64_t* small_k_fb_candidate_workspace(int B, int width) {
  static uint64_t* ws = nullptr;
  static size_t cap = 0;
  const size_t need = 2ull * (size_t)B * (size_t)width;
  if (need > cap) {
    if (ws != nullptr) {
      hipFree(ws);
      ws = nullptr;
      cap = 0;
    }
    if (hipMalloc(reinterpret_cast<void**>(&ws), need * sizeof(uint64_t)) !=
        hipSuccess) {
      throw std::runtime_error("small_k_fb topk: candidate workspace allocation failed");
    }
    cap = need;
  }
  return ws;
}

__device__ __forceinline__ uint64_t pack_key_idx(uint32_t ord, int idx) {
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint32_t>(idx);
}

// One-wave inclusive suffix sum over the 256-bin histogram with the
// "suffix[bin] > target && suffix[bin+1] <= target" selection fused in
// registers: 
//  - no second LDS pass, 
//  - no extra block barrier, 
// and the count strictly above the selected bin (suffix[bin+1]) comes out for free：
//   bin   = selected bin, or -1 when the whole histogram fits (defensive).
//   above = suffix[bin+1].
__device__ __forceinline__ void warp_suffix_threshold_256(
    const int* __restrict__ hist, int target, int lane, int& bin, int& above) {
  constexpr int kBins = topk_common::kRadix / topk_common::kWarpSize;
  static_assert(topk_common::kRadix % topk_common::kWarpSize == 0, "radix");
  int loc[kBins];
#pragma unroll
  for (int j = 0; j < kBins; ++j) loc[j] = hist[lane * kBins + j];

  int within[kBins];
  int acc = 0;
#pragma unroll
  for (int j = kBins - 1; j >= 0; --j) {
    acc += loc[j];
    within[j] = acc;
  }
  const int lane_total = acc;

  int x = lane_total;
#pragma unroll
  for (int off = 1; off < topk_common::kWarpSize; off <<= 1) {
    const int t = topk_common::shfl_down(x, off);
    if (lane + off < topk_common::kWarpSize) x += t;
  }
  const int excl = x - lane_total;  // sum of every lane above this one

  int my_bin = -1;
  int my_above = 0;
#pragma unroll
  for (int j = 0; j < kBins; ++j) {
    const int suf_here = within[j] + excl;
    // suffix of the *next* bin: the following slot in this lane, or `excl`
    // itself when this lane holds the last bin of the range.
    const int suf_next = (j + 1 < kBins) ? within[j + 1] + excl : excl;
    if (suf_here > target && suf_next <= target) {
      my_bin = lane * kBins + j;
      my_above = suf_next;
    }
  }
  // Exactly one bin can match; fold the hit to lane 0 (no-op otherwise).
#pragma unroll
  for (int off = 1; off < topk_common::kWarpSize; off <<= 1) {
    const int ob = topk_common::shfl_xor(my_bin, off);
    const int oa = topk_common::shfl_xor(my_above, off);
    if (ob >= 0 && (my_bin < 0 || ob < my_bin)) {
      my_bin = ob;
      my_above = oa;
    }
  }
  bin = my_bin;
  above = my_above;
}

// ---------------------------------------------------------------------------
// The single body.  `TopK` is the padded bucket (512, 1024 or 2048) and only
// sizes things at compile time; `Sorted` adds the final bitonic sort.
// ---------------------------------------------------------------------------
template <int TopK, bool Sorted>
__device__ __forceinline__ void topk_small_k_fb_body(
    FastTopKParams params,
    float* __restrict__ values_base,
    uint64_t* __restrict__ g_cand) {
  static_assert(!Sorted || TopK <= kSmallKFbThreads,
                "sorted output needs TopK <= blockDim (k=2048 unsupported)");
  const auto& [input, row_starts, indices, lengths, input_stride] = params;
  const int bid = blockIdx.x;
  const int length = lengths[bid];
  const int row_start = row_starts == nullptr ? 0 : row_starts[bid];
  int32_t* __restrict__ out = indices + (size_t)bid * TopK;
  const float* __restrict__ score =
      input + (size_t)bid * input_stride + row_start;
  uint64_t* __restrict__ g_row =
      g_cand + (size_t)bid * 2 * (size_t)input_stride;
  float* __restrict__ values =
      values_base == nullptr ? nullptr : values_base + (size_t)bid * TopK;
  const int tx = threadIdx.x;
  constexpr int BLOCK = kSmallKFbThreads;
  constexpr int BINS = kSmallKFbCoarseBins;
  constexpr int BUCKETS = kSmallKFbCoarseBuckets;
  constexpr int BUCKET_WIDTH = kSmallKFbCoarseBucketWidth;
  constexpr int ROUNDS = kSmallKFbRefineRounds;
  constexpr int CAP = kSmallKFbLdsCap;
  constexpr int kBinsPerLane = RADIX / WARP_SIZE;
  const int lane = tx & (WARP_SIZE - 1);
  __shared__ int s_hist[RADIX];  // bucket sums, then refine histograms
  __shared__ int s_th_coarse;
  __shared__ int s_above_bucket;
  __shared__ int s_th_refine;
  __shared__ int s_num;
  __shared__ int s_next;
  __shared__ int s_fill;
  __shared__ int s_emit;
  __shared__ int s_ties;
  extern __shared__ __align__(16) uint32_t s_arena_u32[];
  int* s_hist12 = reinterpret_cast<int*>(s_arena_u32);  // 4096 bins, 16 KiB
  uint64_t* s_cand0 = reinterpret_cast<uint64_t*>(s_arena_u32);
  uint64_t* s_cand1 = s_cand0 + CAP;

  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);

  // ---------------------------------------------------------------------
  // [1] Short row / sorted selection.
  //     L <= TopK is the identity permutation, so native_topk_cuda is enough
  //     (the same helper the short-row top_small_k.cuh uses).  Sorted output
  //     is a separate concern: the in-kernel bitonic sort below orders the
  //     selected (value, index) pairs; k=2048 sorted is declined by the host
  //     launcher because TopK > blockDim.
  // ---------------------------------------------------------------------
  if (length <= TopK) {
    if constexpr (!Sorted) {
      naive_topk_cuda(score, out, length, TopK);
      if (values != nullptr) {
        for (int i = tx; i < TopK; i += BLOCK) {
          const int idx = out[i];
          values[i] = idx >= 0 ? score[idx] : -INFINITY;
        }
      }
      return;
    } else {
      uint64_t* s_sort = reinterpret_cast<uint64_t*>(s_arena_u32);
      uint64_t v = ~0ull;
      if (tx < length) {
        const uint32_t ord = topk_common::ordered_float(score[tx]);
        v = (static_cast<uint64_t>(~ord) << 32) | static_cast<uint32_t>(tx);
      }

      if (tx < TopK) { 
        s_sort[tx] = v; 
      }
      __syncthreads();

      topk_common::bitonic_sort_u64<(uint32_t)TopK>(s_sort);

      if (tx < TopK) {
        const uint32_t idx = static_cast<uint32_t>(s_sort[tx]);
        const bool valid = idx < static_cast<uint32_t>(length);
        out[tx] = valid ? static_cast<int32_t>(idx) : -1;
        if (values != nullptr) {
          values[tx] = valid
              ? topk_common::unordered_float(
                    ~static_cast<uint32_t>(s_sort[tx] >> 32))
              : -INFINITY;
        }
      }
      return;
    }
  }

  // ---------------------------------------------------------------------
  // [2] Full-row scan.  float4 body plus a scalar prologue/tail; identical for
  //     every k.  Both the coarse histogram and the collect pass use it, so
  //     the two streaming passes have the same access pattern.
  // ---------------------------------------------------------------------
  auto for_each_score = [&](auto&& body) {
    const bool aligned = (reinterpret_cast<uintptr_t>(score) & 0xF) == 0;
    const int nvec = aligned ? (length >> 2) : 0;
    if (aligned) {
      const float4* s4 = reinterpret_cast<const float4*>(score);
#pragma unroll 2
      for (int i = tx; i < nvec; i += BLOCK) {
        const float4 v = s4[i];
        const int base = i << 2;
        body(base, v.x);
        body(base + 1, v.y);
        body(base + 2, v.z);
        body(base + 3, v.w);
      }
    }
    for (int i = (nvec << 2) + tx; i < length; i += BLOCK) {
      body(i, score[i]);
    }
  };

  TOPK_TRACE_BEGIN(total);
  TOPK_STAGE_MARK(0);
  TOPK_TRACE_BEGIN(hist);
  TOPK_STAGE_MARK(1);

  // -------------------------------------------------------------------
  // [3] Coarse key + histogram.
  //     Default: 12-bit integer key `ordered_float(v) >> 20` (sign + 8
  //     exponent + 3 mantissa bits), 4096 LDS bins, 3 residual rounds.
  //     Alternative measured: 8-bit fp16 top byte (topk_common::legacy_non_monotonic::coarse_key_fp16_8),
  //     256 bins, 4 residual rounds.  The 8-bit mapping is cheaper per
  //     element but leaves a much wider boundary bucket; on the measured
  //     matrix it lost 5-30% for k=512/1024 and was neutral for k=2048.
  //
  //     Histogram layout: one 4096-bin copy with plain LDS atomics.  The old
  //     32 wave-private 256-bin copies + cross-wave reduction were faster
  //     when the key was 8 bits and collisions were common; with 4096 bins
  //     the collision rate is low, so the single copy wins on init, reduction
  //     and LDS footprint (16 KiB vs 32 KiB).
  // -------------------------------------------------------------------
  for (int i = tx; i < BINS; i += BLOCK) {
    s_hist12[i] = 0;
  }
  __syncthreads();

  for_each_score([&](int /*idx*/, float v) {
    // Plain per-lane LDS atomic.  The AOT kernel's warp-aggregated
    // `hist_add_aggregated` needs a *per-element* ballot: hoisting the mask
    // out of the loop makes a partial wave count 32 for its single active
    // lane (L not a multiple of 4 * BLOCK), over-counting the histogram and
    // shifting the threshold.  With 4096 bins collisions are rare, so the
    // plain atomic is competitive and much harder to get wrong.
    atomicAdd(&s_hist12[static_cast<int>(topk_common::ordered_float(v) >> 20)],
              1);
  });
  __syncthreads();
  TOPK_TRACE_END(hist);
  TOPK_STAGE_MARK(2);
  TOPK_TRACE_BEGIN(suffix);

  // Bucket sums (256 x 16 bins) then the existing one-wave 256-bin suffix scan
  // to find the bucket, then a 16-bin suffix inside that bucket.
  if (tx < BUCKETS) {
    int total = 0;
#pragma unroll
    for (int j = 0; j < BUCKET_WIDTH; ++j) {
      total += s_hist12[tx * BUCKET_WIDTH + j];
    }
    s_hist[tx] = total;
  }
  __syncthreads();

  if (tx < WARP_SIZE) {
    int th = -1, above = 0;
    warp_suffix_threshold_256(s_hist, TopK, lane, th, above);
    if (lane == 0) {
      s_th_coarse = th < 0 ? 0 : th;
      s_above_bucket = above;
    }
  }
  __syncthreads();

  TOPK_STAGE_MARK(3);  // bucket sums + 256-bin suffix done

  const int bucket = s_th_coarse;
  const int above_bucket = s_above_bucket;
  // 16-bin suffix scan inside the threshold bucket (one wave, lane < 16).
  if (tx < BUCKET_WIDTH) {
    const int* h = s_hist12 + bucket * BUCKET_WIDTH;
    int acc = 0;
    int suf[16];
#pragma unroll
    for (int j = 15; j >= 0; --j) {
      acc += h[j];
      suf[j] = acc;
    }
    const int target = TopK - above_bucket;
    int my_bin = -1;
    int my_above = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int next = (j + 1 < 16) ? suf[j + 1] : 0;
      if (suf[j] > target && next <= target) {
        my_bin = j;
        my_above = next;
      }
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int ob = __shfl_xor(my_bin, off, 16);
      const int oa = __shfl_xor(my_above, off, 16);
      if (ob >= 0 && (my_bin < 0 || ob < my_bin)) {
        my_bin = ob;
        my_above = oa;
      }
    }
    if (tx == 0) {
      s_th_coarse = bucket * BUCKET_WIDTH + (my_bin < 0 ? 0 : my_bin);
      s_above_bucket = above_bucket + my_above;
    }
  }
  __syncthreads();

  TOPK_STAGE_MARK(4);  // 16-bin coarse threshold done

  const int th_coarse = s_th_coarse;  // 12-bit bin
  if (tx < RADIX) s_hist[tx] = 0;     // refine round-0 histogram
  __syncthreads();

  TOPK_TRACE_END(suffix);
  TOPK_TRACE_BEGIN(collect);
  TOPK_STAGE_MARK(5);

  // -------------------------------------------------------------------
  // [4] Collect.  Emit bin > th directly into out; keep bin == th as packed
  //     (ordered-key, index) u64 candidates.  The first kSmallKFbLdsCap go to
  //     LDS and the rest to the per-row g_row spill.
  //
  //     Overflow policy: g_row is written only when p >= CAP.  The retired
  //     8-bit body wrote every boundary candidate to g_row even when it fit in
  //     LDS (so refine could switch between the two representations); that
  //     costs HBM traffic and is not needed here.  n > CAP still refines
  //     directly from g_row, so the result stays exact for any distribution.
  //     The first residual histogram (bits 19..12) is accumulated in this
  //     same pass, removing a full candidate scan from refine.
  // -------------------------------------------------------------------
  if (tx == 0) {
    s_num = 0;
    s_fill = 0;
  }
  __syncthreads();

  for_each_score([&](int idx, float v) {
    const uint32_t ord = topk_common::ordered_float(v);
    const int bin = static_cast<int>(ord >> 20);
    if (bin > th_coarse) {
      const int pos = atomicAdd(&s_fill, 1);
      if (pos < TopK) out[pos] = idx;
    } else if (bin == th_coarse) {
      const int p = atomicAdd(&s_num, 1);
      if (p < CAP) {
        s_cand0[p] = pack_key_idx(ord, idx);
      } else {
        g_row[p] = pack_key_idx(ord, idx);
      }
      topk_common::hist_inc(&s_hist[(ord >> 12) & 0xFF]);
    }
  });
  __syncthreads();

  const int b0 = s_fill;
  int rem = TopK - b0;
  const int n = s_num;
  if (n > CAP) {
    for (int i = tx; i < CAP; i += BLOCK) {
      g_row[i] = s_cand0[i];
    }
    __syncthreads();
  }
  TOPK_TRACE_END(collect);
  TOPK_STAGE_MARK(6);
  TOPK_TRACE_BEGIN(refine);
  TOPK_STAGE_MARK(9);

  // -------------------------------------------------------------------
  // [5] Residual rounds: bits 19..12, 11..4 (radix-256) and 3..0 (radix-16).
  //
  //     Refine-key difference (the main reason this body replaced the old
  //     generic one): the candidate carries its ordered key, so each round
  //     reads a packed u64 from LDS/g_row and never gathers score[idx] from
  //     HBM.  The old u32-index candidate needed two random score[] gathers
  //     per candidate per round (four byte rounds), which made refine latency
  //     bound; the focused trace dropped from ~20.5k to ~9.1k refine ticks at
  //     B=1 L=65536.  The next round's histogram is fused into the current
  //     filter pass, and `rem >= nn` emits the rest without a round.
  // -------------------------------------------------------------------
  {
    uint64_t* buf0 = n <= CAP ? s_cand0 : g_row;
    uint64_t* buf1 = n <= CAP ? s_cand1 : (g_row + input_stride);
    const int cap  = n <= CAP ? CAP : (int)input_stride;
    int nn = n;
    int bb = b0;
    int cur = 0;
    for (int round = 0; round < ROUNDS && rem > 0 && nn > 0; ++round) {
      const int shift = round == 0 ? 12 : (round == 1 ? 4 : 0);
      const int mask = round == 2 ? 0xF : 0xFF;
      const bool last = (round + 1 == ROUNDS);
      TOPK_STAGE_MARK(9 + 2 * round);

      // Every remaining candidate is needed: skip the histogram/threshold pass
      // entirely.  This is the common exit after the first 8-bit round (the
      // boundary bucket is usually empty or smaller than the slots left).
      if (rem >= nn) {
        if (tx == 0) s_fill = bb;
        __syncthreads();
        const uint64_t* cand = cur == 0 ? buf0 : buf1;
        for (int i = tx; i < nn; i += BLOCK) {
          const int pos = atomicAdd(&s_fill, 1);
          if (pos < TopK) out[pos] = static_cast<int>(cand[i]);
        }
        __syncthreads();
        TOPK_STAGE_MARK(11 + 2 * round);
        rem = 0;
        break;
      }

      if (tx < WARP_SIZE) {
        int th = -1, above = 0;
        warp_suffix_threshold_256(s_hist, rem, lane, th, above);
        if (!last) {
#pragma unroll
          for (int j = 0; j < kBinsPerLane; ++j) {
            s_hist[lane * kBinsPerLane + j] = 0;
          }
        }
        if (lane == 0) {
          s_th_refine = th;
          s_emit = above;
          s_fill = bb;
          s_next = 0;
          s_ties = rem - above;
        }
      }
      __syncthreads();
      TOPK_STAGE_MARK(10 + 2 * round);

      const int th = s_th_refine;
      if (th < 0) {  // the whole remaining bucket fits (defensive)
        for (int i = tx; i < nn; i += BLOCK) {
          const int idx = static_cast<int>(static_cast<uint32_t>(
              (cur == 0 ? buf0 : buf1)[i]));
          const int pos = atomicAdd(&s_fill, 1);
          if (pos < TopK) out[pos] = idx;
        }
        TOPK_STAGE_MARK(11 + 2 * round);
        rem = 0;
        break;
      }

      const uint64_t* cand = cur == 0 ? buf0 : buf1;
      uint64_t* nxt = cur == 0 ? buf1 : buf0;
      if (last) {
        for (int i = tx; i < nn; i += BLOCK) {
          const uint64_t e = cand[i];
          const uint32_t ord = static_cast<uint32_t>(e >> 32);
          const int d = static_cast<int>(ord & mask);
          if (d > th) {
            const int pos = atomicAdd(&s_fill, 1);
            if (pos < TopK) out[pos] = static_cast<int>(e);
          } else if (d == th) {
            const int pos = atomicAdd(&s_ties, -1);
            if (pos > 0) out[TopK - pos] = static_cast<int>(e);
          }
        }
      } else {
        // Histogram the digit the *next* round will scan: bits 11..4 after
        // round 0, then bits 3..0 (radix-16) after round 1.
        const int nshift = (round == 0) ? 4 : 0;
        const int nmask = (round == 1) ? 0xF : 0xFF;
        for (int i = tx; i < nn; i += BLOCK) {
          const uint64_t e = cand[i];
          const uint32_t ord = static_cast<uint32_t>(e >> 32);
          const int d = static_cast<int>((ord >> shift) & mask);
          if (d > th) {
            const int pos = atomicAdd(&s_fill, 1);
            if (pos < TopK) out[pos] = static_cast<int>(e);
          } else if (d == th) {
            const int p = atomicAdd(&s_next, 1);
            if (p < cap) nxt[p] = e;
            topk_common::hist_inc(&s_hist[(ord >> nshift) & nmask]);
          }
        }
      }
      __syncthreads();
      TOPK_STAGE_MARK(11 + 2 * round);

      bb += s_emit;
      rem -= s_emit;
      nn = s_next;
      cur ^= 1;
    }

    TOPK_STAGE_MARK(16);
    if (rem > 0 && nn > 0) {  // exact 32-bit ties: any of them is a pick
      const uint64_t* cand = cur == 0 ? buf0 : buf1;
      for (int i = tx; i < nn; i += BLOCK) {
        const int idx = static_cast<int>(static_cast<uint32_t>(cand[i]));
        const int pos = atomicAdd(&s_fill, 1);
        if (pos < TopK) out[pos] = idx;
      }
      __syncthreads();
    }
    TOPK_STAGE_MARK(17);
  }
  __syncthreads();
  TOPK_TRACE_END(refine);

  // -------------------------------------------------------------------
  // [6] Epilogue.  Unsorted writes values directly from out[].  Sorted uses
  //     one in-kernel bitonic pass over (value, index), so no torch.sort or
  //     host-side gather is involved (k=512/1024; k=2048 > blockDim).
  // -------------------------------------------------------------------
  if constexpr (Sorted) {
    TOPK_STAGE_MARK(18);
#if TOPK_TRACE
    TOPK_TRACE_BEGIN(sort);
#endif
    uint64_t* s_sort = reinterpret_cast<uint64_t*>(s_arena_u32);
    if (tx < TopK) {
      const int idx = out[tx];
      if (idx >= 0) {
        const uint32_t ord = topk_common::ordered_float(score[idx]);
        s_sort[tx] = (static_cast<uint64_t>(~ord) << 32) |
                     static_cast<uint32_t>(idx);
      } else {
        s_sort[tx] = ~0ull;
      }
    }
    __syncthreads();
    topk_common::bitonic_sort_u64<(uint32_t)TopK>(s_sort);
    if (tx < TopK) {
      const uint32_t idx = static_cast<uint32_t>(s_sort[tx]);
      const bool valid = idx < static_cast<uint32_t>(length);
      out[tx] = valid ? static_cast<int32_t>(idx) : -1;
      if (values != nullptr) {
        values[tx] = valid
            ? topk_common::unordered_float(
                  ~static_cast<uint32_t>(s_sort[tx] >> 32))
            : -INFINITY;
      }
    }
#if TOPK_TRACE
    __syncthreads();

    TOPK_TRACE_END(sort);
#endif
    TOPK_STAGE_MARK(19);
  } else if (values != nullptr) {
    for (int i = tx; i < TopK; i += BLOCK) {
      const int idx = out[i];
      values[i] = idx >= 0 ? score[idx] : -INFINITY;
    }
  }

  TOPK_STAGE_MARK(23);
#if TOPK_TRACE
  __syncthreads();

  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("top_small_k_fb", TopK, length);
  TOPK_TRACE_NOTE("  n=%d b0=%d\n", n, b0);
#endif
}

// Single kernel entry for every small-k shape: one body, one LDS budget, one
// workspace.  `if constexpr` inside the body only sizes the candidate/epilogue
// code (and turns the bitonic sort off for unsorted); there is no second
// algorithm and no k-specific branch.
template <int TopK, bool Sorted>
__global__ __launch_bounds__(kSmallKFbThreads) void topk_small_k_fb_kernel(
    FastTopKParams params, float* __restrict__ values_base,
    uint64_t* __restrict__ g_cand) {
  topk_small_k_fb_body<TopK, Sorted>(params, values_base, g_cand);
}

// Same launch shape and semantics as the short-row
// launch_topk_kernel_small_k: return false when this device/shape cannot run
// the fallback, true after the kernel is enqueued.  The caller (the single
// try_launch_fused_small_k dispatcher) tries the short kernel first, then this.
template <int TopK, bool Sorted = false>
inline bool launch_topk_small_k_fb(
    const FastTopKParams& params,
    int B,
    float* values_out,
    cudaStream_t stream) {
  if constexpr (Sorted && TopK > kSmallKFbThreads) {
    return false;  // the bitonic sort needs one thread per output slot
  } else {
    if (B <= 0 || params.input_stride <= 0 ||
        params.input_stride > kSmallKFbMaxL) {
      return false;
    }
    const int width = static_cast<int>(params.input_stride);
    uint64_t* g_cand = small_k_fb_candidate_workspace(B, width);
    constexpr size_t smem = small_k_fb_smem_bytes();
    static const bool smem_ok = [] {
      return cudaFuncSetAttribute(
                 &topk_small_k_fb_kernel<TopK, Sorted>,
                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                 (int)smem) == cudaSuccess;
    }();
    if (!smem_ok) {
      (void)cudaGetLastError();
      return false;
    }
    topk_small_k_fb_kernel<TopK, Sorted><<<B, kSmallKFbThreads, smem, stream>>>(
        params, values_out, g_cand);
    return cudaGetLastError() == cudaSuccess;
  }
}

// Minimal host gate for the AMD-only fallback.  The single cross-platform
// dispatcher (try_launch_fused_small_k in topk_indexer_radix.cu) calls this after
// the portable short-row launch fails or the row is too long.
inline bool fast_topk_small_k_fb(
    const FastTopKParams& params,
    float* values_out,
    int B,
    int topk,
    int L,
    bool sorted,
    cudaStream_t stream) {
  if (B <= 0 || L <= 0 || L > kSmallKFbMaxL) return false;
  if (topk == 512) {
    return sorted
        ? launch_topk_small_k_fb<512, true>(params, B, values_out, stream)
        : launch_topk_small_k_fb<512, false>(params, B, values_out, stream);
  }
  if (topk == 1024) {
    return sorted
        ? launch_topk_small_k_fb<1024, true>(params, B, values_out, stream)
        : launch_topk_small_k_fb<1024, false>(params, B, values_out, stream);
  }
  if (topk == 2048) {
    // k=2048 is unsorted only (2048 > blockDim for the bitonic sort).  This
    // file's single-CTA kernel handles the small-L / many-row shape; long
    // few-row rows are declined earlier and take the harnessed row split
    // (topk_harnessed_fb.cuh).
    return !sorted && launch_topk_small_k_fb<2048, false>(
                           params, B, values_out, stream);
  }
  return false;
}

}  // namespace amdgpu

#endif  // defined(__HIP_PLATFORM_AMD__)
