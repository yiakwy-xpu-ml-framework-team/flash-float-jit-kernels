// SPDX-License-Identifier: Apache-2.0
// Fallback small-k single-CTA top-k for long rows: B=1, 16384 < L <= 200000,
// k in {512, 1024}.  ("fb" = fallback; the short-row path is top_small_k.cuh.)
//
// This is the long-row sibling of `top_small_k.cuh` (which is limited to
// L <= 16384 and caches one 8-bit bin per element in LDS).  At L = 184832 that
// bin cache alone would need 180 KiB, so the long-row path cannot reuse it.
// The portable helpers shared with the short path live in `topk_common.cuh`:
//   * topk_common::warp_suffix_sum_256  (single-wave 256-bin suffix scan)
//   * topk_common::find_threshold_bin   (the exact suffix > target invariant)
//   * topk_common::hist_inc             (shared-memory increment)
//   * topk_common::ordered_float / unordered_float / coarse_key_*
//   * topk_common::bitonic_sort_u64     (value+index final sort)
// plus `naive_topk_cuda` for L <= TopK identity selection.
//
// New here is only the long-row machinery:
//   1. one full-row 8-bit histogram of the raw monotonic fp16 key
//      (no row max / sub / clamp pass),
//   2. one full-row emit pass that writes everything above the coarse
//      threshold and keeps the boundary bucket as compact uint32 indices.
//      The first kFbSmallKCandCap candidates go to LDS; every candidate is
//      also written to a persistent global scratch buffer (2 * L uint64), so a
//      boundary bucket bigger than LDS never needs a rescan and the selection
//      stays exact for any distribution,
//   3. four 8-bit residual rounds over those candidates (full float32 key),
//   4. an in-kernel bitonic sort of the selected (value, index) keys so the
//      caller does not need torch.sort.  `Sorted == false` compiles the sort
//      out entirely.
//
// Portable CUDA + HIP: no clusters, no cooperative launch, no DSMEM.  On CUDA
// the host dispatcher uses top_small_k for L <= 16384 and this kernel for
// 16384 < L <= 200000; on gfx1151 the 144 KiB short-row LDS footprint does not
// fit, so this kernel covers the whole B=1 / L <= 200000 range.  The
// distributed 3-stage fallback (`strix_halo/topk_fb_harnessed.cuh`) remains
// for B > 1, L > 200k, or k = 2048.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "topk_common.cuh"

namespace fb_small_k {

constexpr int kFbSmallKMaxL = 200000;
constexpr int kFbSmallKThreads = 1024;
constexpr int kFbSmallKRadix = topk_common::kRadix;
constexpr int kFbSmallKWarpSize = topk_common::kWarpSize;
// Compact boundary-bucket indices kept in LDS (two ping-pong buffers).
// 2 * 6144 * 4 B = 48 KiB, which fits the 64 KiB gfx1151 LDS together with
// the reduced histogram/suffix.  Larger buckets use the global spill buffer.
constexpr int kFbSmallKCandCap = 6144;
constexpr int kFbSmallKHistCopies = kFbSmallKThreads / kFbSmallKWarpSize;

// Keep the algorithm's familiar names local to this namespace.
constexpr int RADIX = kFbSmallKRadix;
constexpr int WARP_SIZE = kFbSmallKWarpSize;

static_assert(kFbSmallKThreads % WARP_SIZE == 0, "CTA must be whole waves");

#if defined(__HIP_PLATFORM_AMD__)
using fb_small_k_stream_t = hipStream_t;
#else
using fb_small_k_stream_t = cudaStream_t;
#endif

#ifndef FB_SMALL_K_PROFILE
#define FB_SMALL_K_PROFILE 0
#endif

// Coarse-key choice and residual-round depth are shared with the short path
// in topk_common.cuh (TOPK_COMMON_COARSE_FP16, default ordered fp16 top byte).
constexpr int kFbSmallKRefineRounds = topk_common::kRefineRounds;
constexpr int kFbSmallKRefineShift = topk_common::kRefineShift;

constexpr size_t fb_small_k_smem_bytes() {
  const size_t cand = 2ull * kFbSmallKCandCap * sizeof(uint32_t);
  const size_t hist = (size_t)kFbSmallKHistCopies * RADIX * sizeof(int);
  const size_t sort512 = (size_t)512 * sizeof(uint64_t);
  const size_t sort1024 = (size_t)1024 * sizeof(uint64_t);
  size_t m = cand > hist ? cand : hist;
  if (sort512 > m) m = sort512;
  if (sort1024 > m) m = sort1024;
  return m;
}

__device__ __forceinline__ uint32_t fb_small_k_coarse_key(float x) {
  return topk_common::coarse_key(x);
}

// Plain LDS atomics.  gfx11 has no native match_any (LLVM lowers it to a
// compare/ballot loop, measured ~2x slower here), so there is no aggregation
// knob in the portable path.
__device__ __forceinline__ void fb_small_k_hist_add(
    int* __restrict__ hist, int bin, int /*lane*/) {
  topk_common::hist_inc(&hist[bin]);
}

// Persistent candidate spill, grow-only and process-global (B == 1, so only
// one row can be in flight).  Each entry is (ordered-key << 32) | index, so the
// large-bucket refinement reads it coalesced instead of gathering score[idx].
// Allocated on the first call, never inside a CUDA/HIP graph capture.  Callers
// must not run two fb_small_k launches concurrently on different streams (the
// same constraint as the 3-stage fallback scratch).
inline uint64_t* fb_small_k_candidate_workspace(int length) {
  static uint64_t* ws = nullptr;
  static size_t cap = 0;
  const size_t need = 2ull * (size_t)length;
  if (need > cap) {
#if defined(__HIP_PLATFORM_AMD__)
    if (ws != nullptr) {
      hipFree(ws);
      ws = nullptr;
      cap = 0;
    }
    if (hipMalloc(reinterpret_cast<void**>(&ws), need * sizeof(uint64_t)) !=
        hipSuccess) {
      throw std::runtime_error("fb_small_k topk: candidate workspace allocation failed");
    }
#else
    if (ws != nullptr) {
      cudaFree(ws);
      ws = nullptr;
      cap = 0;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&ws), need * sizeof(uint64_t)) !=
        cudaSuccess) {
      throw std::runtime_error("fb_small_k topk: candidate workspace allocation failed");
    }
#endif
    cap = need;
  }
  return ws;
}

// ---------------------------------------------------------------------------
// One CTA per row.  TopK is the *padded* bucket (512 or 1024).  `values_out`
// may be nullptr; when non-null the selected raw values are written too (in
// final output order), which removes the gather from the Python adapter.
// ---------------------------------------------------------------------------
template <int TopK, bool Sorted>
__global__ __launch_bounds__(kFbSmallKThreads) void topk_fb_small_k_kernel(
    FastTopKParams params,
    int64_t* __restrict__ out64,
    float* __restrict__ values_out,
    uint64_t* __restrict__ g_cand) {
  const auto& [input, row_starts, indices, lengths, input_stride] = params;
  const int length = lengths[0];
  int32_t* __restrict__ out = indices;
  const float* __restrict__ score =
      input + (row_starts == nullptr ? 0 : row_starts[0]);
  const int tx = threadIdx.x;
  constexpr int BLOCK = kFbSmallKThreads;
  constexpr int CAP = kFbSmallKCandCap;
  const int lane = tx & (WARP_SIZE - 1);
  const int wave = tx / WARP_SIZE;
  __shared__ int s_hist[RADIX];
  __shared__ int s_suffix[RADIX + 1];
  __shared__ int s_th_coarse;
  __shared__ int s_th_refine;
  __shared__ int s_num;
  __shared__ int s_next;
  __shared__ int s_fill;
#if FB_SMALL_K_PROFILE
  __shared__ unsigned long long p_t0, p_t1, p_t2, p_t3, p_t4;
#endif
  extern __shared__ __align__(16) uint32_t s_arena[];

  // ---------------------------------------------------------------------
  // Row shorter than the padded top-k: identity selection.  The sorted
  // variant still has to order the values, which the bitonic path handles.
  // ---------------------------------------------------------------------
  if (length <= TopK) {
    if constexpr (!Sorted) {
      naive_topk_cuda(score, out, length, TopK);
      if (tx < TopK) {
        const int idx = out[tx];
        if (values_out != nullptr) {
          values_out[tx] = idx >= 0 ? score[idx] : -INFINITY;
        }
        if (out64 != nullptr) out64[tx] = static_cast<int64_t>(idx);
      }
      return;
    } else {
      uint64_t* s_sort = reinterpret_cast<uint64_t*>(s_arena);
      uint64_t v = ~0ull;
      if (tx < length) {
        const uint32_t ord = topk_common::ordered_float(score[tx]);
        v = (static_cast<uint64_t>(~ord) << 32) | static_cast<uint32_t>(tx);
      }
      if (tx < TopK) s_sort[tx] = v;
      __syncthreads();
      topk_common::bitonic_sort_u64<(uint32_t)TopK>(s_sort);
      if (tx < TopK) {
        const uint32_t idx = static_cast<uint32_t>(s_sort[tx]);
        const bool valid = idx < static_cast<uint32_t>(length);
        const int32_t result = valid ? static_cast<int32_t>(idx) : -1;
        out[tx] = result;
        if (out64 != nullptr) out64[tx] = static_cast<int64_t>(result);
        if (values_out != nullptr) {
          values_out[tx] = valid
              ? topk_common::unordered_float(
                    ~static_cast<uint32_t>(s_sort[tx] >> 32))
              : -INFINITY;
        }
      }
      return;
    }
  }

  uint32_t* s_cand0 = s_arena;
  uint32_t* s_cand1 = s_arena + CAP;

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

  // ---------------------------------------------------------------------
  // Pass 1: 8-bit coarse histogram of the raw monotonic float key.  One
  // private 256-bin copy per wave removes cross-wave LDS contention.
  // ---------------------------------------------------------------------
#if FB_SMALL_K_PROFILE
  if (tx == 0) p_t0 = clock64();
#endif
  int* s_hist_w = reinterpret_cast<int*>(s_arena);
  for (int i = tx; i < kFbSmallKHistCopies * RADIX; i += BLOCK) {
    s_hist_w[i] = 0;
  }
  __syncthreads();

  {
    int* my_hist = s_hist_w + wave * RADIX;
    for_each_score([&](int /*idx*/, float v) {
      fb_small_k_hist_add(my_hist, (int)fb_small_k_coarse_key(v), lane);
    });
  }
  __syncthreads();

  if (tx < RADIX) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kFbSmallKHistCopies; ++w) {
      total += s_hist_w[w * RADIX + tx];
    }
    s_hist[tx] = total;
  }
  __syncthreads();

  if (tx < WARP_SIZE) {
    topk_common::warp_suffix_sum_256(s_hist, s_suffix, lane);
  }
  __syncthreads();

  if (tx == 0) s_th_coarse = 0;
  if (topk_common::find_threshold_bin(s_suffix, TopK, tx) >= 0) {
    s_th_coarse = tx;
  }
  __syncthreads();
  const int th_coarse = s_th_coarse;
#if FB_SMALL_K_PROFILE
  if (tx == 0) p_t1 = clock64();
#endif

  // ---------------------------------------------------------------------
  // Pass 2: stream the raw logits again.  Everything strictly above the
  // coarse threshold is a final pick; the boundary bucket is kept as compact
  // indices (LDS first, always spilled to global so no rescan is needed).
  // ---------------------------------------------------------------------
  if (tx == 0) {
    s_num = 0;
    s_fill = 0;
  }
  __syncthreads();

  for_each_score([&](int idx, float v) {
    const int bin = (int)fb_small_k_coarse_key(v);
    if (bin > th_coarse) {
      const int pos = atomicAdd(&s_fill, 1);
      if (pos < TopK) out[pos] = idx;
    } else if (bin == th_coarse) {
      const uint32_t ord = topk_common::ordered_float(v);
      const int p = atomicAdd(&s_num, 1);
      if (p < CAP) s_cand0[p] = static_cast<uint32_t>(idx);
      g_cand[p] = (static_cast<uint64_t>(ord) << 32) |
                  static_cast<uint32_t>(idx);
    }
  });
  __syncthreads();

  const int b0 = s_fill;    // number of picks strictly above the threshold
  const int rem = TopK - b0;
  const int n = s_num;
#if FB_SMALL_K_PROFILE
  if (tx == 0) p_t2 = clock64();
#endif

  // Refine over compact candidate indices, one 8-bit key byte per round.
  // Small buckets keep only the index in LDS and recompute the key from the
  // raw row.  Buckets above LDS capacity live in the global spill as
  // (ordered-key, index) pairs, so their rounds are coalesced and do not
  // gather score[] at all.
  auto refine_candidates = [&](auto* __restrict__ buf0,
                               auto* __restrict__ buf1,
                               int cap,
                               int n_in,
                               int b_in,
                               int rem_in) {
    constexpr bool kHasKey = sizeof(*buf0) == 8;
    int nn = n_in;
    int bb = b_in;
    int rr = rem_in;
    int cur = 0;
    for (int round = 0; round < kFbSmallKRefineRounds && rr > 0 && nn > 0; ++round) {
      auto* cand = cur == 0 ? buf0 : buf1;
      const int shift = kFbSmallKRefineShift - (round << 3);

      if (tx < RADIX) s_hist[tx] = 0;
      if (tx == 0) s_next = 0;
      __syncthreads();

      for (int i = tx; i < nn; i += BLOCK) {
        uint32_t ord;
        if constexpr (kHasKey) {
          ord = static_cast<uint32_t>(cand[i] >> 32);
        } else {
          ord = topk_common::ordered_float(score[cand[i]]);
        }
        fb_small_k_hist_add(s_hist, (int)((ord >> shift) & 0xFF), lane);
      }
      __syncthreads();

      if (tx < WARP_SIZE) {
        topk_common::warp_suffix_sum_256(s_hist, s_suffix, lane);
      }
      if (tx == 0) s_th_refine = -1;
      __syncthreads();
      if (topk_common::find_threshold_bin(s_suffix, rr, tx) >= 0) {
        s_th_refine = tx;
      }
      __syncthreads();

      const int th = s_th_refine;
      if (th < 0) {  // the whole remaining bucket fits (defensive)
        if (tx == 0) s_fill = bb;
        __syncthreads();
        for (int i = tx; i < nn; i += BLOCK) {
          const int idx = static_cast<int>(static_cast<uint32_t>(cand[i]));
          const int pos = atomicAdd(&s_fill, 1);
          if (pos < TopK) out[pos] = idx;
        }
        __syncthreads();
        rr = 0;
        break;
      }
      const int emitted = s_suffix[th + 1];
      auto* nxt = cur == 0 ? buf1 : buf0;

      if (tx == 0) s_fill = bb;
      __syncthreads();
      for (int i = tx; i < nn; i += BLOCK) {
        uint32_t ord;
        int idx;
        if constexpr (kHasKey) {
          const uint64_t e = cand[i];
          ord = static_cast<uint32_t>(e >> 32);
          idx = static_cast<int>(static_cast<uint32_t>(e));
        } else {
          idx = static_cast<int>(cand[i]);
          ord = topk_common::ordered_float(score[idx]);
        }
        const int d = (int)((ord >> shift) & 0xFF);
        if (d > th) {
          const int pos = atomicAdd(&s_fill, 1);
          if (pos < TopK) out[pos] = idx;
        } else if (d == th) {
          const int p = atomicAdd(&s_next, 1);
          if (p < cap) {
            if constexpr (kHasKey) {
              nxt[p] = (static_cast<uint64_t>(ord) << 32) |
                       static_cast<uint32_t>(idx);
            } else {
              nxt[p] = static_cast<uint32_t>(idx);
            }
          }
        }
      }
      __syncthreads();

      bb += emitted;
      rr -= emitted;
      nn = s_next;
      cur ^= 1;
    }

    if (rr > 0 && nn > 0) {  // exact 32-bit ties: any of them is a valid pick
      auto* cand = cur == 0 ? buf0 : buf1;
      if (tx == 0) s_fill = bb;
      __syncthreads();
      for (int i = tx; i < nn; i += BLOCK) {
        const int idx = static_cast<int>(static_cast<uint32_t>(cand[i]));
        const int pos = atomicAdd(&s_fill, 1);
        if (pos < TopK) out[pos] = idx;
      }
      __syncthreads();
    }
  };

  if (n <= CAP) {
    refine_candidates(s_cand0, s_cand1, CAP, n, b0, rem);
  } else {
    // Boundary bucket larger than LDS: ping-pong through the persistent
    // global spill.  Capacity is `length`, so this is exact for any input.
    refine_candidates(g_cand, g_cand + length, length, n, b0, rem);
  }
  __syncthreads();
#if FB_SMALL_K_PROFILE
  if (tx == 0) {
    p_t3 = clock64();
    p_t4 = p_t3;
  }
#endif

  // ---------------------------------------------------------------------
  // Final ordering.  The unsorted instantiation stops here (no bitonic, no
  // extra barriers).  The sorted one sorts (inverted value key, index) so
  // equal values keep ascending indices, then optionally writes values.
  // ---------------------------------------------------------------------
  if constexpr (!Sorted) {
    if (tx < TopK) {
      const int idx = out[tx];
      if (values_out != nullptr) {
        values_out[tx] = idx >= 0 ? score[idx] : -INFINITY;
      }
      if (out64 != nullptr) out64[tx] = static_cast<int64_t>(idx);
    }
#if FB_SMALL_K_PROFILE
    if (tx == 0) {
      printf("[fb_small_k k=%d L=%d sorted=0] hist=%llu emit=%llu refine=%llu sort=%llu total=%llu ticks (n=%d b0=%d)\n",
             TopK, length, p_t1 - p_t0, p_t2 - p_t1, p_t3 - p_t2,
             p_t4 - p_t3, p_t4 - p_t0, n, b0);
    }
#endif
    return;
  }

  uint64_t* s_sort = reinterpret_cast<uint64_t*>(s_arena);
  if (tx < TopK) {
    const int idx = out[tx];
    if (idx >= 0) {
      const uint32_t ord = topk_common::ordered_float(score[idx]);
      s_sort[tx] =
          (static_cast<uint64_t>(~ord) << 32) | static_cast<uint32_t>(idx);
    } else {
      s_sort[tx] = ~0ull;
    }
  }
  __syncthreads();
  topk_common::bitonic_sort_u64<(uint32_t)TopK>(s_sort);
  if (tx < TopK) {
    const uint32_t idx = static_cast<uint32_t>(s_sort[tx]);
    out[tx] = static_cast<int32_t>(idx);
    if (out64 != nullptr) out64[tx] = static_cast<int64_t>(idx);
    if (values_out != nullptr) {
      values_out[tx] = topk_common::unordered_float(
          ~static_cast<uint32_t>(s_sort[tx] >> 32));
    }
  }
#if FB_SMALL_K_PROFILE
  __syncthreads();
  if (tx == 0) {
    p_t4 = clock64();
    printf("[fb_small_k k=%d L=%d sorted=1] hist=%llu emit=%llu refine=%llu sort=%llu total=%llu ticks (n=%d b0=%d)\n",
           TopK, length, p_t1 - p_t0, p_t2 - p_t1, p_t3 - p_t2,
           p_t4 - p_t3, p_t4 - p_t0, n, b0);
  }
#endif
}

template <int TopK, bool Sorted>
inline void launch_topk_fb_small_k(
    const FastTopKParams& params,
    int64_t* out64,
    float* values_out,
    uint64_t* g_cand,
    cudaStream_t stream) {
  constexpr size_t smem = fb_small_k_smem_bytes();
  static const bool once = [] {
    return cudaFuncSetAttribute(
               &topk_fb_small_k_kernel<TopK, Sorted>,
               cudaFuncAttributeMaxDynamicSharedMemorySize,
               (int)smem) == cudaSuccess;
  }();
  (void)once;
  topk_fb_small_k_kernel<TopK, Sorted><<<1, kFbSmallKThreads, smem, stream>>>(
      params, out64, values_out, g_cand);
}

// Returns false when the shape is outside this specialization; the caller
// keeps the 3-stage fallback in that case.  `out64` may be nullptr.
inline bool fast_topk_fb_small_k(
    const FastTopKParams& params,
    int64_t* out64,
    float* values_out,
    int B,
    int topk,
    int L,
    bool sorted,
    cudaStream_t stream) {
  if (B != 1 || L <= 0 || L > kFbSmallKMaxL) return false;
  if (topk != 512 && topk != 1024) return false;
  uint64_t* g_cand = fb_small_k_candidate_workspace(L);
  if (topk == 512) {
    if (sorted) {
      launch_topk_fb_small_k<512, true>(params, out64, values_out, g_cand, stream);
    } else {
      launch_topk_fb_small_k<512, false>(params, out64, values_out, g_cand, stream);
    }
    return true;
  }
  if (sorted) {
    launch_topk_fb_small_k<1024, true>(params, out64, values_out, g_cand, stream);
  } else {
    launch_topk_fb_small_k<1024, false>(params, out64, values_out, g_cand, stream);
  }
  return true;
}

}  // namespace fb_small_k

