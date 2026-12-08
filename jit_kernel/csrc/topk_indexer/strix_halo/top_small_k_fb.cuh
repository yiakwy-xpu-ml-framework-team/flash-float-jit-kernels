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
//      The first kSmallKFbCandCap candidates go to LDS; every candidate is
//      also written to a persistent global scratch buffer (2 * L uint64), so a
//      boundary bucket bigger than LDS never needs a rescan and the selection
//      stays exact for any distribution,
//   3. four 8-bit residual rounds over those candidates (full float32 key),
//   4. an in-kernel bitonic sort of the selected (value, index) keys so the
//      caller does not need torch.sort.  `Sorted == false` compiles the sort
//      out entirely.
//
// On gfx1151, top_small_k caches L keys in LDS (~144 KiB at L=16384), which
// exceeds the 64 KiB LDS budget. top_small_k_fb keeps LDS fixed at ~48 KiB and
// uses 2*L*8 B of HBM only for boundary-candidate spill, so it covers B=1,
// L <= 200000.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <cstdint>
#include <stdexcept>

#include "hip_compat.cuh"
#include "topk_common.cuh"
#include "topk_trace_macros.h"

namespace amdgpu {

constexpr int kSmallKFbMaxL = 200000;
constexpr int kSmallKFbThreads = 1024;
constexpr int kSmallKFbRadix = topk_common::kRadix;
constexpr int kSmallKFbWarpSize = topk_common::kWarpSize;
// Compact boundary-bucket indices kept in LDS (two ping-pong buffers).
// 2 * 6144 * 4 B = 48 KiB, which fits the 64 KiB gfx1151 LDS together with
// the reduced histogram/suffix.  Larger buckets use the global spill buffer.
constexpr int kSmallKFbCandCap = 6144;
constexpr int kSmallKFbHistCopies = kSmallKFbThreads / kSmallKFbWarpSize;

// Keep the algorithm's familiar names local to this namespace.
constexpr int RADIX = kSmallKFbRadix;
constexpr int WARP_SIZE = kSmallKFbWarpSize;

static_assert(kSmallKFbThreads % WARP_SIZE == 0, "CTA must be whole waves");

// Coarse-key choice and residual-round depth are shared with the short path
// in topk_common.cuh (TOPK_COMMON_COARSE_FP16, default ordered fp16 top byte).
constexpr int kSmallKFbRefineRounds = topk_common::kRefineRounds;
constexpr int kSmallKFbRefineShift = topk_common::kRefineShift;

constexpr size_t small_k_fb_smem_bytes() {
  const size_t cand = 2ull * kSmallKFbCandCap * sizeof(uint32_t);
  const size_t hist = (size_t)kSmallKFbHistCopies * RADIX * sizeof(int);
  const size_t sort512 = (size_t)512 * sizeof(uint64_t);
  const size_t sort1024 = (size_t)1024 * sizeof(uint64_t);
  size_t m = cand > hist ? cand : hist;
  if (sort512 > m) m = sort512;
  if (sort1024 > m) m = sort1024;
  return m;
}

// Persistent candidate spill, grow-only and process-global (B == 1, so only
// one row can be in flight).  Each entry is (ordered-key << 32) | index, so the
// large-bucket refinement reads it coalesced instead of gathering score[idx].
// Allocated on the first call, never inside a CUDA/HIP graph capture.  Callers
// must not run two small_k_fb launches concurrently on different streams (the
// same constraint as the 3-stage fallback scratch).
inline uint64_t* small_k_fb_candidate_workspace(int length) {
  static uint64_t* ws = nullptr;
  static size_t cap = 0;
  const size_t need = 2ull * (size_t)length;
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

// ---------------------------------------------------------------------------
// One CTA per row.  TopK is the *padded* bucket (512 or 1024).  `values_out`
// may be nullptr; when non-null the selected raw values are written too (in
// final output order), which removes the gather from the Python adapter.
// ---------------------------------------------------------------------------
template <int TopK, bool Sorted>
__global__ __launch_bounds__(kSmallKFbThreads) void topk_small_k_fb_kernel(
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
  constexpr int BLOCK = kSmallKFbThreads;
  constexpr int CAP = kSmallKFbCandCap;
  const int lane = tx & (WARP_SIZE - 1);
  const int wave = tx / WARP_SIZE;
  __shared__ int s_hist[RADIX];
  __shared__ int s_suffix[RADIX + 1];
  __shared__ int s_th_coarse;
  __shared__ int s_th_refine;
  __shared__ int s_num;
  __shared__ int s_next;
  __shared__ int s_fill;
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
        if (out64 != nullptr) {
          out64[tx] = static_cast<int64_t>(idx);
        }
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
        if (out64 != nullptr) {
          out64[tx] = static_cast<int64_t>(result);
        }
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
  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_TRACE_BEGIN(hist);

  int* s_hist_w = reinterpret_cast<int*>(s_arena);
  for (int i = tx; i < kSmallKFbHistCopies * RADIX; i += BLOCK) {
    s_hist_w[i] = 0;
  }
  __syncthreads();

  {
    int* my_hist = s_hist_w + wave * RADIX;
    for_each_score([&](int /*idx*/, float v) {
      topk_common::hist_inc(&my_hist[(int)topk_common::coarse_key(v)]);
    });
  }
  __syncthreads();

  if (tx < RADIX) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kSmallKFbHistCopies; ++w) {
      total += s_hist_w[w * RADIX + tx];
    }
    s_hist[tx] = total;
  }
  __syncthreads();
  TOPK_TRACE_END(hist);
  TOPK_TRACE_BEGIN(suffix);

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
  TOPK_TRACE_END(suffix);
  TOPK_TRACE_BEGIN(collect);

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
    const int bin = (int)topk_common::coarse_key(v);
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
  TOPK_TRACE_END(collect);
  TOPK_TRACE_BEGIN(refine);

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
    for (int round = 0; round < kSmallKFbRefineRounds && rr > 0 && nn > 0; ++round) {
      auto* cand = cur == 0 ? buf0 : buf1;
      const int shift = kSmallKFbRefineShift - (round << 3);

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
        topk_common::hist_inc(&s_hist[(int)((ord >> shift) & 0xFF)]);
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
  TOPK_TRACE_END(refine);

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
      if (out64 != nullptr) {
        out64[tx] = static_cast<int64_t>(idx);
      }
    }
#if TOPK_TRACE
    __syncthreads();
    TOPK_TRACE_END(total);
    TOPK_TRACE_REPORT("top_small_k_fb", TopK, length);
    TOPK_TRACE_NOTE("  n=%d b0=%d\n", n, b0);
#endif
    return;
  }

#if TOPK_TRACE
  TOPK_TRACE_BEGIN(sort);
#endif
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
    if (out64 != nullptr) {
      out64[tx] = static_cast<int64_t>(idx);
    }
    if (values_out != nullptr) {
      values_out[tx] = topk_common::unordered_float(
          ~static_cast<uint32_t>(s_sort[tx] >> 32));
    }
  }
#if TOPK_TRACE
  TOPK_TRACE_END(sort);
  __syncthreads();
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("top_small_k_fb", TopK, length);
  TOPK_TRACE_NOTE("  n=%d b0=%d\n", n, b0);
#endif
}

// Same launch shape and semantics as the short-row
// launch_topk_kernel_small_k: return false when this device/shape cannot run
// the fallback, true after the kernel is enqueued.  The caller (the single
// try_launch_b1_small_k dispatcher) tries the short kernel first, then this.
template <int TopK, bool Sorted = false>
inline bool launch_topk_small_k_fb(
    const FastTopKParams& params,
    int B,
    int64_t* out64,
    float* values_out,
    cudaStream_t stream) {
  if (B != 1 || params.input_stride <= 0 ||
      params.input_stride > kSmallKFbMaxL) {
    return false;
  }
  const int width = static_cast<int>(params.input_stride);
  uint64_t* g_cand = small_k_fb_candidate_workspace(width);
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
  topk_small_k_fb_kernel<TopK, Sorted><<<1, kSmallKFbThreads, smem, stream>>>(
      params, out64, values_out, g_cand);
  return cudaGetLastError() == cudaSuccess;
}

// Minimal host gate for the AMD-only fallback.  The single cross-platform
// dispatcher (try_launch_b1_small_k in topk_indexer_radix.cu) calls this after
// the portable short-row launch fails or the row is too long.
inline bool fast_topk_small_k_fb(
    const FastTopKParams& params,
    int64_t* out64,
    float* values_out,
    int B,
    int topk,
    int L,
    bool sorted,
    cudaStream_t stream) {
  if (B != 1 || L <= 0 || L > kSmallKFbMaxL) return false;
  if (topk == 512) {
    return sorted
        ? launch_topk_small_k_fb<512, true>(
              params, B, out64, values_out, stream)
        : launch_topk_small_k_fb<512, false>(
              params, B, out64, values_out, stream);
  }
  if (topk == 1024) {
    return sorted
        ? launch_topk_small_k_fb<1024, true>(
              params, B, out64, values_out, stream)
        : launch_topk_small_k_fb<1024, false>(
              params, B, out64, values_out, stream);
  }
  return false;
}

}  // namespace amdgpu

#endif  // __HIP_PLATFORM_AMD__

