// SPDX-License-Identifier: Apache-2.0
// AMDGPU topk FALLBACK for the CUDA cluster/NoC kernel ("fb" == fallback; this
// file was renamed from strix_halo/topk_fallback.cuh).
//
// This is NOT a duplicate of `jit_kernel/csrc/topk_indexer/topk_harnessed.cuh`:
//   * topk_harnessed.cuh is the single-launch CUDA cooperative/distributed
//     kernel (cluster DSMEM + grid sync) used on Hopper.
//   * this file is the ROCm implementation of the same radix algorithm, split
//     into 3 explicit launches because gfx1151 has neither thread-block
//     clusters nor cooperative launch.
//
// Included by topk_indexer_radix.cu under __HIP_PLATFORM_AMD__ only. It sees
// FastTopKParams / device_sm_count / MIN / MAX from that translation unit, so
// the CUDA source keeps its structure and the AMDGPU code stays incremental.
//
// Names follow the CUDA algorithm sections, not a shared prefix:
//   local_histogram            stage 1: local 8-bit coarse histogram
//   reduce_histogram_threshold stage 2: aggregate partials, suffix, threshold
//   reduce_histogram_threshold_single_hist  same, single-CTA histogram (no
//                              multi-block reduce because there is no NoC)
//   compact_indices            compaction / write offsets
//   refine_residual            residual radix rounds
// The host launcher keeps the CUDA name fast_topk_split_kv.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "hip_compat.cuh"
#include "topk_common.cuh"
// The long-row split reuses the single-CTA small-k path's key/pack/scan
// helpers (and its constants) from the merged small-k header.
#include "top_small_k_fb.cuh"

// ROCm fallback for the CUDA cooperative kernel.  Grid barriers become kernel
// boundaries; split-KV partials travel through a global workspace.
//
//   P1 (1 CTA/row):       coarse histogram + 256-bin suffix -> threshold/base/cursor
//   P2 (grid B x splits): emit picks above threshold; collect boundary candidates
//   P3 (1 CTA/row):       refine boundary candidates, one byte per round
//
// L <= topk uses identity selection.
namespace amdgpu {

// RADIX / kThreadsPerBlock come from the CUDA translation unit; only the
// refinement depth is AMDGPU-specific.
constexpr int kRounds = 3;  // 8 + 3*8 = 32 bits of key precision

// One-wave inclusive suffix sum over the 256 bins.  This is the same primitive
// the small-k kernels use: 8 bins per lane on RDNA wave32 (4 on CDNA wave64),
// register accumulation plus shuffle-down, no block-wide double buffer.
// The old 256-step scan by tx==0 was exact but serial; replacing it removes a
// per-row fixed cost in the histogram/refine stages.
__device__ __forceinline__ void suffix_sum_256(int* s_hist, int tx) {
  if (tx < topk_common::kWarpSize) {
    topk_common::warp_suffix_sum_256(s_hist, s_hist, tx);
  }
  __syncthreads();
}

// The 8-bit legacy mapping now lives in topk_common.cuh.  The former local
// key8/digit8 wrappers were removed; every call site below spells the canonical
// topk_common::convert_to_uint8(clamp(x, 0, 255)) conversion directly.  The
// residual int(x) domain is intentionally different from the raw monotonic key
// used by the single-CTA small-k path.

__global__ __launch_bounds__(kThreadsPerBlock) void reduce_histogram_threshold_single_hist(
    const FastTopKParams params, int topk, int32_t* __restrict__ threshold,
    int32_t* __restrict__ base, int32_t* __restrict__ cursor) {
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int len = params.lengths[row];
  const int rs = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* x = params.input + (long)row * params.input_stride + rs;

  __shared__ int s_hist[RADIX + 1];

  if (tx < RADIX) s_hist[tx] = 0;
  if (tx == 0) s_hist[RADIX] = 0;
  __syncthreads();

  for (int i = tx; i < len; i += kThreadsPerBlock) {
    const int k = static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(x[i], 0.0f), 255.0f)));
    atomicAdd(&s_hist[k], 1);
  }
  __syncthreads();

  suffix_sum_256(s_hist, tx);

  if (tx == 0) {
    int th = RADIX;  // sentinel: everything fits
    int b0 = 0;
    if (len > topk && s_hist[0] > topk) {
      for (int b = 0; b < RADIX; ++b) {
        if (s_hist[b] > topk && s_hist[b + 1] <= topk) {
          th = b;
          break;
        }
      }
      b0 = s_hist[th + 1];
    }
    threshold[row] = th;
    base[row] = b0;
  }
  __syncthreads();
  if (tx < RADIX) cursor[row * RADIX + tx] = s_hist[tx + 1];
}

// Multi-block histogram, warp-private: one CTA per (row, split) and one
// 256-bin copy per warp in LDS, so shared atomics only contend inside a warp.
// This is the CUDA design's "partials to L2 scratch" stage; the reduce is done
// by the next kernel, one CTA per row.
constexpr int kWarps = kThreadsPerBlock / 32;

__global__ __launch_bounds__(kThreadsPerBlock) void local_histogram(
    const FastTopKParams params, int splits, int32_t* __restrict__ hist) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int len = params.lengths[row];
  const int rs = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* x = params.input + (long)row * params.input_stride + rs;

  __shared__ int s_hist[kWarps][RADIX];
  for (int b = tx; b < kWarps * RADIX; b += kThreadsPerBlock) {
    (&s_hist[0][0])[b] = 0;
  }
  __syncthreads();

  const int chunk = (len + splits - 1) / splits;
  const int begin = split * chunk;
  const int end = (begin + chunk < len) ? (begin + chunk) : len;

  // Vectorized read: 4 scores per instruction when the split start is 16B
  // aligned (measured 1.2-1.9x on the histogram, bit-identical result).
  if ((reinterpret_cast<uintptr_t>(x + begin) & 0xF) == 0) {
    const int nvec = (end - begin) >> 2;
    const float4* b4 = reinterpret_cast<const float4*>(x + begin);
    for (int i = tx; i < nvec; i += kThreadsPerBlock) {
      const float4 v = b4[i];
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(v.x, 0.0f), 255.0f)))], 1);
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(v.y, 0.0f), 255.0f)))], 1);
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(v.z, 0.0f), 255.0f)))], 1);
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(v.w, 0.0f), 255.0f)))], 1);
    }
    for (int i = begin + (nvec << 2) + tx; i < end; i += kThreadsPerBlock) {
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(x[i], 0.0f), 255.0f)))], 1);
    }
  } else {
    for (int i = begin + tx; i < end; i += kThreadsPerBlock) {
      atomicAdd(&s_hist[warp][static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(x[i], 0.0f), 255.0f)))], 1);
    }
  }
  __syncthreads();

  if (tx < RADIX) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += s_hist[w][tx];
    // one writer per (row, split) slot: a plain store is enough
    hist[((long)row * splits + split) * RADIX + tx] = total;
  }
}

// Reduce the per-split histograms and pick the threshold. One CTA per row.
__global__ void reduce_histogram_threshold(
    const int32_t* __restrict__ hist, const int32_t* __restrict__ lengths, int splits,
    int topk, int32_t* __restrict__ threshold, int32_t* __restrict__ base,
    int32_t* __restrict__ cursor) {
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  __shared__ int s_hist[RADIX + 1];

  int v = 0;
  for (int s = 0; s < splits; ++s) {
    v += hist[((long)row * splits + s) * RADIX + tx];
  }
  s_hist[tx] = v;
  __syncthreads();

  suffix_sum_256(s_hist, tx);

  if (tx == 0) {
    const int len = lengths[row];
    int th = RADIX;
    int b0 = 0;
    if (len > topk && s_hist[0] > topk) {
      for (int b = 0; b < RADIX; ++b) {
        if (s_hist[b] > topk && s_hist[b + 1] <= topk) {
          th = b;
          break;
        }
      }
      b0 = s_hist[th + 1];
    }
    threshold[row] = th;
    base[row] = b0;
  }
  __syncthreads();
  if (tx < RADIX) cursor[row * RADIX + tx] = s_hist[tx + 1];
}

__global__ __launch_bounds__(kThreadsPerBlock) void compact_indices(
    const FastTopKParams params, int topk, const int32_t* __restrict__ threshold,
    int32_t* __restrict__ cursor, int32_t* __restrict__ cand_i, float* __restrict__ cand_v,
    int32_t* __restrict__ cand_n, int splits, int cap) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tx = threadIdx.x;
  const int len = params.lengths[row];
  const int rs = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* x = params.input + (long)row * params.input_stride + rs;
  int32_t* out = params.indices + (long)row * topk;
  const int th = threshold[row];

  const int chunk = (len + splits - 1) / splits;
  const int begin = split * chunk;
  const int end = (begin + chunk < len) ? (begin + chunk) : len;

  if (th >= RADIX) {  // row is shorter than topk: identity
    for (int i = begin + tx; i < end; i += kThreadsPerBlock) out[i] = i;
    return;
  }

  auto emit_one = [&](int idx, float v) {
    const int k = static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(v, 0.0f), 255.0f)));
    if (k > th) {
      const int pos = atomicAdd(&cursor[row * RADIX + k], 1);
      if (pos < topk) out[pos] = idx;
    } else if (k == th) {
      const int p = atomicAdd(&cand_n[row], 1);
      if (p < cap) {
        cand_i[(long)row * cap + p] = idx;
        cand_v[(long)row * cap + p] = (v - (float)__float2int_rd(v)) * 256.0f;
      }
    }
  };

  if ((reinterpret_cast<uintptr_t>(x + begin) & 0xF) == 0) {
    const int nvec = (end - begin) >> 2;
    const float4* b4 = reinterpret_cast<const float4*>(x + begin);
    for (int i = tx; i < nvec; i += kThreadsPerBlock) {
      const float4 v = b4[i];
      const int base = begin + (i << 2);
      emit_one(base, v.x);
      emit_one(base + 1, v.y);
      emit_one(base + 2, v.z);
      emit_one(base + 3, v.w);
    }
    for (int i = begin + (nvec << 2) + tx; i < end; i += kThreadsPerBlock) {
      emit_one(i, x[i]);
    }
  } else {
    for (int i = begin + tx; i < end; i += kThreadsPerBlock) {
      emit_one(i, x[i]);
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock) void refine_residual(
    int32_t* __restrict__ indices, int32_t* __restrict__ cand_i, float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_n, int32_t* __restrict__ cand_i2,
    float* __restrict__ cand_v2, const int32_t* __restrict__ base, int topk, int cap) {
  const int row = blockIdx.x;
  const int tx = threadIdx.x;

  int n = (cand_n[row] < cap) ? cand_n[row] : cap;
  int b0 = base[row];
  int rem = topk - b0;
  if (n == 0 || rem <= 0) return;

  int32_t* out = indices + (long)row * topk;
  int32_t* cur_i = cand_i + (long)row * cap;
  float* cur_v = cand_v + (long)row * cap;
  int32_t* nxt_i = cand_i2 + (long)row * cap;
  float* nxt_v = cand_v2 + (long)row * cap;

  __shared__ int s_hist[RADIX + 1];
  __shared__ int s_cursor[RADIX];
  __shared__ int s_kept;
  __shared__ int s_fill;
  __shared__ int s_th;
  __shared__ int s_emit_cnt;

  if (tx == 0) s_fill = 0;
  __syncthreads();

  for (int round = 0; round < kRounds && rem > 0 && n > 0; ++round) {
    if (tx < RADIX) s_hist[tx] = 0;
    if (tx == 0) {
      s_hist[RADIX] = 0;
      s_kept = 0;
    }
    __syncthreads();

    for (int i = tx; i < n; i += kThreadsPerBlock) {
      atomicAdd(&s_hist[static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(cur_v[i], 0.0f), 255.0f)))], 1);
    }
    __syncthreads();

    suffix_sum_256(s_hist, tx);

    if (s_hist[0] <= rem) {  // the whole remaining bucket fits
      for (int i = tx; i < n; i += kThreadsPerBlock) {
        const int pos = atomicAdd(&s_fill, 1);
        if (b0 + pos < topk) out[b0 + pos] = cur_i[i];
      }
      __syncthreads();
      rem = 0;  // uniform across the CTA
      break;
    }

    if (tx == 0) {
      int th = -1;
      for (int b = 0; b < RADIX; ++b) {
        if (s_hist[b] > rem && s_hist[b + 1] <= rem) {
          th = b;
          break;
        }
      }
      s_th = th;
      // Count strictly above the threshold; the rest of the bucket is
      // dropped, so this is NOT n - survivors.
      s_emit_cnt = s_hist[th + 1];
    }
    __syncthreads();

    const int th = s_th;
    if (tx < RADIX) s_cursor[tx] = b0 + s_hist[tx + 1];
    __syncthreads();

    for (int i = tx; i < n; i += kThreadsPerBlock) {
      const int d = static_cast<int>(topk_common::convert_to_uint8(fminf(fmaxf(cur_v[i], 0.0f), 255.0f)));
      if (d > th) {
        const int pos = atomicAdd(&s_cursor[d], 1);
        if (pos < topk) out[pos] = cur_i[i];
      } else if (d == th) {
        const int p = atomicAdd(&s_kept, 1);
        if (p < cap) {
          nxt_i[p] = cur_i[i];
          nxt_v[p] = (cur_v[i] - (float)d) * 256.0f;
        }
      }
    }
    __syncthreads();

    const int survivors = s_kept;
    const int emitted = s_emit_cnt;
    b0 += emitted;
    rem -= emitted;
    int32_t* ti = cur_i; cur_i = nxt_i; nxt_i = ti;
    float* tv = cur_v; cur_v = nxt_v; nxt_v = tv;
    n = survivors;
    __syncthreads();
  }

  if (rem > 0 && n > 0) {  // ties after 32 bits: order is arbitrary
    for (int i = tx; i < n; i += kThreadsPerBlock) {
      const int pos = atomicAdd(&s_fill, 1);
      if (b0 + pos < topk) out[b0 + pos] = cur_i[i];
    }
  }
}

inline int split_count(int L) {
  // Harness override (read once per process): FLASH_FLOAT_TOPK_AMDGPU_SPLITS.
  static const int override_splits = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_AMDGPU_SPLITS");
    return s != nullptr ? std::atoi(s) : 0;
  }();
  if (override_splits > 0) return override_splits;
  return MIN(device_sm_count(), MAX(1, (L + 4095) / 4096));
}

inline int candidate_cap(int L) {
  // The boundary bucket can contain almost the whole row (e.g. a sparse
  // distribution where the top-k threshold falls in bin 0).  Capping below L
  // makes the 3-stage fallback approximate: the refine stage then sees only
  // the first `cap` candidates and can return the wrong values.  Keep the
  // exact bound; the grow-only workspace makes this a one-time allocation.
  return MAX(1, L);
}

// One flat workspace: 3 per-row ints + per-bin cursors + 2 ping-pong candidate
// buffers. Same layout for the at::empty and the hipMalloc variants.
inline size_t workspace_bytes(int B, int L) {
  const int cap = candidate_cap(L);
  const int splits = split_count(L);
  return (size_t)4 *
             ((size_t)B * (3 + RADIX) + (size_t)B * splits * RADIX + (size_t)4 * B * cap) +
         64;
}

// TVM-FFI has no libtorch, so the scratch comes from HIP directly (amdGPU). Allocating
// per call is a disaster on WSL (hipMallocAsync/FreeAsync cost ~15 ms there),
// so keep one grow-only buffer for the process. Callers must not run two topk
// launches concurrently on different streams (same constraint the CUDA
// cooperative path had).
inline void* workspace(size_t bytes) {
  static void* ws = nullptr;
  static size_t cap = 0;
  if (bytes > cap) {
    if (ws != nullptr) {
      hipFree(ws);
      ws = nullptr;
      cap = 0;
    }
    if (hipMalloc(&ws, bytes) != hipSuccess) {
      throw std::runtime_error("amdgpu topk: scratch allocation failed");
    }
    cap = bytes;
  }
  return ws;
}

// ---------------------------------------------------------------------------
// Small-k long-row split ("split_kv", multi-CTA per row) for k = 512/1024/2048.
// This is the large-L branch of the harnessed interface: the single-CTA
// small-k kernel declines the shapes selected by use_split_kv() below and the
// host runs this split instead (unsorted only; sorted stays on the small-k
// bitonic path).
//
// Design C: two launches, "last block of the row" pattern.
//   1) hist kernel, grid(B*S): each block histograms its slice into a 4096-bin
//      LDS histogram, merges the non-empty bins into the row's global 4096-bin
//      histogram, __threadfence(), then atomicAdd(done1[row]).  The block that
//      observes old == S-1 scans the global histogram, computes the 12-bit
//      threshold + above count, writes them, zeroes the histogram and resets
//      done1.  No spin: safe for any occupancy/residency.
//   2) scatter kernel, grid(B*S): each block rescans its slice, emits winners
//      (bin > th) into out[] through a per-row global cursor and writes their
//      values, appends boundary candidates as packed (ordered-key, index) u64
//      into the per-row global spill, __threadfence(), atomicAdd(done2[row]).
//      The block that observes old == S-1 refines the candidates exactly with
//      the same 3 residual rounds as the single-CTA kernel (bits 19..12,
//      11..4, 3..0; LDS when n <= kSmallKFbLdsCap, global spill otherwise) and
//      writes the remaining values.
//
// Design B (default for B <= 4 when resident; FLASH_FLOAT_TOPK_SPLIT_SPIN can
// force it): the same phases in one launch with two per-row generation
// barriers.  It is only safe when every
// block is resident (1 CTA/SM here: 1024 threads + 48 KiB dynamic LDS), gated
// with hipOccupancyMaxActiveBlocksPerMultiprocessor * sm_count.
//
// This is the closest legal equivalent of the DGX Spark cluster/NoC path
// (cluster DSMEM + grid.sync + bin cache) on a device without thread-block
// clusters or cooperative launch: the per-row barrier becomes the last-block
// handshake, and the packed candidate spill replaces the per-row candidate
// LDS buffer.

constexpr int kSplitBins = kSmallKFbCoarseBins;                 // 4096
constexpr int kSplitBuckets = kSmallKFbCoarseBuckets;           // 256
constexpr int kSplitBucketWidth = kSmallKFbCoarseBucketWidth;   // 16
constexpr int kSplitThreads = kSmallKFbThreads;                 // 1024
constexpr int kSplitCap = kSmallKFbLdsCap;                      // 3072
constexpr int kSplitRounds = kSmallKFbRefineRounds;             // 3
constexpr int kSplitMaxS = 40;  // design B is further gated by residency
constexpr int kSplitWarp = kSmallKFbWarpSize;

struct SplitWs {
  int* ghist = nullptr;
  int* gth = nullptr;
  int* gabove = nullptr;
  int* fill = nullptr;
  int* cand_n = nullptr;
  int* done1 = nullptr;
  int* done2 = nullptr;
  int* gen1 = nullptr;
  int* gen2 = nullptr;
  uint64_t* cand = nullptr;
  int B = 0;
  int width = 0;
};

inline SplitWs& ensure_split_ws(int B, int width) {
  static int* ibuf = nullptr;
  static size_t icap = 0;
  static uint64_t* cbuf = nullptr;
  static size_t ccap = 0;
  static SplitWs w;
  const size_t need_i = (size_t)B * ((size_t)kSplitBins + 8);
  if (need_i > icap) {
    if (ibuf != nullptr) {
      hipFree(ibuf);
      ibuf = nullptr;
      icap = 0;
    }
    if (hipMalloc(reinterpret_cast<void**>(&ibuf), need_i * sizeof(int)) !=
        hipSuccess) {
      throw std::runtime_error("split_kv: workspace allocation failed");
    }
    if (hipMemset(ibuf, 0, need_i * sizeof(int)) != hipSuccess) {
      throw std::runtime_error("split_kv: workspace memset failed");
    }
    icap = need_i;
  }
  const size_t need_c = 2ull * (size_t)B * (size_t)width;
  if (need_c > ccap) {
    if (cbuf != nullptr) {
      hipFree(cbuf);
      cbuf = nullptr;
      ccap = 0;
    }
    if (hipMalloc(reinterpret_cast<void**>(&cbuf), need_c * sizeof(uint64_t)) !=
        hipSuccess) {
      throw std::runtime_error("split_kv: candidate spill allocation failed");
    }
    ccap = need_c;
  }
  w.B = B;
  w.width = width;
  w.ghist = ibuf;
  w.gth = ibuf + (size_t)B * kSplitBins;
  w.gabove = w.gth + B;
  w.fill = w.gabove + B;
  w.cand_n = w.fill + B;
  w.done1 = w.cand_n + B;
  w.done2 = w.done1 + B;
  w.gen1 = w.done2 + B;
  w.gen2 = w.gen1 + B;
  w.cand = cbuf;
  return w;
}

__device__ __forceinline__ void slice_range(
    int length, int S, int sl, int& begin, int& end) {
  const int chunk = (length + S - 1) / S;
  begin = sl * chunk;
  if (begin > length) begin = length;
  end = begin + chunk;
  if (end > length) end = length;
}

// ---------------------------------------------------------------------------
// Threshold from the row's complete global histogram (all 1024 threads).
// s_hist[256] and s_part[1024] come from the caller (s_part may live in the
// dynamic arena, which is free by the time this runs).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void threshold_from_ghist(
    const int* __restrict__ ghist_row, int* __restrict__ s_hist,
    int* __restrict__ s_part, int* __restrict__ s_th,
    int* __restrict__ s_above, int target) {
  TOPK_STAGE_MARK(4);  // scan start (after the row barrier)
  const int tx = threadIdx.x;
  const int lane = tx & (kSplitWarp - 1);
  const int4 v = reinterpret_cast<const int4*>(ghist_row)[tx];
  s_part[tx] = v.x + v.y + v.z + v.w;
  __syncthreads();
  if (tx < kSplitBuckets) {
    s_hist[tx] = s_part[tx * 4] + s_part[tx * 4 + 1] + s_part[tx * 4 + 2] +
                 s_part[tx * 4 + 3];
  }
  __syncthreads();
  if (tx < kSplitWarp) {
    int th = -1, above = 0;
    warp_suffix_threshold_256(s_hist, target, lane, th, above);
    if (lane == 0) {
      *s_th = th < 0 ? 0 : th;
      *s_above = above;
    }
  }
  __syncthreads();
  TOPK_STAGE_MARK(5);  // bucket sums + 256-bin suffix done
  const int bucket = *s_th;
  const int above_bucket = *s_above;
  if (tx < kSplitBucketWidth) {
    const int* h = ghist_row + bucket * kSplitBucketWidth;
    int acc = 0;
    int suf[16];
#pragma unroll
    for (int j = 15; j >= 0; --j) {
      acc += h[j];
      suf[j] = acc;
    }
    const int bucket_target = target - above_bucket;
    int my_bin = -1;
    int my_above = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int next = (j + 1 < 16) ? suf[j + 1] : 0;
      if (suf[j] > bucket_target && next <= bucket_target) {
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
      *s_th = bucket * kSplitBucketWidth + (my_bin < 0 ? 0 : my_bin);
      *s_above = above_bucket + my_above;
    }
  }
  __syncthreads();
  TOPK_STAGE_MARK(6);  // 16-bin threshold done
}

// ---------------------------------------------------------------------------
// Exactly resolve the remaining TopK - b0 slots from the packed candidates.
// Runs in one block: loads the row's candidate spill into LDS when it fits,
// otherwise refines in global memory.  `values` may be null; winners in
// [0, b0) already have their values written by the scatter pass.
// ---------------------------------------------------------------------------
template <int TopK>
__device__ __forceinline__ void refine_candidates(
    const float* __restrict__ score, int32_t* __restrict__ out,
    float* __restrict__ values, uint64_t* __restrict__ g_row, int width,
    int* __restrict__ s_hist, int* __restrict__ s_th_refine,
    int* __restrict__ s_emit, int* __restrict__ s_fill,
    int* __restrict__ s_next, int* __restrict__ s_ties,
    uint64_t* __restrict__ s_cand0, uint64_t* __restrict__ s_cand1, int b0,
    int n) {
  const int tx = threadIdx.x;
  constexpr int BLOCK = kSplitThreads;
  constexpr int RADIX = kSmallKFbRadix;
  constexpr int CAP = kSplitCap;
  constexpr int kBinsPerLane = RADIX / kSplitWarp;
  const int lane = tx & (kSplitWarp - 1);

  if (n <= 0) return;
  int rem = TopK - b0;
  if (rem <= 0) return;

  const bool use_lds = n <= CAP;
  uint64_t* buf0 = use_lds ? s_cand0 : g_row;
  uint64_t* buf1 = use_lds ? s_cand1 : (g_row + width);
  const int cap = use_lds ? CAP : width;
  int nn = n;
  int bb = b0;
  int cur = 0;

  if (use_lds) {
    for (int i = tx; i < n; i += BLOCK) s_cand0[i] = g_row[i];
    __syncthreads();
  }

  // Round-0 histogram (key bits 19..12) over the candidate set.
  TOPK_STAGE_MARK(10);
  if (tx < RADIX) s_hist[tx] = 0;
  __syncthreads();
  for (int i = tx; i < nn; i += BLOCK) {
    const uint32_t ord = static_cast<uint32_t>(buf0[i] >> 32);
    topk_common::hist_inc(&s_hist[(ord >> 12) & 0xFF]);
  }
  __syncthreads();
  TOPK_STAGE_MARK(11);  // round-0 histogram done

  for (int round = 0; round < kSplitRounds && rem > 0 && nn > 0; ++round) {
    const int shift = round == 0 ? 12 : (round == 1 ? 4 : 0);
    const int mask = round == 2 ? 0xF : 0xFF;
    const bool last = (round + 1 == kSplitRounds);
    TOPK_STAGE_MARK(round == 0 ? 11 : (round == 1 ? 13 : 16));

    if (tx < kSplitWarp) {
      int th = -1, above = 0;
      warp_suffix_threshold_256(s_hist, rem, lane, th, above);
      if (!last) {
#pragma unroll
        for (int j = 0; j < kBinsPerLane; ++j) {
          s_hist[lane * kBinsPerLane + j] = 0;
        }
      }
      if (lane == 0) {
        *s_th_refine = th;
        *s_emit = above;
        *s_fill = bb;
        *s_next = 0;
        *s_ties = rem - above;
      }
    }
    __syncthreads();
    TOPK_STAGE_MARK(round == 0 ? 12 : (round == 1 ? 15 : 18));

    const int th = *s_th_refine;
    if (th < 0) {  // the whole remaining bucket fits (defensive)
      for (int i = tx; i < nn; i += BLOCK) {
        const int idx = static_cast<int>(static_cast<uint32_t>(
            (cur == 0 ? buf0 : buf1)[i]));
        const int pos = atomicAdd(s_fill, 1);
        if (pos < TopK) out[pos] = idx;
      }
      TOPK_STAGE_MARK(round == 0 ? 13 : (round == 1 ? 16 : 19));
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
          const int pos = atomicAdd(s_fill, 1);
          if (pos < TopK) out[pos] = static_cast<int>(e);
        } else if (d == th) {
          const int pos = atomicAdd(s_ties, -1);
          if (pos > 0) out[TopK - pos] = static_cast<int>(e);
        }
      }
    } else {
      const int nshift = (round == 0) ? 4 : 0;
      const int nmask = (round == 1) ? 0xF : 0xFF;
      for (int i = tx; i < nn; i += BLOCK) {
        const uint64_t e = cand[i];
        const uint32_t ord = static_cast<uint32_t>(e >> 32);
        const int d = static_cast<int>((ord >> shift) & mask);
        if (d > th) {
          const int pos = atomicAdd(s_fill, 1);
          if (pos < TopK) out[pos] = static_cast<int>(e);
        } else if (d == th) {
          const int p = atomicAdd(s_next, 1);
          if (p < cap) nxt[p] = e;
          topk_common::hist_inc(&s_hist[(ord >> nshift) & nmask]);
        }
      }
    }
    __syncthreads();
    TOPK_STAGE_MARK(round == 0 ? 13 : (round == 1 ? 16 : 19));

    bb += *s_emit;
    rem -= *s_emit;
    nn = *s_next;
    cur ^= 1;
  }

  TOPK_STAGE_MARK(20);
  if (rem > 0 && nn > 0) {  // exact 32-bit ties: any of them is a pick
    const uint64_t* cand = cur == 0 ? buf0 : buf1;
    for (int i = tx; i < nn; i += BLOCK) {
      const int idx = static_cast<int>(static_cast<uint32_t>(cand[i]));
      const int pos = atomicAdd(s_fill, 1);
      if (pos < TopK) out[pos] = idx;
    }
    __syncthreads();
  }
  TOPK_STAGE_MARK(21);

  if (values != nullptr) {
    for (int i = b0 + tx; i < TopK; i += BLOCK) {
      const int idx = out[i];
      values[i] = idx >= 0 ? score[idx] : -INFINITY;
    }
  }
}

// ---------------------------------------------------------------------------
// Shared per-block phases.
// ---------------------------------------------------------------------------
// Vectorized slice scan: a scalar prologue reaches a 16-byte boundary, the
// body consumes float4 (4 elements per thread per step), and a scalar tail
// finishes the slice.  `body4(base, v)` must consume base..base+3.
template <typename F4, typename F1>
__device__ __forceinline__ void scan_slice(const float* __restrict__ score,
                                           int begin, int end, F4&& body4,
                                           F1&& body1) {
  const int tx = threadIdx.x;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(score + begin);
  const int lead = static_cast<int>((16 - (addr & 0xF)) & 0xF) >> 2;
  int head_end = begin + lead;
  if (head_end > end) head_end = end;
  for (int i = begin + tx; i < head_end; i += kSplitThreads) body1(i, score[i]);
  const int nvec = (end - head_end) >> 2;
  const float4* s4 = reinterpret_cast<const float4*>(score + head_end);
  for (int k = tx; k < nvec; k += kSplitThreads) {
    const float4 v = s4[k];
    body4(head_end + (k << 2), v);
  }
  for (int i = head_end + (nvec << 2) + tx; i < end; i += kSplitThreads) {
    body1(i, score[i]);
  }
}

__device__ __forceinline__ void hist_slice(
    const float* __restrict__ score, int begin, int end,
    int* __restrict__ s_hist12) {
  const int tx = threadIdx.x;
  for (int i = tx; i < kSplitBins; i += kSplitThreads) s_hist12[i] = 0;
  __syncthreads();
  auto add1 = [&](int /*i*/, float v) {
    atomicAdd(&s_hist12[static_cast<int>(topk_common::ordered_float(v) >> 20)],
              1);
  };
  scan_slice(
      score, begin, end,
      [&](int base, const float4& v) {
        add1(base, v.x);
        add1(base + 1, v.y);
        add1(base + 2, v.z);
        add1(base + 3, v.w);
      },
      add1);
  __syncthreads();
}

__device__ __forceinline__ void hist_merge_global(
    const int* __restrict__ s_hist12, int* __restrict__ ghist_row) {
  const int tx = threadIdx.x;
  for (int i = tx; i < kSplitBins; i += kSplitThreads) {
    const int c = s_hist12[i];
    if (c != 0) atomicAdd(&ghist_row[i], c);
  }
  __threadfence();
  __syncthreads();
}

template <int TopK>
__device__ __forceinline__ void scatter_slice(
    const float* __restrict__ score, int begin, int end, int th,
    int32_t* __restrict__ out, float* __restrict__ values,
    uint64_t* __restrict__ g_row, int width, int* __restrict__ fill,
    int* __restrict__ cand_n) {
  const int tx = threadIdx.x;
  auto handle = [&](int i, float v) {
    const uint32_t ord = topk_common::ordered_float(v);
    const int bin = static_cast<int>(ord >> 20);
    if (bin > th) {
      const int pos = atomicAdd(fill, 1);
      if (pos < TopK) {
        out[pos] = i;
        if (values != nullptr) values[pos] = v;
      }
    } else if (bin == th) {
      const int p = atomicAdd(cand_n, 1);
      if (p < width) g_row[p] = pack_key_idx(ord, i);
    }
  };
  scan_slice(
      score, begin, end,
      [&](int base, const float4& v) {
        handle(base, v.x);
        handle(base + 1, v.y);
        handle(base + 2, v.z);
        handle(base + 3, v.w);
      },
      handle);
}

// Design B only: while histogramming the slice into LDS, also cache the
// 12-bit coarse bin (2 B/element) in LDS.  The bins survive the per-row
// barrier, so the scatter phase resolves every element without re-reading the
// float.  The bins live at the 16 KiB arena offset (the histogram / threshold
// partition use [0, 16 KiB) in their phases); the refine phase later reuses the
// whole arena for candidates, by which time the bins are dead.
__device__ __forceinline__ void hist_slice_bins(
    const float* __restrict__ score, int begin, int end,
    int* __restrict__ s_hist12, uint16_t* __restrict__ lds_bins) {
  const int tx = threadIdx.x;
  for (int i = tx; i < kSplitBins; i += kSplitThreads) s_hist12[i] = 0;
  __syncthreads();
  auto add1 = [&](int i, float v) {
    const uint32_t ord = topk_common::ordered_float(v);
    const int bin = static_cast<int>(ord >> 20);
    atomicAdd(&s_hist12[bin], 1);
    lds_bins[i - begin] = static_cast<uint16_t>(bin);
  };
  scan_slice(
      score, begin, end,
      [&](int base, const float4& v) {
        add1(base, v.x);
        add1(base + 1, v.y);
        add1(base + 2, v.z);
        add1(base + 3, v.w);
      },
      add1);
  __syncthreads();
}

template <int TopK>
__device__ __forceinline__ void scatter_slice_bins(
    const float* __restrict__ score, int begin, int end, int th,
    int32_t* __restrict__ out, float* __restrict__ values,
    uint64_t* __restrict__ g_row, int width, int* __restrict__ fill,
    int* __restrict__ cand_n, const uint16_t* __restrict__ lds_bins) {
  const int tx = threadIdx.x;
  for (int i = begin + tx; i < end; i += kSplitThreads) {
    const int b = static_cast<int>(lds_bins[i - begin]);
    if (b > th) {
      const int pos = atomicAdd(fill, 1);
      if (pos < TopK) {
        out[pos] = i;
        if (values != nullptr) values[pos] = score[i];
      }
    } else if (b == th) {
      const float v = score[i];
      const uint32_t ord = topk_common::ordered_float(v);
      const int p = atomicAdd(cand_n, 1);
      if (p < width) g_row[p] = pack_key_idx(ord, i);
    }
  }
}

template <int TopK>
__device__ __forceinline__ void write_identity_split(
    const float* __restrict__ score, int32_t* __restrict__ out, int length,
    float* __restrict__ values) {
  naive_topk_cuda(score, out, length, TopK);
  if (values != nullptr) {
    const int tx = threadIdx.x;
    for (int i = tx; i < TopK; i += kSplitThreads) {
      const int idx = out[i];
      values[i] = idx >= 0 ? score[idx] : -INFINITY;
    }
  }
}

// ===========================================================================
// Design C: two launches, "last block of the row" does threshold / refine.
// ===========================================================================
template <int TopK>
__global__ __launch_bounds__(kSplitThreads) void split_kv_hist_kernel(
    FastTopKParams params, SplitWs w, int S) {
  const int row = blockIdx.x / S;
  const int sl = blockIdx.x % S;
  const int len = params.lengths[row];
  if (len <= TopK) return;
  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* score =
      params.input + (size_t)row * params.input_stride + row_start;
  const int tx = threadIdx.x;
  extern __shared__ __align__(16) uint32_t s_arena_u32[];
  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_TRACE_BEGIN(hist);
  int begin, end;
  slice_range(len, S, sl, begin, end);
  int* h = reinterpret_cast<int*>(s_arena_u32);
  hist_slice(score, begin, end, h);
  hist_merge_global(h, w.ghist + (size_t)row * kSplitBins);
  TOPK_TRACE_END(hist);

  __shared__ int s_last;
  if (tx == 0) {
    s_last = (atomicAdd(&w.done1[row], 1) == S - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last == 0) return;

  TOPK_TRACE_BEGIN(suffix);
  __shared__ int s_hist[kSmallKFbRadix];
  __shared__ int s_th, s_above;
  threshold_from_ghist(w.ghist + (size_t)row * kSplitBins, s_hist,
                       reinterpret_cast<int*>(s_arena_u32), &s_th, &s_above, TopK);
  if (tx == 0) {
    w.gth[row] = s_th;
    w.gabove[row] = s_above;
  }
  __syncthreads();
  for (int i = tx; i < kSplitBins; i += kSplitThreads) {
    w.ghist[(size_t)row * kSplitBins + i] = 0;
  }
  if (tx == 0) w.done1[row] = 0;
  TOPK_TRACE_END(suffix);
#if TOPK_TRACE
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("split_kv_hist", TopK, len);
  TOPK_TRACE_NOTE("  row=%d sl=%d\n", row, sl);
#endif
}

template <int TopK>
__global__ __launch_bounds__(kSplitThreads) void split_kv_scatter_kernel(
    FastTopKParams params, SplitWs w, int S, float* values_base) {
  const int row = blockIdx.x / S;
  const int sl = blockIdx.x % S;
  const int len = params.lengths[row];
  const int tx = threadIdx.x;
  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* score =
      params.input + (size_t)row * params.input_stride + row_start;
  int32_t* out = params.indices + (size_t)row * TopK;
  float* values =
      values_base == nullptr ? nullptr : values_base + (size_t)row * TopK;
  const int th = w.gth[row];
  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_TRACE_BEGIN(collect);
  if (len <= TopK) {
    if (sl == 0) write_identity_split<TopK>(score, out, len, values);
  } else {
    int begin, end;
    slice_range(len, S, sl, begin, end);
    scatter_slice<TopK>(score, begin, end, th, out, values,
                        w.cand + (size_t)row * 2 * (size_t)w.width, w.width,
                        &w.fill[row], &w.cand_n[row]);
  }
  __threadfence();
  __syncthreads();
  TOPK_TRACE_END(collect);

  __shared__ int s_last;
  if (tx == 0) {
    s_last = (atomicAdd(&w.done2[row], 1) == S - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last == 0) return;

  TOPK_TRACE_BEGIN(refine);
  if (len > TopK) {
    __shared__ int s_hist[kSmallKFbRadix];
    __shared__ int s_th, s_emit, s_fill, s_next, s_ties;
    extern __shared__ __align__(16) uint32_t s_arena_u32[];
    uint64_t* s_cand0 = reinterpret_cast<uint64_t*>(s_arena_u32);
    uint64_t* s_cand1 = s_cand0 + kSplitCap;
    const int b0 = w.fill[row];
    const int n = w.cand_n[row] < w.width ? w.cand_n[row] : w.width;
    refine_candidates<TopK>(score, out, values,
                           w.cand + (size_t)row * 2 * (size_t)w.width, w.width,
                           s_hist, &s_th, &s_emit, &s_fill, &s_next, &s_ties,
                           s_cand0, s_cand1, b0, n);
  }
  if (tx == 0) {
    w.fill[row] = 0;
    w.cand_n[row] = 0;
    w.done2[row] = 0;
  }
  TOPK_TRACE_END(refine);
#if TOPK_TRACE
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("split_kv_scatter", TopK, len);
  TOPK_TRACE_NOTE("  row=%d sl=%d\n", row, sl);
#endif
}

// ===========================================================================
// Design B: one launch, two per-row generation barriers (resident only).
// ===========================================================================
__device__ __forceinline__ void row_barrier_gen(
    int* __restrict__ arrive, int* __restrict__ gen, int S) {
  const int tx = threadIdx.x;
  __syncthreads();
  if (tx == 0) {
    const int g = *reinterpret_cast<volatile int*>(gen);
    __threadfence();
    const int ticket = atomicAdd(arrive, 1);
    if (ticket == S - 1) {
      __threadfence();
      *reinterpret_cast<volatile int*>(gen) = g + 1;
    }
    // Bounded spin: the occupancy gate makes a timeout unreachable; if it ever
    // fires the row's result is invalid but the kernel cannot hang the GPU.
    for (long it = 0; it < (1L << 26); ++it) {
      if (*reinterpret_cast<volatile int*>(gen) != g) break;
    }
    __threadfence();
  }
  __syncthreads();
}

template <int TopK>
__global__ __launch_bounds__(kSplitThreads) void split_kv_resident_kernel(
    FastTopKParams params, SplitWs w, int S, float* values_base) {
  const int row = blockIdx.x / S;
  const int sl = blockIdx.x % S;
  const int len = params.lengths[row];
  const int tx = threadIdx.x;
  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[row];
  const float* score =
      params.input + (size_t)row * params.input_stride + row_start;
  int32_t* out = params.indices + (size_t)row * TopK;
  float* values =
      values_base == nullptr ? nullptr : values_base + (size_t)row * TopK;
  extern __shared__ __align__(16) uint32_t s_arena_u32[];

  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_STAGE_MARK(0);
  TOPK_TRACE_BEGIN(hist);
  TOPK_STAGE_MARK(1);
  int begin = 0, end = 0;
  if (len > TopK) slice_range(len, S, sl, begin, end);
  // 12-bit LDS bin cache: 2 B/element at the 16 KiB arena offset, kept across
  // the hist -> scatter barrier.  Gate: the histogram (16 KiB) plus the bins
  // (2 * slice) must fit the 48 KiB arena.
  const int max_slice = (len + S - 1) / S;
  const bool use_bins = len > TopK && max_slice <= 16384;
  uint16_t* lds_bins = reinterpret_cast<uint16_t*>(s_arena_u32 + kSplitBins);
  if (len > TopK) {
    int* h = reinterpret_cast<int*>(s_arena_u32);
    if (use_bins) {
      hist_slice_bins(score, begin, end, h, lds_bins);
    } else {
      hist_slice(score, begin, end, h);
    }
    TOPK_STAGE_MARK(2);
    hist_merge_global(h, w.ghist + (size_t)row * kSplitBins);
    TOPK_STAGE_MARK(3);
  } else if (sl == 0) {
    write_identity_split<TopK>(score, out, len, values);
  }
  TOPK_TRACE_END(hist);
  TOPK_TRACE_BEGIN(suffix);

  row_barrier_gen(&w.done1[row], &w.gen1[row], S);

  __shared__ int s_hist[kSmallKFbRadix];
  __shared__ int s_th, s_above, s_th_refine, s_emit, s_fill, s_next, s_ties;
  int th = -1;
  if (len > TopK) {
    threshold_from_ghist(w.ghist + (size_t)row * kSplitBins, s_hist,
                         reinterpret_cast<int*>(s_arena_u32), &s_th, &s_above, TopK);
    th = s_th;
  }
  TOPK_TRACE_END(suffix);
  TOPK_TRACE_BEGIN(collect);
  TOPK_STAGE_MARK(7);
  if (len > TopK) {
    if (use_bins) {
      scatter_slice_bins<TopK>(score, begin, end, th, out, values,
                               w.cand + (size_t)row * 2 * (size_t)w.width,
                               w.width, &w.fill[row], &w.cand_n[row],
                               lds_bins);
    } else {
      scatter_slice<TopK>(score, begin, end, th, out, values,
                          w.cand + (size_t)row * 2 * (size_t)w.width, w.width,
                          &w.fill[row], &w.cand_n[row]);
    }
  }
  __threadfence();
  TOPK_STAGE_MARK(8);
  TOPK_TRACE_END(collect);
  TOPK_TRACE_BEGIN(refine);
  row_barrier_gen(&w.done2[row], &w.gen2[row], S);
  TOPK_STAGE_MARK(9);

  if (sl == 0) {
    if (len > TopK) {
      uint64_t* s_cand0 = reinterpret_cast<uint64_t*>(s_arena_u32);
      uint64_t* s_cand1 = s_cand0 + kSplitCap;
      const int b0 = w.fill[row];
      const int n = w.cand_n[row] < w.width ? w.cand_n[row] : w.width;
      refine_candidates<TopK>(score, out, values,
                             w.cand + (size_t)row * 2 * (size_t)w.width,
                             w.width, s_hist, &s_th_refine, &s_emit, &s_fill,
                             &s_next, &s_ties, s_cand0, s_cand1, b0, n);
    }
    for (int i = tx; i < kSplitBins; i += kSplitThreads) {
      w.ghist[(size_t)row * kSplitBins + i] = 0;
    }
    if (tx == 0) {
      w.fill[row] = 0;
      w.cand_n[row] = 0;
      w.done1[row] = 0;
      w.done2[row] = 0;
    }
  }
  TOPK_STAGE_MARK(22);
#if TOPK_TRACE
  __syncthreads();
  TOPK_TRACE_END(refine);
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("split_kv_resident", TopK, len);
  TOPK_TRACE_NOTE("  row=%d sl=%d n=%d b0=%d\n", row, sl, w.cand_n[row],
                  w.fill[row]);
#endif
}



// ---------------------------------------------------------------------------
// Shape policy and launcher for the small-k long-row split ("split_kv").
//
// Measured on gfx1151 (interleaved bursts, vs the single-CTA small-k kernel):
//   * B <= 4, L >= 65536:  split wins 1.03-2.2x with S = clamp(sms/B, 1, 20),
//     one block per runtime CU;
//   * 5 <= B <= 8, L >= 120000: split wins 1.07-1.61x with S = clamp(1.6*sms/B,
//     1, 20) (more blocks than CUs; the last-block pattern tolerates it);
//   * B >= 16 and short rows: the per-row handshake dominates, keep one CTA per
//     row.
// Design B (one launch, per-row barriers) is the default for B <= 4 where every
// block is resident; otherwise the safe two-launch design C runs.
// Env overrides (read per call so one process can A/B):
//   FLASH_FLOAT_TOPK_SPLIT=0|1              disable / enable (default 1)
//   FLASH_FLOAT_TOPK_SPLIT_MIN_L=<int>      default 65536  (B <= 4)
//   FLASH_FLOAT_TOPK_SPLIT_MIN_L_WIDE=<int> default 120000 (B >= 5)
//   FLASH_FLOAT_TOPK_SPLIT_MAX_B=<int>      default 8
//   FLASH_FLOAT_TOPK_SPLIT_S=<int>          default 0 = the policy above
//   FLASH_FLOAT_TOPK_SPLIT_SPIN=-1|0|1      -1 = auto (B <= 4), 0 = C, 1 = B
//   FLASH_FLOAT_TOPK_SPLIT_DEBUG=0|1        stderr trace of the chosen design
// ---------------------------------------------------------------------------
inline int split_env_int(const char* name, int dflt) {
  const char* s = std::getenv(name);
  return (s == nullptr || s[0] == '\0') ? dflt : std::atoi(s);
}

// S = clamp(block_budget / B, 1, 20): one block per runtime CU for B <= 4 and
// 1.6x that for the many-row shapes.  The device's runtime CU count is used,
// not rocminfo's (this box: rocminfo reports 40, hipGetDeviceProperties 20).
inline int split_s_for(int B) {
  int s = split_env_int("FLASH_FLOAT_TOPK_SPLIT_S", 0);
  if (s <= 0) {
    const int sms = device_sm_count() > 0 ? device_sm_count() : 1;
    const int budget = (B <= 4) ? sms : (sms * 8) / 5;
    s = budget / (B > 0 ? B : 1);
    if (s < 1) s = 1;
    if (s > 20) s = 20;
  }
  if (s < 1) s = 1;
  if (s > kSplitMaxS) s = kSplitMaxS;
  return s;
}

// One shape policy for every k (512/1024/2048).
inline bool use_split_kv(int topk, int B, int L) {
  if (topk != 512 && topk != 1024 && topk != 2048) return false;
  if (split_env_int("FLASH_FLOAT_TOPK_SPLIT", 1) == 0) return false;
  if (B <= 0 || B > kSmallKFbMaxB) return false;
  if (L <= topk || L > kSmallKFbMaxL) return false;
  const int max_b = split_env_int("FLASH_FLOAT_TOPK_SPLIT_MAX_B", 8);
  if (B > max_b) return false;
  const int min_l = (B <= 4)
                        ? split_env_int("FLASH_FLOAT_TOPK_SPLIT_MIN_L", 65536)
                        : split_env_int("FLASH_FLOAT_TOPK_SPLIT_MIN_L_WIDE",
                                        120000);
  if (L < min_l) return false;
  return split_s_for(B) >= 2;
}

// Design B when resident (default for B <= 4), design C otherwise.
template <int TopK>
inline bool launch_split_kv_t(const FastTopKParams& params, int B, int L,
                              float* values_out, cudaStream_t stream) {
  const int width = static_cast<int>(params.input_stride);
  if (width <= 0 || width > kSmallKFbMaxL) return false;
  const int S = split_s_for(B);
  if (S < 2) return false;
  constexpr int nsmem = (int)small_k_fb_smem_bytes();
  SplitWs w = ensure_split_ws(B, width);
  const int nblocks = B * S;

  const int spin_env = split_env_int("FLASH_FLOAT_TOPK_SPLIT_SPIN", -1);
  const bool try_design_b = (spin_env >= 0) ? (spin_env != 0) : (B <= 4);
  if (try_design_b) {
    static const int max_resident = [] {
      int occ = 0, dev = 0, sms = 0;
      if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
              &occ, reinterpret_cast<const void*>(&split_kv_resident_kernel<TopK>),
              kSplitThreads, nsmem) != hipSuccess) {
        occ = 0;
      }
      if (cudaGetDevice(&dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
              cudaSuccess) {
        sms = 0;
      }
      (void)hipGetLastError();
      (void)cudaGetLastError();
      return (occ > 0 && sms > 0) ? occ * sms : 0;
    }();
    static const bool okB = [] {
      return cudaFuncSetAttribute(
                 reinterpret_cast<const void*>(
                     &split_kv_resident_kernel<TopK>),
                 cudaFuncAttributeMaxDynamicSharedMemorySize, nsmem) ==
             cudaSuccess;
    }();
    if (okB && nblocks <= max_resident) {
      split_kv_resident_kernel<TopK><<<nblocks, kSplitThreads, nsmem, stream>>>(
          params, w, S, values_out);
      if (split_env_int("FLASH_FLOAT_TOPK_SPLIT_DEBUG", 0) != 0) {
        fprintf(stderr,
                "[split_kv] design=B k=%d B=%d L=%d S=%d blocks=%d\n", TopK, B,
                L, S, nblocks);
      }
      return cudaGetLastError() == cudaSuccess;
    }
    // Not resident: use the safe two-launch design instead of risking a hang.
  }

  static const bool okC = [] {
    return cudaFuncSetAttribute(
               reinterpret_cast<const void*>(&split_kv_hist_kernel<TopK>),
               cudaFuncAttributeMaxDynamicSharedMemorySize, nsmem) ==
               cudaSuccess &&
           cudaFuncSetAttribute(
               reinterpret_cast<const void*>(&split_kv_scatter_kernel<TopK>),
               cudaFuncAttributeMaxDynamicSharedMemorySize, nsmem) ==
               cudaSuccess;
  }();
  if (!okC) {
    (void)cudaGetLastError();
    return false;
  }
  split_kv_hist_kernel<TopK><<<nblocks, kSplitThreads, nsmem, stream>>>(params,
                                                                        w, S);
  split_kv_scatter_kernel<TopK><<<nblocks, kSplitThreads, nsmem, stream>>>(
      params, w, S, values_out);
  if (split_env_int("FLASH_FLOAT_TOPK_SPLIT_DEBUG", 0) != 0) {
    fprintf(stderr, "[split_kv] design=C k=%d B=%d L=%d S=%d blocks=%d\n",
            TopK, B, L, S, nblocks);
  }
  return cudaGetLastError() == cudaSuccess;
}

// Runtime dispatch on the padded top-k; the split is unsorted-only (the sorted
// bitonic stays on the small-k path).
inline bool launch_split_kv(int topk, const FastTopKParams& params, int B, int L,
                            float* values_out, cudaStream_t stream) {
  switch (topk) {
    case 512:
      return launch_split_kv_t<512>(params, B, L, values_out, stream);
    case 1024:
      return launch_split_kv_t<1024>(params, B, L, values_out, stream);
    case 2048:
      return launch_split_kv_t<2048>(params, B, L, values_out, stream);
    default:
      return false;
  }
}


inline bool fast_topk_split_kv(
    const FastTopKParams& params, int B, int topk, int L,
    cudaStream_t stream, float* values_out = nullptr,
    bool sorted = false) {
  // Long-row shapes for any k (512/1024/2048): the row split is the primary
  // path (the single-CTA small-k kernel declined this shape in
  // try_launch_fused_small_k).  Falls through to the 3-stage pipeline if the
  // split cannot be enqueued.
  if (!sorted && use_split_kv(topk, B, L)) {
    if (launch_split_kv(topk, params, B, L, values_out, stream)) {
      return true;  // indices and values were written by the split path
    }
    (void)cudaGetLastError();
  }

  const int splits = split_count(L);
  const int cap = candidate_cap(L);
  const size_t bytes = workspace_bytes(B, L);

  void* raw = workspace(bytes);

  char* p = static_cast<char*>(raw);
  auto take_i = [&](size_t n) {
    int32_t* r = reinterpret_cast<int32_t*>(p);
    p += n * sizeof(int32_t);
    return r;
  };
  auto take_f = [&](size_t n) {
    float* r = reinterpret_cast<float*>(p);
    p += n * sizeof(float);
    return r;
  };
  int32_t* hist = take_i((size_t)B * splits * RADIX);
  int32_t* thr = take_i(B);
  int32_t* base = take_i(B);
  int32_t* cursor = take_i((size_t)B * RADIX);
  int32_t* cand_n = take_i(B);
  int32_t* cand_i = take_i((size_t)B * cap);
  float* cand_v = take_f((size_t)B * cap);
  int32_t* cand_i2 = take_i((size_t)B * cap);
  float* cand_v2 = take_f((size_t)B * cap);

  hipMemsetAsync(cand_n, 0, sizeof(int32_t) * (size_t)B, stream);
  // A/B switch: 1 = multi-block histogram (default), 0 = the original single
  // CTA per row (kept for comparison)
  static const bool mlb_enabled = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST");
    if (s == nullptr) s = std::getenv("FLASH_FLOAT_TOPK_ROCM_SINGLE_HIST");
    return !(s != nullptr && std::atoi(s) != 0);
  }();
  // Rows already fill the GPU when B >= CU; then the extra histogram kernel and
  // its scratch traffic cost more than the parallelism buys (measured: B=128 is
  // 5-12% slower with multi-block hist).
  const bool use_mlb_hist = mlb_enabled && B < device_sm_count();
  if (use_mlb_hist) {
    local_histogram<<<dim3(B, splits), kThreadsPerBlock, 0, stream>>>(params, splits, hist);
    reduce_histogram_threshold<<<B, RADIX, 0, stream>>>(
        hist, params.lengths, splits, topk, thr, base, cursor);
  } else {
    reduce_histogram_threshold_single_hist<<<B, kThreadsPerBlock, 0, stream>>>(params, topk, thr, base, cursor);
  }
  compact_indices<<<dim3(B, splits), kThreadsPerBlock, 0, stream>>>(
      params, topk, thr, cursor, cand_i, cand_v, cand_n, splits, cap);
  refine_residual<<<B, kThreadsPerBlock, 0, stream>>>(
      params.indices, cand_i, cand_v, cand_n, cand_i2, cand_v2, base, topk, cap);

  const auto rc = cudaGetLastError();
  if (rc != cudaSuccess) {
    throw std::runtime_error(std::string("amdgpu topk failed: ") + ::cudaGetErrorString(rc));
  }
  return false;  // 3-stage writes indices only; the caller gathers values
}

}  // namespace amdgpu

#endif  // __HIP_PLATFORM_AMD__
