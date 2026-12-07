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
#include <cstdlib>
#include <stdexcept>

#include "hip_compat.cuh"

// AMDGPU adaptation of our distributed radix TopK (NoC fallback).
//
// The CUDA algorithm lives in fast_topk_split_kv_cuda_tl as one device function
// that relies on cluster DSMEM / a cooperative grid barrier. On this device
// those stages must be separate launches, so each kernel below is one stage of
// that function (histogram -> threshold -> emit -> refine) bridged by HBM
// scratch; the math and the RADIX / convert_to_uint8 helpers are shared.
//
//  > write partials on L2 scratch memory and reduce in one block
//
// gfx1151 has no thread-block clusters and reports
// hipDeviceAttributeCooperativeLaunch == 0, therefore the algorithm turned
// into three explicit launches, which keeps every phase testable and is
// HIP-graph capturable:
//
//   P1  one CTA per row   8-bit histogram -> serial 256-bin suffix scan ->
//                         threshold, base and cursors
//   P2  grid (B, splits)  the only full-row pass: emit everything above the
//                         threshold to its suffix position (global atomic
//                         cursor), append the boundary bucket to candidates
//   P3  one CTA per row   refine the candidates, one 8-bit digit per round
//
// It handles any row length, including L <= topk (identity selection).
namespace amdgpu {

// RADIX / kThreadsPerBlock come from the CUDA translation unit; only the
// refinement depth is AMDGPU-specific.
constexpr int kRounds = 3;  // 8 + 3*8 = 32 bits of key precision

// Same 8-bit monotonic key as the CUDA side (convert_to_uint8 /
// convert_to_monotonic_8bit). The CUDA helper converts int -> uint8_t, so a
// negative input wraps to a *high* key; CUDA callers always stay in the
// [0,255] residual domain, while the AMDGPU entry also receives raw logits
// (YuE2), so clamp the input before reusing the same mapping.
__device__ __forceinline__ int key8(float v) {
  return static_cast<int>(convert_to_uint8(fminf(fmaxf(v, 0.0f), 255.0f)));
}

// Next radix digit of a residual in [0, 256): the CUDA code spells this inline
// as `(val - threshold_bin) * RADIX` inside fast_topk_split_kv_cuda_tl; it is
// the same 8-bit mapping applied to the residual.
__device__ __forceinline__ int digit8(float res) {
  return static_cast<int>(convert_to_uint8(fminf(fmaxf(res, 0.0f), 255.0f)));
}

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
    const int k = key8(x[i]);
    atomicAdd(&s_hist[k], 1);
  }
  __syncthreads();

  if (tx == 0) {
    // 256 bins: one serial scan is exact and monotonic; the parallel scan was
    // a source of non-monotonic suffixes on RDNA and left rows without a
    // threshold.
    for (int b = RADIX - 2; b >= 0; --b) s_hist[b] += s_hist[b + 1];
    s_hist[RADIX] = 0;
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
      atomicAdd(&s_hist[warp][key8(v.x)], 1);
      atomicAdd(&s_hist[warp][key8(v.y)], 1);
      atomicAdd(&s_hist[warp][key8(v.z)], 1);
      atomicAdd(&s_hist[warp][key8(v.w)], 1);
    }
    for (int i = begin + (nvec << 2) + tx; i < end; i += kThreadsPerBlock) {
      atomicAdd(&s_hist[warp][key8(x[i])], 1);
    }
  } else {
    for (int i = begin + tx; i < end; i += kThreadsPerBlock) {
      atomicAdd(&s_hist[warp][key8(x[i])], 1);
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

  if (tx == 0) {
    for (int b = RADIX - 2; b >= 0; --b) s_hist[b] += s_hist[b + 1];
    s_hist[RADIX] = 0;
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
    const int k = key8(v);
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
      atomicAdd(&s_hist[digit8(cur_v[i])], 1);
    }
    __syncthreads();

    if (tx == 0) {
      for (int b = RADIX - 2; b >= 0; --b) s_hist[b] += s_hist[b + 1];
      s_hist[RADIX] = 0;
    }
    __syncthreads();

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
      const int d = digit8(cur_v[i]);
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

inline int candidate_cap(int topk, int L) {
  return MIN(L, MAX(8192, 4 * topk));
}

// One flat workspace: 3 per-row ints + per-bin cursors + 2 ping-pong candidate
// buffers. Same layout for the at::empty and the hipMalloc variants.
inline size_t workspace_bytes(int B, int topk, int L) {
  const int cap = candidate_cap(topk, L);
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

inline void fast_topk_split_kv(
    const FastTopKParams& params, int B, int topk, int L, cudaStream_t stream) {
  const int splits = split_count(L);
  const int cap = candidate_cap(topk, L);
  const size_t bytes = workspace_bytes(B, topk, L);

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
}

}  // namespace amdgpu

#endif  // __HIP_PLATFORM_AMD__
