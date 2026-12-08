#pragma once

// ---------------------------------------------------------------------------
// Single-CTA short-sequence small-K top-k (TopK in {512, 1024, 2048}, L <= 16384).
//
// Rationale : for short L the distributed (NoC cluster) radix spends a fixed
// cross-CTA histogram-reduction + cluster barrier cost every refinement round,
// which dominates the small amount of work.
//
// This specialization runs ONE CTA per row:
//   - no NoC reduce,
//   - no cluster barriers.
//
// After benchmarking we denied TMA streaming to hide partial hist reduction.
// The long-row fallback (top_small_k_fb.cuh) takes over for L > 16384.
//
// The monotonic keys, 256-bin suffix scan, threshold search, candidate
// refinement digits and the final (value,index) bitonic sort live in
// topk_common.cuh and are shared with the long-row fallback.  This kernel now
// uses the same raw monotonic fp16 coarse key + float32 residual rounds as
// top_small_k_fb.cuh, so the host dispatcher can feed both raw logits and the
// legacy shifted domain without reinterpreting the input.
// ---------------------------------------------------------------------------

#include "topk_common.cuh"
#include "topk_trace_macros.h"

// Maximum row length handled by this path.
constexpr int SMALL_K_MAX_L = 16384;

#ifdef SMALL_K_CTA_CTRL

// Survivor buffer capacity (>= TopK + margin).  Overridable for tuning and
// for running the short path on devices with a smaller LDS budget.
#ifndef SMALL_K_CAP
#define SMALL_K_CAP 8192
#endif

template <int TopK, bool Sorted = false>
__global__ __launch_bounds__(kThreadsPerBlock)
void topk_kernel_small_k(
    const FastTopKParams params, int64_t* __restrict__ out64,
    float* __restrict__ values_out) {
  const auto& [input, row_starts, indices, lengths, input_stride] = params;

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto indice = indices + bid * TopK;
  const auto score = input + bid * input_stride;

  const int tx = threadIdx.x;
  const int lane_id = tx % WARP_SIZE;
  constexpr int BLOCK_SIZE = kThreadsPerBlock;
  if constexpr (Sorted) {
    static_assert(TopK <= kThreadsPerBlock,
                  "the shared one-element-per-thread bitonic needs TopK <= block");
  }

  extern __shared__ __align__(16) char sk_smem[];

  // Store the picks in value-descending order (or just expose values/index64)
  // once the selection is complete.  Overlays s_bin, whose 16 KiB capacity is
  // at least TopK * sizeof(uint64_t) for TopK <= 2048.
  auto write_result = [&]() {
    if constexpr (Sorted) {
      uint64_t* s_sort = reinterpret_cast<uint64_t*>(sk_smem);
      if (tx < TopK) {
        const int idx = indice[tx];
        uint64_t key = ~0ull;
        if (idx >= 0) {
          const uint32_t ord = topk_common::ordered_float(score[idx + row_start]);
          key = (static_cast<uint64_t>(~ord) << 32) |
                static_cast<uint32_t>(idx);
        }
        s_sort[tx] = key;
      }
      __syncthreads();
      topk_common::bitonic_sort_u64<(uint32_t)TopK>(s_sort);
      if (tx < TopK) {
        const uint32_t idx = static_cast<uint32_t>(s_sort[tx]);
        const bool valid = idx < static_cast<uint32_t>(length);
        const int32_t result = valid ? static_cast<int32_t>(idx) : -1;
        indice[tx] = result;
        if (values_out != nullptr) {
          values_out[tx] =
              valid ? topk_common::unordered_float(
                          ~static_cast<uint32_t>(s_sort[tx] >> 32))
                    : -INFINITY;
        }
        if (out64 != nullptr) out64[tx] = static_cast<int64_t>(result);
      }
    } else {
      for (int i = tx; i < TopK; i += BLOCK_SIZE) {
        const int idx = indice[i];
        if (values_out != nullptr) {
          values_out[i] = idx >= 0 ? score[idx + row_start] : -INFINITY;
        }
        if (out64 != nullptr) out64[i] = static_cast<int64_t>(idx);
      }
    }
  };

  if (length <= TopK) {
    naive_topk_cuda(score, indice, length, TopK);
    __syncthreads();
    write_result();
    return;
  }
  if (length > SMALL_K_MAX_L) {
    return;  // dispatched only for L <= SMALL_K_MAX_L
  }

  // TODO (yiakwy) : use external memory in case of template instantiation for each TopK
  __shared__ int s_hist[2][RADIX + 128];
  __shared__ int s_threshold_bin;
  __shared__ int s_num_in[2];
  __shared__ int s_write_ptr;

  char* sk_ptr = sk_smem;

  uint8_t* s_bin = reinterpret_cast<uint8_t*>(sk_ptr);
  sk_ptr += SMALL_K_MAX_L;

  unsigned* s_key[2];
  s_key[0] = reinterpret_cast<unsigned*>(sk_ptr);
  sk_ptr += (size_t)SMALL_K_CAP * sizeof(unsigned);

  s_key[1] = reinterpret_cast<unsigned*>(sk_ptr);
  sk_ptr += (size_t)SMALL_K_CAP * sizeof(unsigned);

  unsigned* s_idx[2];
  s_idx[0] = reinterpret_cast<unsigned*>(sk_ptr);
  sk_ptr += (size_t)SMALL_K_CAP * sizeof(unsigned);
  s_idx[1] = reinterpret_cast<unsigned*>(sk_ptr);
  sk_ptr += (size_t)SMALL_K_CAP * sizeof(unsigned);

  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_TRACE_BEGIN(hist);

  if (tx < RADIX + 1) {
    s_hist[0][tx] = 0;
  }
  if (tx == 0) {
    s_threshold_bin = 0;
    s_write_ptr = 0;
    s_num_in[0] = 0;
  }
  __syncthreads();

  const float* base = score + row_start;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(base) & 0xF) == 0);
  const int nvec = length >> 2;
  const int vec_end = aligned4 ? (nvec << 2) : 0;

  if (aligned4) {
    const float4* b4 = reinterpret_cast<const float4*>(base);
    for (int i = tx; i < nvec; i += BLOCK_SIZE) {
      const float4 v = b4[i];
      const int p = i << 2;

      const uint8_t k0 = topk_common::coarse_key(v.x);
      const uint8_t k1 = topk_common::coarse_key(v.y);
      const uint8_t k2 = topk_common::coarse_key(v.z);
      const uint8_t k3 = topk_common::coarse_key(v.w);

      *reinterpret_cast<uint32_t*>(&s_bin[p]) =
          (uint32_t)k0 | ((uint32_t)k1 << 8) | ((uint32_t)k2 << 16) | ((uint32_t)k3 << 24);

      topk_common::hist_inc(&s_hist[0][k0]);
      topk_common::hist_inc(&s_hist[0][k1]);
      topk_common::hist_inc(&s_hist[0][k2]);
      topk_common::hist_inc(&s_hist[0][k3]);
    }
  }
  for (int idx = vec_end + tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = topk_common::coarse_key(base[idx]);
    s_bin[idx] = bin;
    topk_common::hist_inc(&s_hist[0][bin]);
  }
  __syncthreads();

  TOPK_TRACE_END(hist);
  TOPK_TRACE_BEGIN(suffix);

  if (tx < WARP_SIZE) {
    topk_common::warp_suffix_sum_256(s_hist[0], s_hist[1], lane_id);
  }
  __syncthreads();

  if (topk_common::find_threshold_bin(s_hist[1], TopK, tx) >= 0) {
    s_threshold_bin = tx;
  }
  __syncthreads();

  const int threshold_bin = s_threshold_bin;
  int global_remainder = TopK - s_hist[1][threshold_bin + 1];

  TOPK_TRACE_END(suffix);
  TOPK_TRACE_BEGIN(collect);

  const bool want_cand = global_remainder > 0;
  if (tx < RADIX) {
    s_hist[0][tx] = 0;
  }
  if (tx == 0) {
    s_write_ptr = 0;
    s_num_in[0] = 0;
  }
  __syncthreads();

  auto collect_one = [&](int idx, int bin, float val) {
    if (bin > threshold_bin) {
      const int pos = s_hist[1][bin + 1] + ::atomicAdd(&s_hist[0][bin], 1);
      if (pos < TopK) {
        indice[pos] = idx;
      }
    } else if (want_cand && bin == threshold_bin) {
      const uint32_t key = topk_common::ordered_float(val);
      const int pos = ::atomicAdd(&s_num_in[0], 1);
      if (pos < SMALL_K_CAP) {
        s_key[0][pos] = key;
        s_idx[0][pos] = idx;
      }
    }
  };

  if (aligned4) {
    const float4* b4 = reinterpret_cast<const float4*>(base);
    for (int i = tx; i < nvec; i += BLOCK_SIZE) {
      const int p = i << 2;
      const uint32_t packed = *reinterpret_cast<const uint32_t*>(&s_bin[p]);
      const float4 v = b4[i];

      collect_one(p, (int)(packed & 0xFFu), v.x);

      collect_one(p + 1, (int)((packed >> 8) & 0xFFu), v.y);
      collect_one(p + 2, (int)((packed >> 16) & 0xFFu), v.z);
      collect_one(p + 3, (int)((packed >> 24) & 0xFFu), v.w);
    }
  }

  for (int idx = vec_end + tx; idx < length; idx += BLOCK_SIZE) {
    collect_one(idx, s_bin[idx], base[idx]);
  }
  __syncthreads();

  TOPK_TRACE_END(collect);
  TOPK_TRACE_BEGIN(refine);

  int* out_ptr = indice + (TopK - global_remainder);
  int rem = global_remainder;
  int sub_cur = 0;

  // Refine the boundary bucket with the same exact float32 key bytes as
  // top_small_k_fb.cuh.  No int(x) residual rescaling: raw scores are exact.
  for (int round = 0; round < topk_common::kRefineRounds && rem > 0; ++round) {
    const int scan_size = s_num_in[sub_cur];
    const int shift = topk_common::kRefineShift - (round << 3);

    if (tx < RADIX + 1) {
      s_hist[0][tx] = 0;
    }
    if (tx == 0) {
      s_threshold_bin = 0;
      s_write_ptr = 0;
      s_num_in[sub_cur ^ 1] = 0;
    }
    __syncthreads();

    for (int i = tx; i < scan_size; i += BLOCK_SIZE) {
      const int sub_bin = (int)((s_key[sub_cur][i] >> shift) & 0xFFu);
      topk_common::hist_inc(&s_hist[0][sub_bin]);
    }
    __syncthreads();

    if (tx < WARP_SIZE) {
      topk_common::warp_suffix_sum_256(s_hist[0], s_hist[1], lane_id);
    }
    __syncthreads();

    if (topk_common::find_threshold_bin(s_hist[1], rem, tx) >= 0) {
      s_threshold_bin = tx;
    }
    __syncthreads();

    const int next_threshold_bin = s_threshold_bin;
    const int next_remainder = rem - s_hist[1][next_threshold_bin + 1];
    const int sub_next = sub_cur ^ 1;

    for (int i = tx; i < scan_size; i += BLOCK_SIZE) {
      const uint32_t key = s_key[sub_cur][i];
      const int sub_bin = (int)((key >> shift) & 0xFFu);
      if (sub_bin > next_threshold_bin) {
        const int pos = ::atomicAdd(&s_write_ptr, 1);
        if (pos < rem) {
          out_ptr[pos] = s_idx[sub_cur][i];
        }
      } else if (sub_bin == next_threshold_bin && next_remainder > 0) {
        const int pos = ::atomicAdd(&s_num_in[sub_next], 1);
        if (pos < SMALL_K_CAP) {
          s_key[sub_next][pos] = key;
          s_idx[sub_next][pos] = s_idx[sub_cur][i];
        }
      }
    }
    __syncthreads();

    out_ptr += rem - next_remainder;
    rem = next_remainder;
    sub_cur = sub_next;
  }

  if (rem > 0) {
    // Exact 32-bit ties: any of the remaining candidates is a valid pick.
    const unsigned* s_idx_fin = s_idx[sub_cur];
    const int n = s_num_in[sub_cur];
    if (tx == 0) s_write_ptr = 0;
    __syncthreads();
    for (int i = tx; i < n; i += BLOCK_SIZE) {
      const int pos = ::atomicAdd(&s_write_ptr, 1);
      if (pos < rem) {
        out_ptr[pos] = s_idx_fin[i];
      }
    }
    __syncthreads();
  }

  TOPK_TRACE_END(refine);

#if TOPK_TRACE
  if constexpr (Sorted) TOPK_TRACE_BEGIN(sort);
#endif
  __syncthreads();
  write_result();
#if TOPK_TRACE
  if constexpr (Sorted) TOPK_TRACE_END(sort);
  __syncthreads();
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("top_small_k", TopK, length);
#endif
}

template <int TopK, bool Sorted = false>
bool launch_topk_kernel_small_k(
    const FastTopKParams& params, int B, int64_t* out64, float* values_out,
    cudaStream_t stream) {
  constexpr size_t smem = (size_t)SMALL_K_MAX_L + 2 * (size_t)SMALL_K_CAP * sizeof(float) +
                          2 * (size_t)SMALL_K_CAP * sizeof(unsigned);
  static const bool smem_ok = [] {
    return cudaFuncSetAttribute(
               &topk_kernel_small_k<TopK, Sorted>,
               cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess;
  }();
  if (!smem_ok) {
    // Clear the sticky error from the rejected opt-in (e.g. gfx1151 has 64 KiB
    // LDS); the caller falls back to the long-row kernel.
    (void)cudaGetLastError();
    return false;
  }
  topk_kernel_small_k<TopK, Sorted><<<B, kThreadsPerBlock, smem, stream>>>(
      params, out64, values_out);
  return cudaGetLastError() == cudaSuccess;
}

#endif  // SMALL_K_CTA_CTRL
