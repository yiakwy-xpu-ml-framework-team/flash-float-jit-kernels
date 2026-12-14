// SPDX-License-Identifier: Apache-2.0
// Portable CUDA + HIP helpers shared by the two single-CTA small-k paths:
//   * top_small_k.cuh                 L <= SMALL_K_MAX_L (16384), fully cached in LDS
//   * strix_halo/top_small_k_fb.cuh  16384 < L <= 200000, partially cached in LDS,
//                                     streaming when data does not fit LDS
//
// Everything here must compile with nvcc and hipcc: no cluster/NoC, no
// cooperative launch, no platform-specific atomics beyond the guarded
// red.shared/atomic lowering below.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#else

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#endif // defined(__HIP_PLATFORM_AMD__)

namespace topk_common {

constexpr int kRadix = 256;

// ---------------------------------------------------------------------------
// One warp-size / full-mask source of truth.
//
//   CUDA: 32-lane warps, 32-bit mask.
//   HIP gfx9 (CDNA3/CDNA4): 64-lane waves, all 64 mask bits active.
//   HIP gfx10/11/12 (RDNA): 32-lane waves.  The HIP shuffle API still takes a
//   64-bit mask, so FULL_MASK is 0xffffffffull (low 32 bits meaningful, high
//   32 bits zero) even though the active wave is only 32 lanes.
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__)
using mask_type = unsigned long long;
#if defined(__GFX9__)
constexpr int kWarpSize = 64;
constexpr mask_type kFullMask = ~static_cast<mask_type>(0);
#else
constexpr int kWarpSize = 32;
constexpr mask_type kFullMask = 0xffffffffull;
#endif
#else
using mask_type = unsigned int;
constexpr int kWarpSize = 32;
constexpr mask_type kFullMask = 0xffffffffu;
#endif

// ---------------------------------------------------------------------------
// Shuffle wrappers.  HIP's __shfl_xor has no explicit mask; its wave mask is
// implicit.  __shfl_down_sync takes kFullMask (64-bit on HIP, 32-bit on CUDA).
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ T shfl_xor(T v, int lane_mask) {
#if defined(__HIP_PLATFORM_AMD__)
  return __shfl_xor(v, lane_mask, kWarpSize);
#else
  return __shfl_xor_sync(kFullMask, v, lane_mask, kWarpSize);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_down(T v, int delta) {
  return __shfl_down_sync(kFullMask, v, delta, kWarpSize);
}

// ---------------------------------------------------------------------------
// Canonical monotonic mappings (exact, order-preserving).
// ---------------------------------------------------------------------------
namespace monotonic {

__device__ __forceinline__ uint32_t ordered_float(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float unordered_float(uint32_t ord) {
  const uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
  return __uint_as_float(bits);
}

// Legacy int(x) residual bin.  This is NOT the 32-bit ordered_float mapping:
// it keeps the integer part only and is used by the shifted-domain 3-stage
// refinement.  Kept here because its bin order is monotonic in the legacy
// residual domain.
__device__ __forceinline__ uint8_t convert_to_monotonic_8bit(float x) {
  return static_cast<uint8_t>(__float2int_rd(x));
}

__device__ __forceinline__ uint16_t ordered_half(__half h) {
  const uint16_t bits = __half_as_ushort(h);
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits | 0x8000u);
}

}  // namespace monotonic

// ---------------------------------------------------------------------------
// Legacy / coarse mappings.  These intentionally approximate the exact key
// or assume the shifted [0, 255] residual domain; do not mix them with
// monotonic::ordered_float.
// ---------------------------------------------------------------------------
namespace legacy_non_monotonic {

// 12-bit fp16 coarse key used by the sampled multi-cluster path.
__device__ __forceinline__ uint32_t coarse_key_fp16_12(float x) {
  return static_cast<uint32_t>(monotonic::ordered_half(__float2half_rn(x)) >> 4);
}

// dsv4-style coarse key: top 8 bits of the ordered fp16 key.
__device__ __forceinline__ uint32_t coarse_key_fp16_8(float x) {
  return static_cast<uint32_t>(monotonic::ordered_half(__float2half_rn(x)) >> 8);
}

// Ordered float32 top byte (3 residual bytes).
__device__ __forceinline__ uint32_t coarse_key_fp32(float x) {
  return monotonic::ordered_float(x) >> 24;
}

#ifndef TOPK_COMMON_COARSE_FP16
#define TOPK_COMMON_COARSE_FP16 1
#endif

constexpr int kRefineRounds = TOPK_COMMON_COARSE_FP16 ? 4 : 3;
constexpr int kRefineShift = TOPK_COMMON_COARSE_FP16 ? 24 : 16;

// Compile-time selector for the legacy small-k coarse key.  This is a macro,
// not a third mapping function, so there is no coarse_key wrapper.
#if TOPK_COMMON_COARSE_FP16
#define TOPK_COARSE_KEY(x) topk_common::legacy_non_monotonic::coarse_key_fp16_8(x)
#else
#define TOPK_COARSE_KEY(x) topk_common::legacy_non_monotonic::coarse_key_fp32(x)
#endif

#ifndef USE_MONOLIC_RADIX
#define USE_MONOLIC_RADIX 1
#endif

#if !USE_MONOLIC_RADIX && !defined(TOPK_ALLOW_HALF_RADIX_KEY)
#error "topk_common: monolithic int(x) radix key required; define TOPK_ALLOW_HALF_RADIX_KEY to opt into the legacy half-bit mapping"
#endif

__device__ __forceinline__ uint8_t convert_to_uint8(float x) {
#if USE_MONOLIC_RADIX
  return monotonic::convert_to_monotonic_8bit(x);
#else
  return static_cast<uint8_t>(monotonic::ordered_half(__float2half_rn(x)) >> 8);
#endif
}

}  // namespace legacy_non_monotonic

// Backward-compatible unqualified names used by existing kernels.
using monotonic::convert_to_monotonic_8bit;
using monotonic::ordered_float;
using monotonic::unordered_float;
using legacy_non_monotonic::convert_to_uint8;
using legacy_non_monotonic::kRefineRounds;
using legacy_non_monotonic::kRefineShift;

// ---------------------------------------------------------------------------
// 256-bin histogram / suffix scan primitives.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void hist_inc(int* slot) {
#if defined(__HIP_PLATFORM_AMD__)
  ::atomicAdd(slot, 1);  // no PTX on AMD; lowers to ds_add_u32
#else
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(slot));
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(a), "r"(1) : "memory");
#endif
}

// Inclusive suffix sum over 256 bins, one wave, kRadix/kWarpSize bins per lane
// (8 on RDNA wave32, 4 on CDNA wave64).  out[b] = sum(hist[b..255]),
// out[256] = 0.
__device__ __forceinline__ void warp_suffix_sum_256(
    const int* hist, int* out, int lane) {
  constexpr int kBinsPerLane = kRadix / kWarpSize;
  static_assert(kRadix % kWarpSize == 0, "radix must divide evenly over a wave");
  int loc[kBinsPerLane];
#pragma unroll
  for (int j = 0; j < kBinsPerLane; ++j) {
    loc[j] = hist[lane * kBinsPerLane + j];
  }
  int within[kBinsPerLane];
  int acc = 0;
#pragma unroll
  for (int j = kBinsPerLane - 1; j >= 0; --j) {
    acc += loc[j];
    within[j] = acc;
  }
  const int lane_total = acc;

  int x = lane_total;
#pragma unroll
  for (int off = 1; off < kWarpSize; off <<= 1) {
    const int t = shfl_down(x, off);
    if (lane + off < kWarpSize) {
      x += t;
    }
  }
  const int excl = x - lane_total;
#pragma unroll
  for (int j = 0; j < kBinsPerLane; ++j) {
    out[lane * kBinsPerLane + j] = within[j] + excl;
  }
  if (lane == 0) {
    out[kRadix] = 0;
  }
}

// Block-wide BASE-step inclusive suffix sum over the 256 bins.  Kept for the
// multi-CTA / harnessed CUDA paths; single-CTA kernels use the one-wave
// warp_suffix_sum_256 above.  The result lands in s_hist_buf[ITERATIONS & 1],
// i.e. s_hist_buf[0] for BASE in {2,4,16} and s_hist_buf[1] for BASE=256.
// BASE is a compile-time choice; only the values that divide 256 are valid.
template <int BASE>
__device__ __forceinline__ void radix_prefix_sum(
    int s_hist_buf[2][kRadix + 128], const int tx) {
  static_assert((BASE & (BASE - 1)) == 0, "BASE must be a power of 2");
  static_assert(
      BASE == 2 || BASE == 4 || BASE == 16 || BASE == kRadix,
      "radix_prefix_sum supports BASE 2, 4, 16, or 256");

  constexpr int ITERATIONS = (BASE == 2) ? 8 : (BASE == 4) ? 4 : (BASE == 16) ? 2 : 1;

  int base_pow = 1;

#pragma unroll
  for (int i = 0; i < ITERATIONS; ++i) {
    const int k = i & 1;
    if (tx < kRadix) {
      int value = s_hist_buf[k][tx];

#pragma unroll(BASE - 1)
      for (int j = 1; j < BASE; ++j) {
        int offset = j * base_pow;
        if (tx + offset < kRadix) {
          value += s_hist_buf[k][tx + offset];
        }
      }

      s_hist_buf[k ^ 1][tx] = value;
    }
    base_pow *= BASE;
    __syncthreads();
  }
}

// Find the bin with suffix[bin] > target && suffix[bin+1] <= target.
__device__ __forceinline__ int find_threshold_bin(
    const int* suffix, int target, int tx) {
  if (tx < kRadix && suffix[tx] > target && suffix[tx + 1] <= target) {
    return tx;
  }
  return -1;
}

// ---------------------------------------------------------------------------
// Bitonic sort of (inverted value key << 32 | index) keys, ascending.
// One element per thread; N <= blockDim.x.  Strides below a warp use
// shuffles; wider strides use LDS.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int lane_mask) {
  const uint32_t lo = shfl_xor(static_cast<uint32_t>(v), lane_mask);
  const uint32_t hi = shfl_xor(static_cast<uint32_t>(v >> 32), lane_mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

template <uint32_t N, uint32_t K, uint32_t J>
__device__ __forceinline__ uint64_t bitonic_stage(
    uint64_t v, uint64_t* __restrict__ s_vals, uint32_t tx) {
  const bool up = (tx & K) == 0;
  const bool lower = (tx & J) == 0;
  uint64_t w;
  if constexpr (J >= (uint32_t)kWarpSize) {
    __syncthreads();
    if (tx < N) s_vals[tx] = v;
    __syncthreads();
    w = (tx < N) ? s_vals[tx ^ J] : ~0ull;
  } else {
    w = shfl_xor_u64(v, static_cast<int>(J));
  }
  const bool take_min = (lower == up);
  if (take_min) return v < w ? v : w;
  return v > w ? v : w;
}

template <uint32_t N, uint32_t K, uint32_t J>
__device__ __forceinline__ uint64_t bitonic_network(
    uint64_t v, uint64_t* __restrict__ s_vals, uint32_t tx) {
  v = bitonic_stage<N, K, J>(v, s_vals, tx);
  if constexpr (J > 1) {
    return bitonic_network<N, K, J / 2>(v, s_vals, tx);
  } else if constexpr (K < N) {
    return bitonic_network<N, K * 2, K>(v, s_vals, tx);
  } else {
    return v;
  }
}

template <uint32_t N>
__device__ __forceinline__ void bitonic_sort_u64(uint64_t* __restrict__ s_vals) {
  static_assert(N >= 64 && (N & (N - 1)) == 0, "N must be a power of two");
  const uint32_t tx = threadIdx.x;
  uint64_t v = tx < N ? s_vals[tx] : ~0ull;
  v = bitonic_network<N, 2, 1>(v, s_vals, tx);
  __syncthreads();
  if (tx < N) s_vals[tx] = v;
  __syncthreads();
}


// ---------------------------------------------------------------------------
// Global-slab / arrival-word helpers for the histogram/radix path.
//
// The slab is a plain global candidate array.  Each CTA owns a fixed
// partition and publishes its count through one packed 64-bit atomic:
//   high 32 bits: number of CTAs that already arrived
//   low  32 bits: number of candidates those CTAs wrote
// The CTA that observes arrival_rank(old) == num_ctas - 1 is the merge CTA.
// No cluster, NoC, cooperative launch, or global barrier is involved.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t arrival_word(int count) {
  return (static_cast<uint64_t>(1) << 32) |
         static_cast<uint32_t>(count);
}

__device__ __forceinline__ int arrival_rank(uint64_t old) {
  return static_cast<int>(old >> 32);
}

__device__ __forceinline__ int arrival_prev_count(uint64_t old) {
  return static_cast<int>(old & 0xffffffffu);
}

// Conservative two-rung bracket around the sampled crossing bin.
__device__ __forceinline__ int hist_lower_bin(int bin) {
  return bin > 0 ? bin - 1 : 0;
}

__device__ __forceinline__ int hist_upper_bin(int bin) {
  return bin < kRadix - 1 ? bin + 1 : kRadix - 1;
}

// Warp-aggregated append into a per-CTA slab partition.  CUDA-only: the hist
// production path is sm90; the HIP builds keep their existing paths.
#if !defined(__HIP_PLATFORM_AMD__)
template <typename T>
__device__ __forceinline__ void coll_scan_append(
    int* cursor, T* slab, int cap, int lane, bool pred, T value) {
  const unsigned mask = __ballot_sync(kFullMask, pred);
  const int leader = __ffs(mask) - 1;
  int base = 0;
  if (mask != 0 && lane == leader) {
    base = atomicAdd(cursor, __popc(mask));
  }
  base = __shfl_sync(kFullMask, base, mask == 0 ? 0 : leader);
  if (pred && mask != 0) {
    const int pos = base + __popc(mask & ((1u << lane) - 1u));
    if (pos < cap) slab[pos] = value;
  }
}
#endif

}  // namespace topk_common
