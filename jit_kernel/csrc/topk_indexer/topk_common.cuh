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
// Raw monotonic float keys.  No row max / sub / clamp is needed.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ordered_float(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float unordered_float(uint32_t ord) {
  const uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
  return __uint_as_float(bits);
}

// dsv4-style coarse key: top 8 bits of the ordered fp16 key
// (sign + 5 exponent + 2 mantissa bits, four bins per octave).  This is the
// same coarse mapping as the DeepSeek-V4 AOT kernel.  Refinement then covers
// the remaining four float32 key bytes (kRefineRounds=4, kRefineShift=24).
__device__ __forceinline__ uint32_t coarse_key_fp16(float x) {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t ord =
      (bits & 0x8000u) ? (uint16_t)~bits : (uint16_t)(bits | 0x8000u);
  return static_cast<uint32_t>(ord >> 8);
}

// Alternate coarse key: ordered float32 top byte (sign + 7 exponent bits,
// factor-of-4 bins).  Correct but produces much larger raw-logit boundary
// buckets; refinement covers the remaining three float32 key bytes
// (kRefineRounds=3, kRefineShift=16).
__device__ __forceinline__ uint32_t coarse_key_float32(float x) {
  return ordered_float(x) >> 24;
}

// Coarse-key selection shared by both small-k paths.  Default: ordered fp16
// top byte (dsv4 mapping), then 4 float32 residual bytes.  Compile with
// TOPK_COMMON_COARSE_FP16=0 for the literal float32 top byte + 3 bytes.
#ifndef TOPK_COMMON_COARSE_FP16
#define TOPK_COMMON_COARSE_FP16 1
#endif

// Derived from the coarse-key choice: fp16 coarse -> 4 float32 residual
// bytes starting at bit 24; float32 coarse -> 3 residual bytes from bit 16.
constexpr int kRefineRounds = TOPK_COMMON_COARSE_FP16 ? 4 : 3;
constexpr int kRefineShift = TOPK_COMMON_COARSE_FP16 ? 24 : 16;

__device__ __forceinline__ uint32_t coarse_key(float x) {
#if TOPK_COMMON_COARSE_FP16
  return coarse_key_fp16(x);
#else
  return coarse_key_float32(x);
#endif
}

// ---------------------------------------------------------------------------
// Legacy monolithic residual-domain radix key (3-stage / harnessed paths).
//
// The hand-written canonical functions are convert_to_monotonic_8bit /
// convert_to_uint8.  The monolithic int(x) mapping preserves the fractional
// part inside the 8-bit bin and is what keeps the 3-stage refinement at the
// expected 3-round depth; the half-bit branch below is a legacy compatibility
// mapping only.
//
// USE_MONOLIC_RADIX defaults to 1 so a TU that forgets to define it cannot
// silently fall into the half-bit branch.  An explicit opt-out is still
// possible with -DUSE_MONOLIC_RADIX=0 -DTOPK_ALLOW_HALF_RADIX_KEY=1; the
// second macro makes the intent explicit.
// ---------------------------------------------------------------------------
#ifndef USE_MONOLIC_RADIX
#define USE_MONOLIC_RADIX 1
#endif

#if !USE_MONOLIC_RADIX && !defined(TOPK_ALLOW_HALF_RADIX_KEY)
#error "topk_common: monolithic int(x) radix key required; define TOPK_ALLOW_HALF_RADIX_KEY to opt into the legacy half-bit mapping"
#endif

__device__ __forceinline__ uint8_t convert_to_monotonic_8bit(float x) {
  int bin = __float2int_rd(x);
  return static_cast<uint8_t>(bin);
}

__device__ __forceinline__ uint8_t convert_to_uint8(float x) {
#if USE_MONOLIC_RADIX
  return convert_to_monotonic_8bit(x);
#else
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key =
      (bits & 0x8000u) ? (uint16_t)~bits : (uint16_t)(bits | 0x8000u);
  return static_cast<uint8_t>(key >> 8);
#endif
}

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

}  // namespace topk_common
