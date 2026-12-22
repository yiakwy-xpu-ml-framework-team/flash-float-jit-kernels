/**
 * @NOTE: This file is adapted from
 * https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/topk_selector.py
 *
 * Author LEI WANG (yiakwang@ust.hk)
 *
 * Distributed Topk Radix Indexer for Decoding Acceleration in DeepSeek V3.2
 *
 * We studied how Radix should be used together with TopK from massive number (>64K):
 * 1. We reduce decoding latency (batch=1, batch=2,...,batch=64) by introducing distributed topk radix indexer,
      where multi-block cooperatively executes TopK prefix sum and communication via on-chip-netowrk (NoC on H800)
 * 2. Optimize the radix performance with Monotonic functions such as convert_to_monotonic_8bit (int(x)), i.e. bin(x) >= bin(y)
 => x >= y,
 *    whereas previous top 8/11/13 bits from float's exponent and mantissa from float are not monotonic.
 * 3. This is probalistic good enough for topK selection for values ranging from (-1, 1) (e.g. DeepSeek V3.2 normalized
 attention scores), #    after first round of randix Topk
 */

// TODO (yiakwy) : using sglang headers to support ROCm data types
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__)
#include "strix_halo/hip_compat.cuh"
#else

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#endif // defined(__HIP_PLATFORM_AMD__)

#include <mutex>
#include <optional>
#include <stdexcept>

// The classic/harnessed paths use the monolithic int(x) residual key.
#define USE_MONOLIC_RADIX 1

// Portable CUDA+HIP helpers shared by all topk paths (monotonic keys, legacy
// residual keys, suffix scan, bitonic sort).
#include "topk_common.cuh"

// The default (torch JIT) lowering path is built on ATen/libtorch. The optional
// TVM-FFI lowering path (compiled with -DUSE_TVM_FFI) drops the libtorch
// dependency entirely and exposes a raw C entry point instead.
#if !defined(USE_TVM_FFI)
// TODO (yiakwy) : Aten comes with libtorch, will be removed in favor of tvm-ffi raw C interface
#include <ATen/core/TensorBase.h>
#include <ATen/core/TensorBody.h>
#include <torch/torch.h>

// TODO (yiakwy) : libC10 comes with libtorch, will be removed in favor of tvm-ffi raw C interface
#include <c10/cuda/CUDAStream.h>
#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>
#else
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/tvm_ffi.h>

#ifndef C10_LIKELY
#define C10_LIKELY(x) (x)
#define C10_UNLIKELY(x) (x)
#endif
#endif

// enable cooperative blocks launch
#if defined(__HIP_PLATFORM_AMD__)
// hip_cooperative_groups.h is pulled in by hip_compat.cuh
#else
#include <cooperative_groups.h>
#endif

namespace cg = cooperative_groups;

#include "topk_trace_macros.h"

// Cluster DSMEM / cooperative launch do not exist on gfx1151
#if defined(__HIP_PLATFORM_AMD__)

#ifdef ENABLE_HOPPER
#undef ENABLE_HOPPER
#endif

#define ENABLE_HOPPER 0

#elif !defined(ENABLE_HOPPER)

#define ENABLE_HOPPER 1

#endif // defined(__HIP_PLATFORM_AMD__)

#ifndef MIN
#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#endif

#ifndef MAX
#define MAX(x, y) (((x) > (y)) ? (x) : (y))
#endif

#ifndef CEILDIV
#define CEILDIV(x, y) (((x) + (y) - 1) / (y))
#endif

#ifndef SMs
#define SMs 132
#endif

// The split factor must follow the real device as we are supporting more devices
static inline int device_sm_count() {
  static const int count = [] {
    int device = 0;
    int value = 0;
    ::cudaGetDevice(&device);
    if (::cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        value <= 0) {
      value = 1;
    }
    return value;
  }();
  return count;
}

// Hopper can opt into 16-CTA clusters; GB10 (sm121) is limited to 8.
static inline int device_max_cluster_dim() {
#if defined(__HIP_PLATFORM_AMD__)
  // HIP/ROCm has no thread-block clusters; the CUDA-only paths are compiled out.
  return 8;
#else
  static const int value = [] {
    int device = 0;
    cudaDeviceProp prop{};
    ::cudaGetDevice(&device);
    if (::cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
      return 8;
    }
    return prop.major >= 12 ? 8 : 16;
  }();
  return value;
#endif  // defined(__HIP_PLATFORM_AMD__)
}

// v2 split geometry: one 8-CTA cluster per group of 8 SMs, so the launch uses
// as many SMs as possible while every cluster stays on the portable NoC size.
//   GB10 48 SM -> 6 clusters x 8 = 48 blocks
//   H100 114 SM -> 14 clusters x 8 = 112 blocks (2 idle)
//   H800 132 SM -> 16 clusters x 8 = 128 blocks (4 idle)
constexpr int kTopkClusterSize = 8;

static inline int topk_v2_active_blocks() {
  const int sm = device_sm_count();
  int active = (sm / kTopkClusterSize) * kTopkClusterSize;
  // Optional occupancy/geometry probe: keep whole 8-CTA clusters.
  const char* env = std::getenv("FLASH_FLOAT_TOPK_V2_BLOCKS");
  if (env != nullptr) {
    const int request = std::atoi(env);
    if (request >= 2 * kTopkClusterSize) {
      active = (MIN(request, active) / kTopkClusterSize) * kTopkClusterSize;
    }
  }
  return active;
}

static inline void topk_v2_report_geometry_once() {
  static const bool reported = [] {
    const char* env = std::getenv("FLASH_FLOAT_TOPK_GEOMETRY");
    if (env == nullptr || std::atoi(env) == 0) {
      return true;
    }
    const int sm = device_sm_count();
    const int active = topk_v2_active_blocks();
    std::printf(
        "[topk][v2] SM=%d cluster_size=%d clusters=%d active_blocks=%d idle_sm=%d\n",
        sm, kTopkClusterSize, active / kTopkClusterSize, active, sm - active);
    return true;
  }();
  (void)reported;
}

#ifndef TOPK_HARNESSED_MAX_SPLIT
#define TOPK_HARNESSED_MAX_SPLIT 8
#endif

#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER  // Hopper or Blackwell
// NOTE(yiakwy) : Enable dshmem via NoC for faster decoding
#define ENABLE_SM90_FEATURES 1
#endif

namespace {

constexpr int TopK = 2048;

#ifndef TOPK_NUM_THREADS
#define TOPK_NUM_THREADS 512
#endif

constexpr int kThreadsPerBlock = TOPK_NUM_THREADS;
constexpr int RADIX = topk_common::kRadix;
constexpr int WARP_SIZE = topk_common::kWarpSize;
// 64-bit mask on HIP (0xffffffffull on wave32, all ones on wave64),
// 32-bit on CUDA.  Single source of truth lives in topk_common.cuh.
constexpr auto FULL_MASK = topk_common::kFullMask;

constexpr size_t MAX_BIN_CACHE = 4096 * 2;

#ifndef TOPK_MAX_CANDIDATES

#if defined(__HIP_PLATFORM_AMD__)

// gfx1151 exposes 64 KiB LDS per block; the Hopper default needs 144 KiB.
#define TOPK_MAX_CANDIDATES 2048

#else

#define TOPK_MAX_CANDIDATES MAX_BIN_CACHE

#endif // defined(__HIP_PLATFORM_AMD__)

#endif // TOPK_MAX_CANDIDATES

constexpr size_t SMEM_INPUT_SIZE = TOPK_MAX_CANDIDATES;

constexpr size_t kSmem = 2 * SMEM_INPUT_SIZE * (sizeof(float) + sizeof(unsigned int));

template <typename Tval>
__device__ __forceinline__ void
atomicUpdateMaxIndex(int* index_ptr, const Tval* input_ptr, Tval* new_val_ptr, int* new_idx_ptr, int row_start) {
  const Tval& new_val = *new_val_ptr;
  const int& new_idx = *new_idx_ptr;

  int old_idx = *index_ptr;
  int assumed;

  Tval old_val = new_val;

  // printf("[before] [tx#%d] upding old_idx=%d to new_idx=%d....\n\n", threadIdx.x, old_idx, new_idx);

  do {
    assumed = old_idx;

    if (assumed != -1) {
      old_val = input_ptr[assumed + row_start];
      if (new_val <= old_val) {
        // change nothing
        return;
      }
    }

    old_idx = atomicCAS(index_ptr, assumed, new_idx);
  } while (assumed != old_idx);

  // printf("[after] [tx#%d] updated index from old_idx=%d to new_idx=%d\n\n", threadIdx.x, old_idx, new_idx);

  *new_idx_ptr = old_idx;
  *new_val_ptr = input_ptr[old_idx + row_start];

}

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, TopK]
  int32_t* __restrict__ lengths;           // [B]
  int64_t input_stride;
};

// when length <= topk, we can directly write the indices
__device__ void naive_topk_cuda(const float* __restrict__ score, int32_t* __restrict__ indice, int32_t length, int topk) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < MIN(topk, length); i += kThreadsPerBlock) {
    // indice[i] = (i < length) ? i : -1;
    indice[i] = i;
  }
  if (topk >= length) {
    for (int i = tid + length; i < topk; i += kThreadsPerBlock) {
      indice[i] = -1;
    }
  }
}

// keep the first `length` entries, set others to -1
__device__ void naive_topk_transform(
    const float* __restrict__ score,
    int32_t length,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table) {
  const auto tid = threadIdx.x;
  for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
    dst_page_table[i] = (i < length) ? src_page_table[i] : -1;
  }
}

// keep the first `length` entries, set others to -1
__device__ void naive_topk_transform_ragged(
    const float* __restrict__ score, int32_t length, int32_t* __restrict__ topk_indices_ragged, int32_t offset) {
  const auto tid = threadIdx.x;
  for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
    topk_indices_ragged[i] = (i < length) ? static_cast<int32_t>(i) + offset : -1;
  }
}

// Single-CTA short-sequence small-K specialization (top512/1024, L <= 16384).
#include "top_small_k.cuh"

__device__ __forceinline__ int pad_index(int i) {
  return i + (i >> 5);
}

__device__ char* manual_itoa(int num, char* str) {
  if (num == 0) {
    *str++ = '0';
    return str;
  }
  char temp[12];
  int i = 0;
  while (num > 0) {
    temp[i++] = (num % 10) + '0';
    num /= 10;
  }
  while (i > 0) {
    *str++ = temp[--i];
  }
  return str;
}

template <bool AllGather = false>
__device__ __forceinline__ void parallel_reduce_histogram(
    int* s_histogram /*src and dest*/, int* g_scratch/*dest*/,
    const int& tx, const bool& is_split_mode, const int& num_splits,
    const int& split_idx, const int& BLOCK_SIZE, int* s_out = nullptr) {
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();
  if (is_split_mode && num_splits > 1) {
    if constexpr (AllGather) {
      // One cluster barrier: every CTA performs the DSMEM all-gather locally.
      // This is the policy used by the head-cluster refine; it removes the
      // rank0 serial sum and the two extra broadcast barriers.
      cluster.sync();
      int* dst = s_out != nullptr ? s_out : s_histogram;
      for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
        int total = 0;
#pragma unroll
        for (int r = 0; r < num_splits; ++r) {
          int* peer = cluster.map_shared_rank<int>(&s_histogram[0], r);
          total += peer[bin];
        }
        dst[bin] = total;
      }
      __syncthreads();
    } else {
      // Original rank0 reduce + broadcast path (kept for A/B probing).
      cluster.sync();

      if (split_idx == 0) {
        for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
          int total = s_histogram[bin];

#pragma unroll
          for (int r = 1; r < num_splits; ++r) {
            int* other_hist = cluster.map_shared_rank<int>(&s_histogram[0], r);
            total += other_hist[bin];
          }

          s_histogram[bin] = total;
        }
      }
      cluster.sync();

      if (split_idx != 0) {
        for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
          int* dist_hist = cluster.map_shared_rank<int>(&s_histogram[0], 0);
          s_histogram[bin] = dist_hist[bin];
        }
      }
      cluster.sync();
    }
  }
#else
  // L2 fallback: requires cooperative launch / grid.sync.
  if (is_split_mode && num_splits > 1) {
    for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
      ::atomicAdd(&g_scratch[bin], s_histogram[bin]);
    }

    cooperative_groups::this_grid().sync();

    if (tx < RADIX) {
      s_histogram[tx] = g_scratch[tx];
    }
    __syncthreads();
  }
#endif
}

// TODO (yiakwy) : valid optimizatioin; applied to Top2048 pathway

// Harnessed variant: remove cluster barrier
__device__ __forceinline__ void parallel_reduce_histogram_harnessed(int* s_histogram /*src and dest*/, int* g_scratch/*dest*/, const int& tx, const bool& is_split_mode, const int& num_splits, const int& split_idx, const int& BLOCK_SIZE) {
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();
  if (is_split_mode && num_splits > 1) {
    cluster.sync();

    if (split_idx == 0) {
      for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
        int total = s_histogram[bin];
#pragma unroll
        for (int r = 1; r < num_splits; ++r) {
          int* other_hist = cluster.map_shared_rank<int>(&s_histogram[0], r);
          total += other_hist[bin];
        }
        s_histogram[bin] = total;
      }
    }
    cluster.sync();

    if (split_idx != 0) {
      for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
        int* dist_hist = cluster.map_shared_rank<int>(&s_histogram[0], 0);
        s_histogram[bin] = dist_hist[bin];
      }
    }
    __syncthreads();
  }
#else
  parallel_reduce_histogram(s_histogram, g_scratch, tx, is_split_mode, num_splits, split_idx, BLOCK_SIZE);
#endif
}

__device__ __forceinline__ void local_calc_block_offset(int *s_block_count_ptr/*dest*/, int *s_block_offset_ptr/*dest*/, int* g_scratch/*dest*/, const int& tx, const int& lane_id, const int& split_idx, const int& num_splits, const int& threshold_bin, const uint8_t* bin_cache, const float* input, const int& start_offset, const int& end_offset, const int& row_start, const int& BLOCK_SIZE) {
  int local_count = 0;
  for (int idx = start_offset + tx; idx < end_offset; idx += BLOCK_SIZE) {
    // int bin = topk_common::convert_to_uint8(input[idx + row_start]);
    const auto& _idx = idx - start_offset;
    int bin;

    if (_idx < MAX_BIN_CACHE) {
      bin = bin_cache[_idx];
    } else {
      bin = topk_common::convert_to_uint8(input[idx + row_start]);
    }

    if (bin > threshold_bin) {
      local_count++;
    }
  }
  __syncwarp();

  // per warp reduce
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local_count += __shfl_down_sync(FULL_MASK, local_count, offset);
  }
  __syncthreads();

  // per block reduce
  if (lane_id == 0) {
    atomicAdd(s_block_count_ptr, local_count);
  }
  __syncthreads();

#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
 auto cluster = cooperative_groups::this_cluster();

 cluster.sync();

 if (tx == 0) {
   int offset = 0;
   for (int r = 0; r < split_idx; ++r) {
     int* dst_cnt = cluster.map_shared_rank(s_block_count_ptr, r);
     offset += *dst_cnt;
   }
   *s_block_offset_ptr = offset;
 }

 __syncthreads();

#else
 // TODO (yiakwy) : fallback
 if (tx == 0) {
   g_scratch[blockIdx.x + split_idx * blockDim.x] = *s_block_count_ptr;  // write block_count to g_scratch for each block
 }

 cooperative_groups::this_grid().sync();

 if (tx == 0) {
   int offset = 0;
   for (int i = 0; i < split_idx; ++i) {
     offset += g_scratch[blockIdx.x + i * blockDim.x];
   }

   *s_block_offset_ptr = offset;  // write block_offset to shared memory for each block
 }
 __syncthreads();
#endif

}



// NOTE (yiakwy) : add "bin > threshold_bin" short path, to avoid re-computing
__device__ __forceinline__ void local_calc_block_offset_hist(int *s_block_count_ptr/*dest*/, int *s_block_offset_ptr/*dest*/, int* g_scratch/*dest*/, const int& tx, const int& lane_id, const int& split_idx, const int& num_splits, const int& threshold_bin, const int* s_local_hist, const int& BLOCK_SIZE) {
  int local_count = 0;
  for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
    if (bin > threshold_bin) local_count += s_local_hist[bin];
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
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();
  cluster.sync();
  if (tx == 0) {
    int offset = 0;
    for (int r = 0; r < split_idx; ++r) {
      int* dst_cnt = cluster.map_shared_rank(s_block_count_ptr, r);
      offset += *dst_cnt;
    }
    *s_block_offset_ptr = offset;
  }
  __syncthreads();
#else
  if (tx == 0) { g_scratch[blockIdx.x + split_idx * blockDim.x] = *s_block_count_ptr; }
  cooperative_groups::this_grid().sync();
  if (tx == 0) {
    int offset = 0;
    for (int i = 0; i < split_idx; ++i) { offset += g_scratch[blockIdx.x + i * blockDim.x]; }
    *s_block_offset_ptr = offset;
  }
  __syncthreads();
#endif
}

__device__ __forceinline__ void local_calc_block_offset_with_s_input(int *s_block_count_ptr/*dest*/, int *s_block_offset_ptr/*dest*/, int* g_scratch/*dest*/, const int& tx, const int& lane_id, const int& split_idx, const int& num_splits, const int& threshold_bin, const uint8_t* bin_cache, const float* s_input, const int& s_num_input, const int& BLOCK_SIZE) {
  int local_count = 0;
  for (unsigned int idx = tx; idx < s_num_input; idx += BLOCK_SIZE) {
    int bin;

    if (idx < MAX_BIN_CACHE) {
      bin = bin_cache[idx];
    } else {
      bin = topk_common::convert_to_uint8(s_input[idx]);
    }

    if (bin > threshold_bin) {
      local_count++;
    }
  }
  __syncwarp();

  // per warp reduce
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local_count += __shfl_down_sync(FULL_MASK, local_count, offset);
  }
  __syncthreads();

  // per block reduce
  if (lane_id == 0) {
    atomicAdd(s_block_count_ptr, local_count);
  }
  __syncthreads();

#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
 auto cluster = cooperative_groups::this_cluster();

 cluster.sync();

 if (tx == 0) {
   int offset = 0;
   for (int r = 0; r < split_idx; ++r) {
     int* dst_cnt = cluster.map_shared_rank(s_block_count_ptr, r);
     offset += *dst_cnt;
   }
   *s_block_offset_ptr = offset;
 }

 __syncthreads();

#else
 // TODO (yiakwy) : fallback
 if (tx == 0) {
   g_scratch[blockIdx.x + split_idx * blockDim.x] = *s_block_count_ptr;  // write block_count to g_scratch for each block
 }

 cooperative_groups::this_grid().sync();

 if (tx == 0) {
   int offset = 0;
   for (int i = 0; i < split_idx; ++i) {
     offset += g_scratch[blockIdx.x + i * blockDim.x];
   }

   *s_block_offset_ptr = offset;  // write block_offset to shared memory for each block
 }
 __syncthreads();
#endif

}

__device__ __forceinline__ void calc_global_remainder(int* s_last_block_write_offset_ptr/*dest*/, int* s_block_offset_ptr/*src & dest*/, int* s_write_ptr_p/*src & dest*/, int* g_scratch/*dest*/, const int& tx, const int& split_idx, const int& num_splits) {
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();
  if (split_idx != num_splits - 1) {
    if (tx == 0) {
      int* dst_write_ptr = cluster.map_shared_rank(s_write_ptr_p, num_splits - 1);
      int* dst_block_offset = cluster.map_shared_rank(s_block_offset_ptr, num_splits - 1);

      *s_last_block_write_offset_ptr = *dst_block_offset + *dst_write_ptr;
    }
  } else {
    if (tx == 0) {
      *s_last_block_write_offset_ptr = *s_block_offset_ptr + *s_write_ptr_p;
    }
  }

  cluster.sync();
#else
  auto grid = cooperative_groups::this_grid();
  if (tx == 0) {
    g_scratch[blockIdx.x + split_idx * blockDim.x] = *s_block_offset_ptr + *s_write_ptr_p;
  }

  grid.sync();

  if (tx == 0) {
    *s_last_block_write_offset_ptr = g_scratch[blockIdx.x + (num_splits - 1) * blockDim.x];
  }

  grid.sync();
#endif
}

template <int TopK>
__device__ void fast_topk_split_kv_cuda_tl(
    const float* __restrict__ input,
    int* __restrict__ index,
    int row_start,
    int length,
    int topk = TopK,
    int* g_scratch = nullptr,
    bool is_split_mode = false) {
  // using Tval = half;
  using Tval = float;

  // We assume length > TopK here, or it will crash
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;

  alignas(128) __shared__ uint8_t bin_cache[MAX_BIN_CACHE];

  // Sub-bin digits for the threshold-bin candidates.
  alignas(128) __shared__ uint8_t s_sub_bin[2][SMEM_INPUT_SIZE];

  extern __shared__ int shared_mem[][SMEM_INPUT_SIZE];

  Tval (*s_input)[SMEM_INPUT_SIZE] = (Tval(*)[SMEM_INPUT_SIZE]) &shared_mem[0][0];
  unsigned int (*s_input_idx)[SMEM_INPUT_SIZE] = (unsigned int(*)[SMEM_INPUT_SIZE]) (&shared_mem[0][0] + SMEM_INPUT_SIZE);

  Tval (*s_input_b)[SMEM_INPUT_SIZE] = (Tval(*)[SMEM_INPUT_SIZE]) (&shared_mem[0][0] + 2 * SMEM_INPUT_SIZE);
  unsigned int (*s_input_idx_b)[SMEM_INPUT_SIZE] = (unsigned int(*)[SMEM_INPUT_SIZE]) (&shared_mem[0][0] + 3 * SMEM_INPUT_SIZE);

  // double buffer
  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_suffix[RADIX + 1];

  // block-level radix threshold
  alignas(128) __shared__ int s_threshold_bin_id;

  // block-level elements drop in s_threshold_bin_id bin
  alignas(128) __shared__ unsigned int s_num_input[2];

  // block-level counters
  alignas(128) __shared__ int s_block_count;

  // block-level global TopK writing offsets
  alignas(128) __shared__ int s_block_offset;

  // block-level writing index
  alignas(128) __shared__ int s_write_ptr;

  alignas(128) __shared__ int s_last_block_write_offset;

  auto& s_histogram = s_histogram_buf[0];

  const int tx = threadIdx.x;

  const int lane_id = threadIdx.x % WARP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;

  int split_idx = -1;
  int num_splits = 1;

  // stage 0 : cross blocks histogram accumulation preparation
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();

  if (is_split_mode) {
    split_idx = cluster.block_rank();
    num_splits = cluster.num_blocks();
  }
#else
  if (is_split_mode) {
    split_idx = blockIdx.y;
    num_splits = gridDim.y;
  }
#endif

  // stage 1: local 8bit coarse histogram
  const int chunk = (length + num_splits - 1) / num_splits;
  const int start_offset = split_idx * chunk;
  const int end_offset = MIN(start_offset + chunk, length);

  // if (tx == 0 && blockIdx.x == 0 && (blockIdx.y >= 0)) {
  //   printf("[Blk#%d] [Cooperative Blk#%d] start_offset=%d, end_offset=%d, length=%d, chunk_size=%d, split_idx=%d, num_splits=%d\n", blockIdx.x, blockIdx.y, start_offset, end_offset, length, chunk, split_idx, num_splits);
  // }
  // __syncthreads();

  if (tx < RADIX + 1) s_histogram[tx] = 0;
  if (tx == 0) {
    s_block_count = 0;
    s_write_ptr = 0;

    s_last_block_write_offset = 0;
    s_threshold_bin_id = 0;
  }
  __syncthreads();

  for (unsigned int idx = start_offset + tx; idx < end_offset; idx += BLOCK_SIZE) {
    const auto bin = topk_common::convert_to_uint8(input[idx + row_start]);
    const auto& _idx = idx - start_offset;
    if (_idx < MAX_BIN_CACHE) {
      bin_cache[_idx] = bin;
    }
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  // stage 2 : aggregate radix histogram across blocks with NoC (requires compute arch >= 90) or L2 cache
  parallel_reduce_histogram(s_histogram/*src and dest*/, g_scratch/*dest*/, tx, is_split_mode, num_splits, split_idx, BLOCK_SIZE);

  // stage 3 : one-wave suffix sum to cover the most likely topK (upper bound)
  const auto run_cumsum = [&] {
    if (warp_id == 0) {
      topk_common::warp_suffix_sum_256(s_histogram, s_suffix, lane_id);
    }
    __syncthreads();
  };
  run_cumsum();

  if (tx < RADIX) {
    if (s_suffix[tx] > topk && s_suffix[tx + 1] <= topk) {
      ::atomicExch(&s_threshold_bin_id, tx);
    }
  }
  __syncthreads();

  const int threshold_bin = s_threshold_bin_id;
  int global_remainder = topk - s_suffix[threshold_bin + 1];

  // if (blockIdx.x == 0 && blockIdx.y == 0 && tx == 0) {
  //   printf("s_histogram[%d]=%d\n", threshold_bin - 1, s_histogram[threshold_bin - 1]);
  //   printf("s_histogram[%d]=%d\n", threshold_bin, s_histogram[threshold_bin]);
  //   printf("s_histogram[%d]=%d\n", threshold_bin + 1, s_histogram[threshold_bin + 1]);
  // }
  // __syncthreads();

  // stage 4: global offset calculation for each block
  local_calc_block_offset(&s_block_count, &s_block_offset, g_scratch, tx, lane_id, split_idx, num_splits, threshold_bin, bin_cache, input, start_offset, end_offset, row_start, BLOCK_SIZE);

  const int local_remainder = topk - s_block_count;

  // stage 5: write most likely topk indices onto g_mem and narrow down search elements
  if (global_remainder == 0) {

    for (unsigned int idx = start_offset + tx; idx < end_offset && s_write_ptr < topk; idx += BLOCK_SIZE) {
      // int bin = topk_common::convert_to_uint8(input[idx + row_start]);

      const auto& _idx = idx - start_offset;
      int bin;

      if (_idx < MAX_BIN_CACHE) {
        bin = bin_cache[_idx];
      } else {
        bin = topk_common::convert_to_uint8(input[idx + row_start]);
      }

      if (bin > threshold_bin) {
        int local_pos = atomicAdd(&s_write_ptr, 1);
        int global_pos = s_block_offset + local_pos;

        if (global_pos < topk) {
          index[global_pos] = idx;
        }
      }
    }

  } else {
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    if (tx == 0) {
      s_num_input[0] = 0;
    }
    __syncthreads();

    for (unsigned int idx = start_offset + tx; idx < end_offset && s_write_ptr < topk; idx += BLOCK_SIZE) {
      // int bin = topk_common::convert_to_uint8(input[idx + row_start]);

      const auto& _idx = idx - start_offset;
      int bin;

      if (_idx < MAX_BIN_CACHE) {
        bin = bin_cache[_idx];

        bin_cache[_idx] = 0;

        if (bin > threshold_bin) {
          int local_pos = atomicAdd(&s_write_ptr, 1);
          int global_pos = s_block_offset + local_pos;

          if (global_pos < topk) {
            index[global_pos] = idx;
          }
        } else if (bin == threshold_bin) {
          Tval val = input[idx + row_start];
          Tval val_scale = (val - threshold_bin) * RADIX;
          const auto sub_bin = topk_common::convert_to_uint8(val_scale);

          const unsigned int pos = ::atomicAdd(&s_num_input[0], 1);
          if (pos < SMEM_INPUT_SIZE) {
            s_input[0][pos] = val_scale;
            s_input_idx[0][pos] = idx;
            s_sub_bin[0][pos] = sub_bin;

            ::atomicAdd(&s_histogram[sub_bin], 1);
          }
        }
      } else {
        Tval val = input[idx + row_start];
        bin = topk_common::convert_to_uint8(val);

        if (bin > threshold_bin) {
          int local_pos = atomicAdd(&s_write_ptr, 1);
          int global_pos = s_block_offset + local_pos;

          if (global_pos < topk) {
            index[global_pos] = idx;
          }
        } else if (bin == threshold_bin){
          Tval val_scale = (val - threshold_bin) * RADIX;
          const auto sub_bin = topk_common::convert_to_uint8(val_scale);

          const unsigned int pos = ::atomicAdd(&s_num_input[0], 1);
          if (pos < SMEM_INPUT_SIZE) {
            s_input[0][pos] = val_scale;
            s_input_idx[0][pos] = idx;
            s_sub_bin[0][pos] = sub_bin;

            ::atomicAdd(&s_histogram[sub_bin], 1);
          }
        }
      }
    }
    __syncthreads();

    // if (tx == 0) {
    //   printf("[before] [Blk#%d] count=%d; s_input_idx[0]=%d, s_input_idx[1]=%d\n\n", blockIdx.y, s_num_input[0], s_input_idx[0][0], s_input_idx[0][1]);
    // }
    // if (tx == 0 && blockIdx.y == 2) {
    //   for (int i=0; i < 28; i++) {
    //     if (s_input_idx[0][i] == 22134) {
    //       printf("[blk#%d] find it 22134 , pos=%d\n\n", blockIdx.y, i);
    //     }
    //   }
    // }
    // __syncthreads();

    int round = 0;
    int sub_cur = 0;
    index += topk - global_remainder;

    do {
      __syncthreads();

      const int scan_size = s_num_input[0];

      const int sub_next = sub_cur ^ 1;
      Tval (*s_in_cur)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input : s_input_b;
      unsigned int (*s_idx_cur)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input_idx : s_input_idx_b;

      Tval (*s_in_nxt)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input_b : s_input;
      unsigned int (*s_idx_nxt)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input_idx_b : s_input_idx;

      // stage 6 : repeat fine scale radix sort upon narrowed down elements in the threshold bin
      parallel_reduce_histogram(s_histogram, g_scratch, tx, is_split_mode, num_splits, split_idx, BLOCK_SIZE);
      run_cumsum();

      if (tx < RADIX) {
        if (s_suffix[tx] > global_remainder && s_suffix[tx + 1] <= global_remainder) {
          ::atomicExch(&s_threshold_bin_id, tx);
        }
      }
      __syncthreads();

      auto next_threshold_bin = s_threshold_bin_id;
      auto next_global_remainder = global_remainder - s_suffix[next_threshold_bin + 1];

      if (tx == 0) {
        s_block_count = 0;
        s_write_ptr = 0;

        s_last_block_write_offset = 0;
      }
      __syncthreads();

      local_calc_block_offset_with_s_input(&s_block_count, &s_block_offset, g_scratch, tx, lane_id, split_idx, num_splits, next_threshold_bin, s_sub_bin[sub_cur], s_in_cur[0], s_num_input[0], BLOCK_SIZE);
      __syncthreads();

      if (next_global_remainder == 0) {
        for (unsigned int idx = tx; idx < scan_size && s_write_ptr < global_remainder; idx += BLOCK_SIZE) {
          int bin = s_sub_bin[sub_cur][idx];

          if (bin > next_threshold_bin) {
            int local_pos = atomicAdd(&s_write_ptr, 1);
            int global_pos = s_block_offset + local_pos;

            if (global_pos < global_remainder) {
              index[global_pos] = s_idx_cur[0][idx];
            }
          }
        }
      } else {
        if (tx < RADIX + 1) {
          s_histogram[tx] = 0;
        }
        if (tx == 0) {
          s_num_input[0] = 0;
        }
        __syncthreads();

        for (unsigned int idx = tx; idx < scan_size && s_write_ptr < global_remainder; idx += BLOCK_SIZE) {
          int bin = s_sub_bin[sub_cur][idx];

          s_sub_bin[sub_cur][idx] = 0;

          if (bin > next_threshold_bin) {
            int local_pos = atomicAdd(&s_write_ptr, 1);
            int global_pos = s_block_offset + local_pos;

            if (global_pos < global_remainder) {
              index[global_pos] = s_idx_cur[0][idx];
            }
          } else if (bin == next_threshold_bin) {
            Tval val = s_in_cur[0][idx];
            Tval val_scale = (val - next_threshold_bin) * RADIX;
            const auto sub_bin = topk_common::convert_to_uint8(val_scale);

            const unsigned int pos = ::atomicAdd(&s_num_input[0], 1);
            if (pos < SMEM_INPUT_SIZE) {
              s_in_nxt[0][pos] = val_scale;
              s_idx_nxt[0][pos] = s_idx_cur[0][idx];
              s_sub_bin[sub_next][pos] = sub_bin;

              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }

      index += global_remainder - next_global_remainder;
      global_remainder = next_global_remainder;
      sub_cur ^= 1;
      __syncthreads();

#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
      auto cluster = cooperative_groups::this_cluster();
      cluster.sync();
#else
      auto grid = cooperative_groups::this_grid();
      grid.sync();
#endif

    } while (++round < 4 && global_remainder > num_splits); // end of do-while loop for global radix refinement

    // The last round wrote into the buffer selected by `sub_cur`.
    Tval (*s_in_fin)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input : s_input_b;
    unsigned int (*s_idx_fin)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input_idx : s_input_idx_b;

    if (tx == 0) {
      s_write_ptr = 0;
    }
    __syncthreads();

    if (global_remainder != 0) {
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER

      auto cluster = cooperative_groups::this_cluster();
      cluster.sync();

      if (split_idx == 0) {
        if (tx == 0) {
          unsigned int count = s_num_input[0];
          for (int r=1; r < num_splits; r++) {
            unsigned int* dst_input_num_ptr = cluster.map_shared_rank(&s_num_input[0], r);
            int dst_input_num = *dst_input_num_ptr;


            if (dst_input_num > 0) {
              float* dst_input = cluster.map_shared_rank(&s_in_fin[0][0], r);
              unsigned int* dst_input_idx = cluster.map_shared_rank(&s_idx_fin[0][0], r);

              for (unsigned int i = 0; i < dst_input_num && count < SMEM_INPUT_SIZE; i++) {
                s_in_fin[0][count] = dst_input[i];
                s_idx_fin[0][count] = dst_input_idx[i];
                count++;
              }
            }
          }

          s_num_input[0] = count;
        }
        __syncthreads();

        Tval (*s_val)[SMEM_INPUT_SIZE] = (sub_cur == 0) ? s_input_b : s_input;
        for (unsigned int p = tx; p < s_num_input[0]; p += BLOCK_SIZE) {
          s_val[0][p] = static_cast<Tval>(input[s_idx_fin[0][p] + row_start]);
        }
        // The final insertion sort writes local candidate indices into the
        // output segment before converting them to global indices below.
        // A caller-owned/reused `out` would otherwise contain stale global
        // indices, which atomicUpdateMaxIndex would use to index s_val.
        for (int i = tx; i < global_remainder; i += BLOCK_SIZE) {
          index[i] = -1;
        }
        __syncthreads();

        if (tx < s_num_input[0]) {
          Tval val = s_val[0][tx];
          Tval cur_val = val;
          int cur_idx = tx;
          for (int i = 0; i < global_remainder; i++) {
            atomicUpdateMaxIndex(index + i, &s_val[0][0], &cur_val, &cur_idx, 0);

            if (cur_val == -1) { break; }
            if (cur_val != val) {
              val = cur_val;
            }
          }
        }
        __syncthreads();

        if (tx < global_remainder) {
          index[tx] = static_cast<int>(s_idx_fin[0][index[tx]]);
        }
        __syncthreads();
      } // end of split_idx == 0

      cluster.sync();
#else
      auto grid = cooperative_groups::this_grid();
      grid.sync();
      // NOTE (yiakwy) : we will support it soon, but definitely sycn via L2 cache will increase latency
#endif
    }
  } // end of global_remainder > 0 case
}

// v2: whole-device multi-cluster split-radix (cooperative launch + 8-CTA NoC
// clusters). Included before the harnessed wrapper so the latter can reuse
// topk_split_kv_v2::fast_topk_hist_phase.
#include "topk_split_kv_v2.cuh"
#include "topk_harnessed.cuh"

template <int TopK>
__global__ __launch_bounds__(kThreadsPerBlock)  // topk
    void topk_kernel(const FastTopKParams params, int* g_scratch, bool use_split_kv, bool skip_short_len) {
  const auto& [input, row_starts, indices, lengths, input_stride] = params;

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto indice = indices + bid * TopK;
  const auto score = input + bid * input_stride;

  // The single-CTA short path already handled this row (ragged dispatch).
  if (skip_short_len && static_cast<int>(length) <= SMALL_K_MAX_L) {
    return;
  }
  if (length <= TopK) {
    return naive_topk_cuda(score, indice, length, TopK);
  } else {
    return fast_topk_split_kv_cuda_tl<TopK>(score, indice, row_start, length, TopK, g_scratch, use_split_kv);
  }
}


__global__ __launch_bounds__(kThreadsPerBlock)  // decode
    void topk_transform_decode_kernel(
        const FastTopKParams params,
        int32_t* __restrict__ dst_page_table,
        const int32_t* __restrict__ src_page_table,
        const int64_t src_stride) {
  const auto& [input, _1, _2, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = 0;
  const auto length = lengths[bid];
  const auto src_page_entry = src_page_table + bid * src_stride;
  const auto dst_page_entry = dst_page_table + bid * TopK;
  const auto score = input + bid * input_stride;
  if (length <= TopK) {
    return naive_topk_transform(score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[TopK];

    fast_topk_split_kv_cuda_tl<TopK>(score, s_indices, row_start, length);

    // copy src[s_indices] to dst, we manually unroll here
    static_assert(TopK % kThreadsPerBlock == 0);

    // static_assert(TopK / kThreadsPerBlock == 2);

    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_page_entry[idx_0] = src_page_entry[pos_0];
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // prefill
    void topk_transform_prefill_kernel(
        const FastTopKParams params,
        int32_t* __restrict__ dst_page_table,
        const int32_t* __restrict__ src_page_table,
        const int64_t src_stride,
        const int32_t* __restrict__ cu_seqlens_q,
        const int64_t prefill_bs) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto length = lengths[bid];
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto dst_page_entry = dst_page_table + bid * TopK;
  const auto score = input + bid * input_stride;

  /// NOTE: prefill bs is usually small, we can just use a simple loop here
  /// We ensure that last cu_seqlens is equal to number of blocks launched
  __shared__ const int32_t* s_src_page_entry;
  if (C10_LIKELY(prefill_bs <= kThreadsPerBlock)) {
    if (tid < prefill_bs) {
      if (bid >= cu_seqlens_q[tid] && bid < cu_seqlens_q[tid + 1]) {
        s_src_page_entry = src_page_table + tid * src_stride;
      }
    }
  } else {
    for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
      if (bid >= cu_seqlens_q[i] && bid < cu_seqlens_q[i + 1]) {
        s_src_page_entry = src_page_table + i * src_stride;
      }
    }
  }
  __syncthreads();
  const auto src_page_entry = s_src_page_entry;

  if (length <= TopK) {
    return naive_topk_transform(score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[TopK];

    fast_topk_split_kv_cuda_tl<TopK>(score, s_indices, row_start, length);

    // copy src[s_indices] to dst, we manually unroll here
    static_assert(TopK % kThreadsPerBlock == 0);

    // static_assert(TopK / kThreadsPerBlock == 2);

    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];

    dst_page_entry[idx_0] = src_page_entry[pos_0];

    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];

    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // prefill, ragged kv
    void topk_transform_prefill_ragged_kernel(
        const FastTopKParams params,
        int32_t* __restrict__ topk_indices_ragged,
        const int32_t* __restrict__ topk_indices_offset) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto dst_indices_entry = topk_indices_ragged + bid * TopK;
  const auto score = input + bid * input_stride;
  const auto offset = topk_indices_offset[bid];

  if (length <= TopK) {
    return naive_topk_transform_ragged(score, length, dst_indices_entry, offset);
  } else {
    __shared__ int s_indices[TopK];

    fast_topk_split_kv_cuda_tl<TopK>(score, s_indices, row_start, length);

    // copy src[s_indices] to dst, we manually unroll here
    static_assert(TopK % kThreadsPerBlock == 0);

    // static_assert(TopK / kThreadsPerBlock == 2);

    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_indices_entry[idx_0] = pos_0 + offset;
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_indices_entry[idx_1] = pos_1 + offset;
  }
}

#if !defined(USE_TVM_FFI)

auto get_params(
    const at::Tensor& score,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt = std::nullopt,
    std::optional<at::Tensor> indices_opt = std::nullopt) -> FastTopKParams {
  const auto B = score.size(0);
  TORCH_CHECK(score.dim() == 2 && score.stride(1) == 1);
  if (row_starts_opt.has_value()) {
    const auto& row_starts = row_starts_opt.value();
    TORCH_CHECK(row_starts.dim() == 1);
    TORCH_CHECK(row_starts.size(0) == B);
  }
  TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous());
  TORCH_CHECK(lengths.size(0) == B);
  int32_t* indices_data_ptr = nullptr;
  if (indices_opt.has_value()) {
    const auto& indices = indices_opt.value();
    TORCH_CHECK(indices.dim() == 2 && indices.is_contiguous());
    TORCH_CHECK(indices.size(0) == B);
    TORCH_CHECK(
        indices.size(1) == 512 || indices.size(1) == 1024 || indices.size(1) == 2048,
        "fast_topk currently supports topk in {512, 1024, 2048}, got ",
        indices.size(1));
    indices_data_ptr = indices.data_ptr<int32_t>();
  }

  return FastTopKParams{
      .input = score.data_ptr<float>(),
      .row_starts = row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr,
      .indices = indices_data_ptr,
      .lengths = lengths.data_ptr<int32_t>(),
      .input_stride = score.stride(0),
  };
}
#endif  // !USE_TVM_FFI

template <auto* f, size_t max_dynamic_smem>
void setup_kernel_smem_once() {
  [[maybe_unused]]
  static const auto result = [] {
#ifdef USE_ROCM
    // hipify will turn cudaFuncSetAttribute -> hipFuncSetAttribute. On ROCm,
    // hipFuncSetAttribute expects `const void*` and hipcc does not accept passing
    // a function pointer directly, so cast explicitly.
    return ::cudaFuncSetAttribute(
        reinterpret_cast<const void*>(f), ::cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
#else
    // CUDA: keep original behavior (no cast needed).
    return ::cudaFuncSetAttribute(f, ::cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
#endif
  }();
  if (result != cudaSuccess) {
#if !defined(USE_TVM_FFI)
    TORCH_CHECK(false, "set_up_kernel_once failed:", ::cudaGetErrorString(result));
#else
    throw std::runtime_error(
        std::string("set_up_kernel_once failed: ") + ::cudaGetErrorString(result));
#endif
  }
}

}  // namespace

#if !defined(USE_TVM_FFI)
#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#endif  // !USE_TVM_FFI

template <int TopK>
void launch_topk_kernel(
    const FastTopKParams& params,
    dim3 grid,
    dim3 block,
    unsigned int split_kv,
    int* scratch_ptr,
    cudaStream_t stream,
    bool skip_short_len = false) {
  setup_kernel_smem_once<&topk_kernel<TopK>, kSmem>();

  cudaFuncSetAttribute(&topk_kernel<TopK>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);

#if ENABLE_HOPPER
  // NOTE (yiakwy) : opt into clusters larger than the portable 8-CTA cap (Hopper max 16)
  if (split_kv > 8) {
    cudaFuncSetAttribute(&topk_kernel<TopK>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
#endif // ENABLE_HOPPER

#if ENABLE_HOPPER
  cudaLaunchConfig_t config = {0};

  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {1, split_kv, 1};
  config.attrs = attr;
  config.numAttrs = 1;

  cudaLaunchKernelEx(&config, topk_kernel<TopK>, params, nullptr, split_kv > 1, skip_short_len);
#else
  bool use_split_kv = split_kv > 1;
  void* kernelArgs[] = {(void*)&params, (void*)&scratch_ptr, (void*)&use_split_kv, (void*)&skip_short_len};

  cudaLaunchCooperativeKernel((void*)&topk_kernel<TopK>, grid, block, kernelArgs, kSmem, stream);
#endif // ENABLE_HOPPER
}

// Single-CTA launcher for the short-sequence harnessed kernel.
template <int TopK>
void launch_topk_kernel_harnessed(
    const FastTopKParams& params,
    dim3 grid,
    dim3 block,
    unsigned int split_kv,
    int* scratch_ptr,
    cudaStream_t stream) {
  setup_kernel_smem_once<&topk_kernel_harnessed<TopK>, kSmem>();

  cudaFuncSetAttribute(&topk_kernel_harnessed<TopK>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);

#if ENABLE_HOPPER
  // Allow clusters larger than the portable 8-CTA cap (Hopper max 16).
  cudaFuncSetAttribute(&topk_kernel_harnessed<TopK>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif // ENABLE_HOPPER

#if ENABLE_HOPPER
  cudaLaunchConfig_t config = {0};

  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {1, split_kv, 1};
  config.attrs = attr;
  config.numAttrs = 1;

  cudaLaunchKernelEx(&config, topk_kernel_harnessed<TopK>, params, nullptr, split_kv > 1);
#else
  bool use_split_kv = split_kv > 1;
  void* kernelArgs[] = {(void*)&params, (void*)&scratch_ptr, (void*)&use_split_kv};

  cudaLaunchCooperativeKernel((void*)&topk_kernel_harnessed<TopK>, grid, block, kernelArgs, kSmem, stream);
#endif // ENABLE_HOPPER
}

#if ENABLE_HOPPER

// ---------------------------------------------------------------------------
// v2 host side: persistent scratch + cooperative/cluster launchers.
// ---------------------------------------------------------------------------
constexpr int kTopkV2MaxDevices = 16;

struct TopkV2ScratchSlot {
  int* ptr = nullptr;
  size_t capacity = 0;
};

TopkV2ScratchSlot g_topk_v2_scratch[kTopkV2MaxDevices];
std::mutex g_topk_v2_scratch_mutex;

// Scratch is allocated once per device and grown on demand; it is never
// freed, so a CUDA graph captured after the first call keeps a stable
// pointer.  (Growth only happens for a larger B / split count.)
int* topk_v2_scratch_for_device(size_t ints) {
  int device = 0;
  if (::cudaGetDevice(&device) != cudaSuccess) {
    (void)::cudaGetLastError();
    return nullptr;
  }
  if (device < 0 || device >= kTopkV2MaxDevices) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(g_topk_v2_scratch_mutex);
  auto& slot = g_topk_v2_scratch[device];
  if (slot.ptr != nullptr && slot.capacity >= ints) {
    return slot.ptr;
  }
  if (slot.ptr != nullptr) {
    (void)::cudaFree(slot.ptr);
    slot.ptr = nullptr;
    slot.capacity = 0;
  }

  const size_t alloc_ints = ints + ints / 2 + 1024;
  int* ptr = nullptr;
  if (::cudaMalloc(reinterpret_cast<void**>(&ptr), alloc_ints * sizeof(int)) != cudaSuccess) {
    (void)::cudaGetLastError();
    return nullptr;
  }
  // Sampled v2 keeps its arrival/candidate counters in this scratch and
  // resets them at kernel exit; the very first launch needs a zeroed base.
  (void)::cudaMemset(ptr, 0, alloc_ints * sizeof(int));
  slot.ptr = ptr;
  slot.capacity = alloc_ints;
  return ptr;
}

static inline bool topk_split_v2_enabled() {
  static const bool enabled = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_SPLIT_V2");
    return s == nullptr ? true : std::atoi(s) != 0;
  }();
  return enabled;
}

static inline bool topk_split_v2_harness_enabled() {
  static const bool enabled = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_SPLIT_V2_HARNESS");
    return s != nullptr && std::atoi(s) != 0;
  }();
  return enabled;
}

template <int TopK, bool Harnessed>
bool launch_topk_phase_a_v2(
    const FastTopKParams& params,
    dim3 grid,
    int* scratch,
    cudaStream_t stream,
    bool report) {
  int blocks_per_sm = 0;
  cudaError_t occ;
  if constexpr (Harnessed) {
    occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, topk_kernel_harnessed_v2<TopK>, kThreadsPerBlock, 0);
  } else {
    occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, topk_kernel_v2<TopK>, kThreadsPerBlock, 0);
  }
  if (occ != cudaSuccess || blocks_per_sm <= 0) {
    if (report) {
      std::printf("[topk][v2] occupancy failed: %s blocks_per_sm=%d\n",
                  ::cudaGetErrorString(occ), blocks_per_sm);
    }
    (void)cudaGetLastError();
    return false;
  }
  const long long grid_blocks = static_cast<long long>(grid.x) * grid.y;
  if (grid_blocks > static_cast<long long>(blocks_per_sm) * device_sm_count()) {
    if (report) {
      std::printf("[topk][v2] grid too large: %lld > %d x %d\n", grid_blocks,
                  blocks_per_sm, device_sm_count());
    }
    return false;
  }

  cudaLaunchConfig_t config = {0};
  config.gridDim = grid;
  config.blockDim = dim3(kThreadsPerBlock, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;

  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {1, topk_split_kv_v2::kClusterSize, 1};
  attr[1].id = cudaLaunchAttributeCooperative;
  attr[1].val.cooperative = 1;
  config.attrs = attr;
  config.numAttrs = 2;

  // Cluster occupancy is GPC-local, so the per-SM block check above is not
  // sufficient (e.g. one 1-block/SM cluster per GPC on GB10).
  const void* kernel_ptr = Harnessed
      ? reinterpret_cast<const void*>(&topk_kernel_harnessed_v2<TopK>)
      : reinterpret_cast<const void*>(&topk_kernel_v2<TopK>);
  int max_clusters = 0;
  const auto cluster_occ =
      cudaOccupancyMaxActiveClusters(&max_clusters, kernel_ptr, &config);
  if (cluster_occ == cudaSuccess && max_clusters > 0 &&
      grid_blocks > static_cast<long long>(max_clusters) * topk_split_kv_v2::kClusterSize) {
    if (report) {
      std::printf("[topk][v2] cluster grid too large: %lld > %d clusters x %d\n",
                  grid_blocks, max_clusters, topk_split_kv_v2::kClusterSize);
    }
    return false;
  }

  cudaError_t err;
  if constexpr (Harnessed) {
    err = cudaLaunchKernelEx(
        &config, topk_kernel_harnessed_v2<TopK>, params, scratch, true);
  } else {
    err = cudaLaunchKernelEx(&config, topk_kernel_v2<TopK>, params, scratch, true);
  }
  if (err != cudaSuccess) {
    if (report) {
      std::printf("[topk][v2] phase A launch failed: %s\n", ::cudaGetErrorString(err));
    }
    (void)cudaGetLastError();
    return false;
  }
  if (report) {
    std::printf(
        "[topk][v2] phase A topk=%d grid=(%u,%u) blocks_per_sm=%d\n",
        TopK, grid.x, grid.y, blocks_per_sm);
  }
  return true;
}

template <int TopK, bool Harnessed>
bool launch_topk_kernel_v2_impl(
    const FastTopKParams& params,
    dim3 grid,
    cudaStream_t stream) {
  const bool report = [] {
    const char* env = std::getenv("FLASH_FLOAT_TOPK_GEOMETRY");
    return env != nullptr && std::atoi(env) != 0;
  }();

  const int num_splits = static_cast<int>(grid.y);
  const size_t scratch_ints =
      static_cast<size_t>(grid.x) * topk_split_kv_v2::row_scratch_ints(num_splits);
  int* scratch = topk_v2_scratch_for_device(scratch_ints);
  if (scratch == nullptr) {
    if (report) {
      std::printf("[topk][v2] scratch alloc failed (%zu ints)\n", scratch_ints);
    }
    return false;
  }

  if (!launch_topk_phase_a_v2<TopK, Harnessed>(
          params, grid, scratch, stream, report)) {
    return false;
  }
  if (report) {
    std::printf("[topk][v2] launched topk=%d grid=(%u,%u) scratch=%zu ints\n",
                TopK, grid.x, grid.y, scratch_ints);
  }
  return true;
}

template <int TopK>
bool launch_topk_kernel_v2(
    const FastTopKParams& params,
    dim3 grid,
    cudaStream_t stream) {
  return launch_topk_kernel_v2_impl<TopK, false>(params, grid, stream);
}

template <int TopK>
bool launch_topk_kernel_harnessed_v2(
    const FastTopKParams& params,
    dim3 grid,
    cudaStream_t stream) {
  return launch_topk_kernel_v2_impl<TopK, true>(params, grid, stream);
}

// Launch the whole-device v2 kernel for one row (B == 1).  Returns false when
// the geometry/scratch/launch gate fails so the caller can keep v1.
template <int TopK, bool Harnessed>
bool try_launch_topk_v2(
    const FastTopKParams& params,
    int B,
    int row_length,
    cudaStream_t stream) {
  if (B != 1 || row_length <= TopK) {
    return false;
  }
  const int active_blocks = topk_v2_active_blocks();
  if (active_blocks < 2 * topk_split_kv_v2::kClusterSize) {
    return false;
  }
  topk_v2_report_geometry_once();
  const dim3 grid(1, static_cast<unsigned int>(active_blocks), 1);
  if constexpr (Harnessed) {
    return launch_topk_kernel_harnessed_v2<TopK>(params, grid, stream);
  } else {
    return launch_topk_kernel_v2<TopK>(params, grid, stream);
  }
}

template <int TopK>
inline bool try_launch_topk_v2_topk(
    const FastTopKParams& params,
    int B,
    int row_length,
    cudaStream_t stream,
    bool harnessed) {
  if (harnessed) {
    return try_launch_topk_v2<TopK, true>(params, B, row_length, stream);
  }
  return try_launch_topk_v2<TopK, false>(params, B, row_length, stream);
}

inline bool try_launch_topk_v2_dispatch(
    const FastTopKParams& params,
    int B,
    int topk,
    int row_length,
    cudaStream_t stream,
    bool harnessed = false) {
  if (!topk_split_v2_enabled()) {
    return false;
  }
  if (harnessed && !topk_split_v2_harness_enabled()) {
    return false;
  }
  switch (topk) {
    case 512:
      return try_launch_topk_v2_topk<512>(params, B, row_length, stream, harnessed);
    case 1024:
      return try_launch_topk_v2_topk<1024>(params, B, row_length, stream, harnessed);
    case 2048:
      return try_launch_topk_v2_topk<2048>(params, B, row_length, stream, harnessed);
    default:
      return false;
  }
}

#endif  // ENABLE_HOPPER

// 16-CTA has better perforamnce in Small-K long-L workload.
static inline unsigned int smallk_widen_split_kv(int topk, int B, unsigned int split_kv) {
#if ENABLE_HOPPER
  if ((topk == 512 || topk == 1024 || topk == 2048) && B <= 4) {
    // split_kv = MIN(CEILDIV(SMs, B), 16);
    split_kv = MIN(CEILDIV(device_sm_count(), B), device_max_cluster_dim());
  }
#endif
  return split_kv;
}

// AMD/ROCm fallback for the CUDA cluster/NoC kernel ("fb" == fallback).
// It splits the cooperative algorithm into 3 explicit launches because gfx1151
// has no thread-block clusters and no cooperative launch.
#include "strix_halo/topk_harnessed_fb.cuh"

// ROCm/Strix Halo fused small-k path for 1 <= B <= 32, L <= 200k, k in
// {512, 1024, 2048 (unsorted)}.  The header is empty on CUDA; CUDA keeps
// top_small_k plus its own distributed fallback.  On gfx1151 the short-row
// 144 KiB LDS footprint does not fit, so this header covers the fused B/L
// range one CTA per row (the k=2048 12-bit kernel lives inside it too).
// The long-row k=2048 row split lives in strix_halo/topk_harnessed_fb.cuh and
// is reached by declining the shape below.
#if defined(__HIP_PLATFORM_AMD__)
#include "strix_halo/top_small_k_fb.cuh"
#endif

// Host-side dispatch shared by the TVM-FFI and torch bindings.
//   * CUDA: try the portable top_small_k short path; if it does not fit or the
//     sorted TopK exceeds the block, return false so the existing CUDA
//     distributed path handles the row.
//   * gfx1151: try top_small_k, then the AMD-only small_k_fb fallback (the
//     short path needs ~144 KiB LDS vs 64 KiB available).
// Both kernels expose the same launch_topk_kernel_small_k-style signature and
// return true only after enqueueing.  Returns false when neither ran; the
// caller then keeps the existing distributed/default path.
inline bool try_launch_fused_small_k(
    const FastTopKParams& params,
    float* values,
    int B,
    int topk,
    int L,
    bool sorted,
    cudaStream_t stream) {
  constexpr int kSmallKMaxL = 200000;
#if defined(__HIP_PLATFORM_AMD__)
  constexpr int kSmallKMaxB = amdgpu::kSmallKFbMaxB;
#else
  constexpr int kSmallKMaxB = 1;
#endif
  if (B <= 0 || B > kSmallKMaxB || L <= 0 || L > kSmallKMaxL) return false;
  if (topk != 512 && topk != 1024 && topk != 2048) return false;

#if defined(__HIP_PLATFORM_AMD__)
  // Long-row split shapes for any k (512/1024/2048) are owned by the harnessed
  // row split (topk_harnessed_fb.cuh).  The shape policy is shared with that
  // launcher so the two never disagree; sorted output stays on the small-k
  // bitonic path (the split is unsorted-only).
  if (!sorted && amdgpu::use_split_kv(topk, B, L)) return false;
#endif

#if defined(SMALL_K_CTA_CTRL)
  // The short-row kernel still writes values_out[tx] without a row offset;
  // keep it B=1-only and let the fused long-row kernel handle B>1.
  if (B == 1 && L <= SMALL_K_MAX_L) {
    if (topk == 512) {
      if (!sorted) {
        if (launch_topk_kernel_small_k<512, false>(params, B, values, stream)) {
          return true;
        }
      } else if constexpr (kThreadsPerBlock >= 512) {
        if (launch_topk_kernel_small_k<512, true>(params, B, values, stream)) {
          return true;
        }
      }
    } else if (topk == 1024) {
      if (!sorted) {
        if (launch_topk_kernel_small_k<1024, false>(params, B, values, stream)) {
          return true;
        }
      } else if constexpr (kThreadsPerBlock >= 1024) {
        if (launch_topk_kernel_small_k<1024, true>(params, B, values, stream)) {
          return true;
        }
      }
    }
    // The short path did not fit this device's LDS budget (gfx1151: 64 KiB vs
    // ~144 KiB) or the sorted TopK exceeds the block.  Fall through to fb.
  }
#endif

#if defined(__HIP_PLATFORM_AMD__)
  // AMD-only long-row fallback.  CUDA has no fb kernel: if the portable short
  // path above did not fit/apply, return false and let the CUDA distributed
  // path handle the row.
  return amdgpu::fast_topk_small_k_fb(
      params, values, B, topk, L, sorted, stream);
#else
  return false;
#endif
}

#ifdef USE_TVM_FFI

bool fast_topk_default_tvm_interface(
    tvm::ffi::TensorView score,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView row_starts,
    int64_t has_row_starts,
    int64_t sort_output,
    int64_t small_k_fb,
    int64_t stream_ptr) {
  const int B = static_cast<int>(score.size(0));
  const int topk = static_cast<int>(indices.size(1));
  const int L = static_cast<int>(score.size(1));
  if (!(topk == 512 || topk == 1024 || topk == 2048)) {
    throw std::runtime_error("fast_topk supports topk in {512, 1024, 2048}");
  }

  FastTopKParams params{
      static_cast<const float*>(score.data_ptr()),
      has_row_starts ? static_cast<const int32_t*>(row_starts.data_ptr()) : nullptr,
      static_cast<int32_t*>(indices.data_ptr()),
      static_cast<int32_t*>(lengths.data_ptr()),
      static_cast<int64_t>(score.stride(0)),
  };
  float* values_ptr =
      values.numel() > 0 ? static_cast<float*>(values.data_ptr()) : nullptr;
  const auto device = score.device();
  // NOTE(yiakwy) : Hip Graph requires the caller passes torch's current stream
  cudaStream_t stream = stream_ptr != 0
      ? reinterpret_cast<cudaStream_t>(stream_ptr)
      : static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(device.device_type, device.device_id));

  // Single small-k dispatcher: short-row kernel first (if compiled and if its
  // LDS opt-in succeeds), then the fb kernel.  Both expose the same
  // launch_topk_kernel_small_k signature/semantics.
  if (small_k_fb != 0 &&
      try_launch_fused_small_k(params, values_ptr, B, topk, L,
                            sort_output != 0, stream)) {
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) {
      throw std::runtime_error(
          std::string("fast_topk small_k_fb failed: ") + ::cudaGetErrorString(rc));
    }
    return true;
  }

#if defined(__HIP_PLATFORM_AMD__)
  {
    if (L > 0) {
      return amdgpu::fast_topk_split_kv(params, B, topk, L, stream, values_ptr,
                                        sort_output != 0);
    }
    return false;
  }
#endif

#if ENABLE_HOPPER
  // v2 whole-device multi-cluster split (B == 1 long rows); v1 below is the
  // fallback when the geometry/scratch/launch gate rejects it.
  if (try_launch_topk_v2_dispatch(params, B, topk, L, stream, false)) {
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) {
      throw std::runtime_error(
          std::string("fast_topk split_v2 failed: ") + ::cudaGetErrorString(rc));
    }
    return false;
  }
#endif

  unsigned int split_kv = 1;
  if (B < device_sm_count()/*B < SMs*/) {
    split_kv = CEILDIV(device_sm_count()/*SMs*/, B);
    split_kv = MIN(split_kv, 8);
    if (B >= 64) {
      split_kv = MIN(split_kv, 2);
    } else if (B >= 32) {
      split_kv = MIN(split_kv, 4);
    } else {
      split_kv = MIN(split_kv, 8);
    }
  }
  split_kv = smallk_widen_split_kv(topk, B, split_kv);

  dim3 grid(B, split_kv, 1);
  dim3 block(kThreadsPerBlock, 1, 1);

  switch (topk) {
    case 512:
      launch_topk_kernel<512>(params, grid, block, split_kv, nullptr, stream);
      break;
    case 1024:
      launch_topk_kernel<1024>(params, grid, block, split_kv, nullptr, stream);
      break;
    default:
      launch_topk_kernel<2048>(params, grid, block, split_kv, nullptr, stream);
      break;
  }

  const auto result = cudaGetLastError();
  if (result != cudaSuccess) {
    throw std::runtime_error(
        std::string("topk kernel failed: ") + ::cudaGetErrorString(result));
  }
  return false;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk, fast_topk_default_tvm_interface);
// Explicitly named TVM-FFI entry aligned with fast_topk_default_impl.
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_interface, fast_topk_default_tvm_interface);
#endif  // USE_TVM_FFI


#if !defined(__HIP_PLATFORM_AMD__)
namespace multi_cluster {
#ifndef MULTI_CLUSTER_BINS
#define MULTI_CLUSTER_BINS 4096
#endif
static_assert(MULTI_CLUSTER_BINS == 4096,
              "MULTI_CLUSTER_BINS=256 failed exactness probing; keep 4096");
constexpr int NBINS=MULTI_CLUSTER_BINS, KEY_SHIFT=4, THREADS=1024;
constexpr int ITEMS=(NBINS + THREADS - 1) / THREADS;

__device__ __forceinline__ uint32_t multi_cluster_key(float x) {
  return topk_common::legacy_non_monotonic::coarse_key_fp16_12(x);
}
constexpr int RB=8, RS=256;
__device__ __forceinline__ int row_of(int B,int total,int cid){ if(B<=1) return 0; int base=total/B,rem=total%B,st=0; for(int r=0;r<B;++r){int cnt=base+(r<rem); if(cid<st+cnt) return r; st+=cnt;} return B-1; }
__device__ __forceinline__ void threshold_bins_256(
    const int* h, int target, int* out) {
  if (threadIdx.x == 0) {
    int cum = 0;
    *out = 0;
    for (int b = NBINS - 1; b >= 0; --b) {
      cum += h[b];
      if (cum >= target) { *out = b; break; }
    }
  }
}

__device__ __forceinline__ void threshold_bins_4096(
    const int* h, int target, int* sh, int* wt, int* wp, int* out) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < NBINS; i += blockDim.x) sh[i] = h[i];
  __syncthreads();
  int ts = 0;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) ts += sh[tid * ITEMS + j];
  int inc = ts;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) inc += n;
  }
  int we = inc - ts;
  if (lane == 31) wt[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int w = wt[lane], wi = w;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, wi, off);
      if (lane >= off) wi += n;
    }
    wp[lane] = wi - w;
  }
  __syncthreads();
  int total = wp[31] + wt[31];
  int pb = wp[warp] + we;
  if (total < target) {
    if (tid == 0) *out = 0;
  } else {
    int tg = total - target, loc = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      int b = tid * ITEMS + j;
      int bf = pb + loc;
      loc += sh[b];
      int af = pb + loc;
      if (bf <= tg && af > tg) *out = b;
    }
  }
}

__device__ __forceinline__ void multi_cluster_append_one(
    float x, int idx, bool pred, int lane, int cid, int cap,
    int* __restrict__ lcount, float* __restrict__ cval,
    int* __restrict__ cidx) {
  const unsigned mask = __ballot_sync(0xffffffffu, pred);
  int base = 0;
  const int lead = __ffs(mask) - 1;
  if (mask && lane == lead) base = atomicAdd(&lcount[cid], __popc(mask));
  base = __shfl_sync(0xffffffffu, base, mask == 0 ? 0 : lead);
  if (pred && mask) {
    const int pos = base + __popc(mask & ((1u << lane) - 1u));
    if (pos < cap) {
      cval[(size_t)cid * cap + pos] = x;
      cidx[(size_t)cid * cap + pos] = idx;
    }
  }
}

__global__ void topk_kernel_multi_cluster(const float* __restrict__ scores,int L,int B,int num_clusters,int split_kv,int stride,int k_sample,int K,int cap,
  int* __restrict__ lhist,int* __restrict__ lthr,int* __restrict__ lcount,
  float* __restrict__ cval,int* __restrict__ cidx,
  int* __restrict__ done,int* __restrict__ fallback,
  int* __restrict__ mhist,int* __restrict__ mctl,int* __restrict__ out){
  __shared__ int sh[NBINS]; __shared__ int wt[32],wp[32];
  const int cid=blockIdx.y, cta=blockIdx.x, tid=threadIdx.x, lane=tid&31;
  const int row=row_of(B,num_clusters,cid);
  const float* rp=scores+(size_t)row*L;
  const int chunk=(L+num_clusters-1)/num_clusters; const int cs=cid*chunk, ce=min(cs+chunk,L);
  const int sub=(ce-cs+split_kv-1)/split_kv; const int st=cs+cta*sub, en=min(st+sub,ce);
  for(int i=tid;i<NBINS;i+=blockDim.x) sh[i]=0; __syncthreads();
  for(int i=st+tid*stride;i<en;i+=blockDim.x*stride) atomicAdd(&sh[multi_cluster_key(rp[i])],1);
  __syncthreads();
  cg::cluster_group cl=cg::this_cluster(); cl.sync();
  const int slice=NBINS/split_kv, lo=cta*slice, hi=min(lo+slice,NBINS);
  for(int b=lo+tid;b<hi;b+=blockDim.x){int s=0; for(int r=0;r<split_kv;++r){int* p=cl.map_shared_rank(sh,r); s+=p[b];} lhist[(size_t)cid*NBINS+b]=s;}
  __threadfence(); cl.sync(); __threadfence();
  if (cta == 0) {
    threshold_bins_4096(lhist + (size_t)cid * NBINS, k_sample, sh, wt, wp,
                        lthr + cid);
  }
  cl.sync();
  const int t=lthr[cid];
  const int st4 = (st + 3) & ~3;
  const int vec_end = en & ~3;

  // Scalar prologue: align the CTA range to a float4 boundary.  Keep the
  // iteration count warp-uniform because append_one uses __ballot_sync.
  const int pro_end = min(st4, en);
  const int npro = pro_end > st ? (pro_end - st + blockDim.x - 1) / blockDim.x : 0;
  for (int it = 0; it < npro; ++it) {
    const int i = st + it * blockDim.x + tid;
    const bool act = i < pro_end;
    const float x = act ? rp[i] : __int_as_float(0xff800000);
    multi_cluster_append_one(
        x, i, act && (multi_cluster_key(x) >= (uint32_t)t), lane, cid, cap,
        lcount, cval, cidx);
  }

  // Vector body: four candidates per lane, one warp-aggregated cursor.
  for (int base_i = st4; base_i < vec_end; base_i += blockDim.x * 4) {
    const int i = base_i + tid * 4;
    const bool act = (i + 3) < vec_end;
    const float4 v = act
        ? *reinterpret_cast<const float4*>(rp + i)
        : make_float4(__int_as_float(0xff800000), __int_as_float(0xff800000),
                      __int_as_float(0xff800000), __int_as_float(0xff800000));
    const bool p0 = act && (multi_cluster_key(v.x) >= (uint32_t)t);
    const bool p1 = act && (multi_cluster_key(v.y) >= (uint32_t)t);
    const bool p2 = act && (multi_cluster_key(v.z) >= (uint32_t)t);
    const bool p3 = act && (multi_cluster_key(v.w) >= (uint32_t)t);
    const unsigned m = (p0 ? 1u : 0u) | (p1 ? 2u : 0u) |
                       (p2 ? 4u : 0u) | (p3 ? 8u : 0u);
    const int c = __popc(m);
    int prefix = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, prefix, off);
      if (lane >= off) prefix += n;
    }
    const int warp_total = __shfl_sync(0xffffffffu, prefix, 31);
    int base = 0;
    if (lane == 31 && warp_total > 0) base = atomicAdd(&lcount[cid], warp_total);
    base = __shfl_sync(0xffffffffu, base, 31);
    int pos = base + prefix - c;
    if (p0) { if (pos < cap) { cval[(size_t)cid*cap+pos] = v.x; cidx[(size_t)cid*cap+pos] = i; } ++pos; }
    if (p1) { if (pos < cap) { cval[(size_t)cid*cap+pos] = v.y; cidx[(size_t)cid*cap+pos] = i+1; } ++pos; }
    if (p2) { if (pos < cap) { cval[(size_t)cid*cap+pos] = v.z; cidx[(size_t)cid*cap+pos] = i+2; } ++pos; }
    if (p3) { if (pos < cap) { cval[(size_t)cid*cap+pos] = v.w; cidx[(size_t)cid*cap+pos] = i+3; } ++pos; }
  }

  // Scalar tail.
  const int ntail = en > vec_end ? (en - vec_end + blockDim.x - 1) / blockDim.x : 0;
  for (int it = 0; it < ntail; ++it) {
    const int i = vec_end + it * blockDim.x + tid;
    const bool act = i < en;
    const float x = act ? rp[i] : __int_as_float(0xff800000);
    multi_cluster_append_one(
        x, i, act && (multi_cluster_key(x) >= (uint32_t)t), lane, cid, cap,
        lcount, cval, cidx);
  }
  __threadfence(); cl.sync();
  if(cta==0 && tid==0){if(lcount[cid]<K||lcount[cid]>cap) atomicExch(fallback,1); __threadfence(); int old=atomicAdd(done,1); mctl[5+cid]=(old==num_clusters-1);}
  cl.sync();
  if(!mctl[5+cid]) return;
  if(cta==0 && tid==0){mctl[0]=0;mctl[1]=0;mctl[2]=0;mctl[3]=0;mctl[4]=cid;}
  cl.sync();
  unsigned int prefix=0; int remaining=K;
  for(int shift=24;shift>=0;shift-=RB){
    for(int b=tid;b<RS;b+=blockDim.x) sh[b]=0; cl.sync();
    const int g=cta*blockDim.x+tid, gs=split_kv*blockDim.x;
    for(int cc=0;cc<num_clusters;++cc){int n=min(lcount[cc],cap); for(int i=g;i<n;i+=gs){uint32_t key=topk_common::ordered_float(cval[(size_t)cc*cap+i]); bool inp=(shift+RB>=32)||((key>>(shift+RB))==(prefix>>(shift+RB))); if(inp) atomicAdd(&sh[(key>>shift)&(RS-1)],1);}}
    __syncthreads();
    for(int b=tid;b<RS;b+=blockDim.x) mhist[cta*RS+b]=sh[b];
    __threadfence(); cl.sync(); __threadfence();
    if(cta==0){for(int b=tid;b<RS;b+=blockDim.x){int s=0; for(int r=0;r<split_kv;++r) s+=mhist[r*RS+b]; sh[b]=s;}
      __syncthreads(); if(tid==0){int cum=0,bs=0; for(int b=RS-1;b>=0;--b){cum+=sh[b]; if(cum>=remaining){bs=b;break;}} mctl[0]=bs; mctl[1]=cum-sh[bs]; __threadfence();}}
    cl.sync(); __threadfence(); prefix|=(unsigned)mctl[0]<<shift; remaining-=mctl[1]; cl.sync();
  }
  if(cta==0 && tid==0){mctl[2]=0;mctl[3]=0;mctl[4]=(int)prefix;} cl.sync();
  const int g=cta*blockDim.x+tid, gs=split_kv*blockDim.x;
  for(int cc=0;cc<num_clusters;++cc){int n=min(lcount[cc],cap); for(int i=g;i<n;i+=gs){uint32_t key=topk_common::ordered_float(cval[(size_t)cc*cap+i]);
    if(key>prefix){int pos=atomicAdd(&mctl[3],1); if(pos<K) out[row*K+pos]=cidx[(size_t)cc*cap+i];}
    else if(key==prefix){int tie=atomicAdd(&mctl[2],1); if(tie<remaining){int pos=atomicAdd(&mctl[3],1); if(pos<K) out[row*K+pos]=cidx[(size_t)cc*cap+i];}}}}
  cl.sync();
  if(cta==0 && tid==0) done[0]=0;
  if(cta==0){for(int i=tid;i<num_clusters;i+=blockDim.x) lcount[i]=0;}
}
} // namespace
#endif  // !defined(__HIP_PLATFORM_AMD__)

#if !defined(USE_TVM_FFI)
bool fast_topk_default_impl(
    const at::Tensor& score,
    at::Tensor& indices,
    std::optional<at::Tensor> values_opt,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt,
    bool sort_output,
    bool small_k_fb) {
  CHECK_CUDA(score);
  CHECK_CUDA(indices);
  CHECK_CUDA(lengths);
  if (row_starts_opt.has_value()) {
    CHECK_CUDA(row_starts_opt.value());
  }
  if (values_opt.has_value()) {
    CHECK_CUDA(values_opt.value());
  }
  const auto B = static_cast<int>(score.size(0));
  const auto topk = static_cast<int>(indices.size(1));
  const auto L = static_cast<int>(score.size(1));
  const auto params = get_params(score, lengths, row_starts_opt, indices);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  float* values_ptr =
      (values_opt.has_value() && values_opt->numel() > 0)
          ? values_opt->data_ptr<float>()
          : nullptr;
  // One dispatcher for both small-k kernels (same launch signature/semantics):
  // short-row first if compiled and its LDS opt-in succeeds, then the fb kernel.
  if (small_k_fb &&
      try_launch_fused_small_k(params, values_ptr, B, topk, L,
                            sort_output, stream)) {
    const auto rc = cudaGetLastError();
    TORCH_CHECK(rc == cudaSuccess, "fast_topk small_k_fb failed: ",
                ::cudaGetErrorString(rc));
    return true;
  }

#if defined(__HIP_PLATFORM_AMD__)
  // NOTE (yiakwy) : let the CUDA fallback run through hipify with
  // FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK=1.
  //
  // gfx1151 keeps the amdgpu pipeline as there is no cooperative launch.
  static const bool use_cuda_fallback = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK");
    return s != nullptr && std::atoi(s) != 0;
  }();
  if (!use_cuda_fallback) {
    return amdgpu::fast_topk_split_kv(
        params, static_cast<int>(B), topk, L, stream, values_ptr,
        sort_output);
  }
#endif // defined(__HIP_PLATFORM_AMD__)

#if ENABLE_HOPPER
  // NOTE(yiakwy) : in hopper platform only maximum 8 blocks per cluster are supported to use NoC
  constexpr int max_kv_split = 8;
#else
  // const int max_kv_split = SMs;
  const int max_kv_split = device_sm_count();
#endif // ENABLE_HOPPER

  // Ablation override (read once per process)
  static const int split_override = [] {
    const char* s = std::getenv("FLASH_FLOAT_TOPK_SPLIT");
    return s == nullptr ? 0 : std::atoi(s);
  }();

  unsigned int split_kv = 1;
  if (B < device_sm_count()/*B < SMs*/) {  // we have enough batches of data to run in parallel
    split_kv = CEILDIV(device_sm_count()/*SMs*/, B);
    split_kv = MIN(split_kv, max_kv_split);

#if ENABLE_HOPPER
    if (B >= 64) {
      split_kv = MIN(split_kv, 2);
    } else if (B >= 32) {
      split_kv = MIN(split_kv, 4);
    } else {
      split_kv = MIN(split_kv, 8);
    }
#else
    if (B >= 64) {
      split_kv = MIN(split_kv, 2);
    } else if (B >= 32) {
      split_kv = MIN(split_kv, 4);
    } else if (B >= 16) {
      split_kv = MIN(split_kv, 8);
    } else if (B >= 8) {
      split_kv = MIN(split_kv, 16);
    } else if (B >= 4) {
      split_kv = MIN(split_kv, 32);
    } else if (B >= 2) {
      split_kv = MIN(split_kv, 64);
    } else {
      split_kv = MIN(split_kv, 128);
    }
#endif // ENABLE_HOPPER
  } // if (B < device_sm_count()/*B < SMs*/)

  split_kv = smallk_widen_split_kv(topk, static_cast<int>(B), split_kv);

  if (split_override > 0) {
    // Software is limited to 8 CTAs per cluster; Hopper hard limit is 16 CTAs per cluster.
    split_kv = MIN(split_override, device_max_cluster_dim());
  }

  dim3 grid(B, split_kv, 1);
  dim3 block(kThreadsPerBlock, 1, 1);

  int* scratch_ptr = nullptr;

#if !ENABLE_HOPPER
  at::Tensor scratch;
  if (split_kv > 1) {
    scratch = at::zeros({(long)B, (long)split_kv, RADIX}, score.options().dtype(at::kInt));
    scratch_ptr = (int*)scratch.data_ptr();
  }
#else
  (void)scratch_ptr;
#endif // !ENABLE_HOPPER

  const bool use_harnessed = (topk == 512 || topk == 1024) && L > 0 && L <= 32768;

  // Single-CTA short-sequence path for small K (top512/1024/2048, L <= 16384):
  //   - no fixed NoC-reduce
  //   - no cluster-barrier cost that dominates at short L
  //
  // See top_small_k.cuh. Long-L top2048 keeps the distributed cluster path.

  if (use_harnessed) {
#if ENABLE_HOPPER
    // Harnessed v2 is opt-in (short rows usually prefer the low-split v1).
    if (try_launch_topk_v2_dispatch(params, B, topk, L, stream, true)) {
      const auto rc = cudaGetLastError();
      TORCH_CHECK(rc == cudaSuccess, "fast_topk split_v2 harness failed: ",
                  ::cudaGetErrorString(rc));
      return false;
    }
#endif // ENABLE_HOPPER
    // Independent split budget for the harnessed path (can exceed the 8-CTA
    // portable cluster cap, up to the non-portable max), so a single row can
    // occupy more SMs at short L. `bs`-dependent: CEILDIV(device_sm_count(), B).
    unsigned int split_h = CEILDIV(device_sm_count()/*SMs*/, B);
    if (split_h > (unsigned int)TOPK_HARNESSED_MAX_SPLIT) split_h = (unsigned int)TOPK_HARNESSED_MAX_SPLIT;
    if (split_h < 1u) split_h = 1u;
    const dim3 grid_h(B, split_h, 1);
    if (topk == 512) {
      launch_topk_kernel_harnessed<512>(params, grid_h, block, split_h, scratch_ptr, stream);
    } else {
      launch_topk_kernel_harnessed<1024>(params, grid_h, block, split_h, scratch_ptr, stream);
    }
  } else {
#if ENABLE_HOPPER
    // v2 whole-device multi-cluster split for long rows; v1 below is fallback.
    if (try_launch_topk_v2_dispatch(params, B, topk, L, stream, false)) {
      const auto rc = cudaGetLastError();
      TORCH_CHECK(rc == cudaSuccess, "fast_topk split_v2 failed: ",
                  ::cudaGetErrorString(rc));
      return false;
    }
#endif // ENABLE_HOPPER
    switch (topk) {
      case 512:
        launch_topk_kernel<512>(params, grid, block, split_kv, scratch_ptr, stream);
        break;
      case 1024:
        launch_topk_kernel<1024>(params, grid, block, split_kv, scratch_ptr, stream);
        break;
      case 2048:
        launch_topk_kernel<2048>(params, grid, block, split_kv, scratch_ptr, stream);
        break;
      default:
        TORCH_CHECK(false, "fast_topk unsupported topk=", topk, " (expected 512, 1024 or 2048)");
    }

  } // if (use_harnessed)

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
  return false;
}

void fast_topk_transform_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& dst_page_table,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(dst_page_table);
  CHECK_CUDA(src_page_table);
  CHECK_CUDA(cu_seqlens_q);
  if (row_starts_opt.has_value()) {
    CHECK_CUDA(row_starts_opt.value());
  }
  const auto params = get_params(score, lengths, row_starts_opt);
  const auto B = score.size(0);
  TORCH_CHECK(dst_page_table.dim() == 2 && dst_page_table.is_contiguous());
  TORCH_CHECK(src_page_table.dim() == 2 && src_page_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous());
  const auto prefill_bs = cu_seqlens_q.size(0) - 1;
  TORCH_CHECK(dst_page_table.size(0) == B);
  TORCH_CHECK(dst_page_table.size(1) == TopK);
  TORCH_CHECK(src_page_table.size(0) == prefill_bs);
  TORCH_CHECK(prefill_bs <= B);  // prefill_bs should be smaller than expanded bs

  // launch kernel
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  const auto src_stride = src_page_table.stride(0);

  // dispatch to decode or prefill
  // extend and draft extend: row_starts_opt is not null, invokes the prefill kernel
  // decode: row_starts_opt is null, invokes the decode kernel
  // target verify: row_starts_opt is null, invokes the prefill kernel
  const auto is_decode = !row_starts_opt.has_value() && prefill_bs == B;
  if (is_decode) {
    setup_kernel_smem_once<topk_transform_decode_kernel, kSmem>();
    topk_transform_decode_kernel<<<grid, block, kSmem, stream>>>(
        params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride);
  } else {
    setup_kernel_smem_once<topk_transform_prefill_kernel, kSmem>();
    topk_transform_prefill_kernel<<<grid, block, kSmem, stream>>>(
        params,
        dst_page_table.data_ptr<int32_t>(),
        src_page_table.data_ptr<int32_t>(),
        src_stride,
        cu_seqlens_q.data_ptr<int32_t>(),
        prefill_bs);
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_transform_ragged_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& topk_indices_ragged,
    const at::Tensor& topk_indices_offset,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(topk_indices_ragged);
  CHECK_CUDA(topk_indices_offset);
  if (row_starts_opt.has_value()) {
    CHECK_CUDA(row_starts_opt.value());
  }

  const auto params = get_params(score, lengths, row_starts_opt);
  const auto B = score.size(0);
  TORCH_CHECK(topk_indices_ragged.dim() == 2 && topk_indices_ragged.is_contiguous());
  TORCH_CHECK(topk_indices_offset.dim() == 1);

  TORCH_CHECK(topk_indices_ragged.size(0) == B);
  TORCH_CHECK(topk_indices_ragged.size(1) == TopK);
  TORCH_CHECK(topk_indices_offset.size(0) == B);

  // launch kernel
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};

  setup_kernel_smem_once<topk_transform_prefill_ragged_kernel, kSmem>();
  topk_transform_prefill_ragged_kernel<<<grid, block, kSmem, stream>>>(
      params, topk_indices_ragged.data_ptr<int32_t>(), topk_indices_offset.data_ptr<int32_t>());

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

#include <torch/extension.h>
#if !defined(__HIP_PLATFORM_AMD__)
std::vector<torch::Tensor> fast_topk_v3_multi_cluster_interface(
    torch::Tensor scores, torch::Tensor out,
    const std::vector<at::Tensor>& workspace,
    int64_t K, int64_t split_kv, int64_t num_clusters, int64_t cap,
    int64_t stride, int64_t margin) {
  const at::Tensor& lhist = workspace[0];
  const at::Tensor& lthr = workspace[1];
  const at::Tensor& lcount = workspace[2];
  const at::Tensor& cval = workspace[3];
  const at::Tensor& cidx = workspace[4];
  const at::Tensor& done = workspace[5];
  const at::Tensor& fallback = workspace[6];
  const at::Tensor& mhist = workspace[7];
  const at::Tensor& mctl = workspace[8];
  int L=scores.size(1), B=scores.size(0); int ks=(int)((K*margin+stride-1)/stride);
  const int max_cluster_dim = device_max_cluster_dim();
  TORCH_CHECK(split_kv > 0 && split_kv <= max_cluster_dim,
              "fast_topk_sampled cluster_size=", split_kv,
              " exceeds the device limit of ", max_cluster_dim);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(multi_cluster::topk_kernel_multi_cluster,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(split_kv,num_clusters,1); cfg.blockDim=dim3(multi_cluster::THREADS,1,1); cfg.dynamicSmemBytes=0; cfg.stream=stream;
  cudaLaunchAttribute at[1]; at[0].id=cudaLaunchAttributeClusterDimension; at[0].val.clusterDim={(unsigned)split_kv,1,1}; cfg.attrs=at; cfg.numAttrs=1;
  auto err=cudaLaunchKernelEx(&cfg,multi_cluster::topk_kernel_multi_cluster,scores.data_ptr<float>(),L,B,(int)num_clusters,(int)split_kv,(int)stride,ks,(int)K,(int)cap,
    lhist.data_ptr<int>(),lthr.data_ptr<int>(),lcount.data_ptr<int>(),cval.data_ptr<float>(),cidx.data_ptr<int>(),
    done.data_ptr<int>(),fallback.data_ptr<int>(),mhist.data_ptr<int>(),mctl.data_ptr<int>(),out.data_ptr<int>());
  TORCH_CHECK(err==cudaSuccess, "fast_topk_sampled launch: ", cudaGetErrorString(err));
  err=cudaGetLastError(); TORCH_CHECK(err==cudaSuccess, "fast_topk_sampled kernel: ", cudaGetErrorString(err));
  return {out,lcount,fallback};
}


namespace topk_hist_radix {

using topk_common::hist_inc;
using topk_common::warp_suffix_sum_256;
using topk_common::coll_scan_append;
using topk_common::arrival_word;
using topk_common::arrival_rank;
using topk_common::ordered_float;

constexpr int kRadix = 256;

// JIT build switch: 1 compiles the fused head-cluster NoC refine path.
// The Python side resolves "auto" per device before JIT so the kernel does
// not carry both paths in one SRAM budget.
#ifndef TOPK_HIST_NOC
#define TOPK_HIST_NOC 0
#endif

// Experimental A/B: 1 = one-barrier all-gather in the head cluster,
// 0 = original rank0 reduce + broadcast.  Set by the JIT flag of the same name.
#ifndef TOPK_HEAD_REDUCE_ALLGATHER
#define TOPK_HEAD_REDUCE_ALLGATHER 1
#endif

// Experimental A/B: enable PDL between the two launches of backend 2.
#ifndef TOPK_CLUSTER_PDL
#define TOPK_CLUSTER_PDL 0
#endif

constexpr int kSampleBlocks = 128;
constexpr int kBlockFloats = 32;
constexpr int kSampleFloats = kSampleBlocks * kBlockFloats;

__device__ __forceinline__ int find_bin(const int* suffix, int target) {
  int lo = 0, hi = kRadix;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (suffix[mid] > target) lo = mid + 1;
    else hi = mid;
  }
  const int b = lo - 1;
  if (b >= 0 && b < kRadix && suffix[b] > target && suffix[b + 1] <= target) return b;
  return -1;
}

__device__ __forceinline__ void hist16_inc(uint32_t* h, int b) {
  atomicAdd(&h[b >> 1], (b & 1) ? 0x10000u : 1u);
}

__device__ __forceinline__ int hist16_get(const uint32_t* h, int b) {
  const uint32_t w = h[b >> 1];
  return (int)((b & 1) ? (w >> 16) : (w & 0xFFFFu));
}

// Exact single-CTA fallback used only when the sampled candidate window is
// invalid.  It scans the row directly, so it is slower but always exact.
__device__ __forceinline__ void fallback_topk_hist_single_cta(
    const float* __restrict__ rp, int32_t* __restrict__ out,
    int L, int K, int* s_hist, int* s_suffix,
    int* s_prefix, int* s_remaining, int* s_out_pos, int* s_tie_pos) {
  const int tid = threadIdx.x;
  uint32_t prefix = 0;
  int remaining = K;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = tid; i < kRadix; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();

    const uint32_t match_shift =
        (pass == 0) ? 32u : static_cast<uint32_t>(shift + 8);
    for (int i = tid; i < L; i += blockDim.x) {
      const uint32_t key = ordered_float(rp[i]);
      if (pass == 0 || ((key >> match_shift) == (prefix >> match_shift))) {
        atomicAdd(&s_hist[(key >> shift) & 0xFF], 1);
      }
    }
    __syncthreads();

    if (tid < 32) warp_suffix_sum_256(s_hist, s_suffix, tid);
    __syncthreads();

    if (tid == 0) {
      int b = find_bin(s_suffix, remaining - 1);
      if (b < 0) b = 0;
      const int next = remaining - s_suffix[b + 1];
      if (next <= 0) {
        prefix |= static_cast<uint32_t>(b) << shift;
        if (shift > 0) prefix |= (1u << shift) - 1u;
        remaining = 0;
      } else {
        prefix |= static_cast<uint32_t>(b) << shift;
        remaining = next;
      }
      *s_prefix = static_cast<int>(prefix);
      *s_remaining = remaining;
    }
    __syncthreads();

    prefix = static_cast<uint32_t>(*s_prefix);
    remaining = *s_remaining;
    if (remaining == 0) break;
  }

  if (tid == 0) {
    *s_out_pos = 0;
    *s_tie_pos = 0;
  }
  __syncthreads();

  for (int i = tid; i < L; i += blockDim.x) {
    const uint32_t key = ordered_float(rp[i]);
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

// Clean workspace view shared by the host launcher and the hist kernel.  The
// Python side passes one workspace list; the host validates it once and the
// kernel head binds these names, so no mode-specific magic indices leak into
// the device code.
struct HistRadixWorkspace {
  unsigned long long* g_candidate_buffer;
  int* cnt_lo;
  int* cnt_hi;
  int* ovf;
  unsigned long long* arrival;
  int* fallback;
  int* dbg;
  unsigned long long* scratch;
  unsigned long long* trace;
  int* g_cursor;
  int* gout_pos;
  int* gtie_pos;
};

// Exact NoC refine shared by the standalone cluster-refine kernel and the
// fused hist front-end.  The caller must launch an 8-CTA cluster and supply
// the per-CTA shared arrays; every CTA in the head cluster executes this.
template <int CTAS>
__device__ __forceinline__ void cluster_radix_noc_body(
    const unsigned long long* __restrict__ g_candidate_buffer,
    const int* __restrict__ cnt_lo,
    const int* __restrict__ ovf,
    int* __restrict__ gout_pos,
    int* __restrict__ gtie_pos,
    int* __restrict__ out,
    int* __restrict__ fallback,
    int tau_hi24,
    int K, int num_cta, int cap,
    int* s_hist, int* s_hist2, int* s_suffix,
    int* s_counts, int* s_off,
    int* s_total, int* s_any_ovf,
    int* s_prefix, int* s_remaining,
    int* s_threshold, int* s_rem3) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  auto cluster = cg::this_cluster();
  const int cta = cluster.block_rank();

  if (tid < num_cta && tid < 512) {
    s_counts[tid] = min(__ldcg(&cnt_lo[tid]), cap);
  }
  __syncthreads();
  if (tid == 0) {
    int acc = 0;
    int any_ovf = 0;
    for (int c = 0; c < num_cta; ++c) {
      s_off[c] = acc;
      acc += s_counts[c];
      any_ovf |= __ldcg(&ovf[c]);
    }
    s_off[num_cta] = acc;
    *s_total = acc;
    *s_any_ovf = any_ovf;
  }
  __syncthreads();
  const int total = *s_total;
  if (tau_hi24 == 0 || num_cta > 512 || *s_any_ovf || total < K ||
      total > num_cta * cap) {
    if (tid == 0) fallback[0] = 1;
    cluster.sync();
    return;
  }

  // Round 1: 24-bit delta histogram, all CTAs reduce via DSMEM.
  for (int b = tid; b < kRadix; b += blockDim.x) s_hist[b] = 0;
  __syncthreads();
  for (int c = cta; c < num_cta; c += CTAS) {
    const int n = s_counts[c];
    for (int j = tid; j < n; j += blockDim.x) {
      const uint32_t key =
          static_cast<uint32_t>(__ldcg(&g_candidate_buffer[(size_t)c * cap + j]) >> 32);
      int d = static_cast<int>(key >> 8) - tau_hi24;
      if (d < 0) continue;
      if (d >= kRadix) d = kRadix - 1;
      hist_inc(&s_hist[d]);
    }
  }
  __syncthreads();
#if TOPK_HEAD_REDUCE_ALLGATHER
  parallel_reduce_histogram<true>(
      s_hist, nullptr, tid, true, CTAS, cta, blockDim.x, s_hist2);
#else
  parallel_reduce_histogram<false>(
      s_hist, nullptr, tid, true, CTAS, cta, blockDim.x);
#endif
#if TOPK_HEAD_REDUCE_ALLGATHER
  if (warp == 0) warp_suffix_sum_256(s_hist2, s_suffix, lane);
#else
  if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
#endif
  __syncthreads();
  if (tid == 0) {
    const int d = find_bin(s_suffix, K - 1);
    if (d < 0 || d == kRadix - 1) {
      fallback[0] = 1;
    } else {
      *s_prefix = tau_hi24 + d;
      *s_remaining = K - s_suffix[d + 1];
    }
  }
  __syncthreads();
  if (fallback[0]) {
    cluster.sync();
    return;
  }
  const int prefix = *s_prefix;
  const int remaining = *s_remaining;

  // Round 2: low byte inside the crossing 24-bit prefix.
  for (int b = tid; b < kRadix; b += blockDim.x) s_hist[b] = 0;
  __syncthreads();
  for (int c = cta; c < num_cta; c += CTAS) {
    const int n = s_counts[c];
    for (int j = tid; j < n; j += blockDim.x) {
      const uint32_t key =
          static_cast<uint32_t>(__ldcg(&g_candidate_buffer[(size_t)c * cap + j]) >> 32);
      if (static_cast<int>(key >> 8) == prefix) {
        hist_inc(&s_hist[key & 0xFF]);
      }
    }
  }
  __syncthreads();
#if TOPK_HEAD_REDUCE_ALLGATHER
  parallel_reduce_histogram<true>(
      s_hist, nullptr, tid, true, CTAS, cta, blockDim.x, s_hist2);
#else
  parallel_reduce_histogram<false>(
      s_hist, nullptr, tid, true, CTAS, cta, blockDim.x);
#endif
#if TOPK_HEAD_REDUCE_ALLGATHER
  if (warp == 0) warp_suffix_sum_256(s_hist2, s_suffix, lane);
#else
  if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
#endif
  __syncthreads();
  if (tid == 0) {
    const int b = find_bin(s_suffix, remaining - 1);
    if (b < 0) {
      fallback[0] = 1;
    } else {
      *s_threshold = (prefix << 8) | b;
      *s_rem3 = remaining - s_suffix[b + 1];
    }
  }
  __syncthreads();
  if (fallback[0]) {
    cluster.sync();
    return;
  }
  const uint32_t threshold = static_cast<uint32_t>(*s_threshold);
  const int tie_need = *s_rem3;

  // Emit across the cluster; global counters keep the slots dense.
  for (int c = cta; c < num_cta; c += CTAS) {
    const int n = s_counts[c];
    for (int j = tid; j < n; j += blockDim.x) {
      const unsigned long long e = __ldcg(&g_candidate_buffer[(size_t)c * cap + j]);
      const uint32_t key = static_cast<uint32_t>(e >> 32);
      const uint32_t idx = static_cast<uint32_t>(e);
      if (key > threshold) {
        const int pos = atomicAdd(gout_pos, 1);
        if (pos < K) out[pos] = static_cast<int>(idx);
      } else if (key == threshold) {
        const int tie = atomicAdd(gtie_pos, 1);
        if (tie < tie_need) {
          const int pos = atomicAdd(gout_pos, 1);
          if (pos < K) out[pos] = static_cast<int>(idx);
        }
      }
    }
  }
  cluster.sync();
  if (cta == 0 && tid == 0 && *gout_pos != K) {
    fallback[0] = 1;
  }
}

template <bool UseNocRefine>
__global__ void topk_kernel_hist_radix(
    const float* __restrict__ scores,
    int* __restrict__ out,
    HistRadixWorkspace ws,
    int diagnostics, int phase, int mode, int split_kv,
    int L, int K, int num_cta, int cap, int sample_step) {
  extern __shared__ uint32_t s_keys[];
  __shared__ int s_hist[kRadix], s_hist2[kRadix], s_suffix[kRadix + 1];
  __shared__ int s_pos, s_cnt_lo, s_cnt_hi;
  __shared__ int s_tau_hi, s_tau_lo, s_is_last;
  __shared__ int s_out_pos, s_tie_pos;
  __shared__ int s_prefix, s_remaining, s_threshold;
  __shared__ int s_counts[512], s_counts_hi[512], s_off[513], s_total_active, s_ovf[512];
  __shared__ int s_sample_total, s_above_hi, s_above_lo, s_rem_hi;
  __shared__ int s_warp[32], s_warp_off[32], s_use_hi;

  unsigned long long* g_candidate_buffer = ws.g_candidate_buffer;
  int* cnt_lo = ws.cnt_lo;
  int* cnt_hi = ws.cnt_hi;
  int* ovf = ws.ovf;
  unsigned long long* arrival = ws.arrival;
  int* fallback = ws.fallback;
  int* dbg = ws.dbg;
  unsigned long long* scratch = ws.scratch;
  unsigned long long* trace = ws.trace;
  int* g_cursor = ws.g_cursor;
  int* gout_pos = ws.gout_pos;
  int* gtie_pos = ws.gtie_pos;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const int num_ctas = gridDim.x;
  const int wi = row * num_ctas + cta;
  const float* rp = scores + static_cast<size_t>(row) * L;
  int* const out_row = out + static_cast<size_t>(row) * K;
  g_candidate_buffer += static_cast<size_t>(row) * num_ctas * cap;
  scratch += static_cast<size_t>(row) * num_ctas * cap;
  cnt_lo += static_cast<size_t>(row) * num_ctas;
  cnt_hi += static_cast<size_t>(row) * num_ctas;
  ovf += static_cast<size_t>(row) * num_ctas;
  arrival += row;
  fallback += row;
  gout_pos += row;
  gtie_pos += row;
  g_cursor += row;
  trace += static_cast<size_t>(wi) * 16;
  (void)trace;

  TOPK_TRACE_DECL(hist);
  TOPK_TRACE_DECL(suffix);
  TOPK_TRACE_DECL(collect);
  TOPK_TRACE_DECL(refine);
  TOPK_TRACE_DECL(sort);
  TOPK_TRACE_DECL(total);
  TOPK_TRACE_BEGIN(total);
  TOPK_TRACE_BEGIN(hist);

  if (tid == 0) {
    s_pos = 0; s_cnt_lo = 0; s_cnt_hi = 0;
    s_tau_hi = 0; s_tau_lo = 0; s_is_last = 0;
    s_out_pos = 0; s_tie_pos = 0;
  }
  for (int i = tid; i < kRadix; i += blockDim.x) { s_hist[i] = 0; s_hist2[i] = 0; }
  __syncthreads();

  // ---- one global sample pass: store keys + top-8 histogram ----
  for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks; b += nwarps * 4) {
    const float4 v = reinterpret_cast<const float4*>(rp + (size_t)b * sample_step)[lane & 7];
    const uint32_t k0 = ordered_float(v.x), k1 = ordered_float(v.y);
    const uint32_t k2 = ordered_float(v.z), k3 = ordered_float(v.w);
    const int base = b * kBlockFloats + (lane & 7) * 4;
    s_keys[base + 0] = k0; s_keys[base + 1] = k1;
    s_keys[base + 2] = k2; s_keys[base + 3] = k3;
    hist_inc(&s_hist[k0 >> 24]); hist_inc(&s_hist[k1 >> 24]);
    hist_inc(&s_hist[k2 >> 24]); hist_inc(&s_hist[k3 >> 24]);
  }
  __syncthreads();

  if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();
  TOPK_TRACE_END(hist);
  TOPK_TRACE_BEGIN(suffix);

  const int target_hi = max(1, (int)((long long)kSampleFloats * K * 9 / (4LL * L)));
  const int target_lo = max(target_hi + 1,
                            (int)((long long)kSampleFloats * K * 4 / (long long)L));
  __shared__ int s_b0_hi, s_b0_lo;
  if (tid == 0) {
    s_sample_total = s_suffix[0];
    s_b0_hi = (target_hi >= s_suffix[0]) ? 0 : find_bin(s_suffix, target_hi);
    s_b0_lo = (target_lo >= s_suffix[0]) ? 0 : find_bin(s_suffix, target_lo);
    s_above_hi = (s_b0_hi + 1 < kRadix) ? s_suffix[s_b0_hi + 1] : 0;
    s_above_lo = (s_b0_lo + 1 < kRadix) ? s_suffix[s_b0_lo + 1] : 0;
  }
  __syncthreads();
  const int b0_hi = s_b0_hi;
  const int b0_lo = s_b0_lo;

  // ---- level 2 for the high rung ----
  for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks; b += nwarps * 4) {
    const int base = b * kBlockFloats + (lane & 7) * 4;
    const uint32_t k0 = s_keys[base + 0], k1 = s_keys[base + 1];
    const uint32_t k2 = s_keys[base + 2], k3 = s_keys[base + 3];
    if ((int)(k0 >> 24) == b0_hi) hist_inc(&s_hist2[(k0 >> 16) & 0xFF]);
    if ((int)(k1 >> 24) == b0_hi) hist_inc(&s_hist2[(k1 >> 16) & 0xFF]);
    if ((int)(k2 >> 24) == b0_hi) hist_inc(&s_hist2[(k2 >> 16) & 0xFF]);
    if ((int)(k3 >> 24) == b0_hi) hist_inc(&s_hist2[(k3 >> 16) & 0xFF]);
  }
  __syncthreads();
  if (warp == 0) warp_suffix_sum_256(s_hist2, s_suffix, lane);
  __syncthreads();
  int tau_hi16 = 0, rem16 = 0;
  if (tid == 0) {
    const int rem = target_hi - s_above_hi;
    const int b1 = find_bin(s_suffix, rem);
    tau_hi16 = (b1 >= 0) ? ((b0_hi << 8) | b1) : 0;
    rem16 = (b1 >= 0) ? (rem - s_suffix[b1 + 1]) : 0;
    if (target_hi >= s_sample_total) { tau_hi16 = 0; rem16 = 0; }
    s_tau_hi = tau_hi16;
    s_rem_hi = rem16;
  }
  __syncthreads();
  tau_hi16 = s_tau_hi;
  rem16 = s_rem_hi;

  // Third sample level: refine the high rung to 24 bits for a tight g_candidate_buffer.
  for (int i = tid; i < kRadix; i += blockDim.x) s_hist2[i] = 0;
  __syncthreads();
  if (tau_hi16 != 0) {
    for (int b = warp * 4 + (lane >> 3); b < kSampleBlocks; b += nwarps * 4) {
      const int base = b * kBlockFloats + (lane & 7) * 4;
      const uint32_t k0 = s_keys[base + 0], k1 = s_keys[base + 1];
      const uint32_t k2 = s_keys[base + 2], k3 = s_keys[base + 3];
      if ((int)(k0 >> 16) == tau_hi16) hist_inc(&s_hist2[(k0 >> 8) & 0xFF]);
      if ((int)(k1 >> 16) == tau_hi16) hist_inc(&s_hist2[(k1 >> 8) & 0xFF]);
      if ((int)(k2 >> 16) == tau_hi16) hist_inc(&s_hist2[(k2 >> 8) & 0xFF]);
      if ((int)(k3 >> 16) == tau_hi16) hist_inc(&s_hist2[(k3 >> 8) & 0xFF]);
    }
  }
  __syncthreads();
  if (warp == 0) warp_suffix_sum_256(s_hist2, s_suffix, lane);
  __syncthreads();
  int tau_hi24 = 0;
  if (tid == 0) {
    if (tau_hi16 != 0) {
      if (rem16 > 0) {
        const int b2 = find_bin(s_suffix, rem16 - 1);
        tau_hi24 = (tau_hi16 << 8) | (b2 >= 0 ? b2 : 0);
      } else {
        // The sampled K-th value lands exactly on a 16-bit bin boundary.
        // Keep the whole crossing 16-bit bin: threshold it at its low byte 0
        // instead of falling back to "all keys are candidates".
        tau_hi24 = tau_hi16 << 8;
      }
    }
    s_tau_hi = tau_hi24;
  }
  __syncthreads();
  tau_hi24 = s_tau_hi;
  if (tid == 0) dbg[13] = tau_hi24;
  TOPK_TRACE_END(suffix);
  TOPK_TRACE_BEGIN(collect);

  const int tau_lo16 = tau_hi16;

  const uint32_t tau_hi_key = (uint32_t)tau_hi24 << 8;
  const uint32_t tau_lo_key = tau_hi_key;

  // ---- streaming pass ----
  const int chunk = ((L + num_cta - 1) / num_cta + 3) & ~3;
  const int st = cta * chunk;
  const int en = min(st + chunk, L);
  const float4* rp4 = reinterpret_cast<const float4*>(rp);
  const int st4 = st >> 2;
  const int en4 = en >> 2;
  int local_lo = 0;
  const int nloop = (en4 > st4) ? ((en4 - st4 + blockDim.x - 1) / blockDim.x) : 0;
  for (int it = 0; it < nloop; ++it) {
    const int i = st4 + it * blockDim.x + tid;
    const bool act = i < en4;
    const float4 v = act ? rp4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    const uint32_t k0 = ordered_float(v.x), k1 = ordered_float(v.y);
    const uint32_t k2 = ordered_float(v.z), k3 = ordered_float(v.w);
    const bool p0 = act && (k0 >= tau_hi_key);
    const bool p1 = act && (k1 >= tau_hi_key);
    const bool p2 = act && (k2 >= tau_hi_key);
    const bool p3 = act && (k3 >= tau_hi_key);
    const unsigned m = (p0 ? 1u : 0u) | (p1 ? 2u : 0u) |
                       (p2 ? 4u : 0u) | (p3 ? 8u : 0u);
    const int cnt = __popc(m);
    local_lo += cnt;
    int inc = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= off) inc += t;
    }
    const int warp_total = __shfl_sync(0xffffffffu, inc, 31);
    int base = 0;
    int* cursor = (mode == 0) ? g_cursor : &s_pos;
    if (lane == 31 && warp_total > 0) base = atomicAdd(cursor, warp_total);
    base = __shfl_sync(0xffffffffu, base, 31);
    int pos = base + inc - cnt;
    unsigned long long* dst = (mode == 0) ? scratch : (g_candidate_buffer + (size_t)cta * cap);
    const int limit = (mode == 0) ? (num_cta * cap) : cap;
    if (m & 1u) { if (pos < limit) dst[pos] = ((unsigned long long)k0 << 32) | (uint32_t)(i * 4); ++pos; }
    if (m & 2u) { if (pos < limit) dst[pos] = ((unsigned long long)k1 << 32) | (uint32_t)(i * 4 + 1); ++pos; }
    if (m & 4u) { if (pos < limit) dst[pos] = ((unsigned long long)k2 << 32) | (uint32_t)(i * 4 + 2); ++pos; }
    if (m & 8u) { if (pos < limit) dst[pos] = ((unsigned long long)k3 << 32) | (uint32_t)(i * 4 + 3); ++pos; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_lo += __shfl_down_sync(0xffffffffu, local_lo, off);
  }
  if (lane == 0) atomicAdd(&s_cnt_lo, local_lo);
  __syncthreads();
  TOPK_TRACE_END(collect);
  TOPK_TRACE_BEGIN(refine);

  if (tid == 0) {
    cnt_lo[cta] = s_cnt_lo;
    cnt_hi[cta] = s_cnt_lo;
    ovf[cta] = (mode == 0) ? 0 : (s_pos > cap);
#if TOPK_CLUSTER_PDL
    if (phase == 1 && cta == 0) {
      *gout_pos = 0;
      *gtie_pos = 0;
    }
#endif
  }
  __syncthreads();
  if (phase == 1) {
#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __threadfence();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }
  if (tid == 0) {
    __threadfence();
    const unsigned long long old = atomicAdd(arrival, arrival_word(s_pos));
    s_is_last = (arrival_rank(old) == num_ctas - 1);
  }
  __syncthreads();

#if ENABLE_HOPPER
  if constexpr (UseNocRefine) {
    __shared__ int s_noc_total, s_noc_any_ovf, s_noc_prefix;
    __shared__ int s_noc_remaining, s_noc_threshold, s_noc_rem3;
    // All CTAs contribute the coarse scan.  Only the head 8-CTA cluster
    // refines the candidate g_candidate_buffer; every other cluster exits after its
    // arrival.  This keeps the NoC refinement in the same launch.
    auto cluster = cg::this_cluster();
    const int cluster_id = cta / 8;
    const int cluster_rank = cluster.block_rank();
    if (cluster_id != 0) {
      return;
    }
    if (cluster_rank == 0 && tid == 0) {
      while (arrival_rank(atomicAdd(arrival, 0ULL)) < num_ctas) {
        __nanosleep(64);
      }
      *gout_pos = 0;
      *gtie_pos = 0;
      __threadfence();
    }
    cluster.sync();
    __threadfence();

    cluster_radix_noc_body<8>(
        g_candidate_buffer, cnt_lo, ovf, gout_pos, gtie_pos, out_row, fallback,
        tau_hi24, K, num_cta, cap, s_hist, s_hist2, s_suffix, s_counts, s_off,
        &s_noc_total, &s_noc_any_ovf, &s_noc_prefix, &s_noc_remaining,
        &s_noc_threshold, &s_noc_rem3);

    if (fallback[0]) {
      if (cluster_rank == 0) {
        fallback_topk_hist_single_cta(
            rp, out_row, L, K, s_hist, s_suffix, &s_prefix, &s_remaining,
            &s_out_pos, &s_tie_pos);
        if (tid == 0) {
          fallback[0] = 0;
          arrival[0] = 0;
          *gout_pos = 0;
          *gtie_pos = 0;
          for (int c = 0; c < num_cta; ++c) {
            cnt_lo[c] = 0;
            cnt_hi[c] = 0;
            ovf[c] = 0;
          }
        }
      }
      cluster.sync();
      return;
    }

    if (cluster_rank == 0) {
      TOPK_TRACE_END(refine);
      TOPK_TRACE_END(total);
      TOPK_TRACE_REPORT("hist_radix", K, L);
    }
    if (cluster_rank == 0 && tid == 0) {
      arrival[0] = 0;
      *gout_pos = 0;
      *gtie_pos = 0;
      for (int c = 0; c < num_cta; ++c) {
        cnt_lo[c] = 0;
        cnt_hi[c] = 0;
        ovf[c] = 0;
      }
    }
    cluster.sync();
    return;
  }
#endif  // ENABLE_HOPPER

  if (!s_is_last) return;
  __threadfence();

  // ---- last-arrival merge ----
  __shared__ int s_total_lo, s_total_hi, s_any_ovf;
  if (tid < num_cta && tid < 512) {
    s_counts[tid] = min(__ldcg(&cnt_lo[tid]), cap);
    s_ovf[tid] = __ldcg(&ovf[tid]);
  }
  __syncthreads();
  if (tid == 0) { s_total_lo = 0; s_total_hi = 0; s_any_ovf = 0; }
  __syncthreads();
  {
    const bool in = tid < num_cta && tid < 512;
    int lo = in ? s_counts[tid] : 0;
    int ao = (in && s_ovf[tid]) ? 1 : 0;
    for (int off = 16; off > 0; off >>= 1) {
      lo += __shfl_down_sync(0xffffffffu, lo, off);
      ao += __shfl_down_sync(0xffffffffu, ao, off);
    }
    if (lane == 0) {
      atomicAdd(&s_total_lo, lo);
      atomicAdd(&s_any_ovf, ao);
    }
  }
  __syncthreads();
  const int total_lo = s_total_lo;
  const int total_hi = total_lo;
  const int any_ovf = s_any_ovf;
  if (any_ovf || total_lo < K || num_cta > 512 ||
      (mode == 0 && total_lo > num_cta * cap)) {
    fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                  &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
    if (tid == 0) {
      fallback[0] = 0;
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
    }
    return;
  }
  if (tid == 0) s_use_hi = 1;
  __syncthreads();
  const bool use_hi = true;
  const uint32_t base16 = (uint32_t)tau_hi16;
  const uint32_t active_key = base16 << 16;

  int total = total_lo;
  if (mode == 1) {
    if (tid == 0) {
      int acc = 0;
      const int ncs = num_cta < 512 ? num_cta : 512;
      for (int c = 0; c < ncs; ++c) { s_off[c] = acc; acc += s_counts[c]; }
      s_off[ncs] = acc;
      s_total_active = acc;
    }
    __syncthreads();
    total = s_total_active;
    if (total < K) {
      fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                    &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
      if (tid == 0) {
        fallback[0] = 0; arrival[0] = 0;
        for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }

    for (int c = warp; c < num_cta; c += nwarps) {
      const int n = s_counts[c];
      const int pos = s_off[c];
      int i = lane << 1;
      for (; i + 1 < n; i += 64) {
        const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(
            &g_candidate_buffer[(size_t)c * cap + i]);
        scratch[pos + i] = v.x;
        scratch[pos + i + 1] = v.y;
      }
      if ((n & 1) && lane == 0) {
        scratch[pos + n - 1] = __ldcg(&g_candidate_buffer[(size_t)c * cap + n - 1]);
      }
    }
    __syncthreads();
  }

  const bool use24 = false;
  const uint32_t base = use24 ? (uint32_t)tau_hi24 : (uint32_t)tau_hi16;
  const int delta_shift = use24 ? 8 : 16;
  for (int i = tid; i < kRadix; i += blockDim.x) s_hist[i] = 0;
  __syncthreads();
  for (int i = tid; i < total; i += blockDim.x) {
    const unsigned long long e = scratch[i];
    const uint32_t key = (uint32_t)(e >> 32);
    int d = (int)(key >> delta_shift) - (int)base;
    if (d < 0) continue;
    if (d >= kRadix) d = kRadix - 1;
    hist_inc(&s_hist[d]);
  }
  __syncthreads();
  if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();
  int prefix = 0, remaining = 0;
  if (tid == 0) {
    const int d = find_bin(s_suffix, K - 1);
    if (d < 0 || d == kRadix - 1) {
      dbg[0] = 2; dbg[2] = total; dbg[6] = d; fallback[0] = 1;
    } else {
      prefix = (int)base + d;
      remaining = K - s_suffix[d + 1];
      s_prefix = prefix;
      s_remaining = remaining;
    }
  }
  __syncthreads();
  if (fallback[0]) {
    fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                  &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
    if (tid == 0) {
      fallback[0] = 0;
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
    }
    return;
  }
  prefix = s_prefix;
  remaining = s_remaining;

  int rem3 = 0;
  uint32_t threshold = 0;
  if (use24) {
    // Crossing 24-bit prefix: refine the final byte.
    for (int i = tid; i < kRadix; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
      const unsigned long long e = scratch[i];
      const uint32_t key = (uint32_t)(e >> 32);
      if ((int)(key >> 8) == prefix) hist_inc(&s_hist[key & 0xFF]);
    }
    __syncthreads();
    if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
    __syncthreads();
    int byte_lo = 0;
    if (tid == 0) {
      const int b = find_bin(s_suffix, remaining - 1);
      if (b < 0) { dbg[0] = 5; dbg[6] = remaining; fallback[0] = 1; }
      else { byte_lo = b; rem3 = remaining - s_suffix[b + 1]; s_prefix = b; s_remaining = rem3; }
    }
    __syncthreads();
    if (fallback[0]) {
      fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                    &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
      if (tid == 0) {
        fallback[0] = 0;
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }
    byte_lo = s_prefix;
    rem3 = s_remaining;
    threshold = ((uint32_t)prefix << 8) | (uint32_t)byte_lo;
    dbg[9] = 0;
    dbg[10] = byte_lo;
  } else {
    const int prefix16 = prefix;
    // Low16 high byte inside the crossing 16-bit prefix.
    for (int i = tid; i < kRadix; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
      const unsigned long long e = scratch[i];
      const uint32_t key = (uint32_t)(e >> 32);
      if ((int)(key >> 16) == prefix16) hist_inc(&s_hist[(key >> 8) & 0xFF]);
    }
    __syncthreads();
    if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
    __syncthreads();
    int byte_hi = 0, rem2 = 0;
    if (tid == 0) {
      const int b = find_bin(s_suffix, remaining - 1);
      if (b < 0) { dbg[0] = 4; dbg[6] = remaining; fallback[0] = 1; }
      else { byte_hi = b; rem2 = remaining - s_suffix[b + 1]; s_prefix = b; s_remaining = rem2; }
    }
    __syncthreads();
    if (fallback[0]) {
      fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                    &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
      if (tid == 0) {
        fallback[0] = 0;
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }
    byte_hi = s_prefix;
    rem2 = s_remaining;

    for (int i = tid; i < kRadix; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
      const unsigned long long e = scratch[i];
      const uint32_t key = (uint32_t)(e >> 32);
      if ((int)(key >> 16) == prefix16 && (int)((key >> 8) & 0xFF) == byte_hi) {
        hist_inc(&s_hist[key & 0xFF]);
      }
    }
    __syncthreads();
    if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
    __syncthreads();
    int byte_lo = 0;
    if (tid == 0) {
      const int b = find_bin(s_suffix, rem2 - 1);
      if (b < 0) { dbg[0] = 5; dbg[6] = rem2; fallback[0] = 1; }
      else { byte_lo = b; rem3 = rem2 - s_suffix[b + 1]; s_prefix = b; s_remaining = rem3; }
    }
    __syncthreads();
    if (fallback[0]) {
      fallback_topk_hist_single_cta(rp, out_row, L, K, s_hist, s_suffix,
                                    &s_prefix, &s_remaining, &s_out_pos, &s_tie_pos);
      if (tid == 0) {
        fallback[0] = 0;
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }
    byte_lo = s_prefix;
    rem3 = s_remaining;
    threshold = ((uint32_t)prefix16 << 16) |
                ((uint32_t)byte_hi << 8) | (uint32_t)byte_lo;
    dbg[9] = byte_hi;
    dbg[10] = byte_lo;
  }

  // Output.
  s_out_pos = 0;
  s_tie_pos = 0;
  __syncthreads();
  for (int i = tid; i < total; i += blockDim.x) {
    const unsigned long long e = scratch[i];
    const uint32_t key = (uint32_t)(e >> 32);
    const uint32_t idx = (uint32_t)e;
    if (key > threshold) {
      const int pos = atomicAdd(&s_out_pos, 1);
      if (pos < K) out_row[pos] = (int)idx;
    } else if (key == threshold) {
      const int tie = atomicAdd(&s_tie_pos, 1);
      if (tie < rem3) {
        const int pos = atomicAdd(&s_out_pos, 1);
        if (pos < K) out_row[pos] = (int)idx;
      }
    }
  }
  __syncthreads();
  TOPK_TRACE_END(refine);
  TOPK_TRACE_END(total);
  TOPK_TRACE_REPORT("hist_radix", K, L);
  if (tid == 0) {
    dbg[0] = tau_hi16; dbg[1] = tau_lo16;
    dbg[2] = total_lo; dbg[3] = total_hi;
    dbg[4] = 1; dbg[5] = prefix;
    dbg[6] = rem3; dbg[7] = s_out_pos; dbg[8] = s_tie_pos;
    dbg[11] = (int)threshold; dbg[12] = total;
    if (!diagnostics) {
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < num_cta; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
    }
  }
}

void run_hist_radix(const at::Tensor& scores, at::Tensor& out,
         const std::vector<at::Tensor>& workspace,
         int64_t diagnostics, int64_t phase, int64_t split_kv, int64_t K,
         int64_t num_cta, int64_t cap, int64_t sample_step, int64_t block) {
  TORCH_CHECK(workspace.size() >= 16,
              "hist/radix workspace needs at least 16 tensors");
  const int L = static_cast<int>(scores.size(1));
  const int B = static_cast<int>(scores.size(0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  HistRadixWorkspace ws{
      reinterpret_cast<unsigned long long*>(workspace[0].data_ptr<int64_t>()),
      workspace[1].data_ptr<int>(),
      workspace[2].data_ptr<int>(),
      workspace[3].data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(workspace[4].data_ptr<int64_t>()),
      workspace[5].data_ptr<int>(),
      workspace[6].data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(workspace[7].data_ptr<int64_t>()),
      reinterpret_cast<unsigned long long*>(workspace[8].data_ptr<int64_t>()),
      workspace[9].data_ptr<int>(),
      workspace[14].data_ptr<int>(),
      workspace[15].data_ptr<int>(),
  };

  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(topk_kernel_hist_radix<false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kSampleFloats * 4);
#if ENABLE_HOPPER && TOPK_HIST_NOC
    cudaFuncSetAttribute(topk_kernel_hist_radix<true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kSampleFloats * 4);
#endif
    attr_set = true;
  }

  // The fallback word is sticky across launches when the caller disables host
  // validation; clear it before every launch so a previous failure cannot
  // short-circuit this one.
  cudaMemsetAsync(ws.fallback, 0, B * sizeof(int), stream);

  // TOPK_HIST_NOC is resolved by the Python JIT layer (auto/0/1) so only a
  // selected path is compiled.  phase/geometry remain runtime guards because
  // the same launcher serves the phase-1 benchmark path.
  bool use_noc_refine = false;
#if ENABLE_HOPPER && TOPK_HIST_NOC
  // The fused helper is instantiated for an 8-CTA head cluster.  Other
  // split_kv values use the exact per-row last-CTA refine.
  use_noc_refine = phase == 0 && split_kv == 8 &&
                   num_cta >= split_kv && (num_cta % split_kv) == 0;
#endif
  const int nc_launch = use_noc_refine
      ? (static_cast<int>(num_cta) / static_cast<int>(split_kv)) * static_cast<int>(split_kv)
      : static_cast<int>(num_cta);
  if (use_noc_refine) {
    cudaMemsetAsync(ws.arrival, 0, B * sizeof(unsigned long long), stream);
#if ENABLE_HOPPER && TOPK_HIST_NOC
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nc_launch, B, 1);
    cfg.blockDim = dim3(static_cast<int>(block), 1, 1);
    cfg.dynamicSmemBytes = kSampleFloats * 4;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim = {8, 1, 1};
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(
        &cfg, topk_kernel_hist_radix<true>,
        scores.data_ptr<float>(), out.data_ptr<int>(), ws,
        static_cast<int>(diagnostics), static_cast<int>(phase), 1,
        static_cast<int>(split_kv), L,
        static_cast<int>(K), nc_launch, static_cast<int>(cap),
        static_cast<int>(sample_step));
#endif
  } else {
    const int mode = (B > 1 || phase != 0) ? 1 : 0;
    topk_kernel_hist_radix<false>
        <<<dim3(nc_launch, B, 1), static_cast<int>(block),
           kSampleFloats * 4, stream>>>(
        scores.data_ptr<float>(), out.data_ptr<int>(), ws,
        static_cast<int>(diagnostics), static_cast<int>(phase), mode,
        static_cast<int>(split_kv), L, static_cast<int>(K), nc_launch,
        static_cast<int>(cap), static_cast<int>(sample_step));
  }
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "hist16 launch: ", cudaGetErrorString(err));
}

template <int CTAS>
__device__ __forceinline__ void sync_ctas() {
  if constexpr (CTAS == 1) {
    __syncthreads();
  } else {
    cg::this_cluster().sync();
  }
}

template <int CTAS>
__global__ void topk_kernel_cluster_radix_refine(
    const unsigned long long* __restrict__ g_candidate_buffer,
    const int* __restrict__ cnt_lo,
    const int* __restrict__ ovf,
    unsigned long long* __restrict__ scratch,
    int* __restrict__ goff,
    int* __restrict__ gtotal,
    int* __restrict__ mhist,
    int* __restrict__ mctl,
    int* __restrict__ gout_pos,
    int* __restrict__ gtie_pos,
    int* __restrict__ out,
    int* __restrict__ fallback,
    int K, int num_cta, int cap) {
  __shared__ int s_hist[kRadix], s_suffix[kRadix + 1];
  __shared__ int s_counts[512], s_ovf[512], s_off[513];
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;

#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif

  if (cta == 0) {
    if (tid == 0) {
      mctl[0] = 0; mctl[1] = 0; mctl[2] = 1; mctl[3] = 1;
      gtotal[0] = 0; gtotal[1] = 0; gtotal[2] = 0;
      *gout_pos = 0; *gtie_pos = 0;
    }
    if (tid < num_cta && tid < 512) {
      s_counts[tid] = min(__ldcg(&cnt_lo[tid]), cap);
      s_ovf[tid] = __ldcg(&ovf[tid]);
    }
    __syncthreads();
    if (tid == 0) {
      int total = 0, ao = 0;
      const int ncs = num_cta < 512 ? num_cta : 512;
      for (int c = 0; c < ncs; ++c) { total += s_counts[c]; ao |= s_ovf[c]; }
      int acc = 0;
      for (int c = 0; c < ncs; ++c) { s_off[c] = acc; acc += s_counts[c]; }
      s_off[ncs] = acc;
      for (int c = 0; c < ncs; ++c) goff[c] = s_off[c];
      goff[ncs] = acc;
      gtotal[0] = acc;
      gtotal[1] = total;
      gtotal[2] = ao;
      __threadfence();
    }
  }
  sync_ctas<CTAS>();
  __threadfence();
  const int total = gtotal[0];
  const int total_lo = gtotal[1];
  const int any_ovf = gtotal[2];
  if (any_ovf || total < K || total_lo < K || num_cta > 512) {
    if (cta == 0 && tid == 0) fallback[0] = 1;
    sync_ctas<CTAS>();
    return;
  }

  for (int c = cta + CTAS * warp; c < num_cta; c += CTAS * nwarps) {
    const int n = min(__ldcg(&cnt_lo[c]), cap);
    const int pos = __ldcg(&goff[c]);
    int i = lane << 1;
    for (; i + 1 < n; i += 64) {
      const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(
          &g_candidate_buffer[(size_t)c * cap + i]);
      scratch[pos + i] = v.x;
      scratch[pos + i + 1] = v.y;
    }
    if ((n & 1) && lane == 0) {
      scratch[pos + n - 1] = __ldcg(&g_candidate_buffer[(size_t)c * cap + n - 1]);
    }
  }
  sync_ctas<CTAS>();
  __threadfence();

  int prefix = 0, prefix16 = 0, prefix24 = 0;
  int remaining = 0, rem2 = 0, rem3 = 0;
  for (int pass = 0; pass < 4; ++pass) {
    for (int b = tid; b < kRadix; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();
    const int shift = 24 - 8 * pass;
    for (int i = cta * blockDim.x + tid; i < total; i += CTAS * blockDim.x) {
      const unsigned long long e = scratch[i];
      const uint32_t key = (uint32_t)(e >> 32);
      bool match = true;
      if (pass == 1) match = ((key >> 24) == (uint32_t)prefix);
      else if (pass == 2) match = ((key >> 16) == (uint32_t)prefix16);
      else if (pass == 3) match = ((key >> 8) == (uint32_t)prefix24);
      if (match) hist_inc(&s_hist[(key >> shift) & 0xFF]);
    }
    __syncthreads();
    for (int b = tid; b < kRadix; b += blockDim.x) mhist[cta * kRadix + b] = s_hist[b];
    __threadfence();
    sync_ctas<CTAS>();
    if (cta == 0) {
      for (int b = tid; b < kRadix; b += blockDim.x) {
        int s = 0;
#pragma unroll
        for (int r = 0; r < CTAS; ++r) s += mhist[r * kRadix + b];
        s_hist[b] = s;
      }
      __syncthreads();
      if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
      __syncthreads();
      if (tid == 0) {
        if (mctl[3]) {
          const int target = (pass == 0 ? K : (pass == 1 ? remaining : (pass == 2 ? rem2 : rem3))) - 1;
          const int b = find_bin(s_suffix, target);
          if (b < 0) {
            mctl[3] = 0;
          } else {
            mctl[0] = b;
            mctl[1] = (pass == 0 ? K : (pass == 1 ? remaining : (pass == 2 ? rem2 : rem3))) - s_suffix[b + 1];
            mctl[2] = 1;
          }
        }
        __threadfence();
      }
    }
    sync_ctas<CTAS>();
    __threadfence();
    if (!mctl[3]) continue;
    const int b = mctl[0];
    if (pass == 0) { prefix = b; remaining = mctl[1]; }
    else if (pass == 1) { prefix16 = (prefix << 8) | b; rem2 = mctl[1]; }
    else if (pass == 2) { prefix24 = (prefix16 << 8) | b; rem3 = mctl[1]; }
    else if (pass == 3) { rem3 = mctl[1]; }
  }
  if (!mctl[3]) {
    if (cta == 0 && tid == 0) fallback[0] = 1;
    sync_ctas<CTAS>();
    return;
  }
  const uint32_t threshold = ((uint32_t)prefix24 << 8) | (uint32_t)mctl[0];
  const int tie_need = rem3;

  for (int base_i = cta * blockDim.x; base_i < total; base_i += CTAS * blockDim.x) {
    const int i = base_i + tid;
    const bool act = i < total;
    const unsigned long long e = act ? scratch[i] : 0ULL;
    const uint32_t key = (uint32_t)(e >> 32);
    const uint32_t idx = (uint32_t)e;
    const bool gt = act && key > threshold;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (mask != 0) {
      const int leader = __ffs(mask) - 1;
      int base = 0;
      if (lane == leader) base = atomicAdd(gout_pos, __popc(mask));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (gt) {
        const int pos = base + __popc(mask & ((1u << lane) - 1u));
        if (pos < K) out[pos] = (int)idx;
      }
    }
    const bool eq = act && key == threshold;
    const unsigned mask_eq = __ballot_sync(0xffffffffu, eq);
    if (mask_eq != 0) {
      const int leader = __ffs(mask_eq) - 1;
      int base = 0;
      if (lane == leader) base = atomicAdd(gtie_pos, __popc(mask_eq));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (eq) {
        const int tie = base + __popc(mask_eq & ((1u << lane) - 1u));
        if (tie < tie_need) {
          const int pos = atomicAdd(gout_pos, 1);
          if (pos < K) out[pos] = (int)idx;
        }
      }
    }
  }
  sync_ctas<CTAS>();
  if (cta == 0 && tid == 0 && *gout_pos != K) fallback[0] = 1;
  sync_ctas<CTAS>();
}

// Single-cluster exact refine for the 24-bit histogram g_candidate_buffer: one NoC all-gather
// per radix round, no CTA0 serial sum, no scratch compaction.
template <int CTAS>
__global__ void topk_kernel_cluster_radix_noc(
    const unsigned long long* __restrict__ g_candidate_buffer,
    const int* __restrict__ cnt_lo,
    const int* __restrict__ ovf,
    int* __restrict__ gout_pos,
    int* __restrict__ gtie_pos,
    int* __restrict__ out,
    int* __restrict__ fallback,
    const int* __restrict__ tau_ptr, int K, int num_cta, int cap) {
  __shared__ int s_hist[kRadix], s_hist2[kRadix], s_suffix[kRadix + 1];
  __shared__ int s_counts[512], s_off[513];
  __shared__ int s_total, s_any_ovf, s_prefix, s_remaining, s_threshold, s_rem3;
#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int tau_hi24 = tau_ptr ? __ldcg(tau_ptr) : 0;
  cluster_radix_noc_body<CTAS>(
      g_candidate_buffer, cnt_lo, ovf, gout_pos, gtie_pos, out, fallback,
      tau_hi24, K, num_cta, cap, s_hist, s_hist2, s_suffix, s_counts, s_off,
      &s_total, &s_any_ovf, &s_prefix, &s_remaining,
      &s_threshold, &s_rem3);
}

void run_cluster_radix(
    torch::Tensor scores, torch::Tensor out,
    const std::vector<at::Tensor>& workspace,
    int64_t K, int64_t num_cta, int64_t cap, int64_t sample_step, int64_t block,
    int64_t refine_ctas) {
  const at::Tensor& g_candidate_buffer = workspace[0];
  const at::Tensor& cnt_lo = workspace[1];
  const at::Tensor& cnt_hi = workspace[2];
  const at::Tensor& ovf = workspace[3];
  const at::Tensor& arrival = workspace[4];
  const at::Tensor& fallback = workspace[5];
  const at::Tensor& dbg = workspace[6];
  const at::Tensor& scratch = workspace[7];
  const at::Tensor& trace = workspace[8];
  const at::Tensor& g_cursor = workspace[9];
  const at::Tensor& goff = workspace[10];
  const at::Tensor& gtotal = workspace[11];
  const at::Tensor& mhist = workspace[12];
  const at::Tensor& mctl = workspace[13];
  const at::Tensor& gout_pos = workspace[14];
  const at::Tensor& gtie_pos = workspace[15];

  (void)cnt_hi; (void)arrival; (void)trace; (void)g_cursor;
  const int L = static_cast<int>(scores.size(1));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  run_hist_radix(scores, out, workspace, 0, 1, 1, K, num_cta, cap, sample_step, block);

  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "hist phase1 launch: ", cudaGetErrorString(err));

  const auto sptr = reinterpret_cast<const unsigned long long*>(g_candidate_buffer.data_ptr<int64_t>());
  const auto cptr = cnt_lo.data_ptr<int>();
  const auto optr = ovf.data_ptr<int>();
  const auto scr = reinterpret_cast<unsigned long long*>(scratch.data_ptr<int64_t>());
  const auto goptr = goff.data_ptr<int>();
  const auto gtptr = gtotal.data_ptr<int>();
  const auto mhptr = mhist.data_ptr<int>();
  const auto mcptr = mctl.data_ptr<int>();
  const auto gpptr = gout_pos.data_ptr<int>();
  const auto tgptr = gtie_pos.data_ptr<int>();
  const auto outptr = out.data_ptr<int>();
  const auto fbptr = fallback.data_ptr<int>();

  if (refine_ctas == 1) {
#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(1024, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    err = cudaLaunchKernelEx(
        &cfg, topk_kernel_cluster_radix_refine<1>,
        sptr, cptr, optr, scr, goptr, gtptr, mhptr, mcptr, gpptr, tgptr,
        outptr, fbptr, (int)K, (int)num_cta, (int)cap);
#else
    topk_kernel_cluster_radix_refine<1><<<1, 1024, 0, stream>>>(
        sptr, cptr, optr, scr, goptr, gtptr, mhptr, mcptr, gpptr, tgptr,
        outptr, fbptr, (int)K, (int)num_cta, (int)cap);
    err = cudaGetLastError();
#endif
  } else if (refine_ctas == 4) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(4, 1, 1);
    cfg.blockDim = dim3(1024, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute at[2] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {4, 1, 1};
    int num_attrs = 1;
#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    num_attrs = 2;
#endif
    cfg.attrs = at;
    cfg.numAttrs = num_attrs;
    err = cudaLaunchKernelEx(
        &cfg, topk_kernel_cluster_radix_refine<4>,
        sptr, cptr, optr, scr, goptr, gtptr, mhptr, mcptr, gpptr, tgptr,
        outptr, fbptr, (int)K, (int)num_cta, (int)cap);
  } else if (refine_ctas == 8) {
#if !TOPK_CLUSTER_PDL
    cudaMemsetAsync(gpptr, 0, sizeof(int), stream);
    cudaMemsetAsync(tgptr, 0, sizeof(int), stream);
#endif
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(8, 1, 1);
    cfg.blockDim = dim3(1024, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute at[2] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {8, 1, 1};
    int num_attrs = 1;
#if TOPK_CLUSTER_PDL && CUDART_VERSION >= 12000
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    num_attrs = 2;
#endif
    cfg.attrs = at;
    cfg.numAttrs = num_attrs;
    err = cudaLaunchKernelEx(
        &cfg, topk_kernel_cluster_radix_noc<8>,
        sptr, cptr, optr, gpptr, tgptr, outptr, fbptr,
        dbg.data_ptr<int>() + 13, (int)K, (int)num_cta, (int)cap);
  } else {
    TORCH_CHECK(false, "refine_ctas must be 1, 4 or 8");
  }
  TORCH_CHECK(err == cudaSuccess, "hist refine launch: ", cudaGetErrorString(err));
  err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "hist refine kernel: ", cudaGetErrorString(err));
}

}  // namespace topk_hist_radix
#endif  // !defined(__HIP_PLATFORM_AMD__)

enum class TopKBackend : int {
  Default = 0,
  SampledHeadDistRadix = 1,
  SampledHeadDepLaunchDistRadix = 2,  // PDL pending; currently two sequential launches
  ClusterDistRadix = 3,
};

// Single public entry point.  `workspace` is the caller-owned global-HBM
// scratch list; its layout depends on the backend:
//   TopKBackend::Default                       
//   TopKBackend::SampledHeadDistRadix          (16 tensors)
//   TopKBackend::SampledHeadDepLaunchDistRadix (16 tensors)
//   TopKBackend::ClusterDistRadix              ( 9 tensors)
bool fast_topk_interface(
    const at::Tensor& score,
    at::Tensor& indices,
    std::optional<at::Tensor> values_opt,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt,
    bool sort_output,
    bool small_k_fb,
    int64_t backend,
    int64_t diagnostics,
    int64_t phase,
    int64_t split_kv,
    int64_t refine_cta_count,
    int64_t num_cta,
    int64_t candidate_cap,
    int64_t sample_step,
    int64_t block,
    int64_t stride,
    int64_t margin,
    const std::vector<at::Tensor>& workspace) {
  CHECK_CUDA(score);
  CHECK_CUDA(indices);

  const TopKBackend backend_kind = static_cast<TopKBackend>(backend);
  if (backend_kind == TopKBackend::Default) {
    return fast_topk_default_impl(score, indices, values_opt, lengths,
                                 row_starts_opt, sort_output, small_k_fb);
  }

#if !defined(__HIP_PLATFORM_AMD__)
  const int K = static_cast<int>(indices.size(1));
  switch (backend_kind) {
    case TopKBackend::SampledHeadDistRadix:
      TORCH_CHECK(workspace.size() >= 16,
                  "fast_topk hist/radix workspace needs at least 16 tensors");
      topk_hist_radix::run_hist_radix(
          score, indices, workspace,
          diagnostics, phase, split_kv, K, num_cta, candidate_cap, sample_step, block);
      return false;
    case TopKBackend::SampledHeadDepLaunchDistRadix:
      TORCH_CHECK(workspace.size() >= 16,
                  "fast_topk cluster/radix workspace needs at least 16 tensors");
      topk_hist_radix::run_cluster_radix(
          score, indices, workspace,
          K, num_cta, candidate_cap, sample_step, block, refine_cta_count);
      return false;
    case TopKBackend::ClusterDistRadix:
      TORCH_CHECK(workspace.size() >= 9,
                  "fast_topk sampled workspace needs at least 9 tensors");
      fast_topk_v3_multi_cluster_interface(
          score, indices, workspace,
          K, split_kv, num_cta, candidate_cap, stride, margin);
      return false;
    case TopKBackend::Default:
      break;
    default:
      TORCH_CHECK(false, "fast_topk backend must be 0..3");
  }
#else
  TORCH_CHECK(false, "fast_topk backend 1..3 is CUDA-only");
#endif
  return false;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fast_topk", &fast_topk_interface, "fast_topk");
  m.def("fast_topk_transform_fused", &fast_topk_transform_interface, "fast_topk_transform");
  m.def("fast_topk_transform_ragged_fused", &fast_topk_transform_ragged_interface, "fast_topk_transform_ragged");
}
#endif  // !USE_TVM_FFI
