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
 * 2. Optimize the radix performance with Monotonic functions such as convert_to_monotonic_8bit, i.e. bin(x) >= bin(y)
 => x >= y,
 *    whereas previous top 8/11/13 bits from float's exponent and mantissa from float are not monotonic.
 * 3. This is probalistic good enough for topK selection for values ranging from (-1, 1) (e.g. DeepSeek V3.2 normalized
 attention scores), #    after first round of randix Topk
 */

// TODO (yiakwy) : using sglang headers to support ROCm data types
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__)
#include "strix_halo/hip_compat.cuh"
#else

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#endif // defined(__HIP_PLATFORM_AMD__)

#include <optional>
#include <stdexcept>

// Portable CUDA+HIP helpers shared by the short-row and long-row single-CTA
// small-k paths (monotonic keys, suffix scan, bitonic sort).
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

// Cluster DSMEM / cooperative launch do not exist on gfx1151
#if defined(__HIP_PLATFORM_AMD__)

#ifdef ENABLE_HOPPER
#undef ENABLE_HOPPER
#endif

#define ENABLE_HOPPER 0

#elif !defined(ENABLE_HOPPER)

#define ENABLE_HOPPER 1

#endif // defined(__HIP_PLATFORM_AMD__)

#define USE_MONOLIC_RADIX 1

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

// BASE step radix prefix sum
template <int BASE>
__device__ __forceinline__ void radix_prefix_sum(int s_hist_buf[2][RADIX + 128], const int tx) {
  static_assert((BASE & (BASE - 1)) == 0, "BASE must be a power of 2");

  constexpr int ITERATIONS = (BASE == 2) ? 8 : (BASE == 4) ? 4 : (BASE == 16) ? 2 : 1;

  int base_pow = 1;

#pragma unroll
  for (int i = 0; i < ITERATIONS; ++i) {
    const int k = i & 1;
    if (C10_LIKELY(tx < RADIX)) {
      int value = s_hist_buf[k][tx];

#pragma unroll(BASE - 1)
      for (int j = 1; j < BASE; ++j) {
        int offset = j * base_pow;
        if (tx + offset < RADIX) {
          value += s_hist_buf[k][tx + offset];
        }
      }

      s_hist_buf[k ^ 1][tx] = value;
    }
    base_pow *= BASE;
    __syncthreads();
  }
}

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

__device__ __forceinline__ auto convert_to_monotonic_8bit(float x) -> uint8_t;

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
#if USE_MONOLIC_RADIX
  return convert_to_monotonic_8bit(x);
#else
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
#endif
}

// NOTE (yiakwy) : residual-domain key. 
__device__ __forceinline__ auto convert_to_monotonic_8bit(float x) -> uint8_t {
  int bin = __float2int_rd(x);
  return bin;
}

// Single-CTA short-sequence small-K specialization (top512/1024, L <= 16384).
#include "top_small_k.cuh"

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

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

__device__ __forceinline__ void parallel_reduce_histogram(int* s_histogram /*src and dest*/, int* g_scratch/*dest*/, const int& tx, const bool& is_split_mode, const int& num_splits, const int& split_idx, const int& BLOCK_SIZE) {
#if __CUDA_ARCH__ >= 900 && ENABLE_HOPPER
  auto cluster = cooperative_groups::this_cluster();
  // NOTE (yiakwy) : enable dshmem for faster decoding
  if (is_split_mode && num_splits > 1) {
    cluster.sync();

    if (split_idx == 0) {
      for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
        int total = s_histogram[bin];

#pragma unroll
        for (int r = 1; r < num_splits; ++r) {  // accumulate histogram from other blocks
          int* other_hist = cluster.map_shared_rank<int>(&s_histogram[0], r);
          total += other_hist[bin];
        }

        s_histogram[bin] = total;
      }
    }
    cluster.sync();

    if (split_idx != 0) {
      // broadcast
      for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
        int* dist_hist = cluster.map_shared_rank<int>(&s_histogram[0], 0);
        s_histogram[bin] = dist_hist[bin];
      }
    }
    cluster.sync();
  }
#else
  // NOTE(yiakwy) : rollback to the old way via L2 cache
  if (is_split_mode && num_splits > 1) {
    for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
      ::atomicAdd(&g_scratch[bin], s_histogram[bin]);
    }

    cooperative_groups::this_grid().sync();

    if (tx < RADIX) {
      // broadcast
      s_histogram[tx] = g_scratch[tx];
    }
    __syncthreads();
  }
#endif  // end of stage 2  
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
    // int bin = convert_to_uint8(input[idx + row_start]);
    const auto& _idx = idx - start_offset;
    int bin;

    if (_idx < MAX_BIN_CACHE) {
      bin = bin_cache[_idx];
    } else {
      bin = convert_to_uint8(input[idx + row_start]);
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
      bin = convert_to_uint8(s_input[idx]);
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
    const auto bin = convert_to_uint8(input[idx + row_start]);
    const auto& _idx = idx - start_offset;
    if (_idx < MAX_BIN_CACHE) {
      bin_cache[_idx] = bin;
    }
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  // stage 2 : aggregate radix histogram across blocks with NoC (requires compute arch >= 90) or L2 cache
  parallel_reduce_histogram(s_histogram/*src and dest*/, g_scratch/*dest*/, tx, is_split_mode, num_splits, split_idx, BLOCK_SIZE);

  // stage 3 : global prefix sum to cover the most likely topK (upper bound) in each block
  const auto run_cumsum = [&] { radix_prefix_sum<2>(s_histogram_buf, tx); };
  run_cumsum();

  if (tx < RADIX) {
    if (s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      ::atomicExch(&s_threshold_bin_id, tx);
    }
  }
  __syncthreads();

  const int threshold_bin = s_threshold_bin_id;
  int global_remainder = topk - s_histogram[threshold_bin + 1];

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
      // int bin = convert_to_uint8(input[idx + row_start]);
  
      const auto& _idx = idx - start_offset;
      int bin;
  
      if (_idx < MAX_BIN_CACHE) {
        bin = bin_cache[_idx];
      } else {
        bin = convert_to_uint8(input[idx + row_start]);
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
      // int bin = convert_to_uint8(input[idx + row_start]);
  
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
          const auto sub_bin = convert_to_uint8(val_scale);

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
        bin = convert_to_uint8(val);

        if (bin > threshold_bin) {
          int local_pos = atomicAdd(&s_write_ptr, 1);
          int global_pos = s_block_offset + local_pos;
    
          if (global_pos < topk) {
            index[global_pos] = idx;
          }
        } else if (bin == threshold_bin){
          Tval val_scale = (val - threshold_bin) * RADIX;
          const auto sub_bin = convert_to_uint8(val_scale);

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
        if (s_histogram[tx] > global_remainder && s_histogram[tx + 1] <= global_remainder) {
          ::atomicExch(&s_threshold_bin_id, tx);
        }
      }
      __syncthreads();

      auto next_threshold_bin = s_threshold_bin_id;
      auto next_global_remainder = global_remainder - s_histogram[next_threshold_bin + 1];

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
            const auto sub_bin = convert_to_uint8(val_scale);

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

// 16-CTA has better perforamnce in Small-K long-L workload.
static inline unsigned int smallk_widen_split_kv(int topk, int B, unsigned int split_kv) {
#if ENABLE_HOPPER
  if ((topk == 512 || topk == 1024 || topk == 2048) && B <= 4) {
    // split_kv = MIN(CEILDIV(SMs, B), 16);
    split_kv = MIN(CEILDIV(device_sm_count(), B), 16);
  }
#endif
  return split_kv;
}

// AMD/ROCm fallback for the CUDA cluster/NoC kernel: "fb" == fallback.
// It splits the cooperative algorithm into 3 explicit launches because gfx1151
// has no thread-block clusters and no cooperative launch.  This is NOT a
// duplicate of `topk_harnessed.cuh`, which is the single-launch CUDA
// cooperative/distributed path used on Hopper.
#include "strix_halo/topk_fb_harnessed.cuh"
// Portable fallback small-k single-CTA path for B=1, 16384 < L <= 200k,
// k in {512, 1024}.  On CUDA the host dispatcher below uses top_small_k for
// L <= 16384 and this kernel for the rest; on gfx1151 the short-row 144 KiB
// LDS footprint does not fit, so this kernel covers all L <= 200k.
#include "strix_halo/topk_fb_small_k.cuh"

// Host-side dispatch shared by the TVM-FFI and torch bindings.
//   * CUDA: top_small_k for L <= 16384 (when compiled in), fb_small_k above it.
//   * gfx1151: the short-row path needs ~144 KiB LDS (64 KiB available), so
//     fb_small_k covers the whole B=1 / L <= 200000 range.
// Returns false when the shape is not eligible; the caller keeps the existing
// distributed/CUDA path or the ROCm 3-stage fallback.
inline bool try_launch_b1_fb_small_k(
    const FastTopKParams& params,
    int64_t* out64,
    float* values,
    int B,
    int topk,
    int L,
    bool sorted,
    cudaStream_t stream) {
  if (B != 1 || L <= 0 || L > fb_small_k::kFbSmallKMaxL) return false;
  if (topk != 512 && topk != 1024) return false;

#if defined(SMALL_K_CTA_CTRL)
  if (L <= SMALL_K_MAX_L) {
    if (topk == 512) {
      if (!sorted) {
        if (launch_topk_kernel_small_k<512, false>(params, B, out64, values, stream)) {
          return true;
        }
      } else if constexpr (kThreadsPerBlock >= 512) {
        if (launch_topk_kernel_small_k<512, true>(params, B, out64, values, stream)) {
          return true;
        }
      }
    } else {  // topk == 1024
      if (!sorted) {
        if (launch_topk_kernel_small_k<1024, false>(params, B, out64, values, stream)) {
          return true;
        }
      } else if constexpr (kThreadsPerBlock >= 1024) {
        if (launch_topk_kernel_small_k<1024, true>(params, B, out64, values, stream)) {
          return true;
        }
      }
    }
    // The short path did not fit this device's LDS budget (gfx1151: 64 KiB vs
    // ~144 KiB) or the sorted TopK exceeds the block.  Use the long kernel,
    // which handles any L <= 200000.
  }
#endif

  return fb_small_k::fast_topk_fb_small_k(
      params, out64, values, B, topk, L, sorted, stream);
}

#ifdef USE_TVM_FFI

void tvm_jit_fast_topk_launch(
    tvm::ffi::TensorView score,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView row_starts,
    int64_t has_row_starts,
    int64_t stream_ptr) {
  const int B = static_cast<int>(score.size(0));
  const int topk = static_cast<int>(indices.size(1));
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

  const auto device = score.device();

  // NOTE(yiakwy) : Hip Graph requires the caller passes torch's current stream 
  cudaStream_t stream = stream_ptr != 0
      ? reinterpret_cast<cudaStream_t>(stream_ptr)
      : static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(device.device_type, device.device_id));

#if defined(__HIP_PLATFORM_AMD__)
  {
    const int L_amdgpu = static_cast<int>(score.size(1));
    if (L_amdgpu > 0) {
      amdgpu::fast_topk_split_kv(params, B, topk, L_amdgpu, stream);
      return;
    }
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

#ifdef SMALL_K_CTA_CTRL

  auto launch_small_k = [&]() -> bool {
    if (topk == 512) {
      return launch_topk_kernel_small_k<512>(params, B, nullptr, nullptr, stream);
    } else if (topk == 1024) {
      return launch_topk_kernel_small_k<1024>(params, B, nullptr, nullptr, stream);
    } else {
      return launch_topk_kernel_small_k<2048>(params, B, nullptr, nullptr, stream);
    }
  };
  auto throw_if_error = []() {
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) {
      throw std::runtime_error(std::string("topk kernel failed: ") + ::cudaGetErrorString(rc));
    }
  };
  const int64_t L = static_cast<int64_t>(score.size(1));
  if ((topk == 512 || topk == 1024 || topk == 2048) && L > 0 && L <= SMALL_K_MAX_L) {
    if (launch_small_k()) {
      throw_if_error();
      return;
    }
  }
  if ((topk == 512 || topk == 1024 || topk == 2048) && has_row_starts != 0) {
    // Ragged wide tensor: single-CTA for short rows, distributed (skip_short) for the rest.
    const bool short_ok = launch_small_k();
    switch (topk) {
      case 512:
        launch_topk_kernel<512>(params, grid, block, split_kv, nullptr, stream, /*skip_short_len=*/short_ok);
        break;
      case 1024:
        launch_topk_kernel<1024>(params, grid, block, split_kv, nullptr, stream, /*skip_short_len=*/short_ok);
        break;
      default:
        launch_topk_kernel<2048>(params, grid, block, split_kv, nullptr, stream, /*skip_short_len=*/short_ok);
        break;
    }
    throw_if_error();
    return;
  }
#endif // SMALL_K_CTA_CTRL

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
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk, tvm_jit_fast_topk_launch);

// Canonical fb_small_k entry: one launch selects and (optionally) sorts a
// single row.  Shape eligibility is checked by the Python library; this entry
// throws rather than silently running the 3-stage kernel, because the 3-stage
// path does not return value-sorted indices.
void tvm_jit_fast_topk_fb_small_k_launch(
    tvm::ffi::TensorView score,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView indices64,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView row_starts,
    int64_t has_row_starts,
    int64_t sort_output,
    int64_t stream_ptr) {
  const int B = static_cast<int>(score.size(0));
  const int topk = static_cast<int>(indices.size(1));
  const int L = static_cast<int>(score.size(1));
  if (!(topk == 512 || topk == 1024)) {
    throw std::runtime_error("fast_topk_fb_small_k supports topk in {512, 1024}");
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
  int64_t* out64 =
      indices64.numel() > 0 ? static_cast<int64_t*>(indices64.data_ptr()) : nullptr;

  const auto device = score.device();
  cudaStream_t stream = stream_ptr != 0
      ? reinterpret_cast<cudaStream_t>(stream_ptr)
      : static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(device.device_type, device.device_id));

  if (!try_launch_b1_fb_small_k(
          params, out64, values_ptr, B, topk, L, sort_output != 0, stream)) {
    throw std::runtime_error(
        "fast_topk_fb_small_k: shape outside B=1, L<=200000, topk in {512,1024}");
  }
  const auto rc = cudaGetLastError();
  if (rc != cudaSuccess) {
    throw std::runtime_error(
        std::string("fast_topk_fb_small_k failed: ") + ::cudaGetErrorString(rc));
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_fb_small_k, tvm_jit_fast_topk_fb_small_k_launch);
// Compatibility alias for the pre-refactor binding name.
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_topk_single_cta, tvm_jit_fast_topk_fb_small_k_launch);
#endif  // USE_TVM_FFI


namespace dist_radix {
constexpr int NBINS=4096, KEY_SHIFT=4, THREADS=1024, ITEMS=NBINS/THREADS;
constexpr int RB=8, RS=256;
__device__ __forceinline__ uint32_t ck12(float x){ __half h=__float2half_rn(x); uint16_t b=__half_as_ushort(h); uint16_t o=(b&0x8000u)?(uint16_t)~b:(uint16_t)(b|0x8000u); return (uint32_t)(o>>KEY_SHIFT); }
__device__ __forceinline__ uint32_t ok32(float x){ uint32_t u=__float_as_uint(x); return (u&0x80000000u)?~u:(u|0x80000000u); }
__device__ __forceinline__ int row_of(int B,int total,int cid){ if(B<=1) return 0; int base=total/B,rem=total%B,st=0; for(int r=0;r<B;++r){int cnt=base+(r<rem); if(cid<st+cnt) return r; st+=cnt;} return B-1; }
__device__ __forceinline__ void threshold4096(const int* h,int target,int* sh,int* wt,int* wp,int* out){
  int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  for(int i=tid;i<NBINS;i+=blockDim.x) sh[i]=h[i];
  __syncthreads();
  int ts=0;
#pragma unroll
  for(int j=0;j<ITEMS;++j) ts+=sh[tid*ITEMS+j];
  int inc=ts;
#pragma unroll
  for(int off=1;off<32;off<<=1){int n=__shfl_up_sync(0xffffffffu,inc,off); if(lane>=off) inc+=n;}
  int we=inc-ts;
  if(lane==31) wt[warp]=inc;
  __syncthreads();
  if(warp==0){int w=wt[lane],wi=w;
#pragma unroll
    for(int off=1;off<32;off<<=1){int n=__shfl_up_sync(0xffffffffu,wi,off); if(lane>=off) wi+=n;}
    wp[lane]=wi-w;}
  __syncthreads();
  int total=wp[31]+wt[31];
  int pb=wp[warp]+we;
  if(total<target){ if(tid==0) *out=0; }
  else { int tg=total-target,loc=0;
#pragma unroll
    for(int j=0;j<ITEMS;++j){int b=tid*ITEMS+j; int bf=pb+loc; loc+=sh[b]; int af=pb+loc; if(bf<=tg&&af>tg){*out=b;}}
  }
}
__global__ void topk_kernel_sampled(const float* __restrict__ scores,int L,int B,int nc,int C,int stride,int k_sample,int K,int cap,
  int* __restrict__ lhist,int* __restrict__ lthr,int* __restrict__ lcount,
  float* __restrict__ cval,int* __restrict__ cidx,
  int* __restrict__ done,int* __restrict__ fallback,
  int* __restrict__ mhist,int* __restrict__ mctl,int* __restrict__ out){
  __shared__ int sh[NBINS]; __shared__ int wt[32],wp[32];
  const int cid=blockIdx.y, cta=blockIdx.x, tid=threadIdx.x, lane=tid&31;
  const int row=row_of(B,nc,cid);
  const float* rp=scores+(size_t)row*L;
  const int chunk=(L+nc-1)/nc; const int cs=cid*chunk, ce=min(cs+chunk,L);
  const int sub=(ce-cs+C-1)/C; const int st=cs+cta*sub, en=min(st+sub,ce);
  for(int i=tid;i<NBINS;i+=blockDim.x) sh[i]=0; __syncthreads();
  for(int i=st+tid*stride;i<en;i+=blockDim.x*stride) atomicAdd(&sh[ck12(rp[i])],1);
  __syncthreads();
  cg::cluster_group cl=cg::this_cluster(); cl.sync();
  const int slice=NBINS/C, lo=cta*slice, hi=min(lo+slice,NBINS);
  for(int b=lo+tid;b<hi;b+=blockDim.x){int s=0; for(int r=0;r<C;++r){int* p=cl.map_shared_rank(sh,r); s+=p[b];} lhist[(size_t)cid*NBINS+b]=s;}
  __threadfence(); cl.sync(); __threadfence();
  if(cta==0){ threshold4096(lhist+(size_t)cid*NBINS,k_sample,sh,wt,wp,lthr+cid); }
  cl.sync();
  const int t=lthr[cid];
  const int nloop=(en-st+blockDim.x-1)/blockDim.x;
  for(int it=0;it<nloop;++it){ int i=st+it*blockDim.x+tid; bool act=i<en; float x=act?rp[i]:__int_as_float(0xff800000);
    bool pred=act&&(ck12(x)>=(uint32_t)t); unsigned mask=__ballot_sync(0xffffffffu,pred); int lead=__ffs(mask)-1; int base=0;
    if(mask&&lane==lead) base=atomicAdd(&lcount[cid],__popc(mask));
    base=__shfl_sync(0xffffffffu,base,mask==0?0:lead);
    if(pred&&mask){int pos=base+__popc(mask&((1u<<lane)-1u)); if(pos<cap){cval[(size_t)cid*cap+pos]=x; cidx[(size_t)cid*cap+pos]=i;}}
  }
  __threadfence(); cl.sync();
  if(cta==0 && tid==0){if(lcount[cid]<K||lcount[cid]>cap) atomicExch(fallback,1); __threadfence(); int old=atomicAdd(done,1); mctl[5+cid]=(old==nc-1);}
  cl.sync();
  if(!mctl[5+cid]) return;
  if(cta==0 && tid==0){mctl[0]=0;mctl[1]=0;mctl[2]=0;mctl[3]=0;mctl[4]=cid;}
  cl.sync();
  unsigned int prefix=0; int remaining=K;
  for(int shift=24;shift>=0;shift-=RB){
    for(int b=tid;b<RS;b+=blockDim.x) sh[b]=0; cl.sync();
    const int g=cta*blockDim.x+tid, gs=C*blockDim.x;
    for(int cc=0;cc<nc;++cc){int n=min(lcount[cc],cap); for(int i=g;i<n;i+=gs){uint32_t key=ok32(cval[(size_t)cc*cap+i]); bool inp=(shift+RB>=32)||((key>>(shift+RB))==(prefix>>(shift+RB))); if(inp) atomicAdd(&sh[(key>>shift)&(RS-1)],1);}}
    __syncthreads();
    for(int b=tid;b<RS;b+=blockDim.x) mhist[cta*RS+b]=sh[b];
    __threadfence(); cl.sync(); __threadfence();
    if(cta==0){for(int b=tid;b<RS;b+=blockDim.x){int s=0; for(int r=0;r<C;++r) s+=mhist[r*RS+b]; sh[b]=s;}
      __syncthreads(); if(tid==0){int cum=0,bs=0; for(int b=RS-1;b>=0;--b){cum+=sh[b]; if(cum>=remaining){bs=b;break;}} mctl[0]=bs; mctl[1]=cum-sh[bs]; __threadfence();}}
    cl.sync(); __threadfence(); prefix|=(unsigned)mctl[0]<<shift; remaining-=mctl[1]; cl.sync();
  }
  if(cta==0 && tid==0){mctl[2]=0;mctl[3]=0;mctl[4]=(int)prefix;} cl.sync();
  const int g=cta*blockDim.x+tid, gs=C*blockDim.x;
  for(int cc=0;cc<nc;++cc){int n=min(lcount[cc],cap); for(int i=g;i<n;i+=gs){uint32_t key=ok32(cval[(size_t)cc*cap+i]);
    if(key>prefix){int pos=atomicAdd(&mctl[3],1); if(pos<K) out[row*K+pos]=cidx[(size_t)cc*cap+i];}
    else if(key==prefix){int tie=atomicAdd(&mctl[2],1); if(tie<remaining){int pos=atomicAdd(&mctl[3],1); if(pos<K) out[row*K+pos]=cidx[(size_t)cc*cap+i];}}}}
  cl.sync();
  if(cta==0 && tid==0) done[0]=0;
  if(cta==0){for(int i=tid;i<nc;i+=blockDim.x) lcount[i]=0;}
}
} // namespace

#if !defined(USE_TVM_FFI)
void fast_topk_interface(
    const at::Tensor& score, at::Tensor& indices, const at::Tensor& lengths, std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  const auto B = score.size(0);
  const auto topk = static_cast<int>(indices.size(1));

  CHECK_CUDA(indices);

  if (row_starts_opt.has_value()) {
    CHECK_CUDA(row_starts_opt.value());
  }
  CHECK_CUDA(lengths);

  const auto params = get_params(score, lengths, row_starts_opt, indices);

  // TODO (yiakwy) : use tvm ffi raw C interface to launch kernel, instead of Aten CUDAStream
  const auto stream = at::cuda::getCurrentCUDAStream().stream();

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
    const int L_amdgpu = static_cast<int>(score.size(1));
    if (L_amdgpu > 0) {
      amdgpu::fast_topk_split_kv(params, static_cast<int>(B), topk, L_amdgpu, stream);
      return;
    }
  }
#endif

#if ENABLE_HOPPER
  // NOTE(yiakwy) : in hopper platform only maximum 8 blocks per cluster are supported to use NoC
  constexpr int max_kv_split = 8;
#else
  // const int max_kv_split = SMs;
  const int max_kv_split = device_sm_count();
#endif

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
#endif
  }
  split_kv = smallk_widen_split_kv(topk, static_cast<int>(B), split_kv);
  if (split_override > 0) {
    // Software is limited to 8 CTAs per cluster; Hopper hard limit is 16 CTAs per cluster.
    split_kv = MIN(split_override, 16);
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
#endif

  const int L = static_cast<int>(score.size(1));

  const bool use_harnessed = (topk == 512 || topk == 1024) && L > 0 && L <= 32768;

  // Single-CTA short-sequence path for small K (top512/1024/2048, L <= 16384):
  //   - no fixed NoC-reduce
  //   - no cluster-barrier cost that dominates at short L
  //
  // See top_small_k.cuh. Long-L top2048 keeps the distributed cluster path.
#ifdef SMALL_K_CTA_CTRL
  auto launch_small_k = [&]() -> bool {
    if (topk == 512) {
      return launch_topk_kernel_small_k<512>(params, static_cast<int>(B), nullptr, nullptr, stream);
    } else if (topk == 1024) {
      return launch_topk_kernel_small_k<1024>(params, static_cast<int>(B), nullptr, nullptr, stream);
    } else {
      return launch_topk_kernel_small_k<2048>(params, static_cast<int>(B), nullptr, nullptr, stream);
    }
  };

  const bool small_k_topk = (topk == 512 || topk == 1024 || topk == 2048);
  bool short_done = false;
  if (small_k_topk && L > 0 && L <= SMALL_K_MAX_L) {
    // Contiguous short row (or ragged whose tensor width already fits): one CTA.
    short_done = launch_small_k();
  } else if (small_k_topk && row_starts_opt.has_value()) {
    // Ragged wide tensor (window shorter than the tensor width): the single-CTA
    // path handles rows with length <= SMALL_K_MAX_L; the distributed kernel is
    // relaunched with skip_short_len so it only handles the long rows.
    const bool short_ok = launch_small_k();
    switch (topk) {
      case 512:
        launch_topk_kernel<512>(params, grid, block, split_kv, scratch_ptr, stream, /*skip_short_len=*/short_ok);
        break;
      case 1024:
        launch_topk_kernel<1024>(params, grid, block, split_kv, scratch_ptr, stream, /*skip_short_len=*/short_ok);
        break;
      default:
        launch_topk_kernel<2048>(params, grid, block, split_kv, scratch_ptr, stream, /*skip_short_len=*/short_ok);
        break;
    }
    short_done = true;
  }
  if (short_done) {
    const auto result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
    return;
  }
#endif  // SMALL_K_CTA_CTRL

  if (use_harnessed) {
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
  } else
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

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_fb_small_k_interface(
    const at::Tensor& score,
    at::Tensor& indices,
    std::optional<at::Tensor> indices64_opt,
    std::optional<at::Tensor> values_opt,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt,
    bool sort_output) {
  CHECK_CUDA(score);
  CHECK_CUDA(indices);
  CHECK_CUDA(lengths);
  if (row_starts_opt.has_value()) {
    CHECK_CUDA(row_starts_opt.value());
  }
  if (indices64_opt.has_value()) {
    CHECK_CUDA(indices64_opt.value());
  }
  if (values_opt.has_value()) {
    CHECK_CUDA(values_opt.value());
  }
  const auto B = static_cast<int>(score.size(0));
  const auto topk = static_cast<int>(indices.size(1));
  const auto L = static_cast<int>(score.size(1));
  const auto params = get_params(score, lengths, row_starts_opt, indices);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  float* values_ptr = nullptr;
  if (values_opt.has_value() && values_opt->numel() > 0) {
    values_ptr = values_opt->data_ptr<float>();
  }
  int64_t* out64 = nullptr;
  if (indices64_opt.has_value() && indices64_opt->numel() > 0) {
    out64 = indices64_opt->data_ptr<int64_t>();
  }
  TORCH_CHECK(
      try_launch_b1_fb_small_k(
          params, out64, values_ptr, B, topk, L, sort_output, stream),
      "fast_topk_fb_small_k: shape outside B=1, L<=200000, topk in {512,1024}");
  const auto rc = cudaGetLastError();
  TORCH_CHECK(rc == cudaSuccess, "fast_topk_fb_small_k failed: ", ::cudaGetErrorString(rc));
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
std::vector<torch::Tensor> fast_topk_sampled_interface(torch::Tensor scores,torch::Tensor out,torch::Tensor lhist,torch::Tensor lthr,torch::Tensor lcount,torch::Tensor cval,torch::Tensor cidx,torch::Tensor done,torch::Tensor fallback,torch::Tensor mhist,torch::Tensor mctl,int64_t K,int64_t C,int64_t nc,int64_t cap,int64_t stride,int64_t margin){
  int L=scores.size(1), B=scores.size(0); int ks=(int)((K*margin+stride-1)/stride);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(dist_radix::topk_kernel_sampled,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(C,nc,1); cfg.blockDim=dim3(dist_radix::THREADS,1,1); cfg.dynamicSmemBytes=0; cfg.stream=stream;
  cudaLaunchAttribute at[1]; at[0].id=cudaLaunchAttributeClusterDimension; at[0].val.clusterDim={(unsigned)C,1,1}; cfg.attrs=at; cfg.numAttrs=1;
  auto err=cudaLaunchKernelEx(&cfg,dist_radix::topk_kernel_sampled,scores.data_ptr<float>(),L,B,(int)nc,(int)C,(int)stride,ks,(int)K,(int)cap,
    lhist.data_ptr<int>(),lthr.data_ptr<int>(),lcount.data_ptr<int>(),cval.data_ptr<float>(),cidx.data_ptr<int>(),
    done.data_ptr<int>(),fallback.data_ptr<int>(),mhist.data_ptr<int>(),mctl.data_ptr<int>(),out.data_ptr<int>());
  TORCH_CHECK(err==cudaSuccess, "fast_topk_sampled launch: ", cudaGetErrorString(err));
  err=cudaGetLastError(); TORCH_CHECK(err==cudaSuccess, "fast_topk_sampled kernel: ", cudaGetErrorString(err));
  return {out,lcount,fallback};
}


namespace topk_ladder {

using topk_common::hist_inc;
using topk_common::warp_suffix_sum_256;
using topk_common::ladder_slab_append;
using topk_common::ladder_arrival_word;
using topk_common::ladder_arrival_rank;
using topk_common::ordered_float;

constexpr int kRadix = 256;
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

__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void topk_kernel_ladder(
    const float* __restrict__ scores,
    int* __restrict__ out,
    unsigned long long* __restrict__ slab,
    int* __restrict__ cnt_lo,
    int* __restrict__ cnt_hi,
    int* __restrict__ ovf,
    unsigned long long* __restrict__ arrival,
    int* __restrict__ fallback,
    int* __restrict__ dbg,
    unsigned long long* __restrict__ scratch,
    unsigned long long* __restrict__ trace,
    int* __restrict__ g_cursor,
    int debug, int phase, int mode,
    int L, int K, int nc, int cap, int sample_step) {
  extern __shared__ uint32_t s_keys[];
  __shared__ int s_hist[kRadix], s_hist2[kRadix], s_suffix[kRadix + 1];
  __shared__ int s_pos, s_cnt_lo, s_cnt_hi;
  __shared__ int s_tau_hi, s_tau_lo, s_is_last;
  __shared__ int s_out_pos, s_tie_pos;
  __shared__ int s_prefix, s_remaining, s_threshold;
  __shared__ int s_counts[512], s_counts_hi[512], s_off[513], s_total_active, s_ovf[512];
  __shared__ int s_sample_total, s_above_hi, s_above_lo, s_rem_hi;
  __shared__ int s_warp[32], s_warp_off[32], s_use_hi;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int cta = blockIdx.x;
  const float* rp = scores;

  if (tid == 0) {
    s_pos = 0; s_cnt_lo = 0; s_cnt_hi = 0;
    s_tau_hi = 0; s_tau_lo = 0; s_is_last = 0;
    s_out_pos = 0; s_tie_pos = 0;
    if (debug) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      trace[(size_t)cta * 16 + 15] = smid;
      trace[(size_t)cta * 16 + 0] = globaltimer_ns();
    }
  }
  for (int i = tid; i < kRadix; i += blockDim.x) { s_hist[i] = 0; s_hist2[i] = 0; }
  __syncthreads();
  if (debug && tid == 0) trace[(size_t)cta * 16 + 10] = globaltimer_ns();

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
  if (debug && tid == 0) trace[(size_t)cta * 16 + 1] = globaltimer_ns();

  if (warp == 0) warp_suffix_sum_256(s_hist, s_suffix, lane);
  __syncthreads();

  const int target_hi = max(1, (int)((long long)kSampleFloats * K * 3 / (2LL * L)));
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

  // Third sample level: refine the high rung to 24 bits for a tight slab.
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
    if (tau_hi16 != 0 && rem16 > 0) {
      const int b2 = find_bin(s_suffix, rem16 - 1);
      tau_hi24 = (tau_hi16 << 8) | (b2 >= 0 ? b2 : 0);
    }
    s_tau_hi = tau_hi24;
  }
  __syncthreads();
  tau_hi24 = s_tau_hi;

  const int tau_lo16 = tau_hi16;
  if (debug && tid == 0) trace[(size_t)cta * 16 + 2] = globaltimer_ns();

  const uint32_t tau_hi_key = (uint32_t)tau_hi24 << 8;
  const uint32_t tau_lo_key = tau_hi_key;

  // ---- streaming pass ----
  const int chunk = ((L + nc - 1) / nc + 3) & ~3;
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
    unsigned long long* dst = (mode == 0) ? scratch : (slab + (size_t)cta * cap);
    const int limit = (mode == 0) ? (nc * cap) : cap;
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
  if (debug && tid == 0) trace[(size_t)cta * 16 + 3] = globaltimer_ns();

  if (tid == 0) {
    cnt_lo[cta] = s_cnt_lo;
    cnt_hi[cta] = s_cnt_lo;
    ovf[cta] = (mode == 0) ? 0 : (s_pos > cap);
  }
  __syncthreads();
  if (phase == 1) return;
  if (tid == 0) {
    __threadfence();
    const unsigned long long old = atomicAdd(arrival, ladder_arrival_word(s_pos));
    s_is_last = (ladder_arrival_rank(old) == nc - 1);
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();
  if (debug && tid == 0) trace[(size_t)cta * 16 + 4] = globaltimer_ns();

  // ---- last-arrival merge ----
  __shared__ int s_total_lo, s_total_hi, s_any_ovf;
  if (tid < nc && tid < 512) {
    s_counts[tid] = min(__ldcg(&cnt_lo[tid]), cap);
    s_ovf[tid] = __ldcg(&ovf[tid]);
  }
  __syncthreads();
  if (tid == 0) { s_total_lo = 0; s_total_hi = 0; s_any_ovf = 0; }
  __syncthreads();
  {
    const bool in = tid < nc && tid < 512;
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
  if (any_ovf || total_lo < K || nc > 512 ||
      (mode == 0 && total_lo > nc * cap)) {
    if (tid == 0) {
      fallback[0] = 1;
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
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
      const int ncs = nc < 512 ? nc : 512;
      for (int c = 0; c < ncs; ++c) { s_off[c] = acc; acc += s_counts[c]; }
      s_off[ncs] = acc;
      s_total_active = acc;
    }
    __syncthreads();
    total = s_total_active;
    if (total < K) {
      if (tid == 0) {
        fallback[0] = 1; arrival[0] = 0;
        for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }

    for (int c = warp; c < nc; c += nwarps) {
      const int n = s_counts[c];
      const int pos = s_off[c];
      int i = lane << 1;
      for (; i + 1 < n; i += 64) {
        const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(
            &slab[(size_t)c * cap + i]);
        scratch[pos + i] = v.x;
        scratch[pos + i + 1] = v.y;
      }
      if ((n & 1) && lane == 0) {
        scratch[pos + n - 1] = __ldcg(&slab[(size_t)c * cap + n - 1]);
      }
    }
    __syncthreads();
  }
  if (debug && tid == 0) trace[(size_t)cta * 16 + 5] = globaltimer_ns();

  const bool use24 = (L >= 512 * 1024);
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
    if (tid == 0) {
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
    }
    return;
  }
  prefix = s_prefix;
  remaining = s_remaining;
  if (debug && tid == 0) trace[(size_t)cta * 16 + 6] = globaltimer_ns();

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
      if (tid == 0) {
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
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
      if (tid == 0) {
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
      }
      return;
    }
    byte_hi = s_prefix;
    rem2 = s_remaining;
    if (debug && tid == 0) trace[(size_t)cta * 16 + 7] = globaltimer_ns();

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
      if (tid == 0) {
        arrival[0] = 0;
        if (mode == 0) *g_cursor = 0;
        for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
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
  if (debug && tid == 0) trace[(size_t)cta * 16 + 8] = globaltimer_ns();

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
      if (pos < K) out[pos] = (int)idx;
    } else if (key == threshold) {
      const int tie = atomicAdd(&s_tie_pos, 1);
      if (tie < rem3) {
        const int pos = atomicAdd(&s_out_pos, 1);
        if (pos < K) out[pos] = (int)idx;
      }
    }
  }
  __syncthreads();
  if (debug && tid == 0) trace[(size_t)cta * 16 + 9] = globaltimer_ns();
  if (tid == 0) {
    dbg[0] = tau_hi16; dbg[1] = tau_lo16;
    dbg[2] = total_lo; dbg[3] = total_hi;
    dbg[4] = 1; dbg[5] = prefix;
    dbg[6] = rem3; dbg[7] = s_out_pos; dbg[8] = s_tie_pos;
    dbg[11] = (int)threshold; dbg[12] = total;
    if (!debug) {
      arrival[0] = 0;
      if (mode == 0) *g_cursor = 0;
      for (int c = 0; c < nc; ++c) { cnt_lo[c] = 0; cnt_hi[c] = 0; ovf[c] = 0; }
    }
  }
}

void run_ladder(torch::Tensor scores, torch::Tensor out, torch::Tensor slab,
         torch::Tensor cnt_lo, torch::Tensor cnt_hi, torch::Tensor ovf,
         torch::Tensor arrival, torch::Tensor fallback, torch::Tensor dbg,
         torch::Tensor scratch, torch::Tensor trace, torch::Tensor g_cursor,
         int64_t debug, int64_t phase, int64_t K, int64_t nc, int64_t cap,
         int64_t sample_step, int64_t block) {
  const int L = (int)scores.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(topk_kernel_ladder, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kSampleFloats * 4);
    attr_set = true;
  }
  topk_kernel_ladder<<<(int)nc, (int)block, kSampleFloats * 4, stream>>>(
      scores.data_ptr<float>(), out.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(slab.data_ptr<int64_t>()),
      cnt_lo.data_ptr<int>(), cnt_hi.data_ptr<int>(), ovf.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(arrival.data_ptr<int64_t>()),
      fallback.data_ptr<int>(), dbg.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(scratch.data_ptr<int64_t>()),
      reinterpret_cast<unsigned long long*>(trace.data_ptr<int64_t>()),
      g_cursor.data_ptr<int>(), (int)debug, (int)phase, 0, L, (int)K,
      (int)nc, (int)cap, (int)sample_step);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "ladder16 launch: ", cudaGetErrorString(err));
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
__global__ void topk_kernel_ladder_refine(
    const unsigned long long* __restrict__ slab,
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
    int K, int nc, int cap) {
  __shared__ int s_hist[kRadix], s_suffix[kRadix + 1];
  __shared__ int s_counts[512], s_ovf[512], s_off[513];
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;

  if (cta == 0) {
    if (tid == 0) {
      mctl[0] = 0; mctl[1] = 0; mctl[2] = 1; mctl[3] = 1;
      gtotal[0] = 0; gtotal[1] = 0; gtotal[2] = 0;
      *gout_pos = 0; *gtie_pos = 0;
    }
    if (tid < nc && tid < 512) {
      s_counts[tid] = min(__ldcg(&cnt_lo[tid]), cap);
      s_ovf[tid] = __ldcg(&ovf[tid]);
    }
    __syncthreads();
    if (tid == 0) {
      int total = 0, ao = 0;
      const int ncs = nc < 512 ? nc : 512;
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
  if (any_ovf || total < K || total_lo < K || nc > 512) {
    if (cta == 0 && tid == 0) fallback[0] = 1;
    sync_ctas<CTAS>();
    return;
  }

  for (int c = cta + CTAS * warp; c < nc; c += CTAS * nwarps) {
    const int n = min(__ldcg(&cnt_lo[c]), cap);
    const int pos = __ldcg(&goff[c]);
    int i = lane << 1;
    for (; i + 1 < n; i += 64) {
      const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(
          &slab[(size_t)c * cap + i]);
      scratch[pos + i] = v.x;
      scratch[pos + i + 1] = v.y;
    }
    if ((n & 1) && lane == 0) {
      scratch[pos + n - 1] = __ldcg(&slab[(size_t)c * cap + n - 1]);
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

void run_ladder_cluster(
    torch::Tensor scores, torch::Tensor out, torch::Tensor slab,
    torch::Tensor cnt_lo, torch::Tensor cnt_hi, torch::Tensor ovf,
    torch::Tensor arrival, torch::Tensor fallback, torch::Tensor dbg,
    torch::Tensor scratch, torch::Tensor trace, torch::Tensor g_cursor,
    torch::Tensor goff, torch::Tensor gtotal, torch::Tensor mhist,
    torch::Tensor mctl, torch::Tensor gout_pos, torch::Tensor gtie_pos,
    int64_t K, int64_t nc, int64_t cap, int64_t sample_step, int64_t block,
    int64_t refine_ctas) {
  const int L = (int)scores.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(topk_kernel_ladder,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kSampleFloats * 4);
    attr_set = true;
  }
  topk_kernel_ladder<<<(int)nc, (int)block, kSampleFloats * 4, stream>>>(
      scores.data_ptr<float>(), out.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(slab.data_ptr<int64_t>()),
      cnt_lo.data_ptr<int>(), cnt_hi.data_ptr<int>(), ovf.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(arrival.data_ptr<int64_t>()),
      fallback.data_ptr<int>(), dbg.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(scratch.data_ptr<int64_t>()),
      reinterpret_cast<unsigned long long*>(trace.data_ptr<int64_t>()),
      g_cursor.data_ptr<int>(), 0, 1, 1, L, (int)K, (int)nc, (int)cap,
      (int)sample_step);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "ladder phase1 launch: ", cudaGetErrorString(err));

  const auto sptr = reinterpret_cast<const unsigned long long*>(slab.data_ptr<int64_t>());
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
    topk_kernel_ladder_refine<1><<<1, 1024, 0, stream>>>(
        sptr, cptr, optr, scr, goptr, gtptr, mhptr, mcptr, gpptr, tgptr,
        outptr, fbptr, (int)K, (int)nc, (int)cap);
    err = cudaGetLastError();
  } else if (refine_ctas == 4) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(4, 1, 1);
    cfg.blockDim = dim3(1024, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {4, 1, 1};
    cfg.attrs = at;
    cfg.numAttrs = 1;
    err = cudaLaunchKernelEx(
        &cfg, topk_kernel_ladder_refine<4>,
        sptr, cptr, optr, scr, goptr, gtptr, mhptr, mcptr, gpptr, tgptr,
        outptr, fbptr, (int)K, (int)nc, (int)cap);
  } else {
    TORCH_CHECK(false, "refine_ctas must be 1 or 4");
  }
  TORCH_CHECK(err == cudaSuccess, "ladder refine launch: ", cudaGetErrorString(err));
  err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "ladder refine kernel: ", cudaGetErrorString(err));
}

}  // namespace topk_ladder

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fast_topk", &fast_topk_interface, "fast_topk");
  m.def("fast_topk_sampled", &fast_topk_sampled_interface, "last-arrival multi-cluster top-k");
  m.def("fast_topk_ladder", &topk_ladder::run_ladder, "16-bit ladder top-k");
  m.def("fast_topk_ladder_cluster", &topk_ladder::run_ladder_cluster,
        "ladder + cluster/plain exact refine");
  m.def("fast_topk_fb_small_k", &fast_topk_fb_small_k_interface,
        "fast_topk_fb_small_k");
  // Compatibility alias for the pre-refactor binding name.
  m.def("fast_topk_single_cta", &fast_topk_fb_small_k_interface,
        "fast_topk_single_cta (alias)");
  m.def("fast_topk_transform_fused", &fast_topk_transform_interface, "fast_topk_transform");
  m.def("fast_topk_transform_ragged_fused", &fast_topk_transform_ragged_interface, "fast_topk_transform_ragged");
}
#endif  // !USE_TVM_FFI
