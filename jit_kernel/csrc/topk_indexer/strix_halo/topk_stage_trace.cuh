// Optional stage-timestamp buffer for the AMD top-k profiler.
//
// Production builds leave TOPK_STAGE_TRACE undefined: TOPK_STAGE_MARK expands
// to nothing.  The traced TU (benchmark/viz/topk/topk_indexer_radix_traced.cu)
// defines TOPK_STAGE_TRACE=1, which allocates one [block][slot] array and
// records clock64() from thread 0 of blocks 0..kTopkTraceBlocks-1.  The host
// copies the symbol with cudaMemcpyFromSymbol after the launch.
#pragma once

#include <cstdint>

#if defined(TOPK_STAGE_TRACE)

constexpr int kTopkTraceBlocks = 8;
constexpr int kTopkTraceSlots = 32;

__device__ unsigned long long
    g_topk_stage_trace[kTopkTraceBlocks][kTopkTraceSlots];

__device__ __forceinline__ void topk_stage_mark(int slot) {
  const int block = blockIdx.x;
  if (block < kTopkTraceBlocks && threadIdx.x == 0) {
    g_topk_stage_trace[block][slot] = clock64();
  }
}

#define TOPK_STAGE_MARK(slot) topk_stage_mark(slot)
#else
#define TOPK_STAGE_MARK(slot)
#endif
