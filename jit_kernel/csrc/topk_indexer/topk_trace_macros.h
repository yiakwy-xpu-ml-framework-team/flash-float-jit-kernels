// SPDX-License-Identifier: Apache-2.0
// Production-safe stage-trace macros shared by the two single-CTA small-k
// kernels:
//   * top_small_k.cuh      (portable short rows, L <= SMALL_K_MAX_L)
//   * top_small_k_fb.cuh   (ROCm/Strix Halo-only fallback; covers all L <= 200k
//                           on gfx1151 because the short path needs 144 KiB LDS)
//
// Aligned stage names (same order/semantics in both kernels):
//   hist    first full-row 8-bit coarse histogram
//   suffix  256-bin suffix scan + threshold bin selection
//   collect emit above-threshold picks + collect the boundary candidates
//   refine  residual radix rounds + exact-tie fill
//   sort    in-kernel (value,index) bitonic; zero for the unsorted variant
//   total   kernel entry to exit (after a trace-only final barrier)
//
// Design note: TOPK_TRACE defaults to 0.  The DECL/BEGIN/END macros then
// expand to nothing, so no clock variables, branches or printf code survive
// compilation.  Set TOPK_TRACE=1 (FLASH_FLOAT_TOPK_PROFILE=1 in the JIT) to
// compile the clocks in; the report line has the same field order for both
// kernels so the two tables can be compared directly.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include "strix_halo/topk_stage_trace.cuh"
#else
#define TOPK_STAGE_MARK(slot)
#endif

#ifndef TOPK_TRACE
#define TOPK_TRACE 0
#endif

#if TOPK_TRACE

#include <cstdio>

#define TOPK_TRACE_ENABLED 1

// Unified timestamp primitive for diagnostics that need a raw clock inside a
// custom trace block.  Nanoseconds, matching globaltimer-based stage profiles.
__device__ __forceinline__ unsigned long long topk_trace_now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define TOPK_TRACE_NOW() topk_trace_now_ns()

// Local variables are named exactly <stage>_start / <stage>_end.
#define TOPK_TRACE_DECL(stage) \
  unsigned long long stage##_start = 0, stage##_end = 0

#define TOPK_TRACE_BEGIN(stage) \
  do {                          \
    stage##_start = clock64();  \
  } while (0)

#define TOPK_TRACE_END(stage) \
  do {                        \
    stage##_end = clock64();  \
  } while (0)

#if defined(TOPK_TRACE_SPANS)
// Start/end timestamps for every stage.  The profiler converts these to a
// Perfetto timeline; clock64() ticks are scaled to the event-measured total.
#define TOPK_TRACE_REPORT(kernel_name, topk_value, length_value)              \
  do {                                                                       \
    if (blockIdx.x == 0 && threadIdx.x == 0) {                               \
      printf(                                                                \
          "[SPAN] %s k=%d L=%d "                                             \
          "hist_start=%llu hist_end=%llu "                                  \
          "suffix_start=%llu suffix_end=%llu "                              \
          "collect_start=%llu collect_end=%llu "                            \
          "refine_start=%llu refine_end=%llu "                              \
          "sort_start=%llu sort_end=%llu "                                  \
          "total_start=%llu total_end=%llu ticks\n",                        \
          kernel_name, topk_value, length_value,                             \
          hist_start, hist_end, suffix_start, suffix_end,                    \
          collect_start, collect_end, refine_start, refine_end,              \
          sort_start, sort_end, total_start, total_end);                     \
    }                                                                        \
  } while (0)
#else
#define TOPK_TRACE_REPORT(kernel_name, topk_value, length_value)              \
  do {                                                                       \
    if (threadIdx.x == 0) {                                                  \
      printf(                                                                \
          "[%s k=%d L=%d] hist=%llu suffix=%llu collect=%llu refine=%llu "   \
          "sort=%llu total=%llu ticks\n",                                    \
          kernel_name, topk_value, length_value,                             \
          hist_end - hist_start, suffix_end - suffix_start,                  \
          collect_end - collect_start, refine_end - refine_start,            \
          sort_end - sort_start, total_end - total_start);                   \
    }                                                                        \
  } while (0)
#endif

#if defined(TOPK_TRACE_SPANS)
// The timeline samples block 0 (SM0) only; otherwise 20 split blocks
// interleave their printf lines and the host cannot pair a span with its row.
#define TOPK_TRACE_NOTE(...)                 \
  do {                                       \
    if (blockIdx.x == 0 && threadIdx.x == 0) { \
      printf(__VA_ARGS__);                   \
    }                                        \
  } while (0)
#else
#define TOPK_TRACE_NOTE(...)         \
  do {                               \
    if (threadIdx.x == 0) {          \
      printf(__VA_ARGS__);           \
    }                                \
  } while (0)
#endif

#else  // TOPK_TRACE

#define TOPK_TRACE_ENABLED 0
#define TOPK_TRACE_NOW() 0
#define TOPK_TRACE_DECL(stage)
#define TOPK_TRACE_BEGIN(stage)
#define TOPK_TRACE_END(stage)
#define TOPK_TRACE_REPORT(kernel_name, topk_value, length_value)
#define TOPK_TRACE_NOTE(...)

#endif  // TOPK_TRACE
