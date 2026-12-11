// SPDX-License-Identifier: Apache-2.0
// Benchmark-only stage-trace entry.
//
// Include graph (explicit and one-way):
//   benchmark/viz/topk/top_small_k_traced.h
//     -> jit_kernel/csrc/topk_indexer/topk_trace_macros.h
//     -> (when TOPK_TRACE_BENCH_CONTEXT is defined)
//          top_small_k.cuh / strix_halo/top_small_k_fb.cuh
//
// Production kernels include only topk_trace_macros.h; they never include this
// file.  The traced benchmark header is the only place that enables
// TOPK_TRACE and pulls the kernel headers in, and it is meant to be included
// from a benchmark translation unit that already provides the
// topk_indexer_radix context (FastTopKParams, naive_topk_cuda,
// kThreadsPerBlock, ...).  With TOPK_TRACE=0 the tiny macro header expands to
// nothing, so the production build contains no clocks, branches or printf.
#pragma once

#ifndef TOPK_TRACE
#define TOPK_TRACE 1
#endif

#include "topk_trace_macros.h"

// The kernel headers are not standalone: they use FastTopKParams,
// naive_topk_cuda and kThreadsPerBlock from the radix TU.  Define
// TOPK_TRACE_BENCH_CONTEXT in the benchmark TU after providing that context.
#if defined(TOPK_TRACE_BENCH_CONTEXT)
#include "top_small_k.cuh"
#include "strix_halo/top_small_k_fb.cuh"
#endif
