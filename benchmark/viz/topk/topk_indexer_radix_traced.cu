// Profiling wrapper for the AMD Strix Halo top-k kernels.
//
// Compiles the production translation unit with TOPK_STAGE_TRACE=1.  Every
// stage calls TOPK_STAGE_MARK(slot), which records clock64() from thread 0 of
// blocks 0..7 into `g_topk_stage_trace`.  The host copies that symbol into a
// torch tensor through the exported `trace_read` entry; unlike device printf,
// this survives process boundaries and lets the profiler show 4+ SM tracks.
//
// Slot map (see profile_amd_strix_halo.py):
//   0 total_start, 1 hist_start, 2 hist_slice_end, 3 merge_end,
//   4 scan_start, 5 scan_end, 6 threshold_end, 7 collect_start,
//   8 collect_end, 9 barrier2_end/refine_start,
//   10..21 refine r0/r1/r2 (hist/threshold/filter) and tail,
//   22 total_end.
//
// This file is intentionally not part of the production build.
#define TOPK_STAGE_TRACE 1
#include "topk_indexer_radix.cu"

#if defined(USE_TVM_FFI)
void topk_trace_read(tvm::ffi::TensorView out) {
  constexpr size_t kBytes =
      sizeof(unsigned long long) * kTopkTraceBlocks * kTopkTraceSlots;
  void* dst = static_cast<void*>(out.data_ptr());
#if defined(__HIP_PLATFORM_AMD__)
  hipMemcpyFromSymbol(dst, g_topk_stage_trace, kBytes, 0,
                      hipMemcpyDeviceToDevice);
#else
  cudaMemcpyFromSymbol(dst, g_topk_stage_trace, kBytes, 0,
                       cudaMemcpyDeviceToDevice);
#endif
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trace_read, topk_trace_read);
#endif
