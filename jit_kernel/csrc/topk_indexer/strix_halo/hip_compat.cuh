// SPDX-License-Identifier: Apache-2.0
// Minimal CUDA -> HIP compatibility layer for topk_indexer_radix.cu.
//
// The CUDA source is reused as-is on ROCm; this header only supplies the
// runtime spellings hipcc lacks. Approach follows the porting layer in
// yiakwy-xpu-ml-framework-team/AMD-flashinfer-benchmark-fork, branch
// `porting_kernels_amd_ck_hip_version`.
//
// Deliberately absent: thread-block clusters / NoC DSMEM and cooperative
// launch. gfx1151 supports neither, so ENABLE_HOPPER is 0 in the kernel and
// the HIP entry uses the staged rocm_topk pipeline instead.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#ifndef USE_ROCM
#define USE_ROCM 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_fp16.h>
#include <hip/hip_cooperative_groups.h>

using cudaStream_t = hipStream_t;
using cudaError_t = hipError_t;

constexpr auto cudaSuccess = hipSuccess;

constexpr auto cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;
constexpr auto cudaDevAttrMultiProcessorCount =
    hipDeviceAttribute_t::hipDeviceAttributeMultiprocessorCount;

#define cudaGetErrorString(...) hipGetErrorString(__VA_ARGS__)
#define cudaGetLastError(...) hipGetLastError(__VA_ARGS__)
#define cudaDeviceSynchronize(...) hipDeviceSynchronize(__VA_ARGS__)
#define cudaGetDevice(...) hipGetDevice(__VA_ARGS__)
#define cudaSetDevice(...) hipSetDevice(__VA_ARGS__)
#define cudaDeviceGetAttribute(...) hipDeviceGetAttribute(__VA_ARGS__)
#define cudaLaunchCooperativeKernel(...) hipLaunchCooperativeKernel(__VA_ARGS__)

// CUDA accepts the kernel symbol directly; HIP wants const void*.
template <typename Func>
inline hipError_t cudaFuncSetAttribute(Func* func, hipFuncAttribute attr, int value) {
  return ::hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

// torch's hipify pass rewrites cudaFuncSetAttribute -> hipFuncSetAttribute
// before compilation; keep an exact-match overload for kernel symbols.
template <typename Func>
inline hipError_t hipFuncSetAttribute(Func* func, hipFuncAttribute attr, int value) {
  return ::hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

#endif  // __HIP_PLATFORM_AMD__
