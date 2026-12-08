// Instrumented twin of jit_kernel/csrc/topk_indexer/dist_radix_topk.cu.
//
// Every CTA records per-phase start/end via %globaltimer (nanoseconds) into a
// device trace buffer.  The benchmark harness and the Perfetto/PNG renderer
// turn that buffer into per-SM stage timings; the production library uses the
// separate, non-instrumented file for fast_topk_v3.
//
// Phases: hist_init, hist_scan, hist_reduce, thr_scan (global), coll_scan.
// The histogram is a per-row global 4096-bin atomic accumulation; the threshold
// kernel is a parallel suffix scan.  The two unused phase slots are retained so
// the trace layout matches the benchmark's seven-phase table.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <vector>

namespace cg = cooperative_groups;

constexpr int NBINS = 4096;   // 12-bit ordered fp16 key
constexpr int KEY_SHIFT = 4;  // 16-bit ordered key -> 12 bits
constexpr int THREADS = 1024;
constexpr int ITEMS = NBINS / THREADS;

enum {
  PH_HIST_INIT = 0,
  PH_HIST_SCAN = 1,
  PH_HIST_REDUCE = 2,
  PH_THR_LOAD = 3,
  PH_THR_REDUCE = 4,
  PH_THR_SCAN = 5,
  PH_COLL_SCAN = 6,
  NPH = 7,
};

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t coarse_key12(float x) {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t ord =
      (bits & 0x8000u) ? (uint16_t)~bits : (uint16_t)(bits | 0x8000u);
  return static_cast<uint32_t>(ord >> KEY_SHIFT);
}

__device__ __forceinline__ int find_row(const int* offsets, int B, int cluster_id) {
  int row = 0;
  while (row + 1 < B && offsets[row + 1] <= cluster_id) ++row;
  return row;
}

__global__ void radix_hist_trace(const float* __restrict__ scores, int L, int B,
                              int C, int stride,
                              const int* __restrict__ offsets,
                              int* __restrict__ g_hist,
                              unsigned long long* __restrict__ trace) {
  __shared__ int sh[NBINS];
  const int cluster_id = blockIdx.y;
  const int row = find_row(offsets, B, cluster_id);
  const int cin = cluster_id - offsets[row];
  const int nclus = offsets[row + 1] - offsets[row];
  const int rank = cin * C + blockIdx.x;
  const int splits = nclus * C;
  const int chunk = (L + splits - 1) / splits;
  const int start = rank * chunk;
  const int end = min(start + chunk, L);
  unsigned long long* tr =
      trace ? trace + static_cast<size_t>(cluster_id * C + blockIdx.x) * NPH * 2
            : nullptr;

  if (tr) tr[PH_HIST_INIT * 2] = gtimer();
  for (int i = threadIdx.x; i < NBINS; i += blockDim.x) sh[i] = 0;
  __syncthreads();
  if (tr) tr[PH_HIST_INIT * 2 + 1] = gtimer();

  if (tr) tr[PH_HIST_SCAN * 2] = gtimer();
  const float* rowp = scores + static_cast<size_t>(row) * L;
  for (int i = start + threadIdx.x * stride; i < end;
       i += blockDim.x * stride) {
    atomicAdd(&sh[coarse_key12(rowp[i])], 1);
  }
  __syncthreads();
  if (tr) tr[PH_HIST_SCAN * 2 + 1] = gtimer();

  if (tr) tr[PH_HIST_REDUCE * 2] = gtimer();
  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  // Bin-partitioned group reduce: each CTA owns a disjoint bin slice and sums
  // the C peer histograms for that slice.  No CTA-0 8192-bin bottleneck.
  const int slice = NBINS / C;
  const int lo = blockIdx.x * slice;
  const int hi = min(lo + slice, NBINS);
  for (int bin = lo + threadIdx.x; bin < hi; bin += blockDim.x) {
    int total = 0;
    for (int r = 0; r < C; ++r) {
      int* peer = cluster.map_shared_rank(sh, r);
      total += peer[bin];
    }
    atomicAdd(&g_hist[static_cast<size_t>(row) * NBINS + bin], total);
  }
  cluster.sync();
  if (tr) tr[PH_HIST_REDUCE * 2 + 1] = gtimer();
}

// Root-cluster threshold reduction.  The first cluster of C CTAs loads the
// per-cluster partial histograms (distributed round-robin), reduces them via
// cluster DSMEM, then runs the parallel suffix scan.  This replaces the
// single-CTA 14-partial sum that dominated the earlier probe.
__global__ void radix_threshold(const int* __restrict__ g_hist, int B, int K,
                                    int* __restrict__ thr,
                                    int* __restrict__ above,
                                    unsigned long long* __restrict__ trace,
                                    int trace_base) {
  __shared__ int sh[NBINS];
  __shared__ int warp_tot[32];
  __shared__ int warp_pref[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  unsigned long long* tr =
      trace ? trace + static_cast<size_t>(trace_base + row) * NPH * 2 : nullptr;
  for (int bin = tid; bin < NBINS; bin += blockDim.x)
    sh[bin] = g_hist[static_cast<size_t>(row) * NBINS + bin];
  __syncthreads();
  if (tr) tr[PH_THR_SCAN * 2] = gtimer();

  int tsum = 0;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) tsum += sh[tid * ITEMS + j];
  int incl = tsum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += n;
  }
  int wexcl = incl - tsum;
  if (lane == 31) warp_tot[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = warp_tot[lane];
    int wi = w;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, wi, off);
      if (lane >= off) wi += n;
    }
    warp_pref[lane] = wi - w;
  }
  __syncthreads();
  const int total = warp_pref[31] + warp_tot[31];
  const int prefix_before = warp_pref[warp] + wexcl;
  if (total < K) {
    if (tid == 0) { thr[row] = 0; above[row] = total; }
  } else {
    const int target = total - K;
    int local = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      const int b = tid * ITEMS + j;
      const int before = prefix_before + local;
      local += sh[b];
      const int after = prefix_before + local;
      if (before <= target && after > target) {
        thr[row] = b;
        above[row] = total - before;
      }
    }
  }
  if (tr) tr[PH_THR_SCAN * 2 + 1] = gtimer();
}

__global__ void radix_collect_trace(const float* __restrict__ scores, int L, int B,
                                 int C, const int* __restrict__ offsets,
                                 const int* __restrict__ thr,
                                 int* __restrict__ counts,
                                 float* __restrict__ vals,
                                 int* __restrict__ idx, int cap,
                                 unsigned long long* __restrict__ trace) {
  const int cluster_id = blockIdx.y;
  const int row = find_row(offsets, B, cluster_id);
  const int cin = cluster_id - offsets[row];
  const int nclus = offsets[row + 1] - offsets[row];
  const int rank = cin * C + blockIdx.x;
  const int splits = nclus * C;
  const int chunk = (L + splits - 1) / splits;
  const int start = rank * chunk;
  const int end = min(start + chunk, L);
  const int t = thr[row];
  const int lane = threadIdx.x & 31;
  const float* rowp = scores + static_cast<size_t>(row) * L;
  unsigned long long* tr =
      trace ? trace + static_cast<size_t>(cluster_id * C + blockIdx.x) * NPH * 2
            : nullptr;

  if (tr) tr[PH_COLL_SCAN * 2] = gtimer();
  // Uniform trip count so every lane participates in the warp ballot even
  // when the chunk tail is partial.
  const int n_iters = (end - start + blockDim.x - 1) / blockDim.x;
  for (int it = 0; it < n_iters; ++it) {
    const int i = start + it * blockDim.x + threadIdx.x;
    const bool active = i < end;
    const float x = active ? rowp[i] : __int_as_float(0xff800000);
    const bool pred = active && (coarse_key12(x) >= static_cast<uint32_t>(t));
    const unsigned mask = __ballot_sync(0xffffffffu, pred);
    const int leader = __ffs(mask) - 1;
    int base = 0;
    if (mask != 0 && lane == leader)
      base = atomicAdd(&counts[row], __popc(mask));
    base = __shfl_sync(0xffffffffu, base, mask == 0 ? 0 : leader);
    if (pred && mask != 0) {
      const int pos = base + __popc(mask & ((1u << lane) - 1u));
      if (pos < cap) {
        vals[static_cast<size_t>(row) * cap + pos] = x;
        idx[static_cast<size_t>(row) * cap + pos] = i;
      }
    }
  }
  if (tr) tr[PH_COLL_SCAN * 2 + 1] = gtimer();
}

std::vector<torch::Tensor> run_trace(torch::Tensor scores, int64_t topk,
                                           int64_t cluster_size,
                                           int64_t max_clusters, int64_t cap,
                                           int64_t stride, int64_t margin) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kFloat32 &&
                  scores.dim() == 2 && scores.is_contiguous(),
              "scores must be contiguous CUDA float32 [B,L]");
  TORCH_CHECK(cluster_size >= 1 && cluster_size <= 16, "cluster_size must be 1..16");

  const int B = static_cast<int>(scores.size(0));
  const int L = static_cast<int>(scores.size(1));
  const int C = static_cast<int>(cluster_size);
  const int mc = static_cast<int>(max_clusters);
  const int K = static_cast<int>(topk);
  const int cap_i = static_cast<int>(cap);
  const int stride_i = static_cast<int>(stride);
  TORCH_CHECK(stride_i >= 1, "stride must be >= 1");
  const int k_sample =
      static_cast<int>((static_cast<long long>(K) * margin + stride_i - 1) / stride_i);

  auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(scores.device());
  auto offsets_cpu = torch::empty(
      {B + 1}, torch::TensorOptions().dtype(torch::kInt32));
  int* off = offsets_cpu.data_ptr<int>();
  int total;
  if (B <= mc) {
    const int base = mc / B;
    const int rem = mc % B;
    off[0] = 0;
    for (int r = 0; r < B; ++r) off[r + 1] = off[r] + base + (r < rem ? 1 : 0);
    total = mc;
  } else {
    for (int r = 0; r <= B; ++r) off[r] = r;
    total = B;
  }
  auto offsets = offsets_cpu.to(scores.device());

  const int n_cta = total * C;
  auto partial = torch::zeros({static_cast<long>(B) * NBINS}, i32);
  auto thr = torch::zeros({B}, i32);
  auto above = torch::zeros({B}, i32);
  auto counts = torch::zeros({B}, i32);
  auto vals = torch::empty({B, cap_i}, scores.options());
  auto idx = torch::empty({B, cap_i}, i32);
  auto trace = torch::zeros(
      {static_cast<long>(n_cta + B) * NPH * 2},
      torch::TensorOptions().dtype(torch::kInt64).device(scores.device()));
  auto* tr = reinterpret_cast<unsigned long long*>(trace.data_ptr<int64_t>());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(radix_hist_trace,
                       cudaFuncAttributeNonPortableClusterSizeAllowed, 1);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, total, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {static_cast<unsigned int>(C), 1, 1};
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, radix_hist_trace, scores.data_ptr<float>(), L, B, C,
                     stride_i, offsets.data_ptr<int>(), partial.data_ptr<int>(), tr);
  radix_threshold<<<B, THREADS, 0, stream>>>(
      partial.data_ptr<int>(), B, k_sample, thr.data_ptr<int>(),
      above.data_ptr<int>(), tr, n_cta);
  radix_collect_trace<<<dim3(C, total), THREADS, 0, stream>>>(
      scores.data_ptr<float>(), L, B, C, offsets.data_ptr<int>(),
      thr.data_ptr<int>(), counts.data_ptr<int>(), vals.data_ptr<float>(),
      idx.data_ptr<int>(), cap_i, tr);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "trace probe launch failed: ",
              cudaGetErrorString(err));

  return {counts, vals, idx, thr, above, offsets, trace};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_trace", &run_trace, "instrumented sampled multi-cluster top-k");
}
