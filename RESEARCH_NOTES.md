# Research Notes: flash-float-jit-kernels

## thunder_moun GEMM Optimization Direction Human Preferences

Only optimize in the following three directions, prioritized as listed:
1. **on-chip split-k all-reduce**：Reduce the overhead of cross-block reduction.
2. **inplace transpose**：Optimize in-place transpose and improve the output transpose path.
3. **Fragment shape**：Experiment with different fragment shape combinations to fully utilize greater compute capacity (MFU).

Hard Constraints:
- **Don't** move anything originally defined in arch/, block/, fragment/, or tensor/ out of those directories.
- **Don't** rewrite implementations that are functionally identical to existing ones; omit changes without quantifiable performance gains.
- Every edit **must** be accompanied by a clear performance motivation (approx SOL / bottleneck analysis), and keep the existing interfaces of jit_kernel/thunder_moun.py and csrc/ unchanged.

Optimization Record Workflow:
- Before optimization, formulate a plan as a markdown document, placed under sandbox/probes, including the files to be modified and the direction of modification.
- Do not directly edit the source files. Instead, first place the proposed changes under sandbox to form a solution for replacement. Record experimental results and modification content by date.
- Finally, compile an ablation study. Consolidate effective modifications, integrate them, and perform integration testing.
- Only commit successful optimizations. Sync them to the documentation, and record the final modification plan and content in the summary document.

## Paper References

### AutoKernel
- **Core idea**: Automatic kernel optimization via CPU-first safety harness + GPU-centric optimization + keep/revert loop [1]
- **What we took**:
  - 5-stage correctness harness: smoke → shape sweep → stability → determinism → edge cases
  - Keep/revert optimization loop with consecutive-revert stopping
  - Amdahl's Law prioritization for optimization candidates
- **Usage in this repo**: `tools/kernel_agent.py` implements the full 5-stage harness

### DRTriton
- **Core idea**: Curriculum RL for Triton kernel generation with CSP-DAG test synthesis [2]
- **What we took**:
  - Synthetic test generation via constraint satisfaction
  - Curriculum difficulty escalation (small shapes → large shapes → edge cases)
  - Test-time kernel search with multiple candidates
- **Usage in this repo**: Test generation patterns in benchmark scripts, shape sweep in safety harness

### SOLAR
- **Core idea**: Speed-of-Light analysis for systematic kernel optimization [3]
- **What we took**:
  - SOL gap metric: `g = t_best / max(T_compute, T_mem)`
  - MANTIS optimization loop: Measure → Analyze → Nominate → Triage → Implement → Summarize
  - Compute-bound vs memory-bound classification
- **Usage in this repo**: `.opencode/agent/kernel-dev.md` implements MANTIS loop

### DeepSeek Harness
- **Core idea**: Self-Envolv Agent [4] [5]
- **Waht we took**:
  - Defining kerenl-dev loop contract for runtime monkey patch
- **Usage in this repo**: `tools/harness_loop.py` to implement contracts
---

## Hopper Platform Coding Patterns

### 1. Kernel Entry via TVM-FFI

We use TVM FFI as the kernel entry point, NOT `torch.utils.cpp_extension` for complex kernels.
This gives us lower launch overhead and better integration with the SGLang/TVM ecosystem.

```cpp
// Raw C entry point
extern "C" int my_kernel_entry(void* X_ptr, void* Out_ptr, int M, int N, ...) {
    // CUDA kernel setup and launch
}

// TVM-FFI wrapper
#ifdef USE_TVM_FFI
namespace tvm_c_loader {
using namespace tvm::ffi;
void tvm_jit_my_kernel_launch(TensorView X, TensorView Out, int M, int N, ...) {
    DLDevice device = X.device();
    cudaStream_t stream = static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(device.device_type, device.device_id));
    my_kernel_entry(X.data_ptr(), Out.data_ptr(), M, N, ..., stream);
}
} // namespace tvm_c_loader
TVM_FFI_DLL_EXPORT_TYPED_FUNC(my_kernel, (tvm_c_loader::tvm_jit_my_kernel_launch));
#endif
```

Python side:
```python
from tvm_ffi.cpp import load_inline
module = load_inline("my_kernel", cuda_sources=[...], extra_cuda_cflags=[...])
module.my_kernel(x_tensor, out_tensor, M, N)
```

### 2. Hopper-Only Features (SM 90+)

Our kernels are designed for Hopper (H100/H800) and above. We do NOT fall back to Ampere.
Production target: H800 SuperPod with IB9700 (NDR 400G InfiniBand) interconnect. H800 compute peaks match H100 (989.5 TFLOPS FP16 dense, 3,352 GB/s HBM3) but NVLink is reduced to 400 GB/s — so cluster-scale kernels should lean on IB9700 for cross-node traffic rather than NVLink.

| Feature | Usage | PTX |
|---------|-------|-----|
| **WGMMA** | Tensor core GEMM | `wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3` |
| **TMA** | Async bulk copy | `cp.async.bulk.tensor.2d.shared::cluster.global` |
| **mbarrier** | Pipeline sync | `mbarrier.init`, `mbarrier.arrive.expect_tx`, `mbarrier.try_wait.parity` |
| **Cooperative groups** | Cluster-level ops | `this_cluster()`, `cluster.sync()`, `cluster.map_shared_rank` |
| **NoC multicast** | Cross-SM reduction | `cp.async.bulk.tensor.2d...multicast::cluster` |

### 3. Software Pipelining Pattern

4-stage pipeline with mbarrier synchronization:

```cpp
// Stage layout: [stage0, stage1, stage2, stage3]
// Ramp-up: fill stages 0..2, then enter main loop
// Main loop: wait on read_stage, compute, prefetch into write_stage
// Epilogue: reduce split-K results, TMA store

__shared__ __align__(128) uint64_t barriers[STAGES];

// Init (thread 0 only)
for (int s = 0; s < STAGES; ++s) {
    uint32_t bar_ptr = __cvta_generic_to_shared(&barriers[s]);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;\n" :: "r"(bar_ptr));
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();

// Prefetch: arrive + TMA copy
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
    :: "r"(bar_ptr), "r"(total_bytes));
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.L2::cache_hint"
    " [%0], [%1, {%2, %3}], [%4], %5;\n" ...);

// Wait: parity-based wait with nanosleep
asm volatile(
    "{\n"
    ".reg .pred P;\n"
    "WAIT_LOOP:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
    "@P bra DONE;\n"
    "nanosleep.u32 64;\n"
    "bra WAIT_LOOP;\n"
    "DONE:\n"
    "}\n" :: "r"(bar_ptr), "r"(phase) : "memory");
```

### 4. TMA Descriptor Setup

```cpp
CUtensorMap desc;
uint64_t shape[2] = {K, M};       // inner dim first for row-major
uint64_t stride[1] = {M * sizeof(T)};
uint32_t box[2] = {BLOCK_K, BLOCK_M};
uint32_t step[2] = {1, 1};

cuTensorMapEncodeTiled(
    &desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr,
    shape, stride, box, step,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    nvgpu::arch::get_tma_swizzle_mode<BLOCK_K>(),
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
```

### 5. NoC-Based Split-K Reduction

Instead of atomicAdd, we use cluster-level shared memory reduction:

```cpp
auto cluster = cooperative_groups::this_cluster();

if (split_k_id == 0) {
    cluster.sync(); // cluster_consumers_sync();

    for (int r = 1; r < split_k; ++r) {
        OutDtype* remote = cluster.map_shared_rank<OutDtype>(&shmem_epilogue[0], r);
        for (int idx = tid; idx < BM * BN; idx += threads_per_block) {
            shmem_epilogue[idx] += remote[idx];
        }
    }
    // ...
}

cluster.sync(); // cluster_consumers_sync();
```

### 6. Shared Memory Abstraction

We use template-based header-only abstractions (zero cutlass dependency):

```cpp
// SharedBlock: 128-byte aligned, typed shared memory tile
template <typename T, int M, int N>
struct alignas(128) SharedBlock {
    T data[M * N];
};

// FragmentView: in-place transpose view over shared memory
template <typename T, int M, int N, MemoryDomain domain>
struct FragmentView {
    T* smem_ptr;
    void _transpose();  // cooperative in-place transpose
};

// HopperWGMMAAccumulator: register-backed accumulator fragment
template <int BM, int BN, int BK>
struct HopperWGMMAAccumulator {
    float regs[64];  // 64 registers per thread for m64n128k32
    void clear();
    void store(OutDtype* smem_ptr);
    void mul_(const fp8_t* smem_x, const fp8_t* smem_w, int k_step);
    void add_(const HopperWGMMAAccumulator& other);
};
```

### 7. Compile Flags

```python
# Hopper-specific flags
cuda_flags = [
    "-O2", "-std=c++17",
    "-Xcompiler", "-fPIC",
    "-DENABLE_HOPPER=1",
    "-arch=compute_90a",
    "-code=sm_90a",
    "--ptxas-options=-v",
]
```

### 8. Zero Cutlass/Cutlass Dependency

Our codebase deliberately avoids cutlass and cutlass. All abstractions are:
- Header-only templates in `jit_kernel/csrc/thunder_moun/`
- Named with `xpu::` or `nvgpu::` namespace
- Algorithm-driven: the pipeline structure IS the algorithm, not a library call
- File structure: `fragment/`, `block/`, `tensor/`, `arch/tma/`

---

## AMD Strix Halo / gfx1151 top-k

Device: AMD Radeon 8060S (`gfx1151`, RDNA3.5, wave32), ROCm 7.2. The ROCm
top-k keeps the CUDA/Hopper source shared but splits the fallback into two
AMD-only paths.  The detailed design record lives in
`jit_kernel/csrc/topk_indexer/strix_halo/README.md`.

### Dispatch

```text
k=512/1024/2048 unsorted, B<=4, L>=65536   -> split_kv design B (one launch, resident)
k=512/1024/2048 unsorted, 5<=B<=8, L>=120000 -> split_kv design C (two launches)
k=512/1024 sorted, or below split thresholds -> unified small-k, one CTA/row
k=2048 unsorted below split thresholds       -> unified small-k, one CTA/row
unsupported / k=2048 sorted                  -> 3-stage
```

`try_launch_fused_small_k` declines split shapes; `amdgpu::fast_topk_split_kv`
runs the split or falls through to the 3-stage path.  The split returns `true`
when it wrote indices and values, so Python does not issue a second gather.

### 12-bit coarse key

The unified small-k body and split share a 12-bit integer key rather than the
older 8-bit fp16 top byte.  The mapping is monotonic and has no float->half
conversion in the scan:

```cpp
const uint32_t ord = topk_common::ordered_float(v);
const int bin = static_cast<int>(ord >> 20);  // 4096 bins
```

This is the same coarse-key idea used by SGLang's ROCm AOT top-k [A1],
whose coarse/ties/radix shape follows vLLM's cooperative top-k [A2].  The
measured tradeoff: 8-bit fp16 lost 5-30% for k=512/1024; 12-bit + packed
candidates won, while only a few sorted short rows preferred the 8-bit path.

### Packed candidates and exact spill

The boundary bucket is stored as packed `(ordered_key, index)` so refine never
gathers `score[idx]`:

```cpp
s_cand0[p] = (static_cast<uint64_t>(ord) << 32) |
             static_cast<uint32_t>(idx);
// n > 3072: g_row[p] = packed; refine reads the global spill directly
```

The first 3072 candidates stay in LDS (2 x 3072 x 8 B = 48 KiB); the global
spill is grow-only and exact (`n <= L <= width`).  The old u32-index path
needed two random gathers per candidate per round; the focused trace dropped
from ~20.5k to ~9.1k refine ticks at B=1 L=65536.

### Row split: design B vs design C

```cpp
// design B: one launch, resident, per-row generation barrier
row_barrier_gen(&w.done1[row], &w.gen1[row], S);
threshold_from_ghist(...);
scatter_slice(...);
row_barrier_gen(&w.done2[row], &w.gen2[row], S);
refine_candidates<TopK>(...);

// design C: two launches, last-block handshake (no spin)
__threadfence();
if (tx == 0) s_last = (atomicAdd(&w.done1[row], 1) == S - 1);
if (s_last) threshold_from_ghist(...);
// scatter kernel: __threadfence(); done2; last block refines
```

Design B is our own adaptation of the same phases in one kernel; only design C's
last-block pattern is borrowed [A3].  Design B is enabled only when `B*S <= hipOccupancyMaxActiveBlocksPerMultiprocessor * sm_count` (1024
threads + 48 KiB LDS is one CTA per CU).  Design C uses the CUDA
`threadFenceReduction` last-block pattern [A3] and needs no residency; B*S may
exceed the CU count (32 blocks at B=8 L=120000).  The split factor is
`S = clamp(sms/B, 1, 20)` for B<=4 and `1.6*sms/B` for B=5..8; the runtime CU
count is 20 even though `rocminfo` reports 40.

### Bitonic sort in the sorted small-k path

Sorted k=512/1024 uses an in-kernel bitonic sorting network [A4], not
`torch.sort`:

```cpp
uint64_t* s_sort = reinterpret_cast<uint64_t*>(s_arena_u32);
if (tx < TopK) {
  const int idx = out[tx];
  s_sort[tx] = (static_cast<uint64_t>(~ordered_float(score[idx])) << 32) |
               static_cast<uint32_t>(idx);
}
topk_common::bitonic_sort_u64<TopK>(s_sort);
```

Ascending u64 order is descending score because the key is inverted; one CTA
sorts TopK<=1024 in shared memory and writes indices/values in final order.
The production case is SGLang YuE2: `sglang/srt/models/yue2/fastpath.py` routes
the sampler to `sglang/kernels/ops/fast_topk_amdgpu.py`, which calls
`fast_topk_v3(sorted=True)`; the adapter receives bitonic-sorted indices and
the raw values without a host sort or gather.  k=2048 sorted is declined
because the network would need 2048 threads and the CTA is 1024.

### Measured (B=1, L=200000, gaussian)

```text
k=512:  single-CTA 35.5 us -> split 17.9 us (2.0x),  torch 268 us,  V4.1 73 us
k=1024: single-CTA 44.1 us -> split 17.9 us (2.5x)
k=2048: split 17.7 us, torch 299 us, SGLang fast_topk_v2 30.2 us
```

At B=8 L=120000, design C is 0.62-0.81x of the DGX Spark harnessed number
(0.02413 ms); the remaining gap is the second streaming pass and the two-launch
boundary.  Rejected experiments: global 8-bit bin cache (median 0.89x),
per-block staging (B=1/2 0.63-0.86x), and design B at B=8 (not resident).

### AMD top-k references

[A1] SGLang Team, ROCm `fast_topk_v2`: `csrc/elementwise/topk.hip` and
`include/hip/dsa_topk_coop.cuh` (Apache-2.0).  Source of the 12-bit monotonic
key, 12-bit/4-bit coarse histogram, and exact tie refinement.

[A2] vLLM, `csrc/libtorch_stable/cooperative_topk.cuh`, credited by SGLang's
`dsa_topk_coop.cuh`; source of the coarse-histogram / ties / radix shape.

[A3] NVIDIA CUDA Samples, `Samples/6_Performance/reduction/threadFenceReduction`;
source of the `__threadfence` + atomic-counter last-block pattern.

[A4] K. E. Batcher, "Sorting networks and their applications," AFIPS 1968;
source of the bitonic sorting network used by `bitonic_sort_u64`.

---

## Design Principles

1. **Neat and symbolic**: Code reads like the algorithm, not like a CUDA manual
2. **Algorithm-driven**: Template parameters encode algorithmic choices (tile sizes, stages, cluster size)
3. **Zero heavy dependencies**: No cutlass, no cuBLAS, no cuDNN for kernel internals
4. **TVM-FFI for entry**: Lower overhead than PyTorch JIT, integrates with SGLang
5. **Hopper-first**: Design for SM 90+, do not compromise for older architectures
6. **Persistent kernels**: One block per SM, task-based scheduling via atomic counters

## References

[1] J. Jaber and O. Jaber, "AutoKernel: Autonomous GPU Kernel Optimization via Iterative
Agent-Driven Search," arXiv:2603.21331, 2026.

[2] S. Guo, M. Lin, and T. Yang, "DRTriton: Large-Scale Synthetic Data Driven Reinforcement
Learning for Triton Kernel Generation," arXiv:2603.21465, 2026.

[3] S. K. S. Hari et al., "Improving EHiciency of GPU Kernel Optimization Agents using a DSL
and Speed-of-Light Guidance," arXiv:2603.29010, 2026.

[4] DeepSeek Harness : https://github.com/deepseek-ai/deepseek-harness. Accessed online on Sep 1st, 2026.

[5] Yifan Shi, Wei Zhang, Tianyi Cui, "A Programming Paradigm for Spatiotemporal Composabilit", https://arxiv.org/pdf/2608.25512. Accessed online on Sep 1st, 2026.