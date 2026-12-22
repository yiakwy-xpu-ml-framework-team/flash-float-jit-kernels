<div align="center">
  <p align="center">

  <picture>
    <img alt="Flash Float JIT KERNEL" src="https://raw.githubusercontent.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/main/assets/img/FlashFloat.png" width="50%">

  </p>
  <h3>Flash Float Ultra Low Latency Hardware Aware Decoding JIT Kernel Library</h3>
  <a href="#cite-us">📝 Papers</a> | <a href="#QuickStart">🚀 Quick Start</a> | <a href="#support-dits">🎯 Supported Flash-Float-JIT-Kernel</a> | <a href="#dev-guide">📚 Dev Guide </a> | <a href="https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/discussions">📈  Discussion </a> | <a href="#Highlight">📝 Highlight </a></strong>
  <p></p>


</div>

This repository is complementary of "FlashFloat" with JIT Kernels

<h2 id="highlight"> Highlight </h2>

- April 27 2026, [🔥 ultra low latency topk , reduced maximum 50% 🚀 batch=1 latency for 1-M context 🎯!](#Ultra-Low-Latency-TopK-Indexer)
  - Oct 4 2026, [📣 add support for DeepSeek V4.1 (top512/1024)](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/36), maximum 1.53x faster than [DeepSelect (sm90)](https://github.com/deepseek-ai/DeepSelect/pull/14)
  - Dec 12 2026，[💻 add support for AMD Strix Halo](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/39), up to 17x 🚝 faster than Torch.topk
  - Dec 14 2026，[💻 add support for NVIDIA DGX Spark](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/43), 19 $\mu s$ 🚝 for 1 million tokens!

- May 15 2026, [⚡ thunder muon : symmetric gemm , up to 1.88x 💥 acceleration for low batch GEMM, onchip splitk bulk reduction supported 📣](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/blob/main/docs/ThunderMuon/symmetric_gemm.md)

- Aug 18 2026, [🎪 GPU JIT Kernel Harnessing Agent Orchestrator (HAO) , harnessing thunderMuon batched symmetric-gemm to SOL 🏃, supports self-evolving GPU kernel development agent 📌](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/blob/main/tools/KERNEL_AGENT.md)

<h2 id="Ultra-Low-Latency-TopK-Indexer">🔥 Ultra Low Latency TopK Indexer</h2>

The introduction of the NSA (Native Sparse Attention) mechanism in DeepSeek V3.2 has become pivotal for mitigating inference latency in long-context language modeling. The NSA top-k indexer plays a critical role in reducing computational overhead for DeepSeek V3.2 long-context sequence modeling [1]. Recently, DeepSeek V4 [2] [3] further pushes the context window limit to 1 million tokens, where selecting top-2048 dimensions in hybrid sparse attention from up to 1-M context becomes a prohibitive bottleneck, up to **0.1** ms per layer per query token in agentic workflows.

Leveraging the latest SGLang (2026.4) as the benchmark, we investigate the root causes of this latency bottleneck: kernels for conventional throughput-optimized GPU designs suffer from low device utilization in low-batch yet long-context decoding scenarios, due to insufficient inter-block coordination [4]. For example, on-chip networks have been maturely adopted for many years in processors such as Graphcore IPU, Cerebras WSE, and Groq LPU, but were only introduced into Hopper in 2022. By exploiting the limited on-chip communication capabilities of the Hopper architecture (up to 8 blocks per cluster), through hardware-aware algorithm-hardware co-design, we achieve more than **50%** latency reduction in low-batch yet long-context decoding scenarios, demonstrating the effectiveness of synergistic optimization and **NoC** for long-context inference:

**H100/H800**

<div>
<picture>
  <img alt="dist-radix-radix-topk-indexer" src="https://raw.githubusercontent.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/main/assets/img/distributed-radix-topk-indexer.png">
</picture>
</div>

<br/>

**GB300/B300**

| Sequence Length (L) | torch.topk (µs) | sgl fast_topk_v2 (µs) | flash fast_topk_v3 (µs) | vs. sgl (Speedup) | vs. torch (Speedup) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 16,384 | 0.0880 | 0.0144 | 0.0144 | 1.00x | 6.11x |
| 65,536 | 0.0879 | 0.0374 | 0.0182 | 2.05x | 4.81x |
| 98,304 | 0.0878 | 0.0457 | 0.0205 | 2.23x | 4.28x |
| 120,000 | 0.0976 | 0.0492 | 0.0236 | 2.09x | 4.14x |
| 262,144 | 0.1148 | 0.1106 | 0.0369 | 2.99x | 3.11x |
| 524,288 | 0.1536 | 0.1726 | 0.0620 | 2.79x | 2.48x |
| 1,048,576 | 0.2602 | 0.3753 | 0.1107 | 3.39x | 2.35x |

<br />

We hence propose **Distributed Radix Sort via NoC** to extremely reduce decoding latency in workloads of low batch size, yet with up to **1-M** context length.

- First, we compute histograms in parallel to reduce collision rates per block, then accumulate the histograms over the NoC before an N-way prefix sum; we show that this is an effective method to reduce latency for throughput-oriented hardware design.

- Second, we enhance the linear mapping properties for radix sort in the **NSA** problem to reduce the number of radix sorting iterations; instead of the traditional top **8/11/13** bits [9] of IEEE FP32/FP16 format, we redesign the linear mapping such that $\mathrm{bin}(x) \ge \mathrm{bin}(y)$ naturally implies $x \ge y$.

  With this linear mapping design, we greatly reduce the number of elements dropped into the threshold bin in the radix sorting scheme and thus greatly reduce the residual numbers in later rounds.

  This further facilitates cache-friendly re-visiting over **1-M** context length: we hence enable less **SMEM** while revisiting more elements.
<br/>

- Finally, when the remainder is reduced to **8**/**16**, we can simply use **CAS** operations to perform a **neat parallel sorting** in a few cycles. This further reduces the latency overhead in the last round.
<br/>

Previously, L2 cache was commonly used on NVIDIA/AMD GPUs to tackle this problem, for example in the MoE Multi-Block Block-Size-Align Sort Algorithm published in 2025 [5]. We tackle this problem by introducing a mathematically equivalent **unaligned parallel prefix sum**. With distributed radix sort, we further prove that an on-chip network can further reduce the latency of our kernel, facilitating new designs of algorithms and software for **1-M** context.

<br/>

#### Compared to other works at the time article is composing

##### TLE DSL TopK (preview article April 09, 2026; community article April 17, 2026)
Triton-TLE (Triton Language Extension) [TopK](https://github.com/flagos-ai/FlagTree/blob/f9a8d23602a65ec5c1af3b117e1faa46fe6f63b7/python/tutorials/tle/deepseek_v32/01-topk_selector.py#L3055) [6] [7] sits on the Pareto frontier of productivity and performance, filling the gap between our CUDA implementation and other high-level DSLs such as Triton Gluon and TileLang. It is highly efficient and elegant to utilize **DSHMEM** to reduce cross-block communication latency.

The Triton extension introduces semantics for explicitly visiting remote (`tle.remote`) blocks within clusters via block-level device mesh (**tle.device_mesh**), cluster barriers (**tle.distributed_barrier**), and close-loop on-chip processing. While our native CUDA implementation offers peak performance, this DSL drastically simplifies implementation complexity compared with manual CUDA coding.

<br />

##### TileLang
Our CUDA implementation originates from the TileLang DeepSeek-V3.2 TopK example (`examples/deepseek_v32/topk_selector.py`) and follows the same lineage as SGLang's optimized `fast_topk_v2` variant [4] [11]. TileLang is built on TVM IR and migrated its runtime interface to Apache TVM FFI to reduce host-side overhead, which significantly lowers CPU dispatch cost and simplifies adopting tiling-based programming advantages.

At the time of the comparison, the TileLang DeepSeek-V3.2 TopK implementation used one CTA per row and a global workspace for inter-block handoff; it did not use NoC/DSMEM for cross-block communication, which results in significantly higher latency than our CUDA implementation in our benchmarks. TileLang itself has since added CUDA cluster primitives ([PR #1874](https://github.com/tile-ai/tilelang/pull/1874)) and `T.copy_cluster` for TMA multicast and SM-to-SM cluster transfers ([PR #1908](https://github.com/tile-ai/tilelang/pull/1908)), but these are not used by the TopK example we compared against.

On the other hand, TileLang excels in its pipelining mechanism, which enables efficient I/O-compute overlap. This is particularly advantageous in scenarios where the computational load is heavy enough to hide the memory latency of TopK operations. We will further explore these trade-offs and our integration strategies in the discussion of our **ThunderMuon** optimizer.

<br />

##### Triton Gluon
[Triton Gluon](https://github.com/triton-lang/triton/tree/main/python/tutorials/gluon) is Triton's experimental lower-level GPU programming layer [12], exposing explicit layouts, shared memory, and low-level hardware primitives while retaining Python-level productivity. It is a promising vehicle for tiled and cluster-aware TopK experiments, but it is not currently a SOTA baseline for this workload: to our knowledge, there is no publicly available production-grade exact DeepSeek-V3.2 long-context TopK implementation in Gluon that can serve as a fair performance reference. We therefore do not claim a latency comparison here; Gluon remains a portability and DSL direction rather than a current baseline.

<br />

##### FlashInfer TopK (April 27, 2026 vs. current)

**At article composition (April 27, 2026).** FlashInfer's mainline provided general TopK primitives but did not yet contain a merged, dedicated cluster-optimized TopK kernel for the DeepSeek-V3.2 sparse indexer. The optimized clusters TopK and fused DeepSeek-V3.2 indexer PR ([#2814](https://github.com/flashinfer-ai/flashinfer/pull/2814)) [13], opened March 18, 2026, was still open, and its comparisons used separate logits plus FlashInfer's radix TopK as the baseline. In the April comparison, FlashInfer therefore appears as a strong generic baseline rather than a specialized GVR-style kernel.

**Current status (December 2026).** FlashInfer has merged [`top_k_varlen`](https://github.com/flashinfer-ai/flashinfer/pull/3901) [14] with CuTe-DSL `radix` and `gvr` backends (merged August 8, 2026), followed by a `gvr_2` self-sampling GVR V2 backend for NVIDIA SM100/SM103/SM107 GPUs ([#4811](https://github.com/flashinfer-ai/flashinfer/pull/4811)) [15], merged September 4, 2026, ported from TensorRT-LLM. Its shape/dtype-aware `auto` dispatch selects among backends using capture-stable shape rules derived from a large sweep; the GVR/GVR V2 fast paths remain focused on NVIDIA datacenter GPUs, with a CUTLASS radix fallback on other GPUs. Current FlashInfer thus largely follows the TensorRT-LLM GVR V1/V2 direction, while our implementation remains the broad-device, distribution-agnostic alternative.

<br />

##### TRT-LLM GVR V1 (April 27, 2026)

**Summary.** Distinct from distribution-agnostic algorithms with monolithic mapping, the Guess-Verify-Refine (GVR) algorithm [8] optimizes Top-K selection heuristically for DeepSeek-V3.2 on NVIDIA Blackwell GPUs by reducing the number of elements dropping into the target threshold bin each round. NVIDIA's original GVR blog [16] gives the background of the temporal-hint design.

Pivoting from a blind search to a data-aware prediction, the technique is built on mathematical properties of the Toeplitz matrix structure induced by RoPE in DeepSeek-V3.2, such that the prediction of radix step "t+1" strongly relies on radix step "t" (temporal correlation).

**Heuristic and dispatch gate.** The paper's kernel uses approximately 60 KB of shared memory (about 2x the 28 KB radix-select baseline reported in the paper) and is evaluated on real DeepSeek-V3.2 decode-stage indexer logits from the 64K bucket of the SWE-bench-derived LongSeqTasks dataset. Its C++ dispatch remains behind a `canUseHeuristic` gate that checks seven conditions (including non-null `preIdx`, contiguous layout, `K=2048`, `N<200K`, and an allocated scratch buffer); when any condition fails, execution falls through to the radix-select pipeline. The temporal-hint assumption is the part that GVR V2 later removes.

**Production integration: ballot-free CuTeDSL radix kernels.** The earlier [two-stage solution: topKPerRowDecode](https://github.com/NVIDIA/TensorRT-LLM/blame/v1.3.0rc10/cpp/tensorrt_llm/kernels/indexerTopK.cu), see [the details](https://github.com/NVIDIA/TensorRT-LLM/blame/628bb566050d693894ddf22de03581dd101747c3/cpp/tensorrt_llm/kernels/indexerTopK.cu#L743) in TRT-LLM **v1.3.0rc10**, largely limited its peak performance in 1-M context scenarios.

Recognizing this, TRT-LLM integrated CuTeDSL single-pass multi-CTA radix kernels: the [ballot-free kernel](https://github.com/NVIDIA/TensorRT-LLM/pull/12236) opened on March 16, 2026 (merged March 19, 2026), which leverages a Multi-CTA architecture with L2-cache-assisted synchronization, and a cluster-specific multi-CTA [version](https://github.com/NVIDIA/TensorRT-LLM/pull/12354) opened on March 19, 2026 (merged March 23, 2026), with distributed shared memory access via inline PTX:

```ptx
mapa.shared::cluster.u32 dest_reg, src_shmem_ptr, target_cta_id
```

These CuTeDSL kernels are the production ballot-free multi-CTA radix path and are separate from the single-CTA temporal-hint GVR V1 heuristic kernel described in [8]. While the GVR V1 paper focuses on a single-CTA 512-thread design (Section **5.1**, with all inter-phase communication in shared memory), TRT-LLM's production TopK stack also includes these multi-CTA/cluster radix kernels for long-context occupancy.

**Warp voting and our use of `__ballot_sync` / `__popc`.** The GVR paper reports that per-element ballot-based voting can be expensive: `__ballot_sync` acts as a compiler barrier that serializes L2 load pipelining, making the original per-element ballot collector cost about 30,000 cycles versus about 16,000 cycles for the ballot-free version [8]. GVR V1's ballot-free claim applies specifically to its Phase 3 candidate-collection write pass, which reuses cached per-thread counts and precomputed offsets instead of `__ballot_sync`, `__shfl_sync`, and `atomicAdd`. Traditional ballot-based voting also relies on expensive bit-shifting operations (a mechanism we analyze in depth in our upcoming "Ultra-Low Bit Precision" paper). A per-element ballot pattern like the one critiqued in [8] looks like:

```c++
    bool is_one = (val >> tid) & 1;
    // voting to count 1s
    unsigned int mask = __ballot_sync(0xFFFFFFFF, is_one);
    int count = __popc(mask);
    __syncwarp();
```

Our own kernel also uses `__ballot_sync` and `__popc` — specifically for warp-aggregated candidate compaction and final emission, where each warp coalesces sparse candidates into a shared cursor and a single lane performs the atomic add. We do not use them as a per-element voting loop in the radix threshold/histogram core, and we do not claim to avoid these primitives altogether. The relevant architectural difference is that our radix selection is histogram/prefix-sum driven, rather than a per-element ballot loop repeated every pass.

<br />

##### TRT-LLM GVR V2 (current)

**Self-sampling and multi-thresholding.** GVR V2 [10] removes GVR V1's dependence on the previous-step Top-K prior (`pre_idx`) and its temporal-hint lifecycle. Instead, each row estimates its threshold from a deterministic sparse sample of the current row itself (self-sampling) and verifies multiple thresholds in one dense classification pass (multi-thresholding), concentrating exact refinement on the small crossing-bin candidate set. Exactness is guaranteed by count-crossing invariants, not by the quality of the estimate; exhausted brackets or candidate overflow fall back to exact candidate or whole-row refinement.

**Production integration.** TensorRT-LLM merged the [self-sampling GVR V2 kernels](https://github.com/NVIDIA/TensorRT-LLM/pull/17821) in August 2026 and made the path hint-free by default in [PR #18410](https://github.com/NVIDIA/TensorRT-LLM/pull/18410). The CuTeDSL implementation dispatches across four kernel families (`main`, `reg`, `clus`, `reg_clus`) according to batch, row length, K, and SM count, and shares one streaming selection core between prefill and decode. According to the GVR V2 tech blog [10], on B200 it reaches a **5.05x** geometric-mean speedup over TensorRT-LLM radix CUDA and **1.46x** over GVR V1 across 9,746 workloads spanning DeepSeek-V3.2, DeepSeek-V4 Flash, and DeepSeek-V4 Pro. The production dispatch targets NVIDIA datacenter GPUs (SM100/SM103 in TensorRT-LLM, with SM107 support in the FlashInfer port) and a constrained indexer contract (for example K in `{512, 1024, 2048}` and compression ratios 1 or 4).

<br />

##### Our position: SOTA across devices and data distributions

GVR V2 is an excellent specialized baseline on NVIDIA datacenter GPUs, but its fast path is tied to Blackwell/Rubin-class hardware, CuTeDSL, and a narrow indexer contract. Our DistRadixTopK v2 is our SOTA general-purpose design along two axes:

- **Broad device coverage.** One distributed-radix algorithm family covers Hopper H100/H800, Blackwell GB300/B300, NVIDIA DGX Spark (GB10/SM121), and AMD Strix Halo (gfx1151/ROCm), with JIT kernels tuned per architecture. It does not require a Blackwell-only CuTeDSL stack.

- **Broad data coverage.** The algorithm is distribution-agnostic and does not rely on a temporal Top-K prior or a dataset-specific heuristic gate such as `canUseHeuristic`. Its sampled 24-bit histogram front-end, linear monotonic float keys, exact radix refinement, and exact single-CTA fallback remain exact for arbitrary, skewed, adversarial, or tie-heavy score distributions; batched and ragged inputs are covered by the matching exact dispatcher paths.

On DGX Spark (GB10), our default path measures **19–20 µs** for 1-M context / top-2048, about **5x** faster than `torch.topk`; it also runs on Hopper and AMD Strix Halo where the GVR V2 production path is unavailable. That combination — specialized low latency plus broad hardware and distribution coverage — is the SOTA we target.

## Reference

[1] DeepSeek-AI V3.2 (2025.12). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models, arXiv:2512.02556; Accessed on April 26, 2026

[2] DeepSeek-AI V4 (2026). DeepSeek-V4 Technical Report: "Towards Highly Efficient Million Token Context Intelligence", https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf;  Accessed on April 26, 2026

[3] Dissecting DeepSeek V4 ：https://www.zhihu.com/question/2030963929510310856/answer/2031157557008541232?share_code=1nP5rOshEmo63&utm_psn=2031815957111419327; Accessed on April 26, 2026

[4] SGLang 2026.4 (0.5.10.post2.dev419+g635e922eb), classical throughput optimized design of TopK : https://github.com/sgl-project/sglang/blob/c7878dbb6ddfc9c6721b9db20a876f2718b0e955/sgl-kernel/csrc/elementwise/topk.cu#L448; Accessed on April 26 2026

[5] MoE Align and Sort (2025.3), https://huggingface.co/blog/yiakwy-xpu-team/efficient-moe-align-sort-design-for-sglang, LEI (yiak.wy@gmail.com); Accessed on April 26 2026

[6] Triton-TLE TopK faster than Flashinfer : https://zhuanlan.zhihu.com/p/2025245870753429243?utm_source=wechat_session&utm_medium=social&s_r=0, Hui Guo (guohui@baai.ac.cn); Accessed on April 30 2026

[7] Technical Deep Dive : How to Use FlagOS’s New Triton-TLE Language to Build a TopK Selector Faster Than FlashInfer, https://medium.com/@baaiflagopen/technical-deep-dive-how-to-use-flagoss-new-triton-tle-language-to-build-a-topk-selector-faster-97d1c8354953; Accessed on April 30 2026

[8] Guess-Verify-Refine: Data-Aware Top-K for Sparse-Attention Decoding on Blackwell via Temporal Correlation, https://arxiv.org/pdf/2604.22312, Long Cheng, Ritchie Zhao, Timmy Liu, Mindy Li, Xianjie Qiao, Kefeng Duan, Yu-Jung Chen, Xiaoming Chen, Bita Darvish Rouhani, and June Yang; Accessed on April 27 2026

[9] (4-round 11-bit radix select) Parallel top-k algorithms on GPU:  A comprehensive study and new methods, Jingrong Zhang, Akira Naruse, Xipeng Li, and Yong Wang, SC23:  International Conference for High Performance Computing,
Networking, Storage and Analysis, 2023; codes : https://github.com/ZhangJingrong/gpu_topK_benchmark/tree/master/include; accessed on April 30 2026 

[10] NVIDIA TensorRT-LLM Team, GVR V2: Self-Sampling and Multi-Thresholding for Faster Exact Top-K, TensorRT-LLM Tech Blog, 2026, https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html; Accessed on December 22, 2026

[11] TileLang (Tile Language): a concise DSL for high-performance GPU/CPU/NPU kernels, https://github.com/tile-ai/tilelang and https://tilelang.com/; Accessed on December 22, 2026

[12] Triton Team, Triton Gluon tutorials (experimental Gluon GPU programming layer), https://github.com/triton-lang/triton/tree/main/python/tutorials/gluon; Accessed on December 22, 2026

[13] FlashInfer Team, [feat] Add optimized clusters TopK kernel and DeepSeekV3.2 sparse indexer fused kernel, PR #2814, https://github.com/flashinfer-ai/flashinfer/pull/2814; Accessed on December 22, 2026

[14] FlashInfer Team, feat(topk): Add top_k_varlen with GVR and radix backends for sparse-attention KV selection, PR #3901, https://github.com/flashinfer-ai/flashinfer/pull/3901; Accessed on December 22, 2026

[15] FlashInfer Team, feat(topk): self-sampling GVR V2 backend (SM100/103/107), oracle-tracking auto, and the V1 threshold repair, PR #4811, https://github.com/flashinfer-ai/flashinfer/pull/4811; Accessed on December 22, 2026

[16] NVIDIA TensorRT-LLM Team, Temporal Correlation Meets Sparse Attention, TensorRT-LLM Tech Blog, 2026, https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog21_Temporal_Correlation_Meets_Sparse_Attention.html; Accessed on December 22, 2026


## Citation

If you use this codebase, or otherwise find our work valuable, please cite DistRadixTopK2026:

```bibtex
@misc{DistRadixTopK2026,
  title   = {Ultra Low Latency Distributed Radix TopK Indexer Via NoC},
  author  = {LEI WANG, Hao Gu, Hui Guo, Bei Liu, Dongjie Zou, Mingzhe Zheng, Sirui Han, Wei Xue, Qifeng Chen, Yike Guo},
  year    = {2026},
  url     = {https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels}
}
```
