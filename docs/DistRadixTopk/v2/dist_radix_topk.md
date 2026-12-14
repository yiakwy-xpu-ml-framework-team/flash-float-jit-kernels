<h2 id="DistRadixTopK-v2">⚡ DistRadixTopK v2 (Quick Review) : Ultra Low Latency Exact Sampling-Guided Top-K for Universal Devices</h2>

**GB10/Hopper : Exact top-$k$ for sparse-attention indexers with 1M-token rows.**

DistRadixTopK v2 builds on the DistRadixTopK NoC indexer
[DistRadixTopK-2026, Wang]. 

Instead of the previous 256-bin distributed full-histogram reduction, v2 uses an 
alternative 4096-bins self-sample with a 24-bit monotone-key prefix on DGX Spark.

<details>
<summary>click to open</summary>

```text
target NV gpu arch 12.1
[warn] multi16 column skipped: device needs >=16 SMs and 16-CTA clusters (sm121, 48 SMs, max cluster 8)
torch 2.14.1+cu130, CUDA 13.0
gpu NVIDIA GB10 sm121, 48 SMs
[warn] GVR V2 column skipped: TensorRT-LLM is not importable: No module named 'tensorrt_llm'
hist=_fast_topk_hist_radix  multi8/16=_fast_topk_v3_multi_cluster  v3=fast_topk_v3(default dispatch)  stride=8 margin=2
latency is a CUDA-event median of the full end-to-end call

latency (us)
         L torch.topk      hist    multi8        v3  exact
----------------------------------------------------------
     65536       71.2      14.6      50.0      14.6   True
     98304       70.1      16.0      50.4      16.5   True
    120000       71.0      15.4      49.8      15.0   True
    262144       81.4      16.6      57.8      16.6   True
    524288       85.8      16.9      59.3      17.0   True
   1048576       99.5      21.8      62.3      19.8   True

speedup (x, >1 means faster than torch.topk)
         L torch/hist torch/multi8 torch/v3
-------------------------------------------
     65536      4.86x        1.42x    4.88x
     98304      4.38x        1.39x    4.25x
    120000      4.61x        1.42x    4.72x
    262144      4.91x        1.41x    4.90x
    524288      5.07x        1.45x    5.05x
   1048576      4.56x        1.60x    5.03x

correctness (maxdiff / unique / T|F)
         L     hist d/uniq/ok   multi8 d/uniq/ok       v3 d/uniq/ok
-------------------------------------------------------------------
     65536    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
     98304    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
    120000    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
    262144    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
    524288    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
   1048576    0.00e+00/2048/T    0.00e+00/2048/T    0.00e+00/2048/T
```

</details>

In the coarse selection stage (sample + collect), all blocks are classified into
clusters, each block scan its data slice followed by an optional intra cluster 
reduction on chip over NoC and final global reduction via L2 cache.

We have 3 variations for datacenter entry. While, the canonical implementation 
still uses 256-bins and intra cluster reduction on chip over NoC, its 
multi-cluster version builds local 4096-bins in each block for Hopper, and direct 
emits global reduction. 

The combined of the two , deduces harnessed version with 4096 samples for DGX 
Spark : 

> each block only sample the same 4096 samples with 3-level 256-bins histogram and cooperatively scan the whole samples.

In DGX Spark, compared with the full-histogram in canonical reduction over NoC:

- removes the full-row histogram with a 16 KiB sample;
- replaces the 8-CTA all-gather refine with replicated select + parallel emit;
- resets the scratch at kernel exit, avoiding a per-call `cudaMemsetAsync`;
- keeps an exact full-row fallback when the candidate invariant fails.

DistRadixTopK v2 builds on the prior DistRadixTopk NoC indexer
[DistRadixTopK26, Wang], which introduced distributed radix top-k
for 1M-context decoding. 

DistRadixTopk v2 combines sampling technique and more comprehensive study 
over a large varieties of devices. The closest exact baselines are GVR V2 
[GVR-V2-2026]. One of the significant change in GVR V2 is that it removes the 
prior with self-sampling and multi-thresholding.

**Exactness With Sampling**

Let $C$ be the candidates above the sampled threshold. If
$K \le |C| \le C_{\text{cap}}$, then tau <= the K-th largest key, so $C$ 
contains the top-$K$ and radix select from $C$ is exact. 

In the case that $ d=\(key >> 8\) - tau_hi24 >= 255 $, our generic few-pass
select over $C$ will take over and handle the case, which is still exact. 

## Main Result

GB10 (DGX Spark, SM 12.1, 48 SMs), CUDA 13.0, PyTorch 2.14.1. CUDA-event median,
20 iterations × 7 bursts, 64 MiB flush, output checked against `torch.topk`.

| Method | L=1,048,576, K=2,048 (us) | Exact | Notes |
|---|---:|---|---|
| `torch.topk` | 99.9 | yes | baseline |
| default histogram/radix (`hist` / `v3`) | 20.1 / 20.2 | yes | production dispatch |
| v2 full histogram | 25.0 | yes | reference path |
| **DistRadixTopK v2 sampled** | **19.0** | **yes** | production dispatch |
| GVR V2 | 15.8 | yes | H100/H800 reference |

v2 is 24% faster than the full-histogram v2 path and slightly faster than the
production histogram/radix dispatcher at this shape. GVR V2 is a cross-device
H100/H800 reference. Note TensorRT-LLM is not importable on the GB10 host.

## Shape Sweep

All entries: `maxdiff=0`, `unique=K`, `invalid=0`.

| L | K | Latency (us) |
|---:|---:|---:|
| 65,536 | 2,048 | 16.7 |
| 120,000 | 2,048 | 17.2 |
| 262,144 | 2,048 | 17.4 |
| 1,048,576 | 512 | 17.0 |
| 1,048,576 | 1,024 | 18.9 |
| 1,048,576 | 2,048 | 19.0 |

## Stage Breakdown

L=1,048,576, K=2,048.

| Stage | Time (us) | Meaning |
|---|---:|---|
| sample (`hist`) | 4.5 | 4096 samples, three-level threshold |
| candidate scan (`collect`) | 5.9 | warp-aggregated full-row scan |
| arrival wait | 3.6 | cluster-level arrival + cluster barrier |
| refine | 5.1 | 24-bit delta + low-byte select + parallel emit |
| **total** | **19.0** | end-to-end |

Refine core: `select=2.34 us + emit=1.06 us = 3.4 us`; the chart value also
includes cluster entry/exit and final coordination.

<p align="center">
<img width="1100" alt="DistRadixTopK v2 stage profile" src="../../../benchmark/viz/topk/compare_k2048_L1048576_bs1_c8x14_against_grv.png" />
<br>
<em>DistRadixTopK v2 stage profile; GVR V2 is an H100/H800 reference.</em>
</p>

## Ablations via HAO

| Variant | Result | Decision |
|---|---|---|
| Full-histogram v2 front-end | 25.0 us | reference only |
| Sampled front-end (4096, 2.25x) | 19.0 us | adopted |
| Sampled 2048, 1.5x margin | 18.7 us @K=2048; 1815 us @K=512 | rejected (K=512 fallback) |
| Warp-only sample | 33.4 us | rejected (too little parallelism) |
| Per-block candidate regions | 28.3 us | rejected (compaction barrier) |
| Single-CTA refine | 7.5 us refine | superseded |
| 8-CTA all-gather refine | 8.7 us refine | superseded |
| 8-CTA replicated select + parallel emit | 3.4 us core | adopted |
| Remove per-call `cudaMemsetAsync` | 20.9 -> 18.9 us | adopted |

## Exactness

All reported shapes pass:

```text
maxdiff = 0.0
unique  = K
invalid = 0
```

The checks are repeated after six calls to exercise the scratch reset. Short rows
that make the sampled delta window too wide fall back to the generic few-pass
select over the same candidate slab; invalid candidate windows fall back to the
exact full-row single-CTA path.

## Notes

- The target deployment is a 1B-context indexer; the largest measured row is
  1,048,576 tokens.
- The candidate scan is bandwidth-bound: 4 MiB in about 5.9 us. Reaching 12 us
  requires a streaming selector that overlaps sampling and refinement with the
  scan.
- The default `fast_topk_v3` path is unchanged:
  `1048576  hist 20.1  multi8 63.4  v3 20.2  exact=True`.

## References

[Alabi-2012, Alabi] T. Alabi, J. D. Blanchard, B. Gordon, and R. Steinbach.
Fast K-selection algorithms for graphics processing units. *ACM JEA*, 2012.

[AIRTopK-2023, Zhang] Y. Zhang et al. Parallel Top-K Algorithms on GPU: A
Comprehensive Study and New Methods. *SC23*, 2023.

[DeepSeek-V3.2-2025] DeepSeek-AI. DeepSeek-V3.2 Technical Report, 2025.

[DeepSeek-V4-2026] DeepSeek-AI. DeepSeek-V4 Technical Report, 2026.

[DistRadixTopK-2026, L. Wang] L. Wang et al. Ultra Low Latency Distributed Radix
TopK Indexer Via NoC, 2026.
https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels

[DrTopK-2021, Gaihre] A. Gaihre et al. Dr. Top-k: Delegate-Centric Top-k on
GPUs, 2021.

[GVR-2026, Cheng] L. Cheng et al. Guess-Verify-Refine: Data-Aware Top-K for
Sparse-Attention Decoding on Blackwell via Temporal Correlation.
*arXiv:2604.22312*, 2026.

[GVR-V2-2026] NVIDIA TensorRT-LLM Team. GVR V2: Self-Sampling and
Multi-Thresholding for Faster Exact Top-K. *TensorRT-LLM Tech Blog*, 2026.

[RadiK-2024, Li] Z. Li et al. RadiK: Scalable and Optimized GPU-Parallel Radix
Top-K Selection. *ICS*, 2024.

[SGLang-2024, Zheng] L. Zheng et al. SGLang: Efficient Execution of Structured
Language Model Programs. *NeurIPS*, 2024.

[SGLang-fast-topk-v2-2024] SGLang Team. `fast_topk_v2`: SGLang's k=2048 top-k
operator. https://github.com/sgl-project/sglang, 2024.

[Shanbhag-2018, Shanbhag] A. Shanbhag, H. Pirk, and S. Madden. Efficient Top-K
Query Processing on Massively Parallel Hardware. *SIGMOD*, 2018.

## Citation

If you use this codebase, or otherwise find our work valuable, please cite
DistRadixTopK2026 and our pending paper for V2 :

```bibtex
@misc{DistRadixTopK2026,
  title   = {Ultra Low Latency Distributed Radix TopK Indexer Via NoC},
  author  = {LEI WANG, Hao Gu, Hui Guo, Bei Liu, Dongjie Zou, Mingzhe Zheng,
             Sirui Han, Wei Xue, Qifeng Chen, Yike Guo},
  year    = {2026},
  url     = {https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels}
}
```
