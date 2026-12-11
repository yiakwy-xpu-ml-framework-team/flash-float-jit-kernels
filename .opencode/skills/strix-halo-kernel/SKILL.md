---
name: strix-halo-kernel
description: AMD Strix Halo / gfx1151 top-k kernel engineering. Use when editing or benchmarking jit_kernel/csrc/topk_indexer/strix_halo/**, when a ROCm top-k result is slower than SGLang fast_topk_v2 or DGX Spark reference, when choosing the small-L vs large-L dispatch, or when adding a row-split / persistent-barrier path on a device without clusters, NoC, or cooperative launch.
---

# Strix Halo / gfx1151 top-k

Read `jit_kernel/csrc/topk_indexer/strix_halo/README.md` first; it is the
measured design record. This skill is the short operational checklist.

## Hardware facts

- RDNA3.5, wave32 (`gfx1151`), 64 KiB LDS per CU.
- No thread-block clusters, no DSMEM/NoC, no cooperative launch. A software
  grid barrier wedges WSL's paravirtual GPU; use kernel boundaries or a
  last-block handshake, never a grid spin across launches.
- `rocminfo` reports 40 CUs on this box, but `hipGetDeviceProperties` /
  `device_sm_count()` report **20**. All policies use `device_sm_count()`.
  1024 threads + 48 KiB LDS is one CTA per CU.
- WSL launch cost is tens of microseconds; one launch is materially better
  than two for small shapes.

## Dispatch matrix

```text
k=512/1024 unsorted, B<=4, L>=65536     -> split design B
k=512/1024 unsorted, 5<=B<=8, L>=120000 -> split design C
k=512/1024 sorted or short rows         -> top_small_k_fb.cuh, one CTA/row
k=2048 unsorted, B<=4, L>=65536         -> split design B
k=2048 unsorted, 5<=B<=8, L>=120000     -> split design C
k=2048 other supported shapes           -> top_small_k_fb.cuh, one CTA/row
unsupported / sorted k=2048             ->  3-stage (then declined) 
```

**Split design B** refers to **amdgpu::split_kv_resident_kernel<TopK>** in 
device side and **amdgpu::launch_split_kv_t<TopK>** in host side, while 
**split design C** refers to **amdgpu::split_kv_hist_kernel** and 
**amdgpu::split_kv_scatter_kernel<TopK>** in device side with the launch
inteface entry. They are defined in **topk_harnessed_fb.cuh**:

```text
fast_topk_v3
  -> topk_indexer_radix.cu
       if (!sorted && amdgpu::use_split_kv(topk, B, L))
           return false;                         
  -> amdgpu::fast_topk_split_kv(...)              :1339
       -> amdgpu::launch_split_kv(topk, ...)      :1324
          -> amdgpu::launch_split_kv_t<TopK>(...) :1248
             |
             +-- design B:
             |     split_kv_resident_kernel<TopK>
             |       <<<nblocks, kSplitThreads, nsmem, stream>>>
             |       (params, w, S, values_out)
             |       :1073 / launch at :1285
             |
             +-- design C:
                   split_kv_hist_kernel<TopK>
                   split_kv_scatter_kernel<TopK>
```

`fast_topk_split_kv` returns `true` only when the split wrote indices 
**and** values; otherwise the Python layer gathers values for the legacy path.

Single-CTA is the right choice for:

```text
- L<=topk identity
- B=1 L<=16384: portable short-row kernel first
- sorted k=512/1024 (bitonic)
- unsorted k=512/1024: B>8, or B<=4 L<65536, or 5<=B<=8 L<120000
- unsorted k=2048:     B>8, or L<65536
```

The **top_small_k.cuh**'s portable short-row kernel cache keys on LDS andneeds 
more than 144KB LDS. This exeeds capacity (cap) of 64 KiB in gfx1151.

The AMD small k kernel fallback launches 1 CTA per row (grid size is B) without
split kv :

```text
fast_topk_v3
  -> fast_topk (C++ interface)
     -> try_launch_fused_small_k
          gate: 1 <= B <= 32, 0 < L <= 200000
                topk in {512,1024,2048}

          if (!sorted && amdgpu::use_split_kv(topk,B,L))
              return false                      # fb split_kv

          if (B == 1 && L <= SMALL_K_MAX_L == 16384
              && topk in {512,1024})
              -> launch_topk_kernel_small_k<TopK,Sorted>
                   -> topk_kernel_small_k<TopK,Sorted>   # top_small_k.cuh
                 SUCC -> return true
                 FAIL（LDS limited / block）-> try fb

          -> amdgpu::fast_topk_small_k_fb(...)
               -> launch_topk_small_k_fb<TopK,Sorted>
                    -> topk_small_k_fb_kernel<TopK,Sorted>
                         <<<B, kSmallKFbThreads=1024, 48KiB>>>
                       -> topk_small_k_fb_body<TopK,Sorted> 
```


Split covers unsorted long few-row shapes (`B<=4 L>=65536`, `5<=B<=8
L>=120000`). `B=4 L=65536` is marginal (1.03-1.09x); `B=8 L=65536` stays
single-CTA, `B=8 L>=120000` uses design C.

## Small-k unified body

One template for every k; `if constexpr` only for sizing and the sorted
epilogue.

1. `L <= TopK`: `naive_topk_cuda`; `Sorted` adds `bitonic_sort_u64<TopK>`.
2. `float4` scan + scalar prologue/tail.
3. 12-bit coarse key `ordered_float(v) >> 20`, 4096 LDS bins.
4. 256 bucket sums -> 256-bin suffix -> 16-bin sub-suffix.
5. Collect: winners to `out`; packed `(key,index)` u64 candidates. LDS cap
   3072; only `p >= CAP` writes the per-row `g_row` spill.
6. Three residual rounds (bits 19..12, 11..4, 3..0), next histogram fused into
   the filter pass, `rem >= nn` early exit, exact tie tail.
7. `Sorted`: in-kernel bitonic (k<=1024); k=2048 sorted is refused.

Do not reintroduce a second body. The measured alternatives are documented in
the file header and README:

- 8-bit fp16 / 256 bins / 4 rounds: loses 5-30% for k=512/1024; only a few
  sorted short rows win 2-5%.
- 32 x 256 wave-private histogram: worse than one 4096-bin copy once the key
  is 12-bit.
- u32 index + `score[idx]` gather: refine ~20.5k -> ~9.1k ticks when replaced
  by packed keys.
- unconditional `g_row` writes: costs HBM traffic; write only the overflow.

Shape caveat: `B>1, L<=4096` is 8-11% slower than the old 256-bin path because
the 12-bit prologue is fixed-cost heavy. `B=1, L=1024` is ~10 us and a
5-iteration burst can jitter 0.011-0.020 ms; benchmark with `--iters 100+`.

## Row split (k=2048)

Design B (one launch) uses a per-row generation barrier and is enabled only
when `B*S <= hipOccupancyMaxActiveBlocksPerMultiprocessor * sm_count`.
Design C (two launches) uses a last-block handshake:

```text
hist slice -> global ghist -> __threadfence -> done1; last block threshold
scatter slice -> out + packed spill -> __threadfence -> done2; last block refine
```

Policy:

```text
S = clamp(budget / B, 1, 20)
budget = sms        for B <= 4
budget = 1.6 * sms  for 5 <= B <= 8   # 32 blocks measured best at B=8
```

Design C is safe above residency (B*S may exceed CU count); design B is not.
Do not enable the spin path without the occupancy gate.

`split_kv` is templated on `TopK` and serves 512/1024/2048.  At B=1
L=200000 k=512 the split dropped 35.5 us -> 17.9 us with S=20; the k=512
profile shows SM0-SM3 totals.  Sorted k=512/1024 remains on the small-k
bitonic path.

## Benchmark / profile workflow

```bash
# correctness
python benchmark/bench_strix_halo_topk.py --correctness-only   # 1756 cases
TOPK_SKIP_PERF=1 python benchmark/bench_topk.py                # 672 cases

# focused perf (small L needs many iterations)
python benchmark/bench_strix_halo_topk.py --bench-only \
  --bs 1,2,4,8,16,32 --seq-lens 16384,65536,184832,200000 \
  --ks 512,1024,2048 --dist gaussian --iters 100

# Perfetto timeline + PNG (traced body, block 0 = SM0)
python benchmark/viz/topk/profile_amd_strix_halo.py \
  --B 1 --L 200000 --k 2048 --dist gaussian
# -> benchmark/viz/topk/amd_compare_k2048_L200000_bs1.{json,html,png}
```

The profiler compiles `benchmark/viz/topk/topk_indexer_radix_traced.cu` with
`TOPK_STAGE_TRACE=1`; blocks 0..7 record clock64() into a device buffer and the
host copies it through `trace_read`. The timeline shows SM0-SM3 totals and the
SM0 detail (hist, scan, histogram, threshold, collect, refine rounds, tail).
The general Perfetto/PNG workflow is in
`.opencode/skills/stage-timeline-profiler/SKILL.md`.

## Rejected ideas (do not retry without new evidence)

- Global 8-bit bin cache for the split scatter: median 0.89x, hist +24%,
  scatter +9.5%. The row is L2/Infinity-Cache resident; scatter is
  atomic/latency-bound.
- Per-block staging + last-block gather: neutral at B=8, 0.63-0.86x at B=1/2.
- Design B at B=8: only 16 resident blocks; slower than C's 32 blocks.
- 8-bit fp16 coarse as the default: loses broadly; keep it as a probe.

## Files

- `jit_kernel/csrc/topk_indexer/strix_halo/top_small_k_fb.cuh` — unified body.
- `jit_kernel/csrc/topk_indexer/strix_halo/topk_harnessed_fb.cuh` — split.
- `jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu` — dispatch.
- `jit_kernel/topk_indexer.py` — Python gate + JIT header hash.
- `benchmark/viz/topk/profile_amd_strix_halo.py` — timeline.
