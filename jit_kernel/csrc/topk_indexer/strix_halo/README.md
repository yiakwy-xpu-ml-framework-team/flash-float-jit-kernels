# Strix Halo / gfx1151 top-k: AMD optimization and dispatch analysis

Device: AMD Radeon 8060S (`gfx1151`, RDNA3.5, wave32), ROCm 7.2, WSL GPU-PV.
Scope: `fast_topk_v3` for `k = 512/1024/2048`, `1 <= B <= 32`, `L <= 200000`.

This note records the final two-path design, the alternatives that were measured,
and the shape policy. The code is the source of truth; the numbers below are
representative interleaved-burst medians from this box.

## TL;DR

| shape | path | file / entry |
|---|---|---|
| `k=512/1024/2048 unsorted`, `B<=4`, `L>=65536` | row split, design B (one launch, resident) | `topk_harnessed_fb.cuh` |
| `k=512/1024/2048 unsorted`, `5<=B<=8`, `L>=120000` | row split, design C (two launches, last-block) | `topk_harnessed_fb.cuh` |
| `k=512/1024` sorted, or unsorted below the split thresholds | one CTA/row, 12-bit unified body | `top_small_k_fb.cuh` |
| `k=2048` unsorted below the split thresholds / `B>8` | one CTA/row, 12-bit unified body | `top_small_k_fb.cuh` |
| unsupported shape / `k=2048 sorted` | 3-stage (sorted is then declined by the adapter) | `topk_harnessed_fb.cuh::fast_topk_split_kv` |

Dispatch order in `topk_indexer_radix.cu`:

```text
try_launch_fused_small_k
  |  long-row split shape -> return false
  |  otherwise          -> topk_small_k / top_small_k_fb
  v
amdgpu::fast_topk_split_kv(params, B, topk, L, stream, values, sorted)
  |  long-row split shape -> split_kv (B or C)
  |  otherwise          -> 3-stage
```

`fast_topk_split_kv` is the only harnessed entry point. It returns `true` when
the split wrote indices and values; the Python layer then skips its compatibility
`torch.gather`. The 3-stage returns `false` and keeps the old gather.

## Hardware constraints

- **No thread-block clusters / NoC**: the CUDA `topk_harnessed.cuh` path cannot
  run. There is no DSMEM and no cluster-wide barrier.
- **No cooperative launch**: `hipDeviceAttributeCooperativeLaunch = 0`; a
  software grid barrier wedges WSL's paravirtual GPU, so the harnessed path
  uses kernel boundaries plus a last-block handshake, never a grid spin.
- **64 KiB LDS per CU**: the short-row `top_small_k.cuh` needs ~144 KiB at
  L=16384 and does not fit; the long-row kernels keep 48 KiB dynamic.
- **CU count mismatch**: `rocminfo` reports 40 CUs, but
  `hipGetDeviceProperties` / `cudaDeviceGetAttribute` report 20 on this WSL
  stack. All policies use `device_sm_count()` (20), never `rocminfo`.
- **WSL launch cost** is tens of microseconds per submission; one launch is
  materially better than two for small shapes.

## 1. Small-k unified body (`top_small_k_fb.cuh`)

One template body for every k:

```cpp
template <int TopK, bool Sorted>
__device__ __forceinline__ void topk_small_k_fb_body(...);
```

Stages:

1. **Short row / sorted**: `L <= TopK` uses `naive_topk_cuda`; `Sorted` uses
   `bitonic_sort_u64<TopK>`. k=2048 sorted is declined because `2048 > blockDim`.
2. **Scan**: `float4` body with a scalar prologue/tail; shared by the histogram
   and collect passes.
3. **Coarse key**: `ordered_float(v) >> 20` (sign + 8 exponent + 3 mantissa
   bits), 4096 LDS bins.
4. **Threshold**: 256 bucket sums -> one-wave 256-bin suffix -> 16-bin suffix
   inside the threshold bucket.
5. **Collect**: winners go straight to `out`; the boundary bucket is kept as
   packed `(ordered_key << 32) | index` u64 candidates. The first 3072 stay in
   LDS (2 x 3072 x 8 B = 48 KiB); the overflow goes to the per-row `g_row`
   spill and refine reads it directly.
6. **Refine**: bits 19..12, 11..4 (radix 256), 3..0 (radix 16). The next
   round's histogram is accumulated by the current filter pass; `rem >= nn`
   emits the rest and exits. Exact 32-bit ties fill the last slots.
7. **Epilogue**: unsorted writes values; sorted uses the in-kernel bitonic.

`if constexpr` is only used for sizing and the sorted/unsorted epilogue; there
is no second algorithm body.

### Alternatives measured

| stage | default | alternative | result |
|---|---|---|---|
| coarse key | 12-bit int, 4096 bins, 3 rounds | 8-bit fp16 top byte, 256 bins, 4 rounds | 12-bit wins 5-30% for k=512/1024 (median 1.05-1.10x, up to 1.42x), neutral-to-faster for k=2048 |
| histogram | 1 x 4096 + plain LDS atomic | 32 x 256 wave-private + cross-wave reduction | 4096 single copy is faster once the key is 12-bit; the 32-copy layout was for 8-bit collisions |
| candidates | packed u64 in LDS | u32 index + `score[idx]` gather per round | packed keys remove the random gather; focused trace ~20.5k -> ~9.1k refine ticks at B=1 L=65536 |
| overflow | write `g_row` only when `n > 3072` | write every candidate to `g_row` | the old unconditional write cost HBM traffic; values/residual rows improved 1.3-1.4x |
| sorted | in-kernel bitonic (k<=1024) | host `torch.sort` | no host sort; k=2048 remains unsupported |

**Shape note.** On very short rows (`B>1`, `L<=4096`) the 12-bit prologue
(4096-bin init + 2-level 256+16 threshold) is 8-11% slower than the old 256-bin
path. The per-element savings take over by `L>=16384` and dominate at
`L>=65536`. A `B=1, L=1024` row is ~10 us and a 5-iteration burst can jitter
between 0.011 and 0.020 ms; use `--iters 100` or more for those rows. If
small-L many-row becomes important, add a compile-time small-L variant
(8-bit coarse) or extend the portable short-row kernel to B>1; do not change
the long-row default.

### Bitonic sort (sorted k=512/1024)

`topk_common::bitonic_sort_u64<TopK>` is a shared-memory bitonic sorting
network [4].  The selected pairs are packed as

```cpp
// descending score == ascending packed u64
s_sort[tx] = (static_cast<uint64_t>(~ordered_float(score[idx])) << 32) |
             static_cast<uint32_t>(idx);
topk_common::bitonic_sort_u64<TopK>(s_sort);
```

so a single in-CTA network orders the top-k ready for the caller, without a host
`torch.sort` or a second gather.  It is used for sorted `k=512/1024`; `k=2048`
sorted is declined because the bitonic block would need 2048 threads and the CTA
is 1024.

Production case: SGLang YuE2's sampler reaches this path through
`sglang/srt/models/yue2/fastpath.py` -> `sglang/kernels/ops/fast_topk_amdgpu.py`
-> `fast_topk_v3(sorted=True)`.  The adapter returns the bitonic-sorted indices
and the raw values written by the same kernel.

## 2. Large-L row split (`topk_harnessed_fb.cuh`)

SGLang's ROCm `fast_topk_v2` row split maps naturally onto the existing
harnessed stages. Three designs were implemented and measured:

| design | launches | mechanism | use |
|---|---|---|---|
| A | 3-4 | hist -> threshold -> scatter -> refine kernels | safe reference |
| B | 1 | per-row generation barrier, all blocks resident | default for B<=4 |
| C | 2 | last-block handshake [3], no spin | default for B=8 long rows |

### Design C (default for B=8 long rows)

```text
kernel 1: grid(B,S)
  block slice histogram -> atomicAdd to per-row ghist
  __threadfence + done1
  last block: 2-level threshold -> gth/gabove, clear ghist/done1

kernel 2: grid(B,S)
  block slice scatter -> winners to out (global cursor), packed candidates to g_cand
  __threadfence + done2
  last block: refine candidates (LDS if <=3072, else global), write values,
              reset fill/cand_n/done2
```

No spin, no residency requirement; `B*S` may exceed the CU count (32 blocks at
B=8 L=120000).  The `__threadfence` + atomic-counter last-block pattern follows
the CUDA `threadFenceReduction` sample [3].  Correctness relies on the fence
before `done` and the `old == S-1` last-block rule. The candidate spill is exact (`n <= L <= width`,
`n > 3072` refines in global with `cap = width`).

### Design B (one launch, B<=4)

The same phases in one kernel with a per-row generation barrier.  Design B is
our own adaptation; only the last-block pattern in design C is borrowed [3].
It is enabled automatically for `B<=4` only when
`B*S <= hipOccupancyMaxActiveBlocksPerMultiprocessor * sm_count`; otherwise it
falls back to C. The gate is load-bearing: 1024 threads + 48 KiB LDS is one CTA
per CU, so B=8/S=4 (32 blocks) cannot use the spin path. When the slice fits,
design B also keeps the 12-bit bins in LDS across the barrier, so scatter does
not re-read the row.

Env `FLASH_FLOAT_TOPK_SPLIT_SPIN=-1|0|1`: `-1` auto (B<=4), `0` force C,
`1` attempt B (still residency-gated).

### Split heuristic

```text
sms = device_sm_count()                      # 20, not rocminfo's 40
S = clamp(budget / B, 1, 20)
budget = sms        for B <= 4
budget = 1.6 * sms  for 5 <= B <= 8          # 32 blocks measured best at B=8
```

Policy:

```text
B <= 4  && L >= 65536    -> split (B, one launch)
5..8    && L >= 120000   -> split (C, two launches)
otherwise                -> single-CTA small-k
```

`S=20/10/5` for B=1/2/4 at L>=65536; `S=4` for B=8 at L>=120000. Design C is
safe for 32 blocks; design B is not attempted above the residency limit.

### Single-CTA vs split workload table

Single CTA (unified small-k) is the right choice for:

```text
sorted k=512/1024 (any supported L)       # bitonic epilogue
unsorted k=512/1024:
  B > 8                                   # split policy max_b=8
  B <= 4 and L < 65536
  5 <= B <= 8 and L < 120000
unsorted k=2048:
  B > 8
  L < 65536
L <= topk (identity)
B=1 L <= 16384: portable short-row kernel first, unified body if it does not fit
k not in {512,1024,2048}: 3-stage, not this single-CTA path
```

Split is the right choice for:

```text
unsorted k=512/1024/2048:
  B <= 4 and L >= 65536          -> design B, S = sms/B
  5 <= B <= 8 and L >= 120000    -> design C, S = 1.6*sms/B
```

Marginal row: `B=4, L=65536` is only 1.03-1.09x for the split; the default still
splits, but single-CTA is defensible if minimizing kernel variants matters.
`B=8, L=65536` stays single-CTA; `B=8, L=120000+` uses design C.

### Row-split numbers (representative, ms)

| B | L | dist | single-CTA | split | v2 |
|---|---:|---|---:|---:|---:|
| 1 | 65536 | gaussian | 0.0216 | **0.0166** (B) | 0.0267 |
| 2 | 120000 | gaussian | 0.0323 | **0.0228** (B) | 0.0331 |
| 4 | 120000 | sparse | 0.0342 | **0.0236** (B) | 0.0361 |
| 8 | 120000 | sparse | 0.0365 | **0.0302** (C) | 0.0366 |
| 8 | 200000 | gaussian | 0.0460 | **0.0414** (C) | 0.0545 |

At B=8/L=120000 the best C is 0.030-0.039, i.e. 0.62-0.81x of the DGX Spark
harnessed number (0.02413). The remaining gap is the second streaming pass and
the 2-launch boundary, not instruction throughput.

## 3. Performance summary

Small-k, B=1, `bench_strix_halo_topk.py` (torch / 3-stage / ours):

| L | k | dist | torch | 3stage | ours | torch/ours |
|---:|---:|---|---:|---:|---:|---:|
| 184832 | 2048 | gaussian | 0.2813 | 0.0950 | 0.0208 | 13.5x |
| 184832 | 2048 | logits | 0.2880 | 0.0272 | 0.0184 | 15.7x |
| 200000 | 2048 | gaussian | 0.3022 | 0.0990 | 0.0187 | 16.1x |
| 200000 | 2048 | logits | 0.2980 | 0.0279 | 0.0218 | 13.7x |
| 200000 | 512 | gaussian | 0.3069 | 0.0778 | 0.0439 | 7.0x |
| 200000 | 1024 | gaussian | 0.3050 | 0.0692 | 0.0424 | 7.2x |

Against SGLang's ROCm `fast_topk_v2` the split path is 1.2-1.9x faster at the
shapes where it is selected. Against the 3-stage fallback the same rows are
~5x faster for k=2048.

Measurement notes:

- Interleaved bursts, median of several samples; values off unless stated.
- Small L is launch/latency dominated; use `iters >= 100` for `L <= 16384`,
  otherwise a 5-iteration run can swing 1.15x-1.8x on the same code.
- The JIT hashes all `.cu/.cuh/.hip/.h` under `topk_indexer` into
  `FLASH_FLOAT_TOPK_SRC_HASH`; if a local cache looks stale, point
  `TVM_FFI_CACHE_DIR` at a fresh directory.

## 4. Rejected / negative results

These were implemented, measured, and are intentionally not on the default path.

| idea | result | reason |
|---|---|---|
| global 8-bit bin cache for the split scatter | median `cache/C = 0.89`, hist +24%, scatter +9.5% | row is L2/Infinity-Cache resident; scatter is atomic/latency-bound; the cache write costs more than the float re-read saves |
| per-block staging + last-block gather | neutral at B=8, 0.63-0.86x at B=1/2 | the serial gather cancels the removed global atomics |
| design B for B=8 | slower (0.0428 vs 0.0335 at L=120000) | only 16 blocks resident; C's 32 blocks win |
| 8-bit fp16 coarse for all k | wins a few B=1/B=8 sorted short rows by 2-5%, loses 5-30% elsewhere | 12-bit + packed candidates is the better default |
| two bodies (generic 8-bit + 2048 12-bit) | one launch but two algorithms | replaced by the unified 12-bit body; the retired ref header is probe-only |

## 5. Files

```text
jit_kernel/csrc/topk_indexer/strix_halo/top_small_k_fb.cuh
  unified 12-bit small-k body, one kernel/launcher, sorted epilogue, LDS/global
  candidate policy; documents the 8-bit alternatives in comments.

jit_kernel/csrc/topk_indexer/strix_halo/topk_harnessed_fb.cuh
  split_kv helpers: workspace, design C (default), design B (resident only),
  shape policy, 3-stage fallback. Host entry fast_topk_split_kv.

jit_kernel/csrc/topk_indexer/strix_halo/topk_stage_trace.cuh
  Optional TOPK_STAGE_TRACE device buffer used by the Perfetto profiler.

jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu
  dispatch: try_launch_fused_small_k -> fast_topk_split_kv.

jit_kernel/topk_indexer.py
  Python API, shape gate, TVM-FFI/torch binding, header source hash.
```

Env knobs (A/B and debugging; defaults are the measured policy):

```text
FLASH_FLOAT_TOPK_SPLIT=0|1               # unsorted long-row split, default 1
FLASH_FLOAT_TOPK_SPLIT_MIN_L=65536       # B <= 4 threshold
FLASH_FLOAT_TOPK_SPLIT_MIN_L_WIDE=120000 # B >= 5 threshold
FLASH_FLOAT_TOPK_SPLIT_MAX_B=8
FLASH_FLOAT_TOPK_SPLIT_S=0               # 0 = policy (clamp(sms/B,1,20))
FLASH_FLOAT_TOPK_SPLIT_SPIN=-1|0|1       # -1 auto, 0 = C, 1 = try B
FLASH_FLOAT_TOPK_SPLIT_DEBUG=0|1
FLASH_FLOAT_TOPK_SMALL_K_CTA=0|1         # portable short-row kernel
TOPK_SMALLK_LDS_CAP / TOPK_2048_LDS_CAP # candidate cap, default 3072
```

## 6. Profiling timeline (Perfetto + PNG)

`benchmark/viz/topk/profile_amd_strix_halo.py` builds a traced copy of the
production TU (`topk_indexer_radix_traced.cu`, `TOPK_STAGE_TRACE=1`), measures
torch.topk / SGLang `fast_topk_v2` / our kernel, and samples blocks 0..7
(SM0-SM3 are shown). It writes:

```text
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.json   # Chrome/Perfetto trace
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.html   # Perfetto UI wrapper
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.png    # same timeline as an image
```

Run:

```bash
python benchmark/viz/topk/profile_amd_strix_halo.py \
  --B 1 --L 200000 --k 2048 --dist gaussian
```

The timeline has a totals panel (torch, SGLang `fast_topk_v2`, SM0-SM3) and a zoomed SM0
panel with `histogram` (coarse full-row + r0 candidates), `barrier` (both
row barriers), `scan` (bucket sums + 256-bin suffix), `threshold`
(coarse16/r0/r1/r2), `collect`, `cand_load`, `refine` (r0/r1/r2) and `tail`.  `barrier` groups both `row_barrier_gen` waits for all split blocks.
`histogram` groups two different passes: the coarse `hist` is the full-row
4096-bin pass; the residual `histogram` is the 256-bin r0 pass over the
boundary candidates (r1/r2 are fused into the preceding refine pass).  `scan`
is the cumulative bucket/suffix scan over the coarse histogram; it is not a
histogram pass.  `cand_load` is the owner's `g_row -> LDS` candidate copy plus
the zeroed residual histogram.

The unified small-k path (`k=512/1024`) is instrumented with the slots
`0 total, 1-2 histogram, 2-3 scan, 3-4 threshold, 5-6 collect (includes the
fused r0 histogram), 9..15 refine r0/r1/r2, 16-17 tail, 18-19 sort,
23 total`.  It has no split barriers or `cand_load`; the profiler detects the
path from slots 7/8 and draws `collect(+r0 hist)` as one bar.  This is what
gives the k=512 V4.1 profile its stage tracks. The JSON also carries per-SM
hist/scan/collect tracks.  `fast_topk_v2` is SGLang's k=2048 AOT operator;
`deepseek_v4_topk_transform_512` is DeepSeek V4's separate k<=1024 paged
operator.  V4 is integrated into SGLang's `sgl_kernel` but is a different
path/function, not a `fast_topk_v2` variant; it is selected for `k<=1024`
profiles.  The stage timestamps come from a device buffer
(`strix_halo/topk_stage_trace.cuh`), not device printf: printf flushes at process exit and
would not survive an in-process read, while the buffer is copied through the
exported `trace_read` entry. r1/r2 candidate histograms are fused into the
preceding refine pass, so the histogram track normally has only r0.

## 7. Known limitations / next

- `B>1, L<=4096`: known **~12%** slower than our preivous monotonic 256-bin path. 
  A small-L variant or a B>1 short-row kernel is the clean fix; it does not 
  affect the long-row default.
- `k=512/1024` long rows now use the same row split as k=2048 (unsorted only):
  `B<=4 && L>=65536`, `5<=B<=8 && L>=120000`, `S=clamp(sms/B,1,20)`.  At
  B=1 L=200000 k=512 this moved 35.5 us -> 17.9 us (design B, S=20); the k=512
  profile now shows SM0-SM3 totals.  Sorted k=512/1024 stays on the small-k
  bitonic path.  The measured range is 1.03-2.18x over the single-CTA path.
- `B=8, L~120000`: 0.62-0.81x of DGX Spark. The gap is the second streaming pass,
  the 2-launch boundary, and 20-CU occupancy; the global bin cache and staging
  experiments did not close it.
- `k=2048 sorted` is unsupported by design (bitonic needs 2048 threads; CTA is
  1024). The host declines it and the adapter raises.
- Ties: comparisons against `torch.topk` use value-multiset equality when
  exact float32 ties make the index order ambiguous.


## References

[1] SGLang Team, ROCm `fast_topk_v2` implementation:
`python/sglang/kernels/aot/csrc/elementwise/topk.hip` and
`python/sglang/kernels/aot/include/hip/dsa_topk_coop.cuh` (Apache-2.0).
Used for the 12-bit monotonic key, 12-bit + optional 4-bit coarse histogram,
and the exact tie-refinement shape.

[2] vLLM, `csrc/libtorch_stable/cooperative_topk.cuh`, as credited by
SGLang's `dsa_topk_coop.cuh`; source of the coarse-histogram / ties / radix
selection shape.

[3] NVIDIA CUDA Samples, `Samples/6_Performance/reduction/threadFenceReduction`;
source of the `__threadfence` + atomic-counter last-block pattern used by
design C.

[4] K. E. Batcher, "Sorting networks and their applications," AFIPS Spring
Joint Computer Conference, 1968; source of the bitonic sorting network used by
`topk_common::bitonic_sort_u64`.
