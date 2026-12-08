# Distributed radix top-k trace

The production algorithm and the instrumented trace probe are separate files:

```text
jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu        # production ladder + sampled kernels
benchmark/viz/topk/topk_indexer_radix_trace.cu            # %globaltimer trace probe
benchmark/viz/topk/gen_dist_radix_topk_trace.py           # Perfetto + PNG renderer
benchmark/bench_topk_gvr.py                               # GVR vs ladder / 14x8 / 7x16
```

`fast_topk_v3` auto-selects the **16-bit ladder** path for B=1, L>=65536,
contiguous float32, uniform lengths, sm90+ and no `row_starts`; other shapes
keep the legacy exact path.  Pass `sample_mode="ladder"` to force it, or
`cluster_size=8` / `cluster_size=16` to force the older sampled multi-cluster
path:

```python
out = fast_topk_v3(score, lengths, topk, sample_mode="ladder")
```

## Ladder path

The ladder path is a single plain kernel:

1. Every CTA reads the same 4K-float global stride sample (128 blocks of 32
   floats; the 16 KB sample fits in L2) and builds a 256-bin top-byte
   histogram.
2. Two more 256-bin histograms refine the high rung to 24 bits
   (`tau_hi24`, sample target 1.5xK).
3. All CTAs stream their chunk once with float4 loads.  Candidates
   `key >= tau_hi24` are appended to a **global compact slab** with a
   warp-aggregated cursor (no per-CTA copy).  If the high rung has fewer than
   K candidates the host falls back to the legacy exact path.
4. A packed u64 arrival word elects the last CTA; it selects exact top-K
   from the contiguous slab with a 24-bit delta histogram plus one low-byte
   pass at L>=512K (16-bit delta + low16 passes below that).
5. The last CTA writes the original indices.  Other CTAs exit; there is no
   cluster, NoC, cooperative launch, or global barrier.

At L=1M, B=1, K=2048, GPU 0 of a shared 114-SM H100 PCIe, the end-to-end
CUDA-event median is:

| path | end-to-end |
|---|---:|
| torch.topk | 319.8 us |
| **fast_topk_v3 ladder** | **21.3 us** (isolated 20.9-21.6 us) |
| fast_topk_v3 14x8 sampled cluster | 193.6 us |
| fast_topk_v3 7x16 sampled cluster | 175.9 us |
| GVR V2 | 16.0 us |

All four are exact (`maxdiff=0`, `unique=K`).  The ladder path is about 12x
faster than `torch.topk` in the same run and 1.37x slower than GVR V2 on this
shared GPU.  The same-kernel isolated steady state is 20.9-21.6 us; the table
value is from the same run as the GVR column.

## CUDA Graph / launch overhead

The tall Gantt chart of the old four-kernel path shows two ~8-9 us waits between
`hist -> threshold` and `threshold -> collect`.  Those are kernel-boundary
launch/scheduling gaps; for that path CUDA Graph is the only practical way to
remove them.  However, the four-kernel phase sum is already about 39 us, so a
graph replay would only bring the 2.3 ms eager path to roughly 40 us -- still
well behind GVR V2.

For the single-kernel ladder path there is no inter-kernel gap.  Measured on
the same GPU, CUDA Graph replay changed 38.19 us to 37.53 us (about 0.66 us),
so launch overhead is not the remaining bottleneck.  The remaining gap is
inside the kernel: sample+ladder, the last-CTA compaction/fence, and the exact
radix refine.

## Old sampled multi-cluster path

`cluster_size=8` / `cluster_size=16` still forces the in-kernel NoC sampled
path.  It builds a per-CTA 4096-bin (12-bit ordered fp16) sample histogram,
reduces it across the cluster with NoC, streams candidates once, and runs a
32-bit radix select in the last cluster.  It is kept as a control and for
dedicated GPUs where 8-CTA cluster co-residency is affordable; on the shared
GPU it is 6-8x slower than the ladder path.

## Render

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark/viz/topk/gen_dist_radix_topk_trace.py \
    --C 8 --L 1048576 --gvr-us 16.0
```

This writes:

```text
compare_k2048_L1048576_bs1_c8x14_against_grv.json
compare_k2048_L1048576_bs1_c8x14_against_grv.html
compare_k2048_L1048576_bs1_c8x14_against_grv.png
```

The `.html` opens the trace in <https://ui.perfetto.dev>; the `.json` can be
opened directly there.  The PNG is the tall Gantt chart: GVR total on top, then
one group per SM (SM0–SM7), each with a total bar, stage bars, and wait gaps.
The legend is top-right; x is time since kernel start.

The fast total bar is the observed wall-clock span (first stage start to last
stage end).  It includes inter-kernel and launch gaps, which show up as a
single `wait` lane per SM; a gap is split around the global `thr_scan` so the
two launch gaps are visible separately.  On a heavily shared GPU these gaps
can be ~8 us each, which makes the wall-span total much longer than the sum of
the active phases.  The title prints the SM0 active-phase sum; the phase-mean
benchmark column is the analogous per-phase mean and is therefore smaller.
GVR V2 exposes only total kernel/Event time, so its row is total-only; per-SM
GVR stage timestamps would need separate kernel instrumentation.  The trace
probe ends at `coll_scan`; the production exact-selection kernel is a fourth
launch and is not drawn in this chart.

`--gvr-us` is the measured GVR total; pass the value from
`benchmark/bench_topk_gvr.py` for the current run.

## Ladder Phase 1 + exact refine Phase 2

The opt-in refine path is now in the production source:

```python
fast_topk_v3(..., sample_mode="ladder_cluster", ladder_refine_ctas=4)
```

or directly:

```python
fast_topk_ladder_cluster(score, lengths, topk, refine_ctas=4)
```

Phase 1 is the same 114-CTA plain ladder kernel (`phase=1`) and writes the
high-only slab plus per-CTA counts.  Phase 2 is a templated exact refine:

- `refine_ctas=1`: one plain CTA, `__syncthreads`; works on every sm90 host.
  This is the local correctness probe.
- `refine_ctas=4`: four-CTA cluster with `cluster.sync()` and a global
  histogram reduction; intended for a host that can co-schedule four CTAs.

Both are exact on the 1M/K=2048 test (`maxdiff=0`, `unique=2048`).  On an idle
H100 PCIe, Phase 1 + `refine_ctas=1` measures 44.9 us and Phase 1 +
`refine_ctas=4` measures 45.5 us.  The four-CTA variant is correct but not
faster: cluster barriers and the two-kernel boundary dominate.  A chained
plain-CTA Phase 2 + CUDA Graph was also exact but measured 37.8 us.

On the shared GPUs (0-3, 5-7 under continuous load) even a minimal 4-CTA
cluster or 4-CTA cooperative kernel times out; only the newly-idle GPU 4
allowed the cluster path to run.  GVR V2 is unaffected because it uses
`cluster=1`: each CTA can fill any single free SM.

The default `fast_topk_v3` path remains the single-kernel `cluster=1` ladder
(22-25 us on the shared benchmark, 27 us on an idle low-clock GPU).  The 13 us
target is therefore still open: the landed cluster refine is a correctness-
complete path for a cluster-capable host, not yet a 13 us result.

## Stage names vs the original algorithm

| ladder stage | old trace / production stage |
|---|---|
| `sample` | `hist_init` + `hist_scan` (the 4K global sample histogram) |
| `ladder` | `hist_reduce` + `thr_scan` (threshold selection; now local 16/24-bit, no NoC) |
| `stream` | `coll_scan` (collect candidates above the threshold) |
| `arrival` | last-arrival election (the old `done`/arrival protocol) |
| `compact` | candidate union / scratch staging (old global slab hand-off) |
| `delta` | exact radix coarse pass over candidates |
| `low8` / `low16` | crossing-bin residual refine |
| `output` | write the exact top-K original indices (old fourth exact-select launch) |

The chart deliberately shows only SM0-SM7 as per-SM lanes.  The merge CTA is
whichever CTA arrives last; its SM id changes run to run, so it is drawn as a
single `merge CTA [global]` row that includes its own `sample/ladder/stream`
plus the serial merge stages.  It does **not** idle while SM0 works: it first
scans in parallel with all other CTAs, then waits for the *last of all 114
CTAs* to publish candidates, then runs the serial exact merge.  That serial
tail is the remaining 8-9 us; making it parallel needs the cluster/NoC refine,
which currently measures 45.5 us and is opt-in only.

## Merge critical path and what idle SMs change

The chart is a critical-path decomposition:

```text
T_e2e = max_over_CTAs(hist_init + hist_scan + hist_reduce + coll_scan)
      + T_merge_serial
      + T_launch
```

Current 1M/K=2048 numbers: parallel scan ~10-12 us, serial merge ~8.5 us
(last_arrival 1.5, cand_union 1.1, radix_scan 3.0, radix_refine 1.6,
radix_emit 1.3), launch/tail ~1-2 us -> ~21 us.

Idle SMs do **not** by themselves shorten `T_merge_serial`: the merge is one
CTA.  Running the current kernel on an idle H100 measured 20.9-21.6 us, which
is the proof.  Idle SMs help in two other ways:

1. all 114 CTAs start together and the scan/collect front half shrinks
   (roughly 10.5 -> 7-8 us);
2. an 8-CTA cluster/NoC merge can actually be co-scheduled, instead of waiting
   or timing out on a shared GPU.

To reach 13 us the merge itself must go from ~8.5 to ~3-4 us:

- **8-CTA NoC radix**: split the ~3K candidate slab across 8 CTAs, one
  cluster barrier per radix pass, DSMEM histogram reduce.  With a ~0.5 us
  barrier this is ~3-4 us; total ~7.5 + 3.5 + 1 = 12-13 us.
- **GVR-style single-CTA crossing-bin rank gate**: keep one CTA, but avoid
  full radix passes; with Q~2.3K the merge is ~2-3 us; total ~11-12 us.

The current 4-CTA refine measured 45 us because it used two cluster barriers
per pass plus a two-kernel boundary; that is not the 13 us path.  The idle-GPU
experiment should first measure the 8-CTA cluster barrier cost; if it is
>1 us, use the single-CTA rank gate instead.

## Measured 21 us vs projected 13 us

`gen_ladder_projection.py` renders the measured single-kernel ladder against
an **explicitly projected** cluster=8 NoC design:

- measured cluster=1 ladder: **21.09 us** on an idle H100 (scan 12.03,
  single-CTA merge 8.93, launch/tail 0.13);
- projected cluster=8: 13.0 us, assuming one NoC all-reduce+broadcast per
  radix round, two rounds (24-bit delta + low8), and CUDA Graph hiding the
  boundary.  This is a model, not a measurement.

Artifacts:

```text
compare_k2048_L1048576_bs1_c8x14_measured_vs_projected13_against_grv.json
compare_k2048_L1048576_bs1_c8x14_measured_vs_projected13_against_grv.html
compare_k2048_L1048576_bs1_c8x14_measured_vs_projected13_against_grv.png
```

The projection is anchored on the original 8-CTA distributed-radix path,
which already measures 21.2 us on the same idle GPU with 12-bit sampling and
four radix rounds.  Replacing that front-end with the 24-bit ladder slab and
using two rounds is the work needed to validate 13 us on hardware.
