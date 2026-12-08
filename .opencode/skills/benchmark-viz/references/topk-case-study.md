# Top-k case study

This is the top-k specialization of the generic `benchmark-viz` skill.  Read it
when touching `fast_topk_v3`, `topk_indexer`, GVR V2, or
`benchmark/viz/topk`.

## Stage vocabulary

Use these names in the kernel trace, JSON, PNG, and README.

| Stage | Meaning | Notes |
|---|---|---|
| `hist_init` | zero/init local histogram and sample buffers | per CTA |
| `hist_scan` | build the local sample histogram | per CTA |
| `hist_reduce` | refine histogram into a threshold | original cluster path: NoC all-reduce + broadcast; cluster=1 control: local |
| `thr_scan` | suffix scan / threshold digit selection | `radix_prefix_sum` in the original code |
| `coll_scan` | scan the row and collect candidates above the threshold | **not** a sort |
| `last_arrival` | packed arrival word / last-CTA election | cluster=1 control only |
| `cand_union` | count/prefix and candidate union/slab staging | cluster=1 control only; **not** radix sort |
| `radix_select` | one distributed radix round: local hist → NoC all-reduce + broadcast → filter | original cluster algorithm |
| `radix_scan` | radix histogram + suffix scan pass | single-CTA exact select |
| `radix_refine` | residual crossing-bin pass | e.g. low8 / low16 |
| `radix_emit` | write the final top-K original indices | output |
| `wait` | kernel-boundary / launch gap | multi-kernel traces only |

Do not use GVR-only terms (`stream`, `merge`, `sample`) as public labels:
`stream` → `coll_scan`; `compact` → `cand_union`; radix sort/select →
`radix_select` / `radix_scan` / `radix_refine`.

## Cluster=1 vs cluster=8/16

- **Original Hopper algorithm**: one kernel, cluster=8/16.  Every radix round:
  local hist → `parallel_reduce_histogram` (NoC all-reduce + broadcast) →
  `radix_prefix_sum` → filter → next round.  No `last_arrival`, no global
  `cand_union`.
- **Cluster=1 control**: one plain 114-CTA kernel, local ladder, last-arrival,
  single-CTA exact select.  This is the 20–21 µs path on a shared GPU.
- **Hybrid prototype**: the `fast_topk_ladder_cluster` / 4-CTA probe used two
  cluster barriers per pass + two kernels; measured 45.5 µs.  It is not the
  original one-reduce-per-round design.  Keep it internal; public naming stays
  `cluster_size=8/16` + `fast_topk_sampled` / `fast_topk_v3`.

If a cluster probe hangs even at 4 CTAs, the GPU cannot co-schedule the cluster
under the current load.  Do not conclude the algorithm is wrong; move to an
idle GPU or stay cluster=1.

## Measured vs projected

Measured on an idle H100 (1M/K=2048):

```text
cluster=1 ladder ~21.1 us
  scan 12.0, single-CTA merge 8.9, launch 0.1
```

Projected cluster=8 NoC model (explicitly not measured):

```text
hist_init 0.2 + hist_scan 1.0 + hist_reduce(NoC) 1.0 + coll_scan 4.0
+ radix_select_1 1.6 + radix_select_2 1.6 + radix_emit 0.5
+ launch/graph 0.8 + co-residency/slack 2.3
= 13.0 us
```

Assumptions: one NoC all-reduce + broadcast per radix round, two rounds
(24-bit delta + low8), CUDA Graph for the boundary, 8-CTA co-residency.  If the
measured cluster barrier is >1–2 µs, the projection is invalid; use a
single-CTA crossing-bin rank gate instead.

## Commands

```bash
# end-to-end (needs trtllm for GVR; otherwise use the offline loader)
python benchmark/bench_topk_gvr.py --sizes 1048576 --topk 2048

# opt-in refine probe (refine_ctas=1 is the local exact probe)
python benchmark/bench_topk_ladder_cluster.py --sizes 1048576 --refine-ctas 1 --graph

# measured per-SM trace + JSON/HTML/PNG
python benchmark/viz/topk/gen_ladder_trace.py --L 1048576 --K 2048 --gvr-us 15.8

# measured 21 us vs projected 13 us
python benchmark/viz/topk/gen_ladder_projection.py --L 1048576 --K 2048 --gvr-us 15.8
```

Environment: set `TORCH_CUDA_ARCH_LIST=9.0a`, `TORCH_EXTENSIONS_DIR`,
`TRTLLM_CUTE_DSL_CACHE_DIR`, `PYTHONPATH=$REPO`, and `CUDA_VISIBLE_DEVICES` to an
idle GPU.  Delete the cached extension after CUDA edits.

## Chart layout (top-k)

- Top: GVR V2 total (black; GVR exposes only total).
- Next: measured total row (cyan).
- Then: `merge CTA [global]` row, including that CTA's own
  `hist_init/hist_scan/hist_reduce/coll_scan` plus the serial
  `last_arrival/cand_union/radix_*` stages.
- Then: SM0–SM7 lanes only.  Do not add an SM lane for the merge CTA (its SM id
  changes run to run).
- One `wait` lane per SM if there are gaps.
- Title: measured total, SM active sum, global span; projections say
  `projected`.

## Pitfalls found in this work

- **Output ties**: after the low8/low16 refine, broadcast the final tie count
  (`rem3`) via shared memory; otherwise non-thread-0 lanes write `-1`.
- **24-bit threshold**: compose `prefix16<<16 | byte_hi<<8 | byte_lo`; do not
  drop the high byte.
- **Warp ballot/shfl**: all lanes must execute ballot and `__shfl_sync`; never
  put them inside `if (pred)`.
- **Prefix filters**: pass1 compares top8 to the bin, pass2 compares top16 to
  `prefix16`, pass3 compares top24 to `prefix24`; do not shift the accumulated
  prefix again.
- **Global slab cursor**: reset `g_cursor` on every fallback path and at the
  end of a successful run.
- **Arrival**: `__threadfence()` before the packed `atomicAdd`; acquire fence
  after the last-CTA election before reading counts/slab.
- **Trace `debug=1`**: it skips reset; use one call or reset the workspace.
- **Cluster timeout**: even a 4-CTA probe can hang on a saturated GPU; use
  `timeout`, idle GPU, and never leave it unattended.
- **Fairness**: GVR gets a preallocated output; pass `out=` to our path too.
- **Hot vs cold L2**: current `_timed` flushes once per round; report both if
  cache policies differ.
- **CPU dispatch**: `get_device_properties` / `.item()` per call can make a
  10 µs kernel look 20 µs; cache or avoid in the timed path.

## Files

```text
jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu   production kernels + ladder
jit_kernel/topk_indexer.py                           fast_topk_v3 / dispatch
benchmark/bench_topk_gvr.py                          end-to-end benchmark
benchmark/bench_topk_ladder_cluster.py               opt-in refine probe
benchmark/viz/topk/gen_ladder_trace.py               measured JSON/HTML/PNG
benchmark/viz/topk/gen_ladder_projection.py          measured vs projected 13 us
benchmark/viz/topk/README.md                         results + stage mapping
```

Current artifact names (kept for compatibility, content is the ladder trace):

```text
compare_k2048_L1048576_bs1_c8x14_against_grv.{json,html,png}
compare_k2048_L1048576_bs1_c8x14_measured_vs_projected13_against_grv.{json,html,png}
```
