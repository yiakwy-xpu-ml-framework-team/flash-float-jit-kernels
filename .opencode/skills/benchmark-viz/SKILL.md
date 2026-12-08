---
name: benchmark-viz
description: Benchmark and visualize GPU kernels (top-k, GEMM, attention, reductions) with end-to-end CUDA-event medians, fair same-run baselines, per-SM Perfetto/PNG staged traces, and explicitly labeled measured-vs-projected rows. Use for benchmark/viz/<algo>, latency charts, trace generators, GPU-sharing, cluster/NoC measurement, or measured-vs-projected speedup work.
---

# Benchmark & visualization

Use this for **any** kernel benchmark and staged trace: top-k, GEMM, attention,
reductions, fused epilogues, etc.  The method is algorithm-agnostic; the stage
names and reference rows are defined per algorithm.

Top-k is the worked example:
read `references/topk-case-study.md` when touching `fast_topk_v3`,
`topk_indexer`, GVR V2, or `benchmark/viz/topk`.
For a new algorithm copy `references/stage-table-template.md` and define its
stages before writing the generator.

## 0. Golden rules

1. **End-to-end only for the headline.**  Time the full call with CUDA events;
   a phase sum is diagnostic, never the result.
2. **Same-run baseline.**  Reference (GVR, cuBLAS, CUTLASS, torch) and our
   kernel must be measured in the same process/GPU/run, with the same input and
   preallocated output.
3. **Exactness/tolerance first.**  For exact kernels `maxdiff=0` and
   `unique=K`; for floating kernels state the tolerance and compare against a
   double-precision arbiter when attributing error.
4. **No fake chart rows.**  Projected/estimated rows must say `projected` in
   the title, row label, and JSON `args`.  Never mix a measured GVR value with
   a projected bar and call it measured.
5. **Use the algorithm's own vocabulary.**  Do not import another project's
   stage names.  Define a stage table and keep the same names in code, JSON,
   PNG, and README.
6. **Do not run cluster/cooperative kernels on a saturated GPU.**  They can
   hang before any timestamp is written.  Use an idle GPU and a shell
   `timeout`.

## 1. Environment

```bash
export REPO=<repo>
export VENV=<python env with torch + matplotlib>
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=9.0a        # or the target arch
export TORCH_EXTENSIONS_DIR=/dev/shm/torch-ext-<tag>
export PYTHONPATH=$REPO
export CUDA_VISIBLE_DEVICES=<idle-gpu>
```

- `nvidia-smi` first; prefer 0% utilization / 0 MiB.
- Delete the cached extension after CUDA edits (`rm -rf
  "$TORCH_EXTENSIONS_DIR/<module>"`).
- Do not benchmark on a GPU that is still running another experiment; record
  utilization in the output if the machine is shared.

## 2. Benchmark workflow (any kernel)

1. Build and run one correctness call.  Check coverage: no `NaN`/`-1`
   survivors if the output must be fully written.
2. Preallocate output/workspace for every path.  Reference kernels often get a
   preallocated destination; ours must too.
3. Use the same input tensor and the same dtype/layout for all paths.
4. Warm up, sync, then measure:

```python
def timed(fn, iters, flush):
    fn(); torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        flush.zero_(); torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record(); end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)
```

5. Report median, min, and p95 across rounds; interleave A/B (reference,
   ours, reference, ours) to reduce clock/load drift.
6. Measure CPU enqueue separately (wall clock without sync).  If CPU enqueue >
   kernel time the GPU will idle between calls and the end-to-end number is
   CPU-bound.
7. Cache policy: `_timed` above flushes once per round, so most iterations are
   hot-L2.  If paths use different eviction hints (`__ldcs`/`l2ef`), report
   hot and cold per-iteration numbers separately.
8. For an exact kernel, reject the result if `maxdiff != 0`; for a numeric
   kernel, verify against the reference and an fp64 arbiter.

Reference command shape:

```bash
python benchmark/bench_<algo>.py --sizes <...> --json /dev/shm/bench.json
```

## 3. Staged trace workflow

Instrument the kernel once; reuse the generator.

1. Use `%globaltimer` (ns) for cross-SM alignment.  `clock64()` is per-SM and
   cannot align lanes.  A helper:

```cuda
__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
```

2. Record `%smid` per CTA in a spare trace slot:

```cuda
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
```

3. Reserve trace slots for the algorithm's stages.  Document the slot map in
   the generator and skill/case study.  Example top-k map:

```text
0 start, 1 hist_scan end, 2 hist_reduce end, 3 coll_scan end,
4 last_arrival, 5 cand_union, 6 radix_scan, 7 refine_hi, 8 refine_lo,
9 radix_emit, 10 hist_init end, 15 smid
```

4. Guard writes with a `debug` flag.  A debug run may skip state reset; use one
   call or reset the workspace before repeating.
5. Generate Chrome trace JSON + Perfetto HTML + matplotlib PNG from the same
   run.  All three must be written together.

## 4. Define stages for a new algorithm

Before writing a generator, fill a stage table:

| Stage | What happens | Parallel? | Timestamp source | Color |
|---|---|---|---|---|
| `stage_a` | ... | per-CTA / per-SM / serial | globaltimer slot | ... |
| `stage_b` | ... | ... | ... | ... |
| `wait` | launch/barrier gap | — | derived | lightgray |

Rules:

- Stage names are algorithm-local.  Top-k uses `hist_*`, `coll_scan`,
  `radix_*`; GEMM would use `load_A/B`, `mma`, `epilogue`, `split_k_reduce`;
  attention would use `qk_mma`, `softmax`, `pv_mma`, `epilogue`.
- Do not reuse a name from another algorithm if it means something different.
- Keep the exact spelling/color in kernel trace, JSON, PNG, and README.
- `wait` is derived from gaps, not a kernel timestamp.
- Mark serial/global stages explicitly in the chart (a separate global row),
  not as a fake SM lane.

`references/stage-table-template.md` has a ready template and GEMM/attention
examples.

## 5. Chart layout

- x-axis: time since the first CTA start, in **µs** (not ms).
- Top row: baseline total (e.g. GVR, cuBLAS, CUTLASS, torch) in black.
- Next: measured total row (cyan).
- Optional: projected total row, clearly labeled `projected`.
- Then: per-SM/per-CTA lanes (`SM0..SM7` or the relevant lanes), each with a
  total bar, stage bars, and one `wait` lane.
- A serial global stage (last-arrival merge, split-K reduce, epilogue) belongs
  in a separate `global`/`merge CTA` row, not in an SM lane.  Its SM id can
  change run to run.
- Legend top-right; same colors in JSON and PNG.
- Title: measured total, per-SM active sum, and global span; if any row is
  projected, say `projected` in the title.

JSON schema (Perfetto/Chrome):

```json
{"ph":"M","name":"process_name","pid":3,"args":{"name":"SM0 [algo]"}}
{"ph":"M","name":"thread_name","pid":3,"tid":2,"args":{"name":"mma"}}
{"ph":"X","name":"mma","cat":"mma","cname":"tab:blue",
 "pid":3,"tid":2,"ts":1.2,"dur":3.4,"args":{"phase":"mma","cta":0}}
```

HTML is the standard Perfetto iframe loader; PNG is matplotlib with one row per
lane.  Generate all three in one script so they cannot drift.

## 6. Measured vs projected

Use projection only when the question is "what is the potential?".

- Compute the measured critical path from the trace:
  `T = max_parallel_scan + T_serial + T_launch`.
- Project each component with explicit assumptions:
  - per-CTA work `/ N`;
  - one barrier/all-reduce per round;
  - number of rounds;
  - graph/launch overhead;
  - co-residency slack.
- Label every projected row/event `projected`; put the assumptions in the
  title/README.
- Do not claim the projected number as achieved.  The skill/README should say
  what must be measured next.

## 7. Fairness / anti-cheating

- Preallocate outputs for all paths; do not let one path allocate per call.
- Do not cache results, thresholds, or graphs across timed calls unless the
  production path does the same and the chart says so.
- Do not use the previous iteration's output as input.
- Do not skip a full scan or use a data-specific hardcoded threshold.
- Flush L2 per iteration for cold-cache numbers; report hot and cold.
- Check `maxdiff=0`/`unique`/tolerance on every path in the same run.
- Record GPU utilization/clock if the machine is shared.

## 8. GPU sharing, clusters, cooperative launches

- Check `nvidia-smi`; an 8-CTA cluster needs eight SMs simultaneously.  On a
  100%-busy GPU even a 4-CTA cluster or cooperative probe can wait forever.
- Use a shell `timeout` for cluster probes; never leave one unattended.
- If a cluster probe hangs, do not conclude the algorithm is wrong; move to an
  idle GPU or keep the cluster=1 path.
- A cluster/cooperative implementation with two barriers per round and a
  two-kernel boundary can be slower than a single-CTA implementation even with
  1/N compute; measure the barrier/reduce cost before trusting the model.

## 9. File layout

```text
benchmark/bench_<algo>.py                  # end-to-end benchmark
benchmark/viz/<algo>/gen_<algo>_trace.py   # measured JSON/HTML/PNG
benchmark/viz/<algo>/<algo>_trace.cu       # instrumented probe (if needed)
benchmark/viz/<algo>/README.md             # stage table + results + assumptions
benchmark/viz/<algo>/<stem>.{json,html,png}
```

Keep the kernel/library code out of `benchmark/viz`; the trace probe may copy
the kernel, but production code lives in the library.

## 10. Acceptance checklist

- [ ] exact/tolerance check passed on every path.
- [ ] preallocated output on every path.
- [ ] end-to-end median from the full call, same-run baseline.
- [ ] CPU enqueue and hot/cold L2 reported when relevant.
- [ ] stage table defined and used consistently in kernel/JSON/PNG/README.
- [ ] per-SM lanes and a separate global/serial row (no fake SM lane).
- [ ] all three artifacts (JSON/HTML/PNG) regenerated from one run.
- [ ] projected rows labeled projected, with assumptions.
- [ ] no GVR/other-project stage names unless that algorithm is the subject.

## 11. Worked example

`references/topk-case-study.md` contains the top-k stage vocabulary, the
cluster=1 vs cluster=8/16/NoC comparison, measured 21.1 µs vs projected 13 µs,
the exact file map, and the pitfalls found in that work.
