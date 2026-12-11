---
name: stage-timeline-profiler
description: Build a Perfetto JSON/HTML + PNG stage timeline for a GPU kernel. Use when profiling AMD Strix Halo top-k (or porting that workflow to another operator), when comparing torch/DeepSeek/custom kernels, when a single total time hides which stage regressed, or when you need per-SM stage spans (hist, scan, histogram, threshold, collect, refine rounds, tail) exported as data instead of printf.
---

# Stage timeline profiler

This is the general workflow behind
`benchmark/viz/topk/profile_amd_strix_halo.py` and
`benchmark/viz/topk/topk_indexer_radix_traced.cu`.  It turns per-block stage
timestamps into:

```text
<prefix>.json   Chrome/Perfetto trace (ph:"X" events)
<prefix>.html   Perfetto UI iframe with the trace embedded
<prefix>.png    same timeline as an image (totals panel + zoomed stage panel)
```

The top-k example produces
`benchmark/viz/topk/amd_compare_k2048_L200000_bs1.{json,html,png}` for
`B=1 L=200000 k=2048 gaussian`: torch ~270 us, SGLang `fast_topk_v2`
~29 us, ours ~17 us (15-16x vs torch).

## 1. Top-k AMD stages and slots

The traced TU defines `TOPK_STAGE_TRACE=1`; `strix_halo/topk_stage_trace.cuh` owns
`g_topk_stage_trace[block][slot]` and `TOPK_STAGE_MARK(slot)` records
`clock64()` from thread 0 of blocks 0..7.  Slot map used by the top-k split
(design B, B=1 L=200000, S=20):

| slot | stage |
|---:|---|
| 0 | total start |
| 1 | hist start |
| 2 | hist slice end |
| 3 | global hist merge end |
| 4 | scan start (after row barrier) |
| 5 | scan end / threshold start |
| 6 | threshold end |
| 7 | collect start |
| 8 | collect end |
| 9 | barrier2 end / refine start |
| 10 | r0 candidate histogram start |
| 11 | r0 histogram end / threshold start |
| 12 | r0 threshold end / refine start |
| 13 | r0 refine end |
| 15 | r1 threshold end |
| 16 | r1 refine end |
| 18 | r2 threshold end |
| 19 | r2 refine end |
| 20 | tail start |
| 21 | tail end |
| 22 | total end |

Interpretation:

- `histogram` (`hist` is the coarse instance): the coarse pass is the full-row
  4096-bin histogram + global merge; the residual `r0` pass is the 256-bin
  histogram over the boundary candidates (bits 19..12).  They are the same
  operation type on different domains, so the plot groups them on one
  `histogram` track with `coarse(full)` and `r0(cand)` labels.  r1/r2
  histograms are fused into the preceding refine pass.
- `barrier`: slots 3->4 and 8->9.  Both are `row_barrier_gen` waits for all
  split blocks (histogram completion, then scatter completion).
- `scan`: cumulative sum over the coarse histogram: 256 bucket sums + 256-bin
  suffix.  It selects the bucket; it is not itself a histogram pass.
- `histogram`: residual r0 histogram.  r1/r2 histograms are fused into the
  preceding refine pass, so the track usually has only r0.
- `threshold`: the exact selection after the scan: the 16-bin sub-suffix for
  the coarse pass (`coarse16`), then the per-round 256-bin suffix (`r0/r1/r2`)
  during refine.
- `collect`: scatter winners and packed candidates.
- `barrier2`: slot 8->9, the second `row_barrier_gen` wait for all split
  blocks' scatter pass.
- `cand_load`: slot 9->10, the owner's `g_row -> LDS` candidate copy and
  zeroed residual histogram before the first refine round.
- `refine`: r0/r1/r2 filter passes (each includes the next histogram).
- `tail`: exact tie fill for k=2048 unsorted; sorted k<=1024 uses a bitonic
  sort instead.

For the B=1 split, block 0 is row 0 / split 0 (the owner) and refines;
blocks 1..3 are split workers with hist/scan/collect but no refine.  The
profiler samples blocks 0..3 and shows SM0-SM3 totals, SM0 stage detail, and
per-SM hist/scan/collect tracks in the JSON.

The unified small-k path (k=512/1024) uses a different slot map:

```text
0 total start
1-2 histogram (coarse full-row)
2-3 scan (bucket sums + 256-bin suffix)
3-4 threshold (coarse 16-bin)
5-6 collect (includes the fused r0 residual histogram)
9/10/11 refine r0 (threshold start/end, filter end)
11/12/13 refine r1
13/14/15 refine r2
16-17 tail
18-19 sort (sorted k<=1024 only)
23 total end
```

The profiler distinguishes the two paths by slots 7/8: split has nonzero
collect start/end there.  For k=512, `collect(+r0 hist)` is one bar because the
first residual histogram is fused into the collect pass; there are no row
barriers or `cand_load` in the single-CTA path.

SM totals: a split run draws every `SMn total` track the kernel actually
launches.  B=1 split uses S=20 blocks, so SM0-SM3 are four sampled blocks from
the same row and all four totals must appear.  A B=1 single-CTA run is one
block; SM1-SM3 do not exist and must not be invented.  k=512/1024 long rows
now go through the same split path, so a k=512 B=1 profile automatically shows
four SM total tracks (SM0 owner + SM1-SM3 workers).

## 2. Data flow (why not printf)

```text
TOPK_STAGE_MARK(slot)          device: clock64() -> g_topk_stage_trace[b][slot]
trace_read(tensor)             host: cuda/hipMemcpyFromSymbol -> CUDA tensor
profiler                       tensor.cpu() -> per-block stage spans
```

Device printf is flushed at process exit and interleaves across 20 split
blocks; an in-process `dup2` can miss it.  The device buffer is copied through
an exported TVM-FFI function, so 4+ SMs are reliable and the data can be
post-processed.

`topk_indexer_radix_traced.cu` is only a wrapper:

```cpp
#define TOPK_STAGE_TRACE 1
#include "topk_indexer_radix.cu"

#if defined(USE_TVM_FFI)
void topk_trace_read(tvm::ffi::TensorView out) {
  constexpr size_t bytes =
      sizeof(unsigned long long) * kTopkTraceBlocks * kTopkTraceSlots;
  void* dst = static_cast<void*>(out.data_ptr());
  hipMemcpyFromSymbol(dst, g_topk_stage_trace, bytes, 0,
                      hipMemcpyDeviceToDevice);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trace_read, topk_trace_read);
#endif
```

`TOPK_STAGE_MARK` is a no-op in production builds (`TOPK_STAGE_TRACE`
undefined), so the production kernel is unchanged.

## 3. Drawing

### Perfetto JSON

- Metadata: one `process_name` event for the run, one `thread_name` per track.
- Slices: `{"ph":"X","name":..., "cat":..., "cname":..., "pid":1,"tid":N,
  "ts":<us>,"dur":<us>,"args":{...}}`.
- Timestamps are microseconds; use `displayTimeUnit:"ms"` as the display hint.
- Track layout: `torch.topk`, `SGLang fast_topk_v2 (k=2048)` (or
  `DeepSeek V4 topk` for k<=1024), `SM0..3 total`, then stage tracks.
  Do not conflate the two AOT kernels: `fast_topk_v2` is SGLang's k=2048
  operator; `deepseek_v4_topk_transform_512` is DeepSeek V4's k<=1024 paged
  operator.  The V4 kernel is integrated into SGLang's `sgl_kernel` but is a
  different path/function, not a `fast_topk_v2` variant.  A stage with multiple rounds emits multiple `X` events on the
  same `tid` (e.g. `r0`, `r1` on the `SM0 refine` track).

### HTML

Follow the existing pattern: an iframe to `https://ui.perfetto.dev`; embed the
trace as a JS object; `postMessage({perfetto:{type:'openTrace',buffer}})` after
the `PING/PONG` handshake.  The JSON remains the source of truth for offline
tooling.

### PNG

`PIL` is used because matplotlib is not installed on this box.  Two panels:

1. **totals**: torch, SGLang fast_topk_v2 or DeepSeek V4 topk, SM0-SM3 — full x-axis.
2. **SM0 stages**: hist, scan, histogram, threshold, collect, refine, tail —
   zoomed to ~20 us so the small bars are readable.  A track can hold several
   bars (threshold r0/r1/r2, refine r0/r1/r2).

Label each bar with its duration; if the bar is narrow, draw the label outside
the bar.  Keep the two x-scales explicit in the panel headings.

## 4. Porting to another operator

1. **Add a stage buffer** (or reuse `strix_halo/topk_stage_trace.cuh`):
   `kBlocks` sampled blocks × `kSlots` timestamps; `TOPK_STAGE_MARK(slot)`
   writes `clock64()` from thread 0; guard with a compile-time macro so
   production is a no-op.
2. **Reserve slot 0/end** for the kernel entry and exit; leave gaps between
   stages visible (they are barriers/launches).
3. **Mark the real stages**: load, transform, reduction, scan, threshold,
   scatter, refine, epilogue.  If a stage has rounds, use one pair of slots per
   round and put the rounds on one track with labels.
4. **Export with TVM FFI**: a `trace_read(TensorView)` that
   `cuda/hipMemcpyFromSymbol` into a CUDA tensor; return/consume it from Python.
   Do not rely on device printf for multi-block data.
5. **Sample blocks, not just block 0**: choose 4+ representative blocks.  For a
   row-split kernel, block 0 is one split; label owner vs worker.  For a
   many-row kernel, sample one block per SM or one block per row.
6. **Measure baselines separately**: time torch/the reference with CUDA events
   over repeated calls; use the event total to scale clock64 ticks
   (`scale = event_total_us / max_block_ticks`).  Clock rates differ per SM;
   never compare raw ticks across blocks.
7. **Build tracks generically**: totals get one bar at 0; stages get
   `(start,end)` relative to the block's total start.  JSON is the data; PNG is
   a summary.
8. **Add a baseline total** (torch/reference) and the competitor total
   (DeepSeek/SGLang/other) so the speedup is visible in the title.

## 5. Pitfalls

- Device printf is not reliable for multi-block traces: buffered until process
  exit, interleaves across blocks, and is lost by `dup2` timing.  Use the
  stage buffer.
- Restrict writes to `blockIdx.x < kBlocks && threadIdx.x == 0`; otherwise the
  buffer races and the host cannot pair spans with rows.
- Do not sample every block if `kBlocks` is small; cap and document.
- Stage marks inside a device function are fine, but `blockIdx` is the block
  that called it; for split workers that do not refine, later slots stay 0.
- `clock64()` is per-SM; scale each block by the event total.  The slowest
  sampled block defines the critical path.
- `displayTimeUnit` is a display hint; `ts`/`dur` stay microseconds.
- `*.png` is gitignored in this repo; `git add -f` the generated PNG (the
  existing `benchmark/viz/topk/compare_*.png` is tracked that way).
- Keep the traced `.cu` out of the production build; it is a profiling wrapper.

## 6. Files / commands

```bash
python benchmark/viz/topk/profile_amd_strix_halo.py \
  --B 1 --L 200000 --k 2048 --dist gaussian

# outputs
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.json
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.html
benchmark/viz/topk/amd_compare_k2048_L200000_bs1.png
```

```text
jit_kernel/csrc/topk_indexer/strix_halo/topk_stage_trace.cuh  stage buffer + mark
benchmark/viz/topk/topk_indexer_radix_traced.cu        traced wrapper + trace_read
benchmark/viz/topk/profile_amd_strix_halo.py           profiler + JSON/HTML/PNG
jit_kernel/csrc/topk_indexer/strix_halo/README.md       AMD top-k design record
```

See also `.opencode/skills/strix-halo-kernel/SKILL.md` for the kernel/dispatch
details and `.opencode/skills/kernel-debug-probes/SKILL.md` P10 for the probe
methodology.
