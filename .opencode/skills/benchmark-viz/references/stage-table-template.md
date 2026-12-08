# Stage table template

Copy this table into `benchmark/viz/<algo>/README.md` before writing a trace
generator.  The same names must appear in the kernel trace, JSON `name`/`args`,
PNG labels, and the README.

## Template

| Stage | What happens | Parallelism | Timestamp source | Color |
|---|---|---|---|---|
| `stage_a` | ... | per-CTA / per-SM / global serial | globaltimer slot | `tab:blue` |
| `stage_b` | ... | ... | ... | `tab:purple` |
| `stage_c` | ... | ... | ... | `tab:orange` |
| `wait` | launch/barrier gap | derived | gaps between active stages | `lightgray` |

Rules:

- One stage = one contiguous interval in a lane.
- A global/serial stage (last-arrival merge, split-K reduce, epilogue) gets a
  separate `global` row, not an SM lane.
- `wait` is derived, not a kernel timestamp.
- Reserve trace slots in the probe and document them in the README.
- Use `%globaltimer` for cross-SM alignment and `%smid` for lane mapping.
- Keep algorithm-local names; do not import top-k's `hist_scan`/`coll_scan`
  into GEMM.

## GEMM example

| Stage | What happens | Parallelism | Notes |
|---|---|---|---|
| `load_A` | global/L2 → shared (TMA or cp.async) | per-CTA | pipeline stage |
| `load_B` | global/L2 → shared | per-CTA | pipeline stage |
| `mma` | tensor-core matmul | per-CTA / warpgroup | main math |
| `epilogue` | accumulator → shared/registers → global | per-CTA | store path |
| `split_k_reduce` | cross-CTA reduction of split-K partials | global serial/atomic | separate global row |
| `wait` | TMA/barrier/launch gaps | derived | lightgray |

Baseline row: cuBLAS / CUTLASS / torch.matmul, same shape/dtype/layout.
Chart lanes: SM0–SM7 or the SMs that own the measured CTAs.  For a persistent
kernel, label lanes by SM and put the work distributor in a `global` row.

## Attention example

| Stage | What happens | Parallelism |
|---|---|---|
| `qk_load` | Q/K tiles → shared | per-CTA |
| `qk_mma` | QK^T | per-CTA |
| `softmax` | row max/exp/sum | per-CTA |
| `pv_mma` | P·V | per-CTA |
| `epilogue` | output store | per-CTA |
| `wait` | TMA/barrier/launch gaps | derived |

Baseline: FlashAttention / cuDNN / torch SDPA, same dtype/layout/mask.

## Reduction example

| Stage | What happens | Parallelism |
|---|---|---|
| `load` | global → registers/shared | per-CTA |
| `local_reduce` | warp/block reduction | per-CTA |
| `global_reduce` | cross-CTA/atomic finalize | global serial |
| `wait` | barrier/launch gaps | derived |

## Chart rows

```text
baseline total            (black)
measured total            (cyan)
projected total           (optional, labeled projected)
global/serial stage       (separate row, e.g. split_k_reduce)
SM0 total + stages + wait
SM1 total + stages + wait
...
```

## Trace event shape

```json
{"ph":"M","name":"process_name","pid":3,"args":{"name":"SM0 [gemm]"}}
{"ph":"M","name":"thread_name","pid":3,"tid":2,"args":{"name":"mma"}}
{"ph":"X","name":"mma","cat":"mma","cname":"tab:blue",
 "pid":3,"tid":2,"ts":1.2,"dur":3.4,"args":{"phase":"mma","cta":0}}
```

If a row is projected, add `"kind":"projected"` in `args` and put `projected`
in the PNG title/row label.
