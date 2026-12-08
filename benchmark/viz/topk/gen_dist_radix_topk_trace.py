#!/usr/bin/env python3
"""Render a GVR-vs-fast_topk_v3 stage comparison trace.

Top: GVR V2 total runtime (the only GVR measurement available without
per-stage instrumentation).  Below it, one group per SM (SM0..SM7 for C=8,
SM0..SM15 for C=16), each with a total bar, the per-SM stages
(hist_init, hist_scan, hist_reduce, coll_scan), and wait gaps.  The global
threshold scan is a separate fast_topk_v3 lane.  Output is Chrome/Perfetto
JSON + HTML plus a tall matplotlib PNG in the project's viz/topk format.

Usage:
    CUDA_VISIBLE_DEVICES=0 python benchmark/viz/topk/gen_dist_radix_topk_trace.py \
        --C 8 --L 1048576 --gvr-us 15.24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
SRC = HERE / "topk_indexer_radix_trace.cu"

ext = load(
    name="topk_indexer_radix_trace",
    sources=[str(SRC)],
    extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_90a"],
    verbose=False,
)

STAGES = ["hist_init", "hist_scan", "hist_reduce", "thr_load",
          "thr_reduce", "thr_scan", "coll_scan"]
# per-SM stages; 3/4 are zero in the atomic-global-histogram kernel; 5 is global
SM_STAGES = [0, 1, 2, 6]
STAGE_COLOR = {
    "hist_init": "tab:gray",
    "hist_scan": "tab:blue",
    "hist_reduce": "tab:purple",
    "thr_scan": "tab:green",
    "coll_scan": "tab:orange",
    "wait": "lightgray",
    "total": "tab:cyan",
    "grv": "black",
}


def _run_fast(scores, k, C, max_clusters, cap, stride, margin):
    counts, vals, idx, thr, above, offsets, trace = ext.run_trace(
        scores, k, C, max_clusters, cap, stride, margin
    )
    torch.cuda.synchronize()
    n = min(int(counts[0]), cap)
    got = torch.topk(vals[0, :n], k, dim=0, sorted=False).values.sort().values
    ref = torch.topk(scores[0], k, dim=0, sorted=False).values.sort().values
    diff = float((got - ref).abs().max().item())
    return n, diff, offsets, trace


def _intervals(arr, cta, phases, base):
    out = []
    for ph in phases:
        s, e = int(arr[cta, ph, 0]), int(arr[cta, ph, 1])
        if s and e and e >= s:
            out.append((STAGES[ph], (s - base) / 1000.0, (e - base) / 1000.0))
    return out


def _wait_intervals(stages, busy=()):
    """Gaps between active phases; ``busy`` splits a gap around global work."""
    if not stages:
        return []
    points = sorted([(s, e) for _, s, e in stages] + list(busy))
    merged = []
    for s, e in points:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    waits = []
    start = merged[0][0]
    for s, e in merged[1:]:
        if s > start:
            waits.append(("wait", start, s))
        start = max(start, e)
    return waits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=int, default=8, choices=(8, 16))
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--L", type=int, default=1048576)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--cap", type=int, default=131072)
    ap.add_argument("--gvr-us", type=float, default=15.24,
                    help="measured GVR V2 total runtime in microseconds")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    max_clusters = sms // args.C
    torch.manual_seed(20261207)
    scores = (torch.rand(args.B, args.L, device="cuda",
                         dtype=torch.float32) * 255.0).contiguous()
    n, diff, offsets, trace = _run_fast(
        scores, args.K, args.C, max_clusters, args.cap, args.stride, args.margin
    )
    clusters = int(offsets[-1])
    n_cta = clusters * args.C
    arr = trace.cpu().numpy().reshape(n_cta + args.B, len(STAGES), 2)
    print(f"clusters={clusters} CTAs={n_cta} candidates={n} maxdiff={diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("fast_topk_v3 indices are not exact")

    # Global start of the fast kernel (cluster 0 + threshold CTA).
    starts = []
    for cta in range(args.C):
        for ph in SM_STAGES + [5]:
            s, e = int(arr[cta, ph, 0]), int(arr[cta, ph, 1])
            if s and e and e >= s:
                starts.append(s)
    thr_cta = n_cta
    s, e = int(arr[thr_cta, 5, 0]), int(arr[thr_cta, 5, 1])
    if s and e and e >= s:
        starts.append(s)
    fast_base = min(starts) if starts else 0

    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0,
         "args": {"name": "GRV V2"}},
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1,
         "args": {"name": "total"}},
        {"ph": "X", "name": "GRV V2 total", "cat": "grv", "cname": "black",
         "pid": 1, "tid": 1, "ts": 0.0, "dur": args.gvr_us,
         "args": {"phase": "grv_total"}},
        {"ph": "M", "name": "process_name", "pid": 2, "tid": 0,
         "args": {"name": "fast_topk_v3 [global]"}},
        {"ph": "M", "name": "thread_name", "pid": 2, "tid": 1,
         "args": {"name": "thr_scan"}},
    ]
    if s and e and e >= s:
        events.append({
            "ph": "X", "name": "thr_scan", "cat": "thr_scan",
            "cname": STAGE_COLOR["thr_scan"], "pid": 2, "tid": 1,
            "ts": (s - fast_base) / 1000.0, "dur": (e - s) / 1000.0,
            "args": {"phase": "thr_scan", "cta": thr_cta},
        })

    thr_window = ()
    if s and e and e >= s:
        thr_window = (((s - fast_base) / 1000.0), ((e - fast_base) / 1000.0))
    png_rows = [("GRV V2 total", [(0.0, args.gvr_us, STAGE_COLOR["grv"])])]
    if thr_window:
        png_rows.append(("fast_topk_v3 [global] thr_scan",
                         [(thr_window[0], thr_window[1] - thr_window[0],
                           STAGE_COLOR["thr_scan"])]))

    sm0_active = 0.0

    for cta in range(args.C):
        pid = 3 + cta
        stages = _intervals(arr, cta, SM_STAGES, fast_base)
        if not stages:
            continue
        total_start = min(s for _, s, _ in stages)
        total_end = max(e for _, _, e in stages)
        events.extend([
            {"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
             "args": {"name": f"SM{cta} [fast_topk_v3]"}},
            {"ph": "M", "name": "thread_name", "pid": pid, "tid": 1,
             "args": {"name": "total"}},
            {"ph": "X", "name": "total", "cat": "total",
             "cname": STAGE_COLOR["total"], "pid": pid, "tid": 1,
             "ts": total_start, "dur": total_end - total_start,
             "args": {"phase": "total", "cta": cta}},
        ])
        sm_rows = [(f"SM{cta} [fast_topk_v3] total",
                    [(total_start, total_end - total_start, STAGE_COLOR["total"])])]
        # stage tracks
        for tid, (name, ss, ee) in enumerate(stages, start=2):
            events.append({
                "ph": "M", "name": "thread_name", "pid": pid, "tid": tid,
                "args": {"name": name},
            })
            events.append({
                "ph": "X", "name": name, "cat": name,
                "cname": STAGE_COLOR[name], "pid": pid, "tid": tid,
                "ts": ss, "dur": ee - ss,
                "args": {"phase": name, "cta": cta},
            })
            sm_rows.append((f"SM{cta} {name}", [(ss, ee - ss, STAGE_COLOR[name])]))
        waits = _wait_intervals(stages, [thr_window] if thr_window else [])
        if waits:
            tid = 2 + len(stages)
            events.append({
                "ph": "M", "name": "thread_name", "pid": pid, "tid": tid,
                "args": {"name": "wait"},
            })
            for name, ws, we in waits:
                events.append({
                    "ph": "X", "name": "wait", "cat": "wait",
                    "cname": STAGE_COLOR["wait"], "pid": pid, "tid": tid,
                    "ts": ws, "dur": we - ws,
                    "args": {"phase": "wait", "cta": cta},
                })
            # One wait lane per SM, with every gap as its own bar.
            sm_rows.append((f"SM{cta} wait",
                            [(ws, we - ws, STAGE_COLOR["wait"])
                             for _name, ws, we in waits]))
        if cta == 0:
            sm0_active = sum(ee - ss for _name, ss, ee in stages)
        png_rows.extend(sm_rows)

    tag = f"c{args.C}x{clusters}"
    stem = f"compare_k{args.K}_L{args.L}_bs{args.B}_{tag}_against_grv"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_json = {"traceEvents": events, "displayTimeUnit": "ms"}
    json_path = out_dir / (stem + ".json")
    json_path.write_text(json.dumps(trace_json))
    print("wrote", json_path, len(events), "events")

    html = """<!doctype html><html><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>html,body{margin:0;height:100%}#p{width:100%;height:100vh;border:0}</style>
</head><body>
<iframe id="p" src="https://ui.perfetto.dev" allowfullscreen></iframe>
<script>
const TRACE = __TRACE__;
const f=document.getElementById('p');
function open(){const b=new TextEncoder().encode(JSON.stringify(TRACE)).buffer;
f.contentWindow.postMessage({perfetto:{type:'openTrace',buffer:b}},'https://ui.perfetto.dev');}
window.addEventListener('message',e=>{if(e.origin==='https://ui.perfetto.dev'&&e.data==='PONG')open();});
f.onload=()=>f.contentWindow.postMessage('PING','https://ui.perfetto.dev');
</script></body></html>
"""
    html_path = out_dir / (stem + ".html")
    title = (f"TopK stage comparison k={args.K} L={args.L} bs={args.B} "
             f"{tag} (against GRV)")
    html_path.write_text(
        html.replace("__TITLE__", title).replace("__TRACE__", json.dumps(trace_json))
    )
    print("wrote", html_path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig_h = max(10, 0.28 * len(png_rows) + 2)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    y = 0
    ylabels = []
    for label, bars in png_rows:
        for ts, dur, color in bars:
            ax.barh(y, dur, left=ts, height=0.72, color=color)
        ylabels.append(label)
        y += 1
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("time since kernel start (us)")
    ax.set_title(
        f"Topk stage comparison - k{args.K} L={args.L} bs={args.B} {tag} - against GRV\n"
        f"SM0 active phases {sm0_active:.2f} us; total bar includes launch gaps"
    )
    ax.grid(True, axis="x", alpha=0.3)
    handles = [Patch(color=c, label=n) for n, c in STAGE_COLOR.items()]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0),
              fontsize=6, ncol=2, frameon=True)
    fig.tight_layout()
    png_path = out_dir / (stem + ".png")
    fig.savefig(png_path, dpi=160)
    print("wrote", png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
