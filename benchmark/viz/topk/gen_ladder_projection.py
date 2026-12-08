#!/usr/bin/env python3
"""Measured ladder vs projected 8-CTA NoC radix (13 us potential).

The measured row is the current single-kernel ladder trace on an idle H100.
The projected row is explicitly a model: cluster=8, one NoC all-reduce +
broadcast per radix round, two radix rounds (24-bit delta + low8), and CUDA
Graph hiding the launch boundary.  It is not presented as measured.

Usage:
    CUDA_VISIBLE_DEVICES=4 python benchmark/viz/topk/gen_ladder_projection.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gen_ladder_trace import _load_trace  # noqa: E402

STEM = "compare_k2048_L1048576_bs1_c8x14_measured_vs_projected13_against_grv"

COLORS = {
    "hist_init": "tab:gray",
    "hist_scan": "tab:blue",
    "hist_reduce": "tab:purple",
    "coll_scan": "tab:orange",
    "radix_select_1": "tab:green",
    "radix_select_2": "tab:olive",
    "radix_emit": "tab:cyan",
    "launch": "tab:brown",
    "slack": "lightgray",
    "measured_scan": "tab:blue",
    "measured_merge": "tab:orange",
    "measured_launch": "tab:brown",
    "grv": "black",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=1048576)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--gvr-us", type=float, default=15.8)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    trace, n_cta = _load_trace(args.L, args.K)
    starts = trace[:, 0]
    valid = starts > 0
    smids = trace[:, 15]
    by_sm = {}
    for cta in range(n_cta):
        if not valid[cta]:
            continue
        sm = int(smids[cta])
        if sm not in by_sm or int(trace[cta, 0]) < int(trace[by_sm[sm], 0]):
            by_sm[sm] = cta
    merge_cta = max(
        [i for i in range(n_cta) if trace[i, 4] > 0 and trace[i, 9] > 0],
        key=lambda i: int(trace[i, 9]),
    )
    all_starts = [int(trace[c, 0]) for c in by_sm.values()]
    all_ends = []
    for c in by_sm.values():
        for slot in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            if trace[c, slot]:
                all_ends.append(int(trace[c, slot]))
    fast_us = (max(all_ends) - min(all_starts)) / 1000.0

    # Measured front half: worst SM among SM0-SM7.
    def _scan_total(cta):
        return sum(max(0, int(trace[cta, e]) - int(trace[cta, s]))
                   for s, e in ((0, 10), (10, 1), (1, 2), (2, 3))) / 1000.0
    scan_us = max(_scan_total(by_sm[sm]) for sm in range(8) if sm in by_sm)
    merge_us = sum(max(0, int(trace[merge_cta, e]) - int(trace[merge_cta, s]))
                   for s, e in ((3, 4), (4, 5), (5, 6), (6, 8), (8, 9))) / 1000.0
    launch_us = max(0.0, fast_us - scan_us - merge_us)

    measured = [
        ("measured scan (114 CTA, cluster=1)", scan_us, COLORS["measured_scan"]),
        ("measured merge (1 CTA radix select)", merge_us, COLORS["measured_merge"]),
        ("measured launch/tail", launch_us, COLORS["measured_launch"]),
    ]

    # Projected 8-CTA NoC radix breakdown.  These are model numbers, not
    # measurements: 24-bit slab ~3K, two radix rounds, one all-reduce/round.
    projected = [
        ("hist_init", 0.2, COLORS["hist_init"]),
        ("hist_scan", 1.0, COLORS["hist_scan"]),
        ("hist_reduce (NoC all-reduce+broadcast)", 1.0, COLORS["hist_reduce"]),
        ("coll_scan", 4.0, COLORS["coll_scan"]),
        ("radix_select_1 (8 CTA, 1 NoC reduce)", 1.6, COLORS["radix_select_1"]),
        ("radix_select_2 (8 CTA, 1 NoC reduce)", 1.6, COLORS["radix_select_2"]),
        ("radix_emit", 0.5, COLORS["radix_emit"]),
        ("launch/graph", 0.8, COLORS["launch"]),
    ]
    base = sum(v for _n, v, _c in projected)
    projected.append(("co-residency/slack", max(0.0, 13.0 - base), COLORS["slack"]))
    projected_total = sum(v for _n, v, _c in projected)

    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0,
         "args": {"name": "GRV V2"}},
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1,
         "args": {"name": "total"}},
        {"ph": "X", "name": "GRV V2 total", "cat": "grv", "cname": "black",
         "pid": 1, "tid": 1, "ts": 0.0, "dur": args.gvr_us,
         "args": {"phase": "grv_total"}},
        {"ph": "M", "name": "process_name", "pid": 2, "tid": 0,
         "args": {"name": "measured ladder cluster=1"}},
        {"ph": "M", "name": "process_name", "pid": 3, "tid": 0,
         "args": {"name": "projected 8-CTA NoC (13 us potential)"}},
    ]
    for pid, name, rows in (
        (2, "measured", measured),
        (3, "projected", projected),
    ):
        ts = 0.0
        for idx, (label, dur, color) in enumerate(rows):
            events.append({"ph": "M", "name": "thread_name", "pid": pid,
                           "tid": idx + 1, "args": {"name": label}})
            events.append({"ph": "X", "name": label, "cat": name,
                           "cname": color, "pid": pid, "tid": idx + 1,
                           "ts": ts, "dur": dur,
                           "args": {"kind": name, "phase": label}})
            ts += dur
        events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": 1,
                       "args": {"name": "total"}})
        events.append({"ph": "X", "name": "total", "cat": "total",
                       "cname": "tab:cyan", "pid": pid, "tid": 1,
                       "ts": 0.0, "dur": ts,
                       "args": {"kind": name, "phase": "total"}})

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    trace_json = {"traceEvents": events, "displayTimeUnit": "ms"}
    (out / (STEM + ".json")).write_text(json.dumps(trace_json))

    html = """<!doctype html><html><head><meta charset="utf-8">
<title>__TITLE__</title><style>html,body{margin:0;height:100%}#p{width:100%;height:100vh;border:0}</style>
</head><body><iframe id="p" src="https://ui.perfetto.dev" allowfullscreen></iframe>
<script>
const TRACE=__TRACE__;const f=document.getElementById('p');
function open(){const b=new TextEncoder().encode(JSON.stringify(TRACE)).buffer;
f.contentWindow.postMessage({perfetto:{type:'openTrace',buffer:b}},'https://ui.perfetto.dev');}
window.addEventListener('message',e=>{if(e.origin==='https://ui.perfetto.dev'&&e.data==='PONG')open();});
f.onload=()=>f.contentWindow.postMessage('PING','https://ui.perfetto.dev');
</script></body></html>"""
    title = (f"Ladder measured {fast_us:.1f} us vs projected 8-CTA NoC "
             f"{projected_total:.1f} us (k{args.K} L={args.L})")
    (out / (STEM + ".html")).write_text(
        html.replace("__TITLE__", title).replace("__TRACE__", json.dumps(trace_json))
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = [
        (f"GRV V2 total {args.gvr_us:.1f} us",
         [(args.gvr_us, COLORS["grv"])]),
        (f"measured cluster=1 ladder {fast_us:.1f} us",
         [(dur, color) for _n, dur, color in measured]),
        (f"projected 8-CTA NoC {projected_total:.1f} us potential",
         [(dur, color) for _n, dur, color in projected]),
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    for y, (label, bars) in enumerate(rows):
        left = 0.0
        for dur, color in bars:
            ax.barh(y, dur, left=left, height=0.55, color=color)
            left += dur
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("time since kernel start (us)")
    ax.set_title(
        f"TopK ladder measured vs projected 8-CTA NoC - k{args.K} L={args.L}\n"
        f"measured {fast_us:.2f} us; projected {projected_total:.2f} us "
        f"(one NoC all-reduce+broadcast per radix round, 2 rounds)"
    )
    ax.grid(True, axis="x", alpha=0.3)
    handles = []
    seen = set()
    for label, dur, color in measured + projected:
        key = label
        if key not in seen:
            handles.append(Patch(color=color, label=label))
            seen.add(key)
    ax.legend(handles=handles, loc="upper right", fontsize=7, ncol=2, frameon=True)
    fig.tight_layout()
    (out / (STEM + ".png")).write_text("")  # placeholder to fail loudly if save fails
    fig.savefig(out / (STEM + ".png"), dpi=160)
    print(f"measured={fast_us:.2f} us scan={scan_us:.2f} merge={merge_us:.2f} "
          f"launch={launch_us:.2f}")
    print(f"projected={projected_total:.2f} us (model, not measured)")
    print("wrote", out / (STEM + ".json"))
    print("wrote", out / (STEM + ".html"))
    print("wrote", out / (STEM + ".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
