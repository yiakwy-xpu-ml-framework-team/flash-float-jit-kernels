#!/usr/bin/env python3
"""Render the single-kernel ladder trace (no inter-kernel launch gaps).

The ladder kernel writes per-CTA `%globaltimer` timestamps (debug=1).  This
script groups them by physical SM, adds the measured GVR V2 total, and writes
the same JSON/HTML/PNG triplet used by the c8x14 reference chart.

Usage:
    CUDA_VISIBLE_DEVICES=4 python benchmark/viz/topk/gen_ladder_trace.py \
        --L 1048576 --K 2048 --gvr-us 15.8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
STEM = "compare_k2048_L1048576_bs1_c8x14_against_grv"

PHASES = [
    # (start slot, end slot, event name, color)
    (0, 10, "hist_init", "tab:gray"),
    (10, 1, "hist_scan", "tab:blue"),
    (1, 2, "hist_reduce", "tab:purple"),
    (2, 3, "coll_scan", "tab:orange"),
    (3, 4, "last_arrival", "tab:gray"),
    (4, 5, "cand_union", "tab:olive"),
    (5, 6, "radix_scan", "tab:green"),
    (6, 7, "radix_refine_hi", "tab:red"),
    (7, 8, "radix_refine_lo", "tab:pink"),
    (8, 9, "radix_emit", "tab:cyan"),
]
SCAN_NAMES = ["hist_init", "hist_scan", "hist_reduce", "coll_scan"]
MERGE_NAMES = ["last_arrival", "cand_union", "radix_scan",
               "radix_refine_hi", "radix_refine_lo", "radix_emit"]
COLORS = {
    "total": "tab:cyan",
    "wait": "lightgray",
    "grv": "black",
    "radix_refine": "tab:pink",
    **{name: color for _s, _e, name, color in PHASES},
}


def _load_trace(length: int, k: int):
    from jit_kernel.topk_indexer import _ladder_workspace, _sampled_module

    torch.manual_seed(20261207)
    scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    props = torch.cuda.get_device_properties(0)
    nc = min(int(props.multi_processor_count), 512)
    cap = 512
    sample_step = (int(length) // 128 // 32) * 32
    stream = torch.cuda.current_stream().cuda_stream
    ws = _ladder_workspace(scores.device, stream, nc, cap)
    module = _sampled_module()
    module.fast_topk_ladder(
        scores, out, ws["slab"], ws["cnt_lo"], ws["cnt_hi"], ws["ovf"],
        ws["arrival"], ws["fallback"], ws["dbg"], ws["scratch"], ws["trace"],
        ws["g_cursor"], 1, 0, int(k), nc, cap, sample_step, 1024,
    )
    torch.cuda.synchronize()
    ref = torch.topk(scores, k, dim=1, sorted=False).values.sort(dim=1).values
    got = scores.gather(1, out.long()).sort(dim=1).values
    maxdiff = float((got - ref).abs().max())
    if maxdiff != 0.0:
        raise SystemExit(f"ladder trace is not exact: maxdiff={maxdiff}")
    return ws["trace"].cpu().view(nc, 16).numpy(), nc


def _intervals(row, merge: bool, use24: bool = False):
    """Return [(name, start, end)] for one CTA using the vocabulary slots."""
    names = SCAN_NAMES + (MERGE_NAMES if merge else [])
    out = []
    for s_slot, e_slot, name, _color in PHASES:
        if name not in names:
            continue
        if use24 and name in ("radix_refine_hi", "radix_refine_lo"):
            continue
        if use24 and name == "radix_scan":
            # The 24-bit path does delta then one packed low8 pass.
            s = int(row[5]); e = int(row[6])
            if s and e and e >= s:
                out.append(("radix_scan", s, e))
            s = int(row[6]); e = int(row[8])
            if s and e and e >= s:
                out.append(("radix_refine", s, e))
            continue
        s = int(row[s_slot]); e = int(row[e_slot])
        if s and e and e >= s:
            out.append((name, s, e))
    return out


def _wait_intervals(stages):
    if not stages:
        return []
    pts = sorted([(s, e) for _name, s, e in stages])
    merged = []
    for s, e in pts:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    waits = []
    start = merged[0][0]
    for s, e in merged[1:]:
        if s > start:
            waits.append((start, s))
        start = max(start, e)
    return waits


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
    base = int(starts[valid].min())
    merge_ctas = [i for i in range(n_cta) if trace[i, 4] > 0 and trace[i, 9] > 0]
    if not merge_ctas:
        raise SystemExit("no merge CTA found in ladder trace")
    merge_cta = max(merge_ctas, key=lambda i: int(trace[i, 9]))
    smids = trace[:, 15]
    # One CTA per SM in the 114-CTA launch.
    by_sm = {}
    for cta in range(n_cta):
        if not valid[cta]:
            continue
        sm = int(smids[cta])
        if sm not in by_sm or int(trace[cta, 0]) < int(trace[by_sm[sm], 0]):
            by_sm[sm] = cta
    merge_sm = int(smids[merge_cta])
    lanes = [sm for sm in sorted(by_sm) if 0 <= sm < 8]

    all_starts = [int(trace[c, 0]) for c in by_sm.values()]
    all_ends = []
    for c in by_sm.values():
        row = trace[c]
        for slot in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            if row[slot]:
                all_ends.append(int(row[slot]))
    fast_base = min(all_starts)
    fast_end = max(all_ends)
    fast_us = (fast_end - fast_base) / 1000.0

    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0,
         "args": {"name": "GRV V2"}},
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1,
         "args": {"name": "total"}},
        {"ph": "X", "name": "GRV V2 total", "cat": "grv", "cname": "black",
         "pid": 1, "tid": 1, "ts": 0.0, "dur": args.gvr_us,
         "args": {"phase": "grv_total"}},
        {"ph": "M", "name": "process_name", "pid": 2, "tid": 0,
         "args": {"name": "fast_topk_v3 ladder [global]"}},
        {"ph": "M", "name": "thread_name", "pid": 2, "tid": 1,
         "args": {"name": "total"}},
        {"ph": "X", "name": "total", "cat": "total", "cname": COLORS["total"],
         "pid": 2, "tid": 1, "ts": 0.0, "dur": fast_us,
         "args": {"phase": "total"}},
    ]

    png_rows = [
        ("GRV V2 total", [(0.0, args.gvr_us, COLORS["grv"])]),
        ("ladder [global] total", [(0.0, fast_us, COLORS["total"])]),
    ]

    mrow = trace[merge_cta]
    use24 = (mrow[7] == 0 and mrow[8] > 0)
    mstages = _intervals(mrow, True, use24)
    for idx, (name, s, e) in enumerate(mstages):
        ts = (s - fast_base) / 1000.0
        dur = (e - s) / 1000.0
        events.append({
            "ph": "M", "name": "thread_name", "pid": 2,
            "tid": 2 + idx, "args": {"name": name},
        })
        events.append({
            "ph": "X", "name": name, "cat": name, "cname": COLORS[name],
            "pid": 2, "tid": 2 + idx,
            "ts": ts, "dur": dur, "args": {"phase": name, "cta": merge_cta},
        })
        png_rows.append((f"merge CTA [global] {name}", [(ts, dur, COLORS[name])]))

    sm0_active = 0.0
    for lane, sm in enumerate(lanes):
        cta = by_sm[sm]
        row = trace[cta]
        pid = 3 + lane
        stages = _intervals(row, False)
        if not stages:
            continue
        total_start = min(s for _name, s, _e in stages)
        total_end = max(e for _name, _s, e in stages)
        events.extend([
            {"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
             "args": {"name": f"SM{sm} [ladder]"}},
            {"ph": "M", "name": "thread_name", "pid": pid, "tid": 1,
             "args": {"name": "total"}},
            {"ph": "X", "name": "total", "cat": "total",
             "cname": COLORS["total"], "pid": pid, "tid": 1,
             "ts": (total_start - fast_base) / 1000.0,
             "dur": (total_end - total_start) / 1000.0,
             "args": {"phase": "total", "cta": cta}},
        ])
        png_rows.append((f"SM{sm} [ladder] total",
                         [((total_start - fast_base) / 1000.0,
                           (total_end - total_start) / 1000.0, COLORS["total"])]))
        for tid, (name, s, e) in enumerate(stages, start=2):
            ts = (s - fast_base) / 1000.0
            dur = (e - s) / 1000.0
            events.append({"ph": "M", "name": "thread_name", "pid": pid,
                           "tid": tid, "args": {"name": name}})
            events.append({"ph": "X", "name": name, "cat": name,
                           "cname": COLORS[name], "pid": pid, "tid": tid,
                           "ts": ts, "dur": dur,
                           "args": {"phase": name, "cta": cta}})
            png_rows.append((f"SM{sm} {name}", [(ts, dur, COLORS[name])]))
        waits = _wait_intervals(stages)
        if waits:
            tid = 2 + len(stages)
            events.append({"ph": "M", "name": "thread_name", "pid": pid,
                           "tid": tid, "args": {"name": "wait"}})
            for ws, we in waits:
                events.append({"ph": "X", "name": "wait", "cat": "wait",
                               "cname": COLORS["wait"], "pid": pid, "tid": tid,
                               "ts": (ws - fast_base) / 1000.0,
                               "dur": (we - ws) / 1000.0,
                               "args": {"phase": "wait", "cta": cta}})
            png_rows.append((f"SM{sm} wait",
                             [((ws - fast_base) / 1000.0, (we - ws) / 1000.0,
                               COLORS["wait"]) for ws, we in waits]))
        if sm == min(lanes):
            sm0_active = sum(e - s for _n, s, e in stages) / 1000.0

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    trace_json = {"traceEvents": events, "displayTimeUnit": "ms"}
    json_path = out / (STEM + ".json")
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
    title = (f"TopK ladder stage comparison k={args.K} L={args.L} bs=1 "
             f"(against GRV V2)")
    html_path = out / (STEM + ".html")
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
    for y, (label, bars) in enumerate(png_rows):
        for ts, dur, color in bars:
            ax.barh(y, dur, left=ts, height=0.72, color=color)
    ax.set_yticks(range(len(png_rows)))
    ax.set_yticklabels([r[0] for r in png_rows], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("time since kernel start (us)")
    ax.set_title(
        f"Topk ladder stage comparison - k{args.K} L={args.L} bs=1 - against GRV\n"
        f"single normal kernel, 114 CTAs; SM{min(lanes)} active {sm0_active:.2f} us; "
        f"global span {fast_us:.2f} us"
    )
    ax.grid(True, axis="x", alpha=0.3)
    handles = [Patch(color=c, label=n) for n, c in COLORS.items()]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0),
              fontsize=6, ncol=2, frameon=True)
    fig.tight_layout()
    png_path = out / (STEM + ".png")
    fig.savefig(png_path, dpi=160)
    print("wrote", png_path)
    print(f"candidates merge_cta={merge_cta} merge_sm={merge_sm} "
          f"lanes={lanes} fast_us={fast_us:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
