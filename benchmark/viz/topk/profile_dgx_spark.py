#!/usr/bin/env python3
"""Profile the DGX Spark top-k and emit a Perfetto timeline + PNG.

This is the NVIDIA sibling of ``profile_amd_strix_halo.py``; the section
layout and helper names intentionally mirror it.  The v2 split kernel writes
``[v2trace]`` records from split blocks 0..3 with ``%globaltimer``; the host
runs one trace child, parses the per-SM stage records, and then:

  1. measures the clean v2 end-to-end latency,
  2. measures the optional GVR V2 reference,
  3. builds total tracks for GVR and SM0-SM3,
  4. builds stage tracks for SM0, or SM0/SM1 when the SM totals differ,
  5. writes <prefix>.json (Perfetto/Chrome), <prefix>.html (Perfetto UI),
     and <prefix>.png (same timeline, with per-SM stage details).

Path selection:

  --path default / --path sampled
      fast_topk_v3 default dispatch; on GB10 this is the sampled
      hist_radix front-end (the 19.8us benchmark number).
  --path v2
      forced FLASH_FLOAT_TOPK_PREFER_SPLIT_V2=1 split path.  It uses the
      sampled front-end by default; set FLASH_FLOAT_TOPK_V2_SAMPLE=0 for the
      full-histogram reference.  This is the path drawn in the chart.
  --path hist
      call _fast_topk_hist_radix directly.

Stage names are the shared hist_fast/default_impl vocabulary:

  hist    local 256-bin histogram + NoC cluster reduce
  suffix  cross-cluster sum + 256-bin suffix scan + threshold bin
  collect per-block offsets + extraction scan (output picks + boundary slab)
  refine  head-cluster residual radix rounds + exact-tie fill

Example:

  python benchmark/viz/topk/profile_dgx_spark.py \
      --L 1048576 --k 2048 --emit-compare

Output: benchmark/viz/topk/compare_k2048_L1048576_bs1_c8x14_against_grv.{json,html,png}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
KERNEL_DIR = ROOT / "jit_kernel" / "csrc" / "topk_indexer"
SELF = Path(__file__).resolve()

# NVIDIA sibling of profile_amd_strix_halo.py: same section order and helper
# names.  The only structural difference is the trace source: AMD copies a
# trace_read() symbol, NVIDIA v2 reads device printf records from a child.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRACE_BLOCKS = 4
SAMPLE_SMS = 4
COMPARE_STEM = "compare_k2048_L1048576_bs1_c8x14_against_grv"
STAGE_ORDER = ["hist", "suffix", "collect", "wait", "refine", "sort"]
STAGE_COLORS = {
    "hist": "#1f77b4",
    "suffix": "#ff7f0e",
    "collect": "#9467bd",
    "wait": "#7f7f7f",
    "refine": "#d62728",
    "sort": "#bcbd22",
    "total": "#2ca02c",
    "gvr": "#000000",
}

# `[v2trace]` is emitted once per sampled split block.  `head=1` marks the
# blocks that stay in cluster 0 for the exact refinement; `head=0` blocks
# exit after the extraction scan.
_V2TRACE_RE = re.compile(
    r"\[v2trace\]\s+sm=(\d+)\s+head=(\d+)\s+hist=([0-9.]+)\s+"
    r"cluster=([0-9.]+)\s+thr=([0-9.]+)\s+off=([0-9.]+)\s+"
    r"scan=([0-9.]+)\s+wait=([0-9.]+)\s+refine=([0-9.]+)\s+"
    r"total=([0-9.]+)\s+us"
)
_V2TRACE_LEGACY_RE = re.compile(
    r"\[v2trace\]\s+hist=([0-9.]+)\s+cluster=([0-9.]+)\s+"
    r"thr=([0-9.]+)\s+off=([0-9.]+)\s+scan=([0-9.]+)\s+"
    r"refine=([0-9.]+)\s+total=([0-9.]+)\s+us"
)


# ---------------------------------------------------------------------------
# Traced JIT module / timing
# ---------------------------------------------------------------------------
def source_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(KERNEL_DIR.rglob("*")):
        if p.is_file() and p.suffix in (".cu", ".cuh", ".hip", ".h"):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_traced(trace: bool = True, force_v2: bool = True):
    """Import the NVIDIA dispatcher with TOPK_TRACE compiled on/off.

    ``force_v2`` selects the experimental split path; ``force_v2=False``
    leaves the production dispatch (hist_radix on GB10) in place.
    """
    os.environ["FLASH_FLOAT_TOPK_PROFILE"] = "1" if trace else "0"
    os.environ["TOPK_TRACE"] = "1" if trace else "0"
    os.environ["FLASH_FLOAT_TOPK_GEOMETRY"] = "1" if trace else "0"
    if force_v2:
        os.environ["FLASH_FLOAT_TOPK_PREFER_SPLIT_V2"] = "1"
        os.environ["FLASH_FLOAT_TOPK_SPLIT_V2"] = "1"
    else:
        os.environ.pop("FLASH_FLOAT_TOPK_PREFER_SPLIT_V2", None)
        os.environ.pop("FLASH_FLOAT_TOPK_SPLIT_V2", None)

    from jit_kernel.topk_indexer import (  # noqa: E402
        _fast_topk_hist_radix,
        fast_topk_v3,
    )

    return SimpleNamespace(
        fast_topk_v3=fast_topk_v3,
        hist_radix=_fast_topk_hist_radix,
    )


def run_once(module, raw, out, lengths, k):
    module.fast_topk_v3(raw, lengths, k, out=out)
    torch.cuda.synchronize()


def parse_trace(stdout: str) -> dict[int, dict[str, float]]:
    """Return {sampled_split_block: {stage: us}} using the last line per block."""
    per_sm: dict[int, dict[str, float]] = {}
    for m in _V2TRACE_RE.finditer(stdout):
        per_sm[int(m.group(1))] = {
            "head": float(m.group(2)),
            "hist": float(m.group(3)),
            "cluster": float(m.group(4)),
            "thr": float(m.group(5)),
            "off": float(m.group(6)),
            "scan": float(m.group(7)),
            "wait": float(m.group(8)),
            "refine": float(m.group(9)),
            "total": float(m.group(10)),
        }
    if per_sm:
        return {b: per_sm[b] for b in sorted(per_sm)[:TRACE_BLOCKS]}
    # Compatibility with a cached kernel that printed one aggregate line.
    for m in _V2TRACE_LEGACY_RE.finditer(stdout):
        per_sm[0] = {
            "head": 1.0,
            "hist": float(m.group(1)),
            "cluster": float(m.group(2)),
            "thr": float(m.group(3)),
            "off": float(m.group(4)),
            "scan": float(m.group(5)),
            "wait": 0.0,
            "refine": float(m.group(6)),
            "total": float(m.group(7)),
        }
    return {b: per_sm[b] for b in sorted(per_sm)[:TRACE_BLOCKS]}


def read_trace(args):
    """Run one trace child and parse its per-split ``[v2trace]`` records.

    NVIDIA v2 emits its stage timestamps with device printf, so unlike the AMD
    ``trace_read`` symbol the trace is read from a dedicated child process.
    The child is trace-enabled; the parent stays trace-free for clean timing.
    """
    env = dict(os.environ)
    env.update({
        "FLASH_FLOAT_TOPK_PROFILE": "1",
        "TOPK_TRACE": "1",
        "FLASH_FLOAT_TOPK_TRACE_REFINE": "0",
        "FLASH_FLOAT_TOPK_PREFER_SPLIT_V2": "1",
        "FLASH_FLOAT_TOPK_SPLIT_V2": "1",
    })
    cmd = [
        sys.executable, str(SELF),
        "--L", str(args.L), "--k", str(args.k),
        "--path", "v2", "--iters", "2", "--seed", str(args.seed),
        "--trace-once",
    ]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True,
                          check=True)
    if args.trace_refine:
        # Diagnostic only: the rank-0 refine printf inflates the SM0 trace,
        # so run it in a separate child instead of feeding it to the chart.
        detail_env = dict(env)
        detail_env["FLASH_FLOAT_TOPK_TRACE_REFINE"] = "1"
        detail = subprocess.run(cmd, env=detail_env, text=True,
                                capture_output=True, check=True)
        refine_lines = [
            line for line in detail.stdout.splitlines()
            if "[v2traceB]" in line or "[v2traceS]" in line
        ]
        if refine_lines:
            print("refine detail:", refine_lines[-1], flush=True)
    return parse_trace(proc.stdout)


def burst_ms(fn, iters: int, bursts: int, flush=None) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(bursts):
        if flush is not None:
            flush.zero_()
            torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) / iters)
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Stage extraction
# ---------------------------------------------------------------------------
# Slot map recorded by the v2 [v2trace] line:
#   sm, head, hist, cluster, thr, off, scan, wait, refine, total.
# The canonical hist_fast/default_impl vocabulary groups the sub-stages as:
#   hist = hist + cluster, suffix = thr, collect = off + scan, refine = refine;
#   wait is the head-cluster arrival wait (all split blocks -> rank 0).
def span(tr, block, name, scale):
    """Return one raw v2 stage duration in microseconds."""
    return float(tr[block].get(name, 0.0)) * scale


def total_ticks(tr, block):
    return max(0.0, float(tr[block].get("total", 0.0)))


def canonical_stages(tr, block, scale):
    """Group v2 sub-stages onto the hist_fast/default_impl vocabulary."""
    refine = span(tr, block, "refine", scale)
    if not tr[block].get("head", 1.0):
        refine = 0.0
    return [
        ("hist", span(tr, block, "hist", scale)
         + span(tr, block, "cluster", scale)),
        ("suffix", span(tr, block, "thr", scale)),
        ("collect", span(tr, block, "off", scale)
         + span(tr, block, "scan", scale)),
        ("wait", span(tr, block, "wait", scale)),
        ("refine", refine),
    ]


def block_tracks(tr, block, scale, label):
    """Return (total_us, grouped stage events, owner detail events).

    Same-type stages share one track.  v2 has no owner-only stages, so the
    owner list is empty; the tuple shape matches profile_amd_strix_halo.py.
    """
    total_us = total_ticks(tr, block) * scale
    grouped = []
    ts = 0.0
    for name, dur in canonical_stages(tr, block, scale):
        if dur > 0.0:
            grouped.append((name, [(ts, dur, name)]))
        ts += dur
    return total_us, grouped, []


def _same_totals(totals: dict[int, float]) -> bool:
    if len(totals) <= 1:
        return True
    lo, hi = min(totals.values()), max(totals.values())
    return (hi - lo) <= max(0.25, 0.02 * hi)


# ---------------------------------------------------------------------------
# Baseline selection
# ---------------------------------------------------------------------------
def select_baseline(raw, lengths, k, ref_us):
    """Return (label, short_label, note, fn).

    TensorRT-LLM GVR V2 is optional.  On GB10/sm121 it is not importable, so
    the chart falls back to the measured ``--gvr-us`` reference; on H100 it can
    be measured directly with the same path as bench_topk_gvr.py.
    """
    try:
        import tensorrt_llm  # noqa: F401
        from tensorrt_llm._torch.kernels.blackwell.top_k import (  # noqa: E402
            gvr_topk_decode_self_sampling_host as gvr,
        )

        props = torch.cuda.get_device_properties(0)
        sm = props.major * 10 + props.minor
        supported = getattr(gvr, "SUPPORTED_SM_VERSIONS", None)
        if supported is not None and sm not in supported:
            raise RuntimeError(f"SM{sm} is not in GVR SUPPORTED_SM_VERSIONS")

        B, L = raw.shape
        pre_idx = torch.randint(
            0, L, (B, k), device=raw.device, dtype=torch.int32)
        gvr_out = torch.full(
            (B, k), -1, device=raw.device, dtype=torch.int32)
        length = int(lengths[0].item())
        return (
            "GVR V2",
            "GVR V2",
            "TensorRT-LLM GVR V2 measured on this device.",
            lambda: gvr.run(raw, pre_idx, length, gvr_out),
        )
    except Exception as exc:
        return (
            "GVR V2 (H100/H800)",
            "GVR V2 (H100/H800)",
            f"TensorRT-LLM GVR V2 is unavailable on this machine ({exc}); "
            f"the {ref_us:.2f} us bar is H100/H800 reference data "
            "(--gvr-us).",
            None,
        )


# ---------------------------------------------------------------------------
# Tracks and output
# ---------------------------------------------------------------------------
def build_tracks(tr, t_base_us, t_ours_us, baseline_label, baseline_note):
    baseline = dict(name=f"{baseline_label} total", cat="baseline",
                    color=STAGE_COLORS["gvr"],
                    events=[(0.0, t_base_us, "total")])
    if not tr:
        # No stage records: still show the two totals.
        return [
            baseline,
            dict(name="ours total", cat="ours",
                 color=STAGE_COLORS["total"],
                 events=[(0.0, t_ours_us, "total")]),
        ]

    blocks = sorted(tr)[:SAMPLE_SMS]
    totals = {b: total_ticks(tr, b) for b in blocks}
    max_ticks = max(1.0, max(totals.values()))
    scale = t_ours_us / max_ticks
    same = _same_totals({b: totals[b] * scale for b in blocks})
    stage_blocks = blocks[:1] if same else blocks[:2]

    tracks = [baseline]
    for b in blocks:
        tracks.append(dict(name=f"SM{b} total", cat="ours",
                           color=STAGE_COLORS["total"],
                           events=[(0.0, totals[b] * scale, "total")]))
    for b in stage_blocks:
        _total_us, base, owner = block_tracks(tr, b, scale, f"SM{b}")
        for name, evs in base:
            tracks.append(dict(name=f"SM{b} {name}", cat="stage",
                               color=STAGE_COLORS[name], events=evs))
        for name, evs in owner:
            tracks.append(dict(name=f"SM{b} {name}", cat="stage",
                               color=STAGE_COLORS[name], events=evs))
    return tracks


def write_perfetto(path: Path, title: str, tracks, baseline_note):
    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0,
         "args": {"name": title, "baseline_note": baseline_note}},
    ]
    for i, track in enumerate(tracks, start=1):
        events.append({
            "ph": "M", "name": "thread_name", "pid": 1, "tid": i,
            "args": {"name": track["name"]},
        })
        for ts, dur, label in track["events"]:
            events.append({
                "ph": "X", "name": label, "cat": track["cat"],
                "cname": track["color"], "pid": 1, "tid": i,
                "ts": round(ts, 6), "dur": round(dur, 6),
                "args": {"track": track["name"], "label": label,
                         "us": round(dur, 3)},
            })
    trace = {"traceEvents": events, "displayTimeUnit": "ms"}
    path.write_text(json.dumps(trace, separators=(",", ":")))
    return trace


def write_html(path: Path, title: str, trace):
    trace_json = json.dumps(trace, separators=(",", ":"))
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>{title}</title>
<style>html,body{{margin:0;height:100%;font-family:sans-serif}}
#p{{width:100%;height:100vh;border:0}}</style></head><body>
<iframe id="p" src="https://ui.perfetto.dev" allowfullscreen></iframe>
<script>
const TRACE = {trace_json};
const f=document.getElementById('p');
function openTrace(){{const b=new TextEncoder().encode(JSON.stringify(TRACE)).buffer;
f.contentWindow.postMessage({{perfetto:{{type:'openTrace',buffer:b}}}},'https://ui.perfetto.dev');}}
window.addEventListener('message',e=>{{if(e.origin==='https://ui.perfetto.dev'&&e.data==='PONG')openTrace();}});
f.onload=()=>f.contentWindow.postMessage('PING','https://ui.perfetto.dev');
</script></body></html>
"""
    path.write_text(html)


def _font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def write_png(path: Path, title: str, tracks, t_base_us, t_ours_us,
              baseline_short, baseline_note, sampled: bool):
    totals = tracks[:1] + [
        t for t in tracks[1:] if t["name"].endswith(" total")
    ]
    sm_totals = [t for t in totals if t["name"].startswith("SM")]
    same = _same_totals({
        i: t["events"][0][1] for i, t in enumerate(sm_totals)
    }) if sm_totals else True
    stages = [
        t for t in tracks
        if t["name"].startswith("SM") and not t["name"].endswith(" total")
    ]
    stage_rows = sorted(
        stages,
        key=lambda t: (
            int(t["name"].split()[0][2:]),
            STAGE_ORDER.index(t["name"].split(" ", 1)[1])
            if t["name"].split(" ", 1)[1] in STAGE_ORDER else 99,
        ),
    )
    stage_sms = sorted({
        int(t["name"].split()[0][2:]) for t in stage_rows
    })

    n_tot = len(totals)
    n_stage = len(stage_rows)
    H = 112 + 30 + n_tot * 58 + 60
    H += (30 + n_stage * 58 + 60) if n_stage else 80
    H += 190
    W = 1800
    left, right = 380, 60
    f_title = _font(30)
    f_sub = _font(20)
    f_label = _font(18)
    f_value = _font(15)
    f_axis = _font(16)
    f_panel = _font(21)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((left, 24), title, fill="#111111", font=f_title)
    d.text(
        (left, 66),
        f"{baseline_short} {t_base_us/1000:.4f} ms   |   "
        f"ours {t_ours_us/1000:.4f} ms   "
        f"({t_ours_us/t_base_us:.2f}x of {baseline_short}, lower is better)",
        fill="#444444", font=f_sub,
    )

    def panel(items, y0, x_max, heading):
        plot_w = W - left - right
        plot_h = len(items) * 58
        d.text((left, y0), heading, fill="#222222", font=f_panel)
        y0 += 30
        for i in range(6):
            x = left + int(plot_w * i / 5)
            d.line([(x, y0 - 4), (x, y0 + plot_h + 4)], fill="#ececec")
            d.text((x - 16, y0 + plot_h + 10), f"{x_max*i/5:.0f}",
                   fill="#666666", font=f_axis)
        d.text((left + plot_w // 2 - 40, y0 + plot_h + 36), "time (us)",
               fill="#666666", font=f_axis)
        for idx, track in enumerate(items):
            ry0 = y0 + idx * 58
            ry1 = ry0 + 44
            cy = (ry0 + ry1) // 2
            d.rectangle([(18, cy - 9), (34, cy + 9)], fill=track["color"])
            d.text((44, cy - 11), track["name"], fill="#111111", font=f_label)
            for ts, dur, label in track["events"]:
                x0 = left + int(plot_w * ts / x_max)
                x1 = left + int(plot_w * (ts + dur) / x_max)
                if x1 <= x0:
                    x1 = x0 + 1
                d.rectangle([(x0, ry0 + 6), (x1, ry1 - 6)],
                            fill=track["color"], outline="#333333")
                txt = f"{label} {dur:.2f}us"
                if x1 - x0 > 120:
                    d.text((x0 + 4, cy - 8), txt, fill="white", font=f_value)
                else:
                    d.text((x1 + 4, cy - 8), txt, fill="#333333",
                           font=f_value)
        return y0 + plot_h + 60

    total_sms = sorted({
        int(t["name"].split()[0][2:]) for t in sm_totals
    })
    tot_sm_span = (
        f"SM{total_sms[0]}-SM{total_sms[-1]}"
        if len(total_sms) > 1 else f"SM{total_sms[0]}"
    ) if total_sms else "SM0-SM3"
    x_full = max(
        [t_base_us] + [ts + dur for t in totals for ts, dur, _ in t["events"]]
    ) * 1.06
    x_zoom = max(
        [ts + dur for t in stage_rows for ts, dur, _ in t["events"]] + [1.0]
    ) * 1.15
    y = panel(totals, 112, x_full, f"totals ({baseline_short} / {tot_sm_span})")

    sm_label = "/".join(f"SM{sm}" for sm in stage_sms)
    if stage_rows:
        stage_names = []
        for track in stage_rows:
            name = track["name"].split(" ", 1)[1]
            if name not in stage_names:
                stage_names.append(name)
        panel(stage_rows, y + 10, x_zoom,
              f"{sm_label} stages (" + " / ".join(stage_names) + ")")
    else:
        d.text((left, y + 18),
               "no stage marks for this path; totals only.",
               fill="#666666", font=f_panel)

    if sampled:
        footer = [
            "sampled front-end: hist = 4096-point monotone-key threshold; "
            "collect = warp-aggregated candidate scan;",
            "suffix/cluster = 0; wait = head-cluster arrival wait; "
            "refine = replicated 24-bit select + parallel 8-CTA emit.",
        ]
    else:
        footer = [
            "hist = local 256-bin histogram + NoC cluster reduce; "
            "suffix = cross-cluster sum + suffix scan + threshold bin;",
            "collect = per-block offsets + extraction scan (output picks + "
            "boundary slab); wait = head-cluster arrival wait;",
            "refine = replicated select + parallel 8-CTA emit.",
        ]
    if same:
        footer.append(
            f"{tot_sm_span} totals match within 2%; only the SM0 stage "
            "breakdown is shown."
        )
    else:
        footer.append(
            f"{tot_sm_span} totals differ; {sm_label} stage breakdowns are "
            "shown. Non-head clusters exit after collect."
        )
        footer.append(
            "SM0-SM7 are the head cluster and all participate in the parallel "
            "refine; SM0 waits for every split block before it starts."
        )
    footer.extend(textwrap.wrap(baseline_note, width=150))
    fy = H - 24 - 19 * len(footer)
    for line in footer:
        d.text((18, fy), line, fill="#777777", font=f_axis)
        fy += 19
    img.save(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=1048576)
    ap.add_argument("--k", type=int, default=2048)
    ap.add_argument(
        "--path",
        choices=("default", "sampled", "v2", "hist", "both"),
        default="v2",
        help="default/sampled: production fast_topk_v3 dispatch (hist_radix "
             "sample on GB10); v2: forced split path (sampled by default, "
             "FLASH_FLOAT_TOPK_V2_SAMPLE=0 for full histogram); hist: "
             "_fast_topk_hist_radix directly",
    )
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--bursts", type=int, default=7)
    ap.add_argument(
        "--no-trace",
        action="store_true",
        help="compile the parent module without TOPK_TRACE for clean timing",
    )
    ap.add_argument("--trace-once", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--trace-refine", action="store_true",
                    help="print rank-0 refine sub-stages (inflates the trace; "
                         "the chart still uses the normal trace)")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--emit-compare", action="store_true",
                    help="write the Perfetto/HTML/PNG comparison triplet")
    ap.add_argument("--gvr-us", type=float, default=15.8,
                    help="GVR V2 reference latency when TensorRT-LLM is absent")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--outdir", "--out-dir", type=Path, dest="outdir",
                    default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    if args.emit_compare:
        # The comparison chart is specifically the v2 split path.
        args.path = "v2"

    props = torch.cuda.get_device_properties(0)
    print(
        f"gpu={props.name} sm={props.multi_processor_count} "
        f"cc={props.major}.{props.minor} src={source_hash()}",
        flush=True,
    )

    # Keep the parent trace-free when generating the chart: the one-shot
    # stage trace is read from a dedicated trace child in read_trace().
    trace_parent = args.trace_once or (
        not args.no_trace and not args.emit_compare)
    module = load_traced(
        trace=trace_parent,
        force_v2=args.path in ("v2", "both") or args.emit_compare,
    )

    torch.manual_seed(args.seed)
    raw = (
        torch.rand(1, args.L, device="cuda", dtype=torch.float32) * 255.0
    ).contiguous()
    lengths = torch.tensor([args.L], dtype=torch.int32, device="cuda")
    out = torch.full((1, args.k), -1, dtype=torch.int32, device="cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ref = torch.topk(
        raw, args.k, dim=1, sorted=False).values.sort(dim=1).values

    def check():
        got = raw.gather(1, out.long()).sort(dim=1).values
        maxdiff = float((got - ref).abs().max())
        unique = int(out.unique().numel())
        return maxdiff, unique

    if args.trace_once:
        # One warm call + one measured call: the latter's four [v2trace]
        # records all come from the same launch and the same clock window.
        run_once(module, raw, out, lengths, args.k)
        run_once(module, raw, out, lengths, args.k)
        return 0

    t_ours = None
    # The chart lives on the clean end-to-end median, not on the single-shot
    # trace, so use enough iterations even when --iters 1 keeps the trace
    # readable.
    timing_iters = max(args.iters, 20) if args.emit_compare else args.iters
    if args.path in ("default", "sampled"):
        run_once(module, raw, out, lengths, args.k)
        maxdiff, unique = check()
        print(f"{args.path} exact: maxdiff={maxdiff:.1e} unique={unique}",
              flush=True)
        fn = lambda: module.fast_topk_v3(  # noqa: E731
            raw, lengths, args.k, out=out)
        t_default = burst_ms(fn, timing_iters, args.bursts, flush)
        print(f"{args.path} median: {t_default * 1000.0:.2f} us", flush=True)

    if args.path in ("v2", "both") or args.emit_compare:
        run_once(module, raw, out, lengths, args.k)
        maxdiff, unique = check()
        print(f"v2 exact: maxdiff={maxdiff:.1e} unique={unique}", flush=True)
        fn = lambda: module.fast_topk_v3(  # noqa: E731
            raw, lengths, args.k, out=out)
        t_ours = burst_ms(fn, timing_iters, args.bursts, flush)
        print(f"v2 median: {t_ours * 1000.0:.2f} us", flush=True)

    if args.path in ("hist", "both"):
        fn = lambda: module.hist_radix(  # noqa: E731
            raw, lengths, args.k, out=out, validate=False)
        fn()
        torch.cuda.synchronize()
        maxdiff, unique = check()
        print(f"hist exact: maxdiff={maxdiff:.1e} unique={unique}", flush=True)
        t_hist = burst_ms(fn, timing_iters, args.bursts, flush)
        print(f"hist median: {t_hist * 1000.0:.2f} us", flush=True)

    if not args.emit_compare:
        return 0

    if t_ours is None:
        raise SystemExit("v2 timing is required for the comparison chart")

    base_label, base_short, base_note, base_fn = select_baseline(
        raw, lengths, args.k, args.gvr_us)
    if base_fn is not None:
        t_base = burst_ms(base_fn, timing_iters, args.bursts, flush)
    else:
        t_base = args.gvr_us / 1000.0

    tr = read_trace(args)
    if not tr:
        raise SystemExit(
            "no [v2trace] records; run the child with TOPK_TRACE=1")

    v2_sample = os.environ.get("FLASH_FLOAT_TOPK_V2_SAMPLE", "1") != "0"
    mode = "forced split, sampled" if v2_sample else "forced split"
    title = (
        f"DGX Spark fast_topk_v3 v2 ({mode}) k={args.k} "
        f"L={args.L} bs=1"
    )
    tracks = build_tracks(
        tr, t_base * 1000.0, t_ours * 1000.0, base_label, base_note)
    front_end = "sampled" if v2_sample else "full-histogram"
    chart_note = (
        base_note + f" v2 front-end: {front_end}. SM0-SM3 tracks are one-shot "
        "%globaltimer samples scaled to the clean v2 median; stage names "
        "follow the shared hist_fast/default_impl vocabulary."
    )

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    stem = args.prefix or COMPARE_STEM
    json_path = outdir / f"{stem}.json"
    html_path = outdir / f"{stem}.html"
    png_path = outdir / f"{stem}.png"

    trace = write_perfetto(json_path, title, tracks, chart_note)
    write_html(html_path, title, trace)
    write_png(png_path, title, tracks, t_base * 1000.0, t_ours * 1000.0,
              base_short, chart_note, v2_sample)

    blocks = sorted(tr)[:SAMPLE_SMS]
    raw_totals = {b: total_ticks(tr, b) for b in blocks}
    scale = t_ours * 1000.0 / max(1.0, max(raw_totals.values()))
    totals = {b: raw_totals[b] * scale for b in blocks}
    same = _same_totals(totals)
    stage_sms = blocks[:1] if same else blocks[:2]

    print(f"B=1 L={args.L} k={args.k}")
    print(f"  {base_label:<20} {t_base * 1000:9.3f} us")
    print(f"  ours total          {t_ours * 1000:9.3f} us")
    print(f"  speedup vs GVR      {t_base / t_ours:9.2f}x")
    print("  v2 totals: " + ", ".join(
        f"SM{b}={totals[b]:.2f}us" for b in blocks))
    print("  v2 stage rows: " + ", ".join(f"SM{b}" for b in stage_sms)
          + (" (totals equal)" if same else " (totals differ)"))
    print(f"  wrote {json_path}")
    print(f"  wrote {html_path}")
    print(f"  wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
