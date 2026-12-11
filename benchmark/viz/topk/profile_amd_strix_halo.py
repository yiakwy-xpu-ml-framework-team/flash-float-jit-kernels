#!/usr/bin/env python3
"""Profile the AMD Strix Halo top-k and emit a Perfetto timeline + PNG.

`topk_indexer_radix_traced.cu` compiles the production TU with
`TOPK_STAGE_TRACE=1`.  Stages record clock64() for blocks 0..7; the host copies
the symbol into a tensor through `trace_read`.  This script:

  1. loads the traced module and runs it twice (warm + measured),
  2. reads the per-block stage timestamps,
  3. measures torch.topk, the SGLang k=2048 fast_topk_v2 operator (or the
     separate DeepSeek V4 topk for k<=1024), and fast_topk_v3,
  4. writes <prefix>.json (Perfetto/Chrome), <prefix>.html (Perfetto UI), and
     <prefix>.png (same timeline, with SM0 stage details).

Example:

  python benchmark/viz/topk/profile_amd_strix_halo.py \
      --B 1 --L 200000 --k 2048 --dist gaussian

Output: benchmark/viz/topk/amd_compare_k2048_L200000_bs1.{json,html,png}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import textwrap
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
KERNEL_DIR = ROOT / "jit_kernel" / "csrc" / "topk_indexer"
TRACED_CU = Path(__file__).with_name("topk_indexer_radix_traced.cu")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EF = torch.empty(0, dtype=torch.float32, device="cuda")
EI = torch.empty(0, dtype=torch.int32, device="cuda")

TRACE_BLOCKS = 8
TRACE_SLOTS = 32
SAMPLE_SMS = 4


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


def load_traced(cache_dir: Path):
    from tvm_ffi.cpp import load_inline

    source = TRACED_CU.read_text()
    flags = [
        "-O2",
        "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
        "-std=c++17",
        "-DSMALL_K_CTA_CTRL",
        "-D__HIP_PLATFORM_AMD__=1",
        "-DUSE_TVM_FFI",
        f"-I{KERNEL_DIR}",
        f"-DFLASH_FLOAT_TOPK_SRC_HASH=0x{source_hash()}",
    ]
    os.environ["TVM_FFI_CACHE_DIR"] = str(cache_dir)
    os.environ.setdefault("TVM_FFI_GPU_BACKEND", "hip")
    os.environ.setdefault("TVM_FFI_ROCM_ARCH_LIST", "gfx1151")
    return load_inline(
        name="topk_trace_amd",
        cuda_sources=[source],
        functions=[],
        extra_cuda_cflags=flags,
        extra_ldflags=["-lamdhip64"],
    )


def run_once(module, raw, out, lengths):
    module.fast_topk(
        raw,
        out,
        EF,
        lengths,
        EI,
        0,
        0,
        1,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()


def read_trace(module):
    trace = torch.zeros(
        (TRACE_BLOCKS, TRACE_SLOTS), dtype=torch.int64, device="cuda"
    )
    module.trace_read(trace)
    torch.cuda.synchronize()
    return trace.cpu().numpy()


def burst_ms(fn, iters: int, bursts: int) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(bursts):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / iters)
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Stage extraction
# ---------------------------------------------------------------------------
# Slot map recorded by TOPK_STAGE_MARK in topk_harnessed_fb.cuh:
#   0 total_start, 1 hist_start, 2 hist_slice_end, 3 merge_end,
#   4 scan_start, 5 scan_end, 6 threshold_end, 7 collect_start,
#   8 collect_end, 9 barrier2_end/refine_start,
#   10 r0 hist start, 11 r0 hist end, 12 r0 threshold end,
#   13 r0 filter end, 15 r1 threshold end, 16 r1 filter end,
#   18 r2 threshold end, 19 r2 filter end, 20 tail_start, 21 tail_end,
#   22 total_end.
def span(tr, block, a, b, scale):
    if a >= TRACE_SLOTS or b >= TRACE_SLOTS:
        return None
    s, e = int(tr[block, a]), int(tr[block, b])
    if s <= 0 or e <= s:
        return None
    return (s - int(tr[block, 0])) * scale, (e - s) * scale


def total_ticks(tr, block):
    split = int(tr[block, 7]) > 0 and int(tr[block, 8]) > 0
    end_slot = 22 if split else 23
    return max(0, int(tr[block, end_slot]) - int(tr[block, 0]))


def block_tracks(tr, block, scale, label):
    """Return (total_us, grouped stage events, owner detail events).

    Same-type stages share one track:
      histogram: coarse full-row histogram (+ r0 for the split owner)
      barrier:   split-only row_barrier_gen waits
    Small-k (k<=1024) uses the unified body's slots; split uses the row-split
    slots.  The two paths are distinguished by the collect slots 7/8.
    """
    split = int(tr[block, 7]) > 0 and int(tr[block, 8]) > 0
    total_us = total_ticks(tr, block) * scale

    grouped = {}

    def add(name, a, b, lab):
        sp = span(tr, block, a, b, scale)
        if sp is not None:
            grouped.setdefault(name, []).append((sp[0], sp[1], lab))

    detail = {}
    if split:
        add("histogram", 1, 3, "coarse(full)")
        add("barrier", 3, 4, "hist wait")
        add("scan", 4, 5, "coarse scan")
        add("collect", 7, 8, "collect")
        add("barrier", 8, 9, "scatter wait")
        add("cand_load", 9, 10, "LDS copy")
        if block == 0:
            add("histogram", 10, 11, "r0(cand)")
            for name, (a, b), lab in (
                ("threshold", (5, 6), "coarse16"),
                ("threshold", (11, 12), "r0"),
                ("threshold", (13, 15), "r1"),
                ("threshold", (16, 18), "r2"),
                ("refine", (12, 13), "r0"),
                ("refine", (15, 16), "r1"),
                ("refine", (18, 19), "r2"),
                ("tail", (20, 21), "tail"),
            ):
                sp = span(tr, block, a, b, scale)
                if sp is not None:
                    detail.setdefault(name, []).append((sp[0], sp[1], lab))
    else:
        add("histogram", 1, 2, "coarse(full)")
        add("scan", 2, 3, "coarse scan")
        add("collect", 5, 6, "collect(+r0 hist)")
        for name, (a, b), lab in (
            ("threshold", (3, 4), "coarse16"),
            ("threshold", (9, 10), "r0"),
            ("threshold", (11, 12), "r1"),
            ("threshold", (13, 14), "r2"),
            ("refine", (10, 11), "r0"),
            ("refine", (12, 13), "r1"),
            ("refine", (14, 15), "r2"),
            ("tail", (16, 17), "tail"),
            ("sort", (18, 19), "bitonic"),
        ):
            sp = span(tr, block, a, b, scale)
            if sp is not None:
                detail.setdefault(name, []).append((sp[0], sp[1], lab))

    return total_us, list(grouped.items()), list(detail.items())


def select_baseline(raw, lengths, k):
    """Return (label, short_label, note, fn).

    Two different AOT kernels live in sgl_kernel and must not be conflated:
      * fast_topk_v2          -- SGLang's k=2048 AOT top-k operator (it is
        used by the DeepSeek-v3.2 model, but it is a SGLang operator).
      * deepseek_v4_topk_transform_512 -- DeepSeek-V4 indexer topk.  It is
        integrated into SGLang's sgl_kernel but is a different path/function:
        k<=1024, paged output, not the fast_topk_v2 ABI.
    """
    if k == 2048:
        try:
            from sgl_kernel import fast_topk_v2

            return (
                "SGLang fast_topk_v2 (k=2048)",
                "SGLang fast_topk_v2",
                "SGLang fast_topk_v2 is SGLang's k=2048 AOT operator. "
                "DeepSeek V4.1 topk (deepseek_v4_topk_transform_512) is "
                "integrated into SGLang's sgl_kernel, but it is a different "
                "path/function (k<=1024, paged output); n/a at k=2048. "
                "See the k=512 companion profile.",
                lambda: fast_topk_v2(raw, lengths, k),
            )
        except Exception:
            pass
    if k <= 1024:
        try:
            from sgl_kernel import deepseek_v4_topk_transform_512

            B, L = raw.shape
            page_table = torch.arange(
                L, dtype=torch.int32, device=raw.device
            ).unsqueeze(0).expand(B, L).contiguous()
            page_indices = torch.empty(
                (B, k), dtype=torch.int32, device=raw.device
            )

            def v4_fn():
                deepseek_v4_topk_transform_512(
                    raw, lengths, page_table, page_indices, 1, None, False
                )

            return (
                f"DeepSeek V4.1 topk (k={k})",
                "DeepSeek V4.1 topk",
                "DeepSeek V4.1 topk is integrated in SGLang but is a different "
                "path/function from SGLang fast_topk_v2 (k=2048); "
                "fast_topk_v2 is n/a here.",
                v4_fn,
            )
        except Exception:
            pass
    from jit_kernel.topk_indexer import fast_topk_v3

    return (
        "3-stage harnessed",
        "3-stage",
        "neither fast_topk_v2 (k=2048) nor DeepSeek V4 topk (k<=1024) applies; "
        "using the shared 3-stage harnessed path.",
        lambda: fast_topk_v3(raw, lengths, k, out=out, small_k_fb=False),
    )


def build_tracks(tr, t_torch_us, t_base_us, t_ours_us, baseline_label,
                 baseline_note, nrows):
    baseline = dict(name=baseline_label, cat="baseline", color="#ff7f0e",
                    events=[(0.0, t_base_us, "total")])
    if not any(int(tr[b, 0]) for b in range(SAMPLE_SMS)):
        # The selected path has no stage marks.  Still show totals.
        return [
            dict(name="torch.topk", cat="torch", color="#7f7f7f",
                 events=[(0.0, t_torch_us, "total")]),
            baseline,
            dict(name="ours total", cat="ours", color="#2ca02c",
                 events=[(0.0, t_ours_us, "total")]),
        ]

    split_mode = any(
        int(tr[b, 7]) > 0 and int(tr[b, 8]) > 0
        for b in range(SAMPLE_SMS)
    )
    nblocks = SAMPLE_SMS if split_mode else min(SAMPLE_SMS, max(1, nrows))
    totals = [total_ticks(tr, b) for b in range(nblocks)]
    max_ticks = max(1, max(totals))
    scale = t_ours_us / max_ticks

    colors = {
        "histogram": "#1f77b4",
        "barrier": "#7f7f7f",
        "scan": "#17becf",
        "collect": "#9467bd",
        "cand_load": "#8c564b",
        "threshold": "#e377c2",
        "refine": "#d62728",
        "sort": "#bcbd22",
        "tail": "#bcbd22",
    }
    tracks = [
        dict(name="torch.topk", cat="torch", color="#7f7f7f",
             events=[(0.0, t_torch_us, "total")]),
        baseline,
    ]
    for b in range(nblocks):
        total_us, base, owner = block_tracks(tr, b, scale, f"SM{b}")
        tracks.append(dict(name=f"SM{b} total", cat="ours", color="#2ca02c",
                           events=[(0.0, total_us, "total")]))
        for name, evs in base:
            tracks.append(dict(name=f"SM{b} {name}", cat="stage",
                               color=colors[name], events=evs))
        for name, evs in owner:
            tracks.append(dict(name=f"SM{b} {name}", cat="stage",
                               color=colors[name], events=evs))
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


def write_png(path: Path, title: str, tracks, t_torch_us, t_base_us,
              t_ours_us, baseline_short, baseline_note, split_mode):
    totals = tracks[:2] + [t for t in tracks[2:] if t["name"].endswith(" total")]
    sm_totals = [t for t in totals if t["name"].startswith("SM")]
    n_sms = max(1, len(sm_totals))
    stages = [
        t for t in tracks[2:]
        if t["name"].split()[0] in ("SM0", "SM1")
        and not t["name"].endswith(" total")
    ]
    order = ["histogram", "barrier", "scan", "threshold", "collect",
             "cand_load", "refine", "sort", "tail"]
    stage_rows = sorted(
        stages,
        key=lambda t: (
            int(t["name"][2]),
            order.index(t["name"].split(" ", 1)[1])
            if t["name"].split(" ", 1)[1] in order else 99,
        ),
    )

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
        f"torch {t_torch_us/1000:.4f} ms   |   "
        f"{baseline_short} {t_base_us/1000:.4f} ms"
        f"   |   ours {t_ours_us/1000:.4f} ms   "
        f"({t_torch_us/t_ours_us:.2f}x vs torch, "
        f"{t_base_us/t_ours_us:.2f}x vs baseline)",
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
                if x1 - x0 > 80:
                    d.text((x0 + 4, cy - 8), txt, fill="white", font=f_value)
                else:
                    d.text((x1 + 4, cy - 8), txt, fill="#333333",
                           font=f_value)
        return y0 + plot_h + 60

    x_full = max(
        [t_torch_us, t_base_us] +
        [ts + dur for t in totals for ts, dur, _ in t["events"]]
    ) * 1.06
    x_zoom = max(
        [ts + dur for t in stage_rows for ts, dur, _ in t["events"]] + [1.0]
    ) * 1.15
    sm_span = "SM0" if n_sms == 1 else f"SM0-SM{n_sms-1}"
    y = panel(totals, 112, x_full,
              f"totals (torch / baseline / {sm_span})")
    if stage_rows:
        sm_label = "SM0" if n_sms == 1 else "SM0/SM1"
        if split_mode:
            heading = (f"{sm_label} stages (histogram coarse+r0 / barrier hist wait+"
                       "scatter wait / scan / threshold / collect / cand_load / "
                       "refine rounds / tail)")
        else:
            heading = (f"{sm_label} stages (histogram coarse / scan / threshold / "
                       "collect(+r0 hist) / refine rounds / tail)")
        panel(stage_rows, y + 10, x_zoom, heading)
    else:
        d.text((left, y + 18),
               "no stage marks for this path; totals only.",
               fill="#666666", font=f_panel)
    footer = []
    if stage_rows and split_mode:
        footer.append(
            "SM0(owner)/SM1(worker): histogram = coarse(full) + r0(cand); "
            "barrier = both row_barrier_gen waits; cand_load/tail are owner-only."
        )
        footer.append(
            "SM1 has no cand_load/refine/tail; that is the SM0-vs-SM1 total "
            "difference. histogram r1/r2 are fused into refine."
        )
    elif stage_rows:
        footer.append(
            "single-CTA small-k: histogram = coarse full-row; r0 histogram is "
            "fused into collect; no row barriers."
        )
        footer.append(
            "coarse+collect are two full-row passes; r0 resolves the remaining "
            "slots, so r1/r2 are skipped on this data."
        )
        if n_sms > 1:
            footer.append(
                "Each SM is one row; SM0/SM1 stages shown, SM2-SM3 totals only."
            )
    else:
        footer.append(
            "totals only: this small-k path has no TOPK_STAGE_MARK "
            "instrumentation; use k=2048 for the split stage timeline."
        )
    if n_sms == 1:
        footer.append(
            "B=1 small-k path is one CTA/one row; SM1-SM3 do not exist. "
            "The k=2048 split path uses 20 CTAs, which is why it is faster "
            "at the same L."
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--L", type=int, default=200000)
    ap.add_argument("--k", type=int, default=2048)
    ap.add_argument("--dist", default="gaussian")
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parent)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--cache", type=Path,
                    default=Path("/tmp/opencode/tvmffi_amd_trace"))
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--bursts", type=int, default=7)
    args = ap.parse_args()

    from benchmark.bench_strix_halo_topk import make_lengths, make_scores
    from jit_kernel.topk_indexer import fast_topk_v3

    os.environ["FLASH_FLOAT_TOPK_SPLIT"] = "1"
    os.environ["FLASH_FLOAT_TOPK_SPLIT_SPIN"] = "-1"
    os.environ["FLASH_FLOAT_TOPK_SPLIT_DEBUG"] = "0"

    raw = make_scores(args.B, args.L, args.dist)
    lengths = make_lengths(args.B, args.L)
    out = torch.empty((args.B, args.k), dtype=torch.int32, device="cuda")

    t_torch = burst_ms(lambda: raw.topk(args.k, dim=1), args.iters, args.bursts)
    t_ours = burst_ms(
        lambda: fast_topk_v3(raw, lengths, args.k, out=out, sorted=False),
        args.iters, args.bursts,
    )
    base_label, base_short, base_note, base_fn = select_baseline(
        raw, lengths, args.k
    )
    t_base = burst_ms(base_fn, args.iters, args.bursts)

    module = load_traced(args.cache)
    run_once(module, raw, out, lengths)
    run_once(module, raw, out, lengths)
    tr = read_trace(module)

    title = f"AMD Strix Halo top-k  B={args.B} L={args.L} k={args.k} {args.dist}"
    tracks = build_tracks(tr, t_torch * 1000.0, t_base * 1000.0,
                          t_ours * 1000.0, base_label, base_note, args.B)

    tid = args.prefix or f"amd_compare_k{args.k}_L{args.L}_bs{args.B}"
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / f"{tid}.json"
    html_path = outdir / f"{tid}.html"
    png_path = outdir / f"{tid}.png"

    trace = write_perfetto(json_path, title, tracks, base_note)
    write_html(html_path, title, trace)
    split_mode = any(
        int(tr[b, 7]) > 0 and int(tr[b, 8]) > 0
        for b in range(SAMPLE_SMS)
    )
    write_png(png_path, title, tracks, t_torch * 1000.0, t_base * 1000.0,
              t_ours * 1000.0, base_short, base_note, split_mode)

    print(f"B={args.B} L={args.L} k={args.k} {args.dist}")
    print(f"  torch.topk          {t_torch*1000:9.3f} us")
    print(f"  {base_label:<20} {t_base*1000:9.3f} us")
    print(f"  ours total          {t_ours*1000:9.3f} us")
    print(f"  speedup vs torch    {t_torch/t_ours:9.2f}x")
    print(f"  speedup vs baseline {t_base/t_ours:9.2f}x")
    if any(int(tr[b, 0]) for b in range(SAMPLE_SMS)):
        for b in range(SAMPLE_SMS):
            t = total_ticks(tr, b)
            if t:
                print(f"  SM{b} total ticks: {t}")
    else:
        print("  (no stage marks for this path; totals only)")
    print(f"  wrote {json_path}")
    print(f"  wrote {html_path}")
    print(f"  wrote {png_path}")


if __name__ == "__main__":
    main()
