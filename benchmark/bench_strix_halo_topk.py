"""Strix Halo top-k: correctness matrix, perf table, and tunable harness.

This is the single canonical entrypoint for the flash-float top-k work on this
ROCm box.  It replaces the former separate `test_strix_halo_*` and
`bench_amdgpu_harness.py` scripts.

Modes
-----
default             correctness matrix first, then the perf table
--correctness-only  matrix only
--bench-only        perf table only
--harness           subprocess-per-config sweep of the AMDGPU tunables
--worker            internal worker for --harness

Correctness matrix (B=1 unless noted):
  L=1024/65536/184832/200000, k=100/512/1024, gaussian/logits/residual
  * torch.topk reference
  * raw small_k_fb (value-sorted, exact values, int32 + int64 output)
  * unsorted small_k_fb selection
  * legacy 3-stage fast_topk_v3 on the shifted domain
  * SGLang fast_topk_amdgpu adapter, if importable
  * row_starts window, L<TopK padding, B>1 and k=2048 fallbacks, HIP graph

Perf table:
  torch.topk, legacy fast_topk_v3, strix_halo BatchedTopk, small_k_fb raw,
  small_k_fb through the SGLang adapter (when available).

Harness tunables (read once per process, hence one subprocess per config):
  FLASH_FLOAT_TOPK_AMDGPU_SPLITS=N       multi-block split count (0 = auto)
  FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST=1  single-CTA histogram
  FLASH_FLOAT_TOPK_BENCH_SMALL_K_FB=1    benchmark-only sweep selector for the
                                          native small-k path (the library
                                          selects it automatically by shape)
  FLASH_FLOAT_TOPK_BENCH_SORTED=1        value-sorted output
  FLASH_FLOAT_TOPK_BENCH_DIST=...        residual | gaussian | logits

Stage tracing: FLASH_FLOAT_TOPK_PROFILE=1 (or TOPK_TRACE=1) compiles
jit_kernel/csrc/topk_indexer/topk_trace_macros.h and prints aligned
hist/suffix/collect/refine/sort/total ticks for both small-k kernels.  The
benchmark/viz wrapper is not part of the production build; when iterating on
compiled sources use FLASH_FLOAT_TOPK_FORCE_BUILD=1 (torch) or clear the
tvm-ffi cache.  Edits to the production macro header are already hashed by
the JIT source fingerprint.

Usage
-----
  python benchmark/bench_strix_halo_topk.py
  python benchmark/bench_strix_halo_topk.py --correctness-only
  python benchmark/bench_strix_halo_topk.py --bench-only --bs 1,8 \
      --seq-lens 65536,184832 --ks 512,1024 --dist gaussian,logits
  python benchmark/bench_strix_halo_topk.py --harness --splits 0 --hist multi \
      --sorted 1 --small-k-fb 1 --dist gaussian
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from jit_kernel.sched.strix_halo import BatchedTopk  # noqa: E402
from jit_kernel.topk_indexer import (  # noqa: E402
    can_use_small_k_fb,
    fast_topk_v3,
)

SEED = 42
DISTRIBUTIONS = ("residual", "gaussian", "logits")
MATRIX_LENS = (1024, 65536, 184832, 200000)
MATRIX_KS = (100, 512, 1024)
MATRIX_DISTS = ("gaussian", "logits", "residual")
HARNESS_CASES = (
    (1, 65536, 512),
    (1, 65536, 1024),
    (1, 131072, 512),
    (1, 131072, 1024),
    (1, 131072, 2048),
    (1, 184832, 512),
    (1, 184832, 1024),
    (1, 200000, 512),
    (1, 200000, 1024),
    (8, 65536, 512),
    (8, 65536, 1024),
    (128, 65536, 512),
)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def make_scores(B: int, L: int, dist: str, device="cuda") -> torch.Tensor:
    """Raw scores (no normalization); legacy providers normalize explicitly."""
    g = torch.Generator(device=device).manual_seed(SEED)
    if dist == "residual":
        return torch.rand(B, L, device=device, generator=g) * 255.0
    if dist == "gaussian":
        return torch.randn(B, L, device=device, generator=g)
    if dist == "logits":
        return torch.randn(B, L, device=device, generator=g) * 8.0 + 4.0
    if dist == "skewed":
        return torch.rand(B, L, device=device, generator=g).pow_(6) * 255.0
    raise ValueError(f"unknown dist {dist!r}")


def legacy_domain(score: torch.Tensor) -> torch.Tensor:
    """Shift-only normalization used by the legacy 3-stage int(x) key."""
    hi = score.max(dim=-1, keepdim=True).values
    return (score - hi + 255.0).clamp_(0.0, 255.0)


def k_pad(k: int) -> int:
    for bucket in (512, 1024, 2048):
        if k <= bucket:
            return bucket
    raise ValueError(f"k={k} exceeds 2048")


def make_lengths(B: int, L: int) -> torch.Tensor:
    return torch.full((B,), L, dtype=torch.int32, device="cuda")


# ---------------------------------------------------------------------------
# Adapter (optional; SGLang repo)
# ---------------------------------------------------------------------------
def load_sglang_adapter():
    root = os.environ.get(
        "SGLANG_PYTHON_ROOT",
        "/home/yiakwy/workspace/Github/sglang-dev/python",
    )
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from sglang.kernels.ops import fast_topk_amdgpu  # noqa: PLC0415

        return fast_topk_amdgpu
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[bench] SGLang adapter unavailable: {exc}", flush=True)
        return None


def adapter_topk(adapter, score, k):
    # The adapter selects the native path automatically for B=1/width<=200k/
    # k<=1024; unsupported shapes use its explicit 3-stage + torch.sort fallback.
    return adapter.topk(
        score, k, sorted=True, indices_type=torch.int64, return_value=True
    )


# ---------------------------------------------------------------------------
# Correctness helpers
# ---------------------------------------------------------------------------
def overlap(out: torch.Tensor, ref: torch.Tensor) -> float:
    return min(
        torch.isin(out[b], ref[b]).float().mean().item() for b in range(out.size(0))
    )


def check_selection(tag, out, ref_i, min_overlap, extra=""):
    neg = int((out < 0).sum())
    ov = overlap(out, ref_i)
    ok = neg == 0 and ov >= min_overlap
    print(
        f"{'PASS' if ok else 'FAIL'} {tag:<38} ov={ov:.5f} neg={neg} {extra}",
        flush=True,
    )
    return ok


def check_sorted(tag, out, vals, ref_v, ref_i, k, min_overlap, extra=""):
    neg = int((out < 0).sum())
    ov = overlap(out[:, :k], ref_i[:, :k])
    sorted_ok = bool(torch.all(vals[:, 1:] <= vals[:, :-1]))
    vals_ok = torch.equal(vals[:, :k], ref_v[:, :k])
    ok = neg == 0 and ov >= min_overlap and sorted_ok and vals_ok
    print(
        f"{'PASS' if ok else 'FAIL'} {tag:<38} ov={ov:.5f} neg={neg} "
        f"sorted={sorted_ok} vals={vals_ok} {extra}",
        flush=True,
    )
    return ok


def matrix_fb_raw(B, L, k, dist, min_overlap):
    kp = k_pad(k)
    score = make_scores(B, L, dist)
    lengths = make_lengths(B, L)
    ref_v, ref_i = score.topk(kp, dim=1)
    out = torch.full((B, kp), -1, dtype=torch.int32, device="cuda")
    vals = torch.empty((B, kp), dtype=torch.float32, device="cuda")
    fast_topk_v3(score, lengths, kp, out=out, sorted=True, values=vals)
    torch.cuda.synchronize()
    return check_sorted(
        f"small_k_fb raw {dist} B={B} L={L} k={k}", out, vals, ref_v, ref_i,
        k, min_overlap,
    )


def matrix_fb_unsorted(B, L, k, dist, min_overlap):
    kp = k_pad(k)
    score = make_scores(B, L, dist)
    lengths = make_lengths(B, L)
    ref_i = score.topk(kp, dim=1).indices
    out = torch.full((B, kp), -1, dtype=torch.int32, device="cuda")
    vals = torch.empty((B, kp), dtype=torch.float32, device="cuda")
    fast_topk_v3(score, lengths, kp, out=out, sorted=False, values=vals)
    torch.cuda.synchronize()
    vals_ok = torch.equal(vals, torch.gather(score, 1, out.long()))
    ok = check_selection(
        f"small_k_fb unsorted {dist} B={B} L={L} k={k}", out, ref_i,
        min_overlap, f"vals={vals_ok}",
    )
    return ok and vals_ok


def matrix_legacy(B, L, k, dist, min_overlap):
    """Legacy 3-stage unsorted selection; values must be gather-only."""
    kp = k_pad(k)
    score = make_scores(B, L, dist)
    norm = legacy_domain(score)
    lengths = make_lengths(B, L)
    ref_i = score.topk(kp, dim=1).indices
    out = torch.full((B, kp), -1, dtype=torch.int32, device="cuda")
    vals = torch.empty((B, kp), dtype=torch.float32, device="cuda")
    fast_topk_v3(
        norm, lengths, kp, out=out, sorted=False, values=vals, small_k_fb=False
    )
    torch.cuda.synchronize()
    vals_ok = torch.equal(vals, torch.gather(norm, 1, out.long()))
    ok = check_selection(
        f"legacy3 {dist} B={B} L={L} k={k}", out, ref_i, min_overlap,
        f"vals={vals_ok}",
    )
    return ok and vals_ok


def matrix_sorted_unsupported():
    """sorted=True must raise when the native small-k path cannot run."""
    ok = True
    cases = [
        (8, 65536, 512, None),
        (1, 200001, 512, None),
        (1, 184832, 2048, None),
        (1, 184832, 512, False),  # diagnostic force-off on an eligible shape
    ]
    for B, L, k, force in cases:
        score = make_scores(B, L, "gaussian")
        lengths = make_lengths(B, L)
        out = torch.empty((B, k), dtype=torch.int32, device="cuda")
        kwargs = {"sorted": True}
        if force is not None:
            kwargs["small_k_fb"] = force
        try:
            fast_topk_v3(score, lengths, k, out=out, **kwargs)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            msg = str(exc)
            case_ok = "native small-k" in msg
            print(
                f"{'PASS' if case_ok else 'FAIL'} "
                f"sorted unsupported B={B} L={L} k={k} force={force} "
                f"raised={type(exc).__name__}",
                flush=True,
            )
        else:
            case_ok = False
            print(
                f"FAIL sorted unsupported B={B} L={L} k={k} force={force} "
                "did not raise",
                flush=True,
            )
        ok &= case_ok
    return ok


def matrix_adapter(adapter, B, L, k, dist, min_overlap):
    if adapter is None:
        return True
    score = make_scores(B, L, dist)
    ref_v, ref_i = score.topk(k, dim=1)
    vals, out = adapter_topk(adapter, score, k)
    torch.cuda.synchronize()
    return check_sorted(
        f"adapter skfb {dist} B={B} L={L} k={k}", out, vals, ref_v, ref_i,
        k, min_overlap,
    )


def matrix_row_starts(min_overlap):
    W, L, k = 200000, 131072, 512
    score = make_scores(1, W, "gaussian")
    rs = torch.tensor([12345], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([L], dtype=torch.int32, device="cuda")
    out = torch.full((1, k), -1, dtype=torch.int32, device="cuda")
    vals = torch.empty((1, k), dtype=torch.float32, device="cuda")
    fast_topk_v3(
        score, lengths, k, row_starts=rs, out=out, sorted=True,
        values=vals,
    )
    torch.cuda.synchronize()
    ref_v, ref_i = score[0, 12345 : 12345 + L].topk(k)
    ov = overlap(out, ref_i.unsqueeze(0))
    ok = ov >= min_overlap and torch.equal(vals[0], ref_v)
    print(
        f"{'PASS' if ok else 'FAIL'} {'small_k_fb row_starts':<38} "
        f"ov={ov:.5f} vals={torch.equal(vals[0], ref_v)}",
        flush=True,
    )
    return ok


def matrix_short(min_overlap):
    """L < padded TopK: identity selection, -1 padding, exact values."""
    L, kp = 1000, 1024
    score = make_scores(1, L, "gaussian")
    lengths = make_lengths(1, L)
    ok = True
    for sorted_flag in (False, True):
        out = torch.full((1, kp), -7, dtype=torch.int32, device="cuda")
        vals = torch.empty((1, kp), dtype=torch.float32, device="cuda")
        fast_topk_v3(
            score, lengths, kp, out=out, sorted=sorted_flag, values=vals,
        )
        torch.cuda.synchronize()
        neg = int((out < 0).sum())
        gathered = torch.gather(score, 1, out[:, :L].long())[0]
        vals_ok = torch.equal(vals[0, :L], gathered)
        pad_ok = bool((out[0, L:] == -1).all()) and bool(
            (vals[0, L:] == float("-inf")).all()
        )
        if sorted_flag:
            ref_v = score.topk(L, dim=1).values[0]
            order_ok = torch.equal(vals[0, :L], ref_v)
        else:
            order_ok = bool((out[0, :L] == torch.arange(L, device="cuda")).all())
        case_ok = neg == kp - L and vals_ok and pad_ok and order_ok
        ok &= case_ok
        print(
            f"{'PASS' if case_ok else 'FAIL'} "
            f"small_k_fb L<TopK sorted={sorted_flag}  neg={neg} "
            f"vals={vals_ok} pad={pad_ok} order={order_ok}",
            flush=True,
        )
    return ok


def matrix_graph(min_overlap):
    L, k = 184832, 512
    score = make_scores(1, L, "gaussian")
    lengths = make_lengths(1, L)
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    vals = torch.empty((1, k), dtype=torch.float32, device="cuda")

    def run():
        fast_topk_v3(score, lengths, k, out=out, sorted=True, values=vals)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    score.normal_()
    graph.replay()
    torch.cuda.synchronize()
    ref_v, ref_i = score.topk(k, dim=1)
    ov = overlap(out, ref_i)
    ok = ov >= min_overlap and torch.equal(vals, ref_v)
    print(
        f"{'PASS' if ok else 'FAIL'} {'small_k_fb hip_graph':<38} "
        f"ov={ov:.5f}",
        flush=True,
    )
    return ok


def matrix_batched(B, L, k, dist, min_overlap, batch=4):
    """Existing strix_halo graph-batched provider (legacy 3-stage domain)."""
    raw = make_scores(B, L, dist)
    norm = legacy_domain(raw)
    lengths = make_lengths(B, L)
    sched = BatchedTopk(norm, lengths, k, batch=batch)
    outs = sched.run()
    torch.cuda.synchronize()
    ref_i = raw.topk(k, dim=1).indices
    worst = min(overlap(o, ref_i) for o in outs)
    neg = max(int((o < 0).sum()) for o in outs)
    ok = neg == 0 and worst >= min_overlap
    print(
        f"{'PASS' if ok else 'FAIL'} "
        f"{f'BatchedTopk {dist} B={B} L={L} k={k}':<38} "
        f"ov={worst:.5f} neg={neg} slots={batch}",
        flush=True,
    )
    return ok


def run_correctness(min_overlap, adapter) -> bool:
    print("\n" + "=" * 96)
    print("Correctness matrix")
    print("=" * 96)
    ok = True
    for dist in MATRIX_DISTS:
        for L in MATRIX_LENS:
            for k in MATRIX_KS:
                if L < k:
                    continue
                ok &= matrix_fb_raw(1, L, k, dist, min_overlap)
                ok &= matrix_fb_unsorted(1, L, k, dist, min_overlap)
                ok &= matrix_legacy(1, L, k, dist, min_overlap)
                ok &= matrix_adapter(adapter, 1, L, k, dist, min_overlap)

    # B>1 and k=2048 exercise the unsorted legacy fallbacks.
    ok &= matrix_legacy(8, 65536, 512, "gaussian", min_overlap)
    ok &= matrix_adapter(adapter, 8, 65536, 512, "gaussian", min_overlap)
    ok &= matrix_legacy(1, 184832, 2048, "logits", min_overlap)
    ok &= matrix_adapter(adapter, 1, 184832, 2048, "logits", min_overlap)
    ok &= matrix_sorted_unsupported()

    ok &= matrix_row_starts(min_overlap)
    ok &= matrix_short(min_overlap)
    ok &= matrix_batched(1, 65536, 512, "gaussian", min_overlap)
    ok &= matrix_batched(8, 65536, 512, "gaussian", min_overlap)
    ok &= matrix_graph(min_overlap)
    print("CORRECTNESS:", "ALL PASS" if ok else "FAILURES", flush=True)
    return ok


# ---------------------------------------------------------------------------
# Perf
# ---------------------------------------------------------------------------
def ms_per_call(fn, iters: int = 30, inner: int = 1, bursts: int = 5) -> float:
    """Median per-call GPU time over several event-burst samples."""
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(bursts):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters / inner)
    return statistics.median(samples)


def bench_one(B, L, k, dist, batch, iters, adapter):
    raw = make_scores(B, L, dist)
    norm = legacy_domain(raw)
    lengths = make_lengths(B, L)
    kp = k_pad(k)
    out = torch.empty((B, kp), dtype=torch.int32, device="cuda")
    vals = torch.empty((B, kp), dtype=torch.float32, device="cuda")
    sched = BatchedTopk(norm, lengths, kp, batch=batch)

    t_torch = ms_per_call(lambda: raw.topk(k, dim=1), iters)
    t_legacy = ms_per_call(
        lambda: fast_topk_v3(norm, lengths, kp, out=out, small_k_fb=False), iters
    )
    t_sched = ms_per_call(sched.run, iters, inner=batch)
    t_fb = float("nan")
    if B == 1 and can_use_small_k_fb(raw, kp):
        t_fb = ms_per_call(
            lambda: fast_topk_v3(
                raw, lengths, kp, out=out, sorted=True, values=vals
            ),
            iters,
        )
    t_ad = float("nan")
    if adapter is not None:
        t_ad = ms_per_call(lambda: adapter_topk(adapter, raw, k), iters)
    return dict(
        torch=t_torch, legacy=t_legacy, sched=t_sched, fb=t_fb, adapter=t_ad,
        gb=B * L * 4 / 1e9,
    )


def run_perf(bs_list, lens, ks, dists, batch, iters, adapter) -> None:
    header = (
        f"{'dist':<9} {'B':>3} {'L':>7} {'k':>5} {'torch':>8} {'3stage':>8} "
        f"{'strix':>8} {'skfb_raw':>9} {'adapter':>8} {'torch/skfb':>11}"
    )
    print("\n" + "=" * len(header))
    print("Per-call GPU time (ms, event burst); strix_halo divides a batch replay")
    print(header)
    print("-" * len(header))
    for dist, B, L, k in itertools.product(dists, bs_list, lens, ks):
        if L < k:
            continue
        r = bench_one(B, L, k, dist, batch, iters, adapter)
        gb = r["gb"]
        fb_spd = "n/a" if r["fb"] != r["fb"] else f"{r['torch'] / r['fb']:.2f}x"
        print(
            f"{dist:<9} {B:>3} {L:>7} {k:>5} {r['torch']:>8.4f} "
            f"{r['legacy']:>8.4f} {r['sched']:>8.4f} {r['fb']:>8.4f} "
            f"{r['adapter']:>8.4f} {fb_spd:>9}",
            flush=True,
        )
    print("=" * len(header))


# ---------------------------------------------------------------------------
# Harness sweep (subprocess per config; tunables are read once per process)
# ---------------------------------------------------------------------------
def harness_worker() -> int:
    sorted_out = os.environ.get("FLASH_FLOAT_TOPK_BENCH_SORTED", "0") == "1"
    fb_env = os.environ.get("FLASH_FLOAT_TOPK_BENCH_SMALL_K_FB", "0") == "1"
    dist = os.environ.get("FLASH_FLOAT_TOPK_BENCH_DIST", "residual")

    for B, L, k in HARNESS_CASES:
        raw = make_scores(B, L, dist)
        if sorted_out and not can_use_small_k_fb(raw, k):
            # Sorted output is only supported by the native B=1/L<=200k/k512/1024
            # path; the legacy 3-stage path has no sorted output.
            continue
        norm = legacy_domain(raw)
        lengths = make_lengths(B, L)
        out = torch.empty((B, k), dtype=torch.int32, device="cuda")
        vals = torch.empty((B, k), dtype=torch.float32, device="cuda")
        use_small_k_fb = fb_env and can_use_small_k_fb(raw, k)

        def call():
            if sorted_out and not use_small_k_fb:
                raise RuntimeError(
                    "harness config error: sorted legacy output is unsupported"
                )
            if use_small_k_fb:
                fast_topk_v3(
                    raw, lengths, k, out=out, sorted=sorted_out, values=vals
                )
            else:
                fast_topk_v3(
                    norm, lengths, k, out=out, sorted=False, values=vals,
                    small_k_fb=False,
                )

        call()
        torch.cuda.synchronize()
        ref = raw.topk(k, dim=1)
        ov = overlap(out, ref.indices)
        neg = int((out < 0).sum())
        sorted_ok = bool(torch.all(vals[:, 1:] <= vals[:, :-1])) if sorted_out else True
        vals_src = raw if use_small_k_fb else norm
        vals_ok = torch.equal(vals, torch.gather(vals_src, 1, out.long()))
        ok = neg == 0 and ov >= (0.999 if use_small_k_fb else 0.99) and sorted_ok and vals_ok
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        for _ in range(30):
            call()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 30
        print(
            json.dumps(
                dict(
                    B=B, L=L, k=k, sorted=sorted_out, small_k_fb=use_small_k_fb,
                    dist=dist, ok=ok, overlap=ov,
                    neg=neg, sorted_ok=sorted_ok, vals_ok=vals_ok, ms=ms,
                    splits=os.environ.get("FLASH_FLOAT_TOPK_AMDGPU_SPLITS", "auto"),
                    hist="single"
                    if os.environ.get("FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST") == "1"
                    else "multi",
                )
            ),
            flush=True,
        )
    return 0


def run_worker(env_overrides: dict) -> list[dict]:
    env = dict(os.environ)
    env["PATH"] = "/home/yiakwy/venvs/sglang-yue2/bin:" + env["PATH"]
    for key in (
        "FLASH_FLOAT_TOPK_AMDGPU_SPLITS",
        "FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST",
        "FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK",
        "FLASH_FLOAT_TOPK_BENCH_SMALL_K_FB",
        "FLASH_FLOAT_TOPK_BENCH_SORTED",
        "FLASH_FLOAT_TOPK_BENCH_DIST",
        "FLASH_FLOAT_TOPK_PROFILE",
    ):
        env.pop(key, None)
    env.update(env_overrides)
    out = subprocess.run(
        [sys.executable, __file__, "--worker"],
        env=env, capture_output=True, text=True, timeout=3600,
    )
    rows = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    if not rows:
        print(out.stdout[-2000:], out.stderr[-2000:], file=sys.stderr)
    return rows


def run_harness(args) -> int:
    harness_dist = args.dist.split(",")[0]
    configs = []
    for splits, hist, sorted_ in itertools.product(
        args.splits.split(","), args.hist.split(","), args.sorted.split(",")
    ):
        if sorted_ != "0":
            # The legacy 3-stage path has no sorted output in the library.
            continue
        configs.append(
            {
                "FLASH_FLOAT_TOPK_AMDGPU_SPLITS": splits,
                **(
                    {"FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST": "1"}
                    if hist == "single"
                    else {}
                ),
                "FLASH_FLOAT_TOPK_BENCH_SORTED": sorted_,
                "FLASH_FLOAT_TOPK_BENCH_DIST": harness_dist,
                "_label": f"splits={splits:<3} hist={hist:<6} sort={sorted_}",
            }
        )
    for sorted_ in args.sorted.split(","):
        if args.small_k_fb == "0":
            break
        configs.append(
            {
                "FLASH_FLOAT_TOPK_BENCH_SMALL_K_FB": "1",
                "FLASH_FLOAT_TOPK_BENCH_SORTED": sorted_,
                "FLASH_FLOAT_TOPK_BENCH_DIST": harness_dist,
                "_label": f"small_k_fb=1   sort={sorted_}",
            }
        )
    # Baseline = legacy 3-stage with default splits/hist.
    baseline = {}
    for sorted_ in args.sorted.split(","):
        baseline_env = {
            "FLASH_FLOAT_TOPK_BENCH_SORTED": sorted_,
            "FLASH_FLOAT_TOPK_BENCH_DIST": harness_dist,
        }
        if sorted_ == "0":
            baseline_env["FLASH_FLOAT_TOPK_AMDGPU_SPLITS"] = "0"
        else:
            baseline_env["FLASH_FLOAT_TOPK_BENCH_SMALL_K_FB"] = "1"
        rows = run_worker(baseline_env)
        for r in rows:
            baseline[(r["B"], r["L"], r["k"], r["sorted"])] = r
        print(f"[harness] baseline sort={sorted_}: {len(rows)} cases", flush=True)

    results = {}
    for cfg in configs:
        label = cfg.pop("_label")
        rows = run_worker(cfg)
        results[label] = {(r["B"], r["L"], r["k"], r["sorted"]): r for r in rows}
        print(f"[harness] {label}: {len(rows)} cases", flush=True)

    print("\n" + "=" * 112)
    print(f"Best AMDGPU config per case (ms, verified); dist={harness_dist}; "
          "baseline = legacy 3-stage")
    print(f"{'B':>4} {'L':>8} {'k':>5} {'sort':>4} {'best config':<30} "
          f"{'ms':>9} {'baseline':>9} {'vs base':>8} {'ok':>4}")
    print("-" * 112)
    for B, L, K, s in [
        (B, L, K, bool(int(s)))
        for (B, L, K) in HARNESS_CASES
        for s in args.sorted.split(",")
    ]:
        best = None
        for label, table in results.items():
            r = table.get((B, L, K, s))
            if r is None or not r["ok"]:
                continue
            if best is None or r["ms"] < best[1]["ms"]:
                best = (label, r)
        if best is None:
            print(f"{B:>4} {L:>8} {K:>5} {int(s):>4} {'NO VERIFIED CONFIG':<30}")
            continue
        label, r = best
        if not r.get("small_k_fb"):
            label += " (fallback)"
        base = baseline.get((B, L, K, s))
        base_ms = base["ms"] if base else float("nan")
        print(
            f"{B:>4} {L:>8} {K:>5} {int(s):>4} {label:<30} {r['ms']:>9.4f} "
            f"{base_ms:>9.4f} {base_ms / r['ms']:>7.2f}x "
            f"{'PASS' if r['ok'] else 'FAIL':>4}"
        )
    print("=" * 112)
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    global MATRIX_LENS, MATRIX_KS, MATRIX_DISTS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--harness", action="store_true", help="tunable sweep mode")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--matrix-lens", default=",".join(map(str, MATRIX_LENS)))
    ap.add_argument("--matrix-ks", default=",".join(map(str, MATRIX_KS)))
    ap.add_argument("--matrix-dists", default=",".join(MATRIX_DISTS))
    ap.add_argument("--bs", default="1,8")
    ap.add_argument("--seq-lens", default="65536,184832")
    ap.add_argument("--ks", default="512,1024")
    ap.add_argument("--dist", default="gaussian,logits")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--min-overlap", type=float, default=0.999)
    ap.add_argument("--splits", default="0,8,16,32")
    ap.add_argument("--hist", default="multi,single")
    ap.add_argument("--sorted", default="0,1")
    ap.add_argument("--small-k-fb", dest="small_k_fb", default="0,1")
    args = ap.parse_args()

    if args.worker:
        return harness_worker()

    MATRIX_LENS = tuple(int(x) for x in args.matrix_lens.split(",") if x)
    MATRIX_KS = tuple(int(x) for x in args.matrix_ks.split(",") if x)
    MATRIX_DISTS = tuple(x for x in args.matrix_dists.split(",") if x)

    if args.harness:
        return run_harness(args)

    print(
        f"[bench] torch {torch.__version__} hip={torch.version.hip} "
        f"device={torch.cuda.get_device_name(0)} "
        f"small_k_fb=auto"
    )
    adapter = load_sglang_adapter()
    ok = True
    if not args.bench_only:
        ok = run_correctness(args.min_overlap, adapter)
    if not args.correctness_only:
        bs_list = [int(x) for x in args.bs.split(",") if x]
        lens = [int(x) for x in args.seq_lens.split(",") if x]
        ks = [int(x) for x in args.ks.split(",") if x]
        dists = [x for x in args.dist.split(",") if x]
        run_perf(bs_list, lens, ks, dists, args.batch, args.iters, adapter)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
