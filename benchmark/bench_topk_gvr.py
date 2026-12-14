#!/usr/bin/env python3
"""GVR V2 vs fast_topk_v3 (14x8 / 7x16) vs torch.topk.

GVR V2 is the CuTe-DSL self-sampling kernel shipped under
``tensorrt_llm._torch.kernels.blackwell.top_k``.  TensorRT-LLM is optional:
if it is not installed/importable, or the current GPU is not in GVR's
``SUPPORTED_SM_VERSIONS`` (for example GB10 / sm121), this script prints a
warning and omits the GVR V2 column.  The remaining flash-only columns still
run:

    python benchmark/bench_topk_gvr.py

The two ``fast_topk_v3`` columns are the production sampled distributed 12-bit
sampled kernel (``jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu``), exposed
through ``jit_kernel.topk_indexer.fast_topk_v3(..., cluster_size=...)``:

    * 14 clusters x 8 CTAs  (B=1, 114-SM H100)
    * 7  clusters x 16 CTAs

Every column is a **CUDA-event median of the full end-to-end call**, so the
fast_topk_v3 numbers include all kernel launches, candidate selection, and
allocations.  The instrumented phase trace in
``benchmark/viz/topk/topk_indexer_radix_traced.cu`` is for visualization only
and is not used for the table.

``v3`` is the public ``fast_topk_v3`` dispatcher, not a standalone device
kernel.  For long single rows it selects ``_fast_topk_hist_radix``; short,
ragged, or batched shapes fall back to the split-KV ``topk_kernel<TopK>``
path, whose core is the device function ``fast_topk_split_kv_cuda_tl``, or
its harnessed/split variants.

Usage:
    CUDA_VISIBLE_DEVICES=0 python benchmark/bench_topk_gvr.py
    python benchmark/bench_topk_gvr.py --sizes 65536 262144 1048576 --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

gvr = None
GVR_IMPORT_ERROR = None
try:
    import tensorrt_llm  # noqa: F401
    from tensorrt_llm._torch.kernels.blackwell.top_k import (  # noqa: E402
        gvr_topk_decode_self_sampling_host as gvr,
    )
except Exception as exc:  # pragma: no cover - env dependent
    # TensorRT-LLM is an optional comparison target.  Keep the flash-only
    # columns usable on machines where it is absent or ABI-incompatible.
    GVR_IMPORT_ERROR = exc

from jit_kernel.topk_indexer import (  # noqa: E402
    _fast_topk_cluster_radix,
    _fast_topk_hist_radix,
    _fast_topk_v3_multi_cluster,
    fast_topk_v3,
)

DEFAULT_SIZES = [65536, 98304, 120000, 262144, 524288, 1048576]
DEFAULT_K = 2048
SEED = 20261207  # same scores as the trace generator

# Regression-only matrix (formerly bench_topk_regression.py).
REGRESSION_SHAPES = [
    (1, 65_536, 512, False),
    (1, 65_536, 1024, False),
    (1, 65_536, 2048, False),
    (1, 120_000, 2048, False),
    (1, 262_144, 2048, False),
    (1, 1_048_576, 512, False),
    (1, 1_048_576, 1024, False),
    (1, 1_048_576, 2048, False),
    (4, 120_000, 512, False),
    (4, 120_000, 2048, False),
    (8, 65_536, 512, True),
]


def _fmt_time(value, width: int) -> str:
    if value is None:
        return f"{'-':>{width}}"
    return f"{value:>{width}.1f}"


def _fmt_ratio(value, width: int) -> str:
    if value is None:
        return f"{'-':>{width}}"
    return f"{value:.2f}x".rjust(width)


def _fmt_check(ok, diff, unique, width: int) -> str:
    if ok is None or diff is None or unique is None:
        return f"{'-':>{width}}"
    return f"{diff:.2e}/{unique}/{'T' if ok else 'F'}".rjust(width)


def _exact_indices(ref: torch.Tensor, idx: torch.Tensor, k: int, length: int) -> tuple[bool, float, int]:
    """Tie-aware value-multiset check for an index output."""
    idx = idx.to(torch.int64)
    unique = int(torch.unique(idx).numel())
    lo, hi = int(idx.min()), int(idx.max())
    if unique != k or lo < 0 or hi >= length:
        return False, float("inf"), unique
    got = ref.gather(1, idx).sort(dim=1).values
    want = torch.topk(ref, k, dim=1, sorted=False).values.sort(dim=1).values
    diff = float((got - want).abs().max().item())
    return diff <= 1e-4, diff, unique


def _timed(fn, iters: int, flush: torch.Tensor) -> float:
    """Median CUDA-event latency in microseconds over 3 rounds."""
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)


def _iters(length: int) -> int:
    if length <= 262144:
        return 100
    if length <= 524288:
        return 50
    return 30


def _sampled_run(scores: torch.Tensor, lengths: torch.Tensor, k: int, C: int,
            cap: int, stride: int, margin: int, out=None):
    indices, _counts, _clusters = _fast_topk_v3_multi_cluster(
        scores, lengths, k, C, stride=stride, margin=margin, cap=cap,
        out=out, validate=False,
    )
    return indices


def _hist_radix_run(scores: torch.Tensor, lengths: torch.Tensor, k: int, out=None,
                    validate: bool = False):
    return _fast_topk_hist_radix(
        scores, lengths, k, out=out, validate=validate,
    )


def _v3_run(scores: torch.Tensor, lengths: torch.Tensor, k: int, out=None):
    return fast_topk_v3(scores, lengths, k, out=out)



# ---------------------------------------------------------------------------
# Optional modes migrated from the old standalone scripts.  Default ("gvr")
# output is unchanged.
# ---------------------------------------------------------------------------
def _shape_key(B: int, L: int, K: int, row_starts: bool) -> str:
    return f"B{B}_L{L}_K{K}_rs{int(row_starts)}"


def _make_regression_case(B: int, L: int, K: int, row_starts: bool):
    torch.manual_seed(20261211 + B * 131 + L + K)
    scores = (torch.rand(B, L, device="cuda", dtype=torch.float32) * 255.0).contiguous()
    lengths = torch.full((B,), L, dtype=torch.int32, device="cuda")
    rs = None
    if row_starts:
        lengths = torch.full((B,), L - 4096, dtype=torch.int32, device="cuda")
        rs = torch.full((B,), 2048, dtype=torch.int32, device="cuda")
    out = torch.full((B, K), -1, dtype=torch.int32, device="cuda")
    return scores, lengths, rs, out


def _regression_exactness(scores, lengths, rs, out, K: int):
    lengths_cpu = lengths.cpu().tolist()
    invalid = 0
    for b in range(out.size(0)):
        row = out[b]
        invalid += int(((row < 0) | (row >= lengths_cpu[b])).sum().item())
    if invalid:
        return float("inf"), False, invalid
    unique_ok = all(int(out[b].unique().numel()) == K for b in range(out.size(0)))
    if rs is None:
        ref = torch.topk(scores, K, dim=1, sorted=False).values.sort(dim=1).values
        got = scores.gather(1, out.long()).sort(dim=1).values
        return float((got - ref).abs().max()), unique_ok, 0
    vals = []
    refs = []
    for b in range(scores.size(0)):
        lo = int(rs[b])
        hi = lo + int(lengths[b])
        window = scores[b, lo:hi]
        sel = out[b].long() + lo
        vals.append(scores[b].gather(0, sel))
        refs.append(torch.topk(window, K, sorted=False).values)
    got = torch.stack(vals).sort(dim=1).values
    ref = torch.stack(refs).sort(dim=1).values
    return float((got - ref).abs().max()), unique_ok, 0


def _run_regression(args, props) -> int:
    print(f"gpu={props.name} sm={props.multi_processor_count} "
          f"cc={props.major}.{props.minor}", flush=True)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    results = {}
    failures = 0
    shapes = [
        shape for shape in REGRESSION_SHAPES
        if args.only is None or args.only in _shape_key(*shape)
    ]
    if not shapes:
        print(f"no shape matches --only {args.only!r}", file=sys.stderr)
        return 2
    for B, L, K, rs_flag in shapes:
        key = _shape_key(B, L, K, rs_flag)
        scores, lengths, rs, out = _make_regression_case(B, L, K, rs_flag)
        fn = lambda: fast_topk_v3(scores, lengths, K, row_starts=rs, out=out)
        fn()
        torch.cuda.synchronize()
        maxdiff, ok, invalid = _regression_exactness(scores, lengths, rs, out, K)
        us = _timed(fn, args.iters, flush)
        results[key] = {
            "B": B, "L": L, "K": K, "row_starts": rs_flag,
            "us": us, "maxdiff": maxdiff, "exact": ok, "invalid": invalid,
        }
        failures += 0 if ok else 1
        print(f"{key:<28} {us:8.2f} us  exact={str(ok):<5} "
              f"maxdiff={maxdiff:.2e} invalid={invalid}", flush=True)
        del scores, lengths, rs, out
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.json}")
    if failures:
        print(f"exactness failures: {failures}", file=sys.stderr)
        return 1
    if args.baseline_json is None:
        return 0
    baseline = json.loads(args.baseline_json.read_text())
    regressions = []
    print("\nregression check:", flush=True)
    print(f"{'shape':<28} {'baseline':>10} {'current':>10} "
          f"{'ratio':>8} {'status':>10}", flush=True)
    for key, cur in results.items():
        base = baseline.get(key)
        if base is None:
            print(f"{key:<28} {'-':>10} {cur['us']:10.2f} {'-':>8} {'new':>10}")
            continue
        ratio = cur["us"] / base["us"]
        status = "REGRESSION" if ratio > 1.0 + args.max_regression_pct / 100.0 else "ok"
        if status == "REGRESSION":
            regressions.append((key, ratio))
        print(f"{key:<28} {base['us']:10.2f} {cur['us']:10.2f} "
              f"{ratio:8.3f} {status:>10}", flush=True)
    if regressions:
        print(f"\n{len(regressions)} shape(s) exceed "
              f"+{args.max_regression_pct:.1f}%:", file=sys.stderr)
        return 1
    return 0


def _run_cluster_radix(args, props) -> int:
    print(f"gpu {props.name} sm{props.major * 10 + props.minor}, "
          f"{props.multi_processor_count} SMs", flush=True)
    print(f"cluster-radix refine: refine_ctas={args.refine_ctas}, "
          f"graph={args.graph}", flush=True)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    rows = []
    for length in args.sizes:
        k = int(args.topk)
        torch.manual_seed(SEED)
        scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        out = torch.empty((1, k), dtype=torch.int32, device="cuda")
        _fast_topk_cluster_radix(
            scores, lengths, k, out=out, refine_ctas=args.refine_ctas, validate=True)
        torch.cuda.synchronize()
        ref = torch.topk(scores, k, dim=1, sorted=False).values.sort(dim=1).values
        got = scores.gather(1, out.long()).sort(dim=1).values
        maxdiff = float((got - ref).abs().max())
        unique = int(out.unique().numel())
        if maxdiff != 0.0 or unique != k:
            raise SystemExit(f"correctness failed: maxdiff={maxdiff} unique={unique}")
        fn = lambda: _fast_topk_cluster_radix(
            scores, lengths, k, out=out, refine_ctas=args.refine_ctas, validate=False)
        eager_us = _timed(fn, 30, flush)
        graph_us = None
        if args.graph:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            graph.replay()
            torch.cuda.synchronize()
            graph_us = _timed(graph.replay, 30, flush)
            got = scores.gather(1, out.long()).sort(dim=1).values
            if float((got - ref).abs().max()) != 0.0:
                raise SystemExit("graph correctness failed")
        row = {"L": length, "topk": k, "refine_ctas": args.refine_ctas,
               "eager_us": eager_us, "graph_us": graph_us,
               "maxdiff": maxdiff, "unique": unique}
        rows.append(row)
        print(f"L={length} k={k} eager={eager_us:.2f} us "
              f"graph={graph_us if graph_us is None else round(graph_us, 2)} us "
              f"maxdiff={maxdiff:.1e} unique={unique}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--topk", type=int, default=DEFAULT_K)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--margin", type=int, default=2)
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--mode", choices=("gvr", "regression", "cluster-radix"), default="gvr",
        help="gvr: original comparison table; regression: default-path matrix; "
             "cluster-radix: phase1 + cluster refine probe",
    )
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--only", default=None)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--max-regression-pct", type=float, default=5.0)
    parser.add_argument("--refine-ctas", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if args.mode == "regression":
        return _run_regression(args, props)
    if args.mode == "cluster-radix":
        return _run_cluster_radix(args, props)

    sm = props.major * 10 + props.minor
    sms = props.multi_processor_count

    gvr_available = gvr is not None
    gvr_reason = None
    if gvr_available:
        supported = getattr(gvr, "SUPPORTED_SM_VERSIONS", None)
        if supported and sm not in supported:
            gvr_available = False
            gvr_reason = (
                f"GVR V2 supports {supported}, current device is sm{sm}"
            )
    elif GVR_IMPORT_ERROR is not None:
        gvr_reason = f"TensorRT-LLM is not importable: {GVR_IMPORT_ERROR}"
    else:
        gvr_reason = "TensorRT-LLM GVR V2 is unavailable"

    # 12th-generation NVIDIA parts (GB10/sm121) support at most 8-CTA
    # clusters, so the 7x16 sampled column is not runnable there.
    max_cluster = 8 if int(props.major) >= 12 else 16
    fast14_available = sms >= 8 and max_cluster >= 8
    fast16_available = sms >= 16 and max_cluster >= 16
    hist_any = sm >= 90 and any(length >= 65536 for length in args.sizes)
    if not fast14_available:
        print(
            "[warn] multi8 column skipped: device needs >=8 SMs and "
            f"8-CTA clusters (sm{sm}, {sms} SMs, max cluster {max_cluster})",
            file=sys.stderr,
            flush=True,
        )
    if not fast16_available:
        print(
            "[warn] multi16 column skipped: device needs >=16 SMs and "
            f"16-CTA clusters (sm{sm}, {sms} SMs, max cluster {max_cluster})",
            file=sys.stderr,
            flush=True,
        )
    if not hist_any:
        print(
            "[warn] hist column skipped: the hist/radix path requires "
            "sm90+ and at least one L >= 65536",
            file=sys.stderr,
            flush=True,
        )

    k = int(args.topk)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    print(f"gpu {props.name} sm{sm}, {sms} SMs", flush=True)
    if not gvr_available:
        print(
            f"[warn] GVR V2 column skipped: {gvr_reason}",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"hist=_fast_topk_hist_radix  multi8/16=_fast_topk_v3_multi_cluster  "
        f"v3=fast_topk_v3(default dispatch)  "
        f"stride={args.stride} margin={args.margin}",
        flush=True,
    )
    print(
        "latency is a CUDA-event median of the full end-to-end call",
        flush=True,
    )

    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    rows = []
    latency_rows = []
    speedup_rows = []
    check_rows = []
    failures = 0

    method_specs = [
        ("torch", "torch.topk", 10),
        ("hist", "hist", 9),
        ("fast14", "multi8", 9),
        ("fast16", "multi16", 9),
        ("v3", "v3", 9),
        ("gvr", "GVR V2", 8),
    ]
    method_available = {
        "torch": True,
        "hist": hist_any,
        "fast14": fast14_available,
        "fast16": fast16_available,
        "v3": True,
        "gvr": gvr_available,
    }
    methods = [
        spec for spec in method_specs if method_available[spec[0]]
    ]
    ratio_specs = [
        ("torch/hist", "torch", "hist"),
        ("torch/multi8", "torch", "fast14"),
        ("torch/multi16", "torch", "fast16"),
        ("torch/v3", "torch", "v3"),
        ("torch/gvr", "torch", "gvr"),
        ("v3/gvr", "v3", "gvr"),
    ]
    ratios = [
        spec for spec in ratio_specs
        if method_available[spec[1]] and method_available[spec[2]]
    ]
    latency_columns = [("L", 10)]
    latency_columns += [(label, width) for _key, label, width in methods]
    latency_columns += [("exact", 6)]
    latency_header = " ".join(
        f"{label:>{width}}" for label, width in latency_columns
    )
    speedup_columns = [("L", 10)]
    speedup_columns += [
        (label, max(8, len(label))) for label, _lhs, _rhs in ratios
    ]
    speedup_header = " ".join(
        f"{label:>{width}}" for label, width in speedup_columns
    )
    print("\nlatency (us)", flush=True)
    print(latency_header, flush=True)
    print("-" * len(latency_header), flush=True)

    check_methods = [spec for spec in methods if spec[0] != "torch"]
    check_columns = [("L", 10)]
    check_columns += [
        (f"{label} d/uniq/ok", max(18, len(label) + 10))
        for _key, label, _width in check_methods
    ]

    for length in args.sizes:
        if length % 64:
            raise SystemExit(f"length must be a multiple of 64, got {length}")
        hist_available = sm >= 90 and length >= 65536
        torch.manual_seed(SEED)
        scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        pre_idx = None
        gvr_out = None
        if gvr_available:
            pre_idx = torch.randint(
                0, length, (1, k), device="cuda", dtype=torch.int32)
            gvr_out = torch.full((1, k), -1, dtype=torch.int32, device="cuda")
        hist_out = (
            torch.empty((1, k), dtype=torch.int32, device="cuda")
            if hist_available else None
        )
        f14_out = (
            torch.empty((1, k), dtype=torch.int32, device="cuda")
            if fast14_available else None
        )
        f16_out = (
            torch.empty((1, k), dtype=torch.int32, device="cuda")
            if fast16_available else None
        )
        v3_out = torch.empty((1, k), dtype=torch.int32, device="cuda")

        # End-to-end calls: every launch, allocation, and selection is timed.
        hist_first = None
        if hist_available:
            t0 = time.time()
            _hist_radix_run(scores, lengths, k, out=hist_out, validate=True)
            torch.cuda.synchronize()
            hist_first = time.time() - t0

        t0 = time.time()
        v3_out = _v3_run(scores, lengths, k, out=v3_out)
        torch.cuda.synchronize()
        v3_first = time.time() - t0

        mc14_first = None
        if fast14_available:
            t0 = time.time()
            f14_out = _sampled_run(
                scores, lengths, k, 8, args.cap, args.stride, args.margin,
                out=f14_out)
            torch.cuda.synchronize()
            mc14_first = time.time() - t0

        mc16_first = None
        if fast16_available:
            t0 = time.time()
            f16_out = _sampled_run(
                scores, lengths, k, 16, args.cap, args.stride, args.margin,
                out=f16_out)
            torch.cuda.synchronize()
            mc16_first = time.time() - t0

        if hist_available:
            hist_ok, hist_diff, hist_unique = _exact_indices(
                scores, hist_out, k, length)
        else:
            hist_ok = hist_diff = hist_unique = None
        if fast14_available:
            f14_ok, f14_diff, f14_unique = _exact_indices(
                scores, f14_out, k, length)
        else:
            f14_ok = f14_diff = f14_unique = None
        if fast16_available:
            f16_ok, f16_diff, f16_unique = _exact_indices(
                scores, f16_out, k, length)
        else:
            f16_ok = f16_diff = f16_unique = None
        v3_ok, v3_diff, v3_unique = _exact_indices(
            scores, v3_out, k, length)

        torch_fn = lambda: torch.topk(scores, k, dim=1, sorted=False).indices  # noqa: E731
        gvr_fn = None
        gvr_first = None
        gvr_ok = None
        gvr_diff = None
        gvr_unique = None
        if gvr_available:
            gvr_fn = lambda: gvr.run(scores, pre_idx, length, gvr_out)  # noqa: E731
            t0 = time.time()
            gvr_fn()
            torch.cuda.synchronize()
            gvr_first = time.time() - t0
            gvr_ok, gvr_diff, gvr_unique = _exact_indices(
                scores, gvr_out, k, length)

        exact = (
            (hist_ok if hist_available else True)
            and (f14_ok if fast14_available else True)
            and (f16_ok if fast16_available else True)
            and v3_ok
            and (gvr_ok if gvr_available else True)
        )
        failures += 0 if exact else 1

        torch_us = _timed(torch_fn, _iters(length), flush)
        gvr_us = _timed(gvr_fn, _iters(length), flush) if gvr_available else None
        hist_us = (
            _timed(
                lambda: _hist_radix_run(
                    scores, lengths, k, out=hist_out),
                _iters(length), flush)
            if hist_available else None
        )
        f14_us = (
            _timed(
                lambda: _sampled_run(
                    scores, lengths, k, 8, args.cap, args.stride,
                    args.margin, out=f14_out),
                _iters(length), flush)
            if fast14_available else None
        )
        f16_us = (
            _timed(
                lambda: _sampled_run(
                    scores, lengths, k, 16, args.cap, args.stride,
                    args.margin, out=f16_out),
                _iters(length), flush)
            if fast16_available else None
        )
        v3_us = _timed(
            lambda: _v3_run(scores, lengths, k, out=v3_out),
            _iters(length), flush)

        row = {
            "L": length,
            "torch_us": torch_us,
            "hist_us": hist_us,
            "fast14_us": f14_us,
            "fast16_us": f16_us,
            "v3_us": v3_us,
            "gvr_us": gvr_us,
            "gvr_available": gvr_available,
            "gvr_reason": gvr_reason,
            "hist_available": hist_available,
            "fast14_available": fast14_available,
            "fast16_available": fast16_available,
            "hist_vs_torch": torch_us / hist_us if hist_us else None,
            "hist_vs_gvr": (
                hist_us / gvr_us if hist_us and gvr_us else None),
            "hist_exact": hist_ok,
            "hist_maxdiff": hist_diff,
            "fast14_vs_torch": torch_us / f14_us if f14_us else None,
            "fast16_vs_torch": torch_us / f16_us if f16_us else None,
            "v3_vs_torch": torch_us / v3_us if v3_us else None,
            "gvr_vs_torch": torch_us / gvr_us if gvr_us else None,
            "fast14_vs_gvr": (
                f14_us / gvr_us if f14_us and gvr_us else None),
            "fast16_vs_gvr": (
                f16_us / gvr_us if f16_us and gvr_us else None),
            "v3_vs_gvr": v3_us / gvr_us if v3_us and gvr_us else None,
            "fast14_exact": f14_ok,
            "fast16_exact": f16_ok,
            "v3_exact": v3_ok,
            "gvr_exact": gvr_ok,
            "fast14_maxdiff": f14_diff,
            "fast16_maxdiff": f16_diff,
            "v3_maxdiff": v3_diff,
            "gvr_maxdiff": gvr_diff,
            "v3_unique": v3_unique,
            "gvr_unique": gvr_unique,
            "hist_first_call_s": hist_first,
            "v3_first_call_s": v3_first,
            "fast14_first_call_s": mc14_first,
            "fast16_first_call_s": mc16_first,
            "gvr_first_call_s": gvr_first,
        }
        rows.append(row)

        times = {
            "torch": torch_us,
            "hist": hist_us,
            "fast14": f14_us,
            "fast16": f16_us,
            "v3": v3_us,
            "gvr": gvr_us,
        }
        latency_row = [f"{length:>10}"]
        latency_row += [
            _fmt_time(times[key], width)
            for key, _label, width in methods
        ]
        latency_row.append(f"{str(exact):>6}")
        latency_rows.append(" ".join(latency_row))

        speedup_row = [f"{length:>10}"]
        speedup_row += [
            _fmt_ratio(
                times[lhs] / times[rhs]
                if times[lhs] is not None and times[rhs] is not None else None,
                max(8, len(label)),
            )
            for label, lhs, rhs in ratios
        ]
        speedup_rows.append(" ".join(speedup_row))

        checks = {
            "hist": (hist_ok, hist_diff, hist_unique),
            "fast14": (f14_ok, f14_diff, f14_unique),
            "fast16": (f16_ok, f16_diff, f16_unique),
            "v3": (v3_ok, v3_diff, v3_unique),
            "gvr": (gvr_ok, gvr_diff, gvr_unique),
        }
        check_row = [f"{length:>10}"]
        check_row += [
            _fmt_check(*checks[key], max(18, len(label) + 10))
            for key, label, _width in check_methods
        ]
        check_rows.append(" ".join(check_row))

    for line in latency_rows:
        print(line, flush=True)

    if ratios:
        print("\nspeedup (x, >1 means faster than torch.topk)", flush=True)
        print(speedup_header, flush=True)
        print("-" * len(speedup_header), flush=True)
        for line in speedup_rows:
            print(line, flush=True)

    if check_methods:
        check_header = " ".join(
            f"{label:>{width}}" for label, width in check_columns
        )
        print(
            "\ncorrectness (maxdiff / unique / T|F)",
            flush=True,
        )
        print(check_header, flush=True)
        print("-" * len(check_header), flush=True)
        for line in check_rows:
            print(line, flush=True)
        if hist_any and any(length < 65536 for length in args.sizes):
            print("note: '-' means hist is not available for that L.")
    else:
        print("\ncorrectness: no flash kernel columns were available.")

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
