#!/usr/bin/env python3
"""GVR V2 vs fast_topk_v3 (14x8 / 7x16) vs torch.topk.

This benchmark intentionally depends on TensorRT-LLM (``trtllm``): GVR V2 is
the CuTe-DSL self-sampling kernel shipped under
``tensorrt_llm._torch.kernels.blackwell.top_k``.  If TensorRT-LLM is not
installed/importable, this script exits with instructions to use the
flash-only benchmark instead:

    python benchmark/bench_topk.py

The two ``fast_topk_v3`` columns are the production sampled distributed 12-bit
sampled kernel (``jit_kernel/csrc/topk_indexer/dist_radix_topk.cu``), exposed
through ``jit_kernel.topk_indexer.fast_topk_v3(..., cluster_size=...)``:

    * 14 clusters x 8 CTAs  (B=1, 114-SM H100)
    * 7  clusters x 16 CTAs

Every column is a **CUDA-event median of the full end-to-end call**, so the
fast_topk_v3 numbers include all kernel launches, candidate selection, and
allocations.  The instrumented phase trace in
``benchmark/viz/topk/topk_indexer_radix_trace.cu`` is for visualization only and
is not used for the table.

Usage:
    CUDA_VISIBLE_DEVICES=0 python benchmark/bench_topk_gvr.py
    python benchmark/bench_topk_gvr.py --sizes 16384 65536 1048576 --json out.json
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

try:
    import tensorrt_llm  # noqa: F401
    from tensorrt_llm._torch.kernels.blackwell.top_k import (  # noqa: E402
        gvr_topk_decode_self_sampling_host as gvr,
    )
except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - env dependent
    raise SystemExit(
        "bench_topk_gvr.py requires TensorRT-LLM (`trtllm`) with the CuTe DSL "
        "GVR V2 kernels.\n"
        "Install/activate TensorRT-LLM so `import tensorrt_llm` works, or run "
        "the flash-only benchmark:\n"
        "    python benchmark/bench_topk.py\n"
        f"Import error: {exc}"
    ) from exc

from jit_kernel.topk_indexer import fast_topk_v3  # noqa: E402

DEFAULT_SIZES = [16384, 65536, 98304, 120000, 262144, 524288, 1048576]
DEFAULT_K = 2048
SEED = 20261207  # same scores as the trace generator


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
    return fast_topk_v3(
        scores, lengths, k, cluster_size=C, out=out,
        sample_stride=stride, sample_margin=margin, sample_cap=cap,
        sample_validate=False,
    )


def _ladder_run(scores: torch.Tensor, lengths: torch.Tensor, k: int, out=None):
    return fast_topk_v3(
        scores, lengths, k, sample_mode="ladder", out=out,
        sample_validate=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--topk", type=int, default=DEFAULT_K)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--margin", type=int, default=2)
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    sm = props.major * 10 + props.minor
    if sm not in gvr.SUPPORTED_SM_VERSIONS:
        raise SystemExit(
            f"GVR V2 supports sm{gvr.SUPPORTED_SM_VERSIONS}, current device is sm{sm}"
        )
    sms = props.multi_processor_count

    k = int(args.topk)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    print(f"gpu {props.name} sm{sm}, {sms} SMs", flush=True)
    print(
        f"fast_topk_v3 ladder 16-bit / sampled 14x8 / 7x16, stride={args.stride} "
        f"margin={args.margin}, end-to-end CUDA-event median",
        flush=True,
    )

    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    rows = []
    failures = 0

    header = (
        f"{'L':>10} {'torch.topk':>10} {'ladder':>9} {'fast14':>9} "
        f"{'fast16':>9} {'GVR V2':>8} "
        f"{'lad/torch':>9} {'gvr/torch':>9} {'lad/gvr':>8} {'exact':>6}"
    )
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)

    for length in args.sizes:
        if length % 64:
            raise SystemExit(f"length must be a multiple of 64, got {length}")
        torch.manual_seed(SEED)
        scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        pre_idx = torch.randint(0, length, (1, k), device="cuda", dtype=torch.int32)
        gvr_out = torch.full((1, k), -1, dtype=torch.int32, device="cuda")
        ladder_out = torch.empty((1, k), dtype=torch.int32, device="cuda")
        f14_out = torch.empty((1, k), dtype=torch.int32, device="cuda")
        f16_out = torch.empty((1, k), dtype=torch.int32, device="cuda")

        # End-to-end calls: every launch, allocation, and selection is timed.
        t0 = time.time()
        _ladder_run(scores, lengths, k, out=ladder_out)
        torch.cuda.synchronize()
        ladder_first = time.time() - t0
        t0 = time.time()
        f14_out = _sampled_run(
            scores, lengths, k, 8, args.cap, args.stride, args.margin, out=f14_out)
        torch.cuda.synchronize()
        mc14_first = time.time() - t0
        t0 = time.time()
        f16_out = _sampled_run(
            scores, lengths, k, 16, args.cap, args.stride, args.margin, out=f16_out)
        torch.cuda.synchronize()
        mc16_first = time.time() - t0

        ladder_ok, ladder_diff, ladder_unique = _exact_indices(scores, ladder_out, k, length)
        f14_ok, f14_diff, f14_unique = _exact_indices(scores, f14_out, k, length)
        f16_ok, f16_diff, f16_unique = _exact_indices(scores, f16_out, k, length)

        torch_fn = lambda: torch.topk(scores, k, dim=1, sorted=False).indices  # noqa: E731
        gvr_fn = lambda: gvr.run(scores, pre_idx, length, gvr_out)  # noqa: E731

        t0 = time.time()
        gvr_fn()
        torch.cuda.synchronize()
        gvr_first = time.time() - t0
        gvr_ok, gvr_diff, gvr_unique = _exact_indices(scores, gvr_out, k, length)
        exact = ladder_ok and f14_ok and f16_ok and gvr_ok
        failures += 0 if exact else 1

        torch_us = _timed(torch_fn, _iters(length), flush)
        gvr_us = _timed(gvr_fn, _iters(length), flush)
        ladder_us = _timed(
            lambda: _ladder_run(scores, lengths, k, out=ladder_out),
            _iters(length), flush)
        f14_us = _timed(
            lambda: _sampled_run(scores, lengths, k, 8, args.cap, args.stride, args.margin, out=f14_out),
            _iters(length), flush)
        f16_us = _timed(
            lambda: _sampled_run(scores, lengths, k, 16, args.cap, args.stride, args.margin, out=f16_out),
            _iters(length), flush)

        row = {
            "L": length,
            "torch_us": torch_us,
            "ladder_us": ladder_us,
            "fast14_us": f14_us,
            "fast16_us": f16_us,
            "gvr_us": gvr_us,
            "ladder_vs_torch": torch_us / ladder_us,
            "ladder_vs_gvr": ladder_us / gvr_us,
            "ladder_exact": ladder_ok,
            "ladder_maxdiff": ladder_diff,
            "fast14_vs_torch": torch_us / f14_us,
            "fast16_vs_torch": torch_us / f16_us,
            "gvr_vs_torch": torch_us / gvr_us,
            "fast14_vs_gvr": f14_us / gvr_us,
            "fast16_vs_gvr": f16_us / gvr_us,
            "fast14_exact": f14_ok,
            "fast16_exact": f16_ok,
            "gvr_exact": gvr_ok,
            "fast14_maxdiff": f14_diff,
            "fast16_maxdiff": f16_diff,
            "gvr_maxdiff": gvr_diff,
            "gvr_unique": gvr_unique,
            "ladder_first_call_s": ladder_first,
            "fast14_first_call_s": mc14_first,
            "fast16_first_call_s": mc16_first,
            "gvr_first_call_s": gvr_first,
        }
        rows.append(row)
        print(
            f"{length:>10} {torch_us:>10.1f} {ladder_us:>9.1f} {f14_us:>9.1f} "
            f"{f16_us:>9.1f} {gvr_us:>8.1f} "
            f"{row['ladder_vs_torch']:>8.2f}x {row['gvr_vs_torch']:>8.2f}x "
            f"{row['ladder_vs_gvr']:>7.2f}x {str(exact):>6}",
            flush=True,
        )
        print(
            f"  check: ladder maxdiff={ladder_diff:.2e} unique={ladder_unique}; "
            f"f14 maxdiff={f14_diff:.2e} unique={f14_unique}; "
            f"f16 maxdiff={f16_diff:.2e} unique={f16_unique}; "
            f"gvr maxdiff={gvr_diff:.2e} unique={gvr_unique}",
            flush=True,
        )

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
