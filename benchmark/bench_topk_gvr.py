#!/usr/bin/env python3
"""GVR V2 vs flash-float fast_topk_v3 vs torch.topk.

This benchmark intentionally depends on TensorRT-LLM (``trtllm``): GVR V2 is
the CuTe-DSL self-sampling kernel shipped under
``tensorrt_llm._torch.kernels.blackwell.top_k``.  If TensorRT-LLM is not
installed/importable, this script exits with instructions to use the
flash-only benchmark instead:

    python benchmark/bench_topk.py

For ``fast_topk_v3`` this benchmark assumes the K=2048 long-row launch fix in
``jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu`` (widening
``smallk_widen_split_kv`` to top-k 2048 so a B=1 row uses 16 CTAs instead of
8).  It also sets ``FLASH_FLOAT_TOPK_THREADS=1024`` before importing the JIT
module.  Without those, B=1/L=1M falls back to 8 CTAs x 512 threads.

Usage:
    CUDA_VISIBLE_DEVICES=0 python benchmark/bench_topk_gvr.py
    python benchmark/bench_topk_gvr.py --sizes 16384 65536 1048576 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

# Must be set before importing jit_kernel.topk_indexer: it is read at import.
os.environ.setdefault("FLASH_FLOAT_TOPK_THREADS", "1024")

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
SEED = 42


def _exact(ref: torch.Tensor, idx: torch.Tensor, k: int, length: int) -> tuple[bool, float, int]:
    """Tie-aware value-multiset check against the full-tensor top-k reference."""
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--topk", type=int, default=DEFAULT_K)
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

    k = int(args.topk)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    print(f"gpu {props.name} sm{sm}, {props.multi_processor_count} SMs", flush=True)
    print(
        "fast_topk_v3: split-16 K=2048 fix, "
        f"FLASH_FLOAT_TOPK_THREADS={os.environ.get('FLASH_FLOAT_TOPK_THREADS')}",
        flush=True,
    )

    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    rows = []
    failures = 0

    header = (
        f"{'L':>10} {'torch(us)':>11} {'fast(us)':>10} {'gvr(us)':>9} "
        f"{'fast/torch':>10} {'gvr/torch':>10} {'gvr/fast':>9} {'exact':>6}"
    )
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)

    for length in args.sizes:
        if length % 64:
            raise SystemExit(f"length must be a multiple of 64, got {length}")
        torch.manual_seed(SEED + length)
        # Native [0, 255] score domain expected by the fast_topk_v3 legacy path.
        scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        pre_idx = torch.randint(0, length, (1, k), device="cuda", dtype=torch.int32)
        gvr_out = torch.full((1, k), -1, dtype=torch.int32, device="cuda")

        torch_fn = lambda: torch.topk(scores, k, dim=1, sorted=False).indices  # noqa: E731
        fast_fn = lambda: fast_topk_v3(scores, lengths, k)  # noqa: E731
        gvr_fn = lambda: gvr.run(scores, pre_idx, length, gvr_out)  # noqa: E731

        # Compile/warm up both JIT kernels before timing.
        t0 = time.time()
        fast_out = fast_fn()
        torch.cuda.synchronize()
        fast_first = time.time() - t0
        t0 = time.time()
        gvr_fn()
        torch.cuda.synchronize()
        gvr_first = time.time() - t0

        ref = scores
        fast_ok, fast_diff, fast_unique = _exact(ref, fast_out, k, length)
        gvr_ok, gvr_diff, gvr_unique = _exact(ref, gvr_out, k, length)
        exact = fast_ok and gvr_ok
        failures += 0 if exact else 1

        torch_us = _timed(torch_fn, _iters(length), flush)
        fast_us = _timed(fast_fn, _iters(length), flush)
        gvr_us = _timed(gvr_fn, _iters(length), flush)

        row = {
            "L": length,
            "torch_us": torch_us,
            "fast_us": fast_us,
            "gvr_us": gvr_us,
            "fast_vs_torch": torch_us / fast_us,
            "gvr_vs_torch": torch_us / gvr_us,
            "gvr_vs_fast": fast_us / gvr_us,
            "fast_exact": fast_ok,
            "gvr_exact": gvr_ok,
            "fast_maxdiff": fast_diff,
            "gvr_maxdiff": gvr_diff,
            "fast_unique": fast_unique,
            "gvr_unique": gvr_unique,
            "fast_first_call_s": fast_first,
            "gvr_first_call_s": gvr_first,
        }
        rows.append(row)
        print(
            f"{length:>10} {torch_us:>11.1f} {fast_us:>10.1f} {gvr_us:>9.1f} "
            f"{row['fast_vs_torch']:>9.2f}x {row['gvr_vs_torch']:>9.2f}x "
            f"{row['gvr_vs_fast']:>8.2f}x {str(exact):>6}",
            flush=True,
        )
        print(
            f"  check: fast maxdiff={fast_diff:.2e} unique={fast_unique}; "
            f"gvr maxdiff={gvr_diff:.2e} unique={gvr_unique}",
            flush=True,
        )

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
