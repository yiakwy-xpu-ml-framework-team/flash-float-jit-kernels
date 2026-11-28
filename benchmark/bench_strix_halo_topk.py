"""Strix Halo batched submission vs plain fast_topk_v3 vs torch.topk.

Modelled on benchmark/bench_topk.py, but scoped to the three providers that
exist on this ROCm box (no sgl-kernel / DeepSelect dependency):

  * torch.topk                ground truth and latency baseline
  * fast_topk_v3              one call per submission (HIP kernels, eager)
  * strix_halo                N calls captured into one HIP graph; the reported
                              per-call latency divides the replay by N

Method: CUDA-event timing around a burst of enqueued calls. Never time with a
per-call torch.cuda.synchronize(): on WSL the HIP runtime busy-waits and the
result is host overhead, not GPU time.

Score domain: the radix kernel maps `int(x)` onto an 8-bit key, so inputs are
generated in [0, 255]. `--dist logits` additionally exercises values outside
that range (the ROCm entry clamps them).

Usage:
  python benchmark/bench_strix_halo_topk.py --bs 1,8,128 --seq-lens 65536,131072 \
      --k 512 --batch 8 --dist gaussian
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

# Runnable from anywhere: `python benchmark/bench_strix_halo_topk.py` puts
# benchmark/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from jit_kernel.sched.strix_halo import BatchedTopk
from jit_kernel.topk_indexer import fast_topk_v3

SEED = 42
DISTRIBUTIONS = ("residual", "gaussian", "logits", "skewed")


# ---------------------------------------------------------------------------
# Inputs (all in the kernel's 8-bit key domain)
# ---------------------------------------------------------------------------
def make_scores(bs: int, seq_len: int, dist: str, device="cuda") -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(SEED)
    if dist == "residual":  # uniform over all 256 bins
        return torch.rand(bs, seq_len, device=device, generator=g) * 255.0
    if dist == "gaussian":  # centred, realistic post-normalisation spread
        x = torch.randn(bs, seq_len, device=device, generator=g) * 32.0 + 128.0
        return x.clamp_(0.0, 255.0)
    if dist == "logits":  # raw logits: negatives must clamp, not wrap
        return torch.randn(bs, seq_len, device=device, generator=g) * 8.0 + 4.0
    if dist == "skewed":
        return torch.rand(bs, seq_len, device=device, generator=g).pow_(6) * 255.0
    raise ValueError(f"unknown dist {dist!r}")


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def ms_per_call(fn, iters: int = 30, inner: int = 1) -> float:
    """GPU time per call via one event pair around `iters` bursts of `inner`."""
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / inner


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
def check_indices(out: torch.Tensor, ref: torch.Tensor, min_overlap: float) -> Tuple[bool, str]:
    neg = int((out < 0).sum())
    overlap = min(
        torch.isin(out[b], ref[b]).float().mean().item() for b in range(out.size(0))
    )
    ok = neg == 0 and overlap >= min_overlap
    return ok, f"neg={neg} overlap={overlap:.4f}"


def verify(bs: int, seq_len: int, k: int, dist: str, batch: int, min_overlap: float) -> bool:
    score = make_scores(bs, seq_len, dist)
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="cuda")
    ref = score.topk(k, dim=1).indices

    out = torch.empty((bs, k), dtype=torch.int32, device="cuda")
    fast_topk_v3(score, lengths, k, out=out)
    torch.cuda.synchronize()
    ok_fast, detail_fast = check_indices(out, ref, min_overlap)

    sched = BatchedTopk(score, lengths, k, batch=batch)
    outs = sched.run()
    torch.cuda.synchronize()
    slots = [check_indices(o, ref, min_overlap) for o in outs]
    ok_sched = all(ok for ok, _ in slots)
    worst = min(detail for _, detail in slots)

    print(
        f"{'PASS' if ok_fast and ok_sched else 'FAIL'} "
        f"bs={bs} seq_len={seq_len} k={k} {dist:<8} "
        f"fast_topk_v3[{detail_fast}] strix_halo[{worst}] slots={batch}",
        flush=True,
    )
    return ok_fast and ok_sched


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def bench_one(bs: int, seq_len: int, k: int, dist: str, batch: int, iters: int) -> dict:
    score = make_scores(bs, seq_len, dist)
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="cuda")
    out = torch.empty((bs, k), dtype=torch.int32, device="cuda")
    sched = BatchedTopk(score, lengths, k, batch=batch)

    torch_ms = ms_per_call(lambda: score.topk(k, dim=1), iters=iters)
    fast_ms = ms_per_call(lambda: fast_topk_v3(score, lengths, k, out=out), iters=iters)
    strix_ms = ms_per_call(sched.run, iters=iters, inner=batch)

    return {
        "torch": torch_ms,
        "fast_topk": fast_ms,
        "strix_halo": strix_ms,
        "bandwidth_gb": bs * seq_len * 4 / 1e9,
    }


def run(bs_list: List[int], lens: List[int], k: int, dist: str, batch: int, iters: int) -> None:
    header = (
        f"{'bs':>4} {'seq_len':>8} {'k':>5} {'batch':>5} "
        f"{'torch':>10} {'fast_topk':>10} {'strix_halo':>11} "
        f"{'spd_fast':>9} {'spd_strix':>10} {'BW_fast':>8} {'BW_strix':>9}"
    )
    print("\n" + "=" * len(header))
    print("Per-call latency (ms, CUDA events); speedup vs torch.topk; BW = GB/s")
    print(header)
    print("-" * len(header))
    for bs in bs_list:
        for seq_len in lens:
            if seq_len < k:
                continue
            r = bench_one(bs, seq_len, k, dist, batch, iters)
            gb = r["bandwidth_gb"]
            print(
                f"{bs:>4} {seq_len:>8} {k:>5} {batch:>5} "
                f"{r['torch']:>10.4f} {r['fast_topk']:>10.4f} {r['strix_halo']:>11.4f} "
                f"{r['torch'] / r['fast_topk']:>8.2f}x {r['torch'] / r['strix_halo']:>9.2f}x "
                f"{gb / (r['fast_topk'] / 1e3):>8.1f} {gb / (r['strix_halo'] / 1e3):>9.1f}",
                flush=True,
            )
    print("=" * len(header))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bs", default="1,8,128", help="comma-separated batch sizes")
    ap.add_argument("--seq-lens", default="65536,131072", help="comma-separated lengths")
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="strix_halo graph slots")
    ap.add_argument("--dist", default="gaussian", choices=DISTRIBUTIONS)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--min-overlap", type=float, default=0.999)
    args = ap.parse_args()

    bs_list = [int(x) for x in args.bs.split(",") if x]
    lens = [int(x) for x in args.seq_lens.split(",") if x]

    print(f"[bench] jit_kernel fast_topk_v3 from {fast_topk_v3.__module__}")
    print(f"[bench] torch {torch.__version__} hip={torch.version.hip} device={torch.cuda.get_device_name(0)}")

    ok = True
    if os.getenv("TOPK_SKIP_CORRECTNESS", "0") != "1":
        print("\n" + "=" * 60)
        print("Correctness (ROCm radix key domain [0, 255])")
        print("=" * 60)
        for bs in bs_list:
            for seq_len in lens:
                if seq_len < args.k:
                    continue
                for dist in DISTRIBUTIONS:
                    ok &= verify(bs, seq_len, args.k, dist, args.batch, args.min_overlap)
        print("CORRECTNESS:", "ALL PASS" if ok else "FAILURES")

    if os.getenv("TOPK_SKIP_PERF", "0") != "1":
        run(bs_list, lens, args.k, args.dist, args.batch, args.iters)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
