"""Harness loop for the AMDGPU topk path: sweep tunables, verify, compare.

Tunables (read once per process, hence one subprocess per config):

  FLASH_FLOAT_TOPK_AMDGPU_SPLITS=N       multi-block split count (0 = auto)
  FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST=1   single-CTA histogram instead of the
                                          multi-block + one-block-reduce form

Baseline: the unmodified CUDA fallback path
(`FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK=1`), which runs the same radix
algorithm through hipify + cooperative launch.

Usage:
  python benchmark/bench_amdgpu_harness.py                # sweep + fallback
  python benchmark/bench_amdgpu_harness.py --worker ...   # internal
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (1, 65536, 512),
    (1, 131072, 512),
    (1, 131072, 2048),
    (8, 65536, 512),
    (8, 65536, 1024),
    (128, 65536, 512),
]


def worker(args) -> int:
    sys.path.insert(0, str(ROOT))
    import torch

    from jit_kernel.topk_indexer import fast_topk_v3

    for B, L, k in CASES:
        torch.manual_seed(0)
        score = torch.rand(B, L, device="cuda") * 255.0
        lengths = torch.full((B,), L, dtype=torch.int32, device="cuda")
        out = torch.empty((B, k), dtype=torch.int32, device="cuda")
        idx = fast_topk_v3(score, lengths, k, out=out)
        torch.cuda.synchronize()
        ref = score.topk(k, dim=1).indices
        neg = int((out < 0).sum())
        overlap = min(
            torch.isin(out[b], ref[b]).float().mean().item() for b in range(B)
        )
        ok = neg == 0 and overlap >= 0.999

        for _ in range(5):
            fast_topk_v3(score, lengths, k, out=out)
        torch.cuda.synchronize()
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        for _ in range(30):
            fast_topk_v3(score, lengths, k, out=out)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 30
        gb = B * L * 4 / 1e9
        print(
            json.dumps(
                dict(
                    B=B, L=L, k=k, ok=ok, neg=neg, overlap=overlap,
                    ms=ms, gbps=gb / (ms / 1e3),
                    splits=os.environ.get("FLASH_FLOAT_TOPK_AMDGPU_SPLITS", "auto"),
                    hist="single" if os.environ.get("FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST") == "1" else "multi",
                    fallback=os.environ.get("FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK") == "1",
                )
            ),
            flush=True,
        )
    return 0


def run_worker(env_overrides: dict) -> list[dict]:
    env = dict(os.environ)
    env["PATH"] = "/home/yiakwy/venvs/sglang-yue2/bin:" + env["PATH"]
    env.pop("FLASH_FLOAT_TOPK_AMDGPU_SPLITS", None)
    env.pop("FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST", None)
    env.pop("FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK", None)
    env.update(env_overrides)
    out = subprocess.run(
        [sys.executable, __file__, "--worker"],
        env=env, capture_output=True, text=True, timeout=1800,
    )
    rows = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    if not rows:
        print(out.stdout[-2000:], out.stderr[-2000:], file=sys.stderr)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--splits", default="0,8,16,32")
    ap.add_argument("--hist", default="multi,single")
    ap.add_argument("--skip-fallback", action="store_true")
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    configs = []
    for splits, hist in itertools.product(args.splits.split(","), args.hist.split(",")):
        configs.append(
            {
                "FLASH_FLOAT_TOPK_AMDGPU_SPLITS": splits,
                **({"FLASH_FLOAT_TOPK_AMDGPU_SINGLE_HIST": "1"} if hist == "single" else {}),
                "_label": f"splits={splits:<4} hist={hist:<6}",
            }
        )

    results = {}
    for cfg in configs:
        label = cfg.pop("_label")
        rows = run_worker(cfg)
        results[label] = {(r["B"], r["L"], r["k"]): r for r in rows}
        print(f"[harness] {label}: {len(rows)} cases", flush=True)

    baseline = {}
    if not args.skip_fallback:
        rows = run_worker({"FLASH_FLOAT_TOPK_AMDGPU_CUDA_FALLBACK": "1"})
        baseline = {(r["B"], r["L"], r["k"]): r for r in rows}
        print(f"[harness] fallback: {len(rows)} cases", flush=True)

    print("\n" + "=" * 100)
    print("Best AMDGPU config per case (ms, verified); baseline = CUDA fallback")
    print(f"{'B':>4} {'L':>8} {'k':>5} {'best config':<26} {'ms':>9} {'GB/s':>7} "
          f"{'fallback':>9} {'vs fb':>7} {'ok':>4}")
    print("-" * 100)
    for key in CASES:
        best = None
        for label, table in results.items():
            r = table.get(key)
            if r is None or not r["ok"]:
                continue
            if best is None or r["ms"] < best[1]["ms"]:
                best = (label, r)
        if best is None:
            print(f"{key[0]:>4} {key[1]:>8} {key[2]:>5} {'NO VERIFIED CONFIG':<26}")
            continue
        label, r = best
        fb = baseline.get(key)
        fb_ms = fb["ms"] if fb else float("nan")
        print(
            f"{key[0]:>4} {key[1]:>8} {key[2]:>5} {label:<26} {r['ms']:>9.4f} "
            f"{r['gbps']:>7.1f} {fb_ms:>9.4f} {fb_ms / r['ms']:>6.2f}x "
            f"{'PASS' if r['ok'] else 'FAIL':>4}"
        )
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
