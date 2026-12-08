#!/usr/bin/env python3
"""Benchmark the optional ladder Phase 1 + exact-refine Phase 2 path.

`--refine-ctas 1` runs the refine in one plain CTA and works on any sm90 host
(this is the local correctness probe).  `--refine-ctas 4` is the 4-CTA
cluster/NoC variant intended for a host that can co-schedule four CTAs; on a
fully shared GPU the cluster launch can wait indefinitely.

The default `fast_topk_v3` path is the single-kernel ladder and does not use
this script.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from jit_kernel.topk_indexer import fast_topk_ladder_cluster


def _timed(fn, iters: int, flush: torch.Tensor) -> float:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1048576])
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--refine-ctas", type=int, choices=(1, 4), default=1)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(f"gpu {props.name} sm{props.major * 10 + props.minor}, "
          f"{props.multi_processor_count} SMs", flush=True)
    print(f"ladder cluster refine: refine_ctas={args.refine_ctas}, "
          f"graph={args.graph}", flush=True)

    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    rows = []
    for length in args.sizes:
        k = int(args.topk)
        torch.manual_seed(20261207)
        scores = (torch.rand(1, length, device="cuda", dtype=torch.float32) * 255.0).contiguous()
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        out = torch.empty((1, k), dtype=torch.int32, device="cuda")

        # Validate on the first call, then time without host fallback checks.
        fast_topk_ladder_cluster(
            scores, lengths, k, out=out, refine_ctas=args.refine_ctas, validate=True)
        torch.cuda.synchronize()
        ref = torch.topk(scores, k, dim=1, sorted=False).values.sort(dim=1).values
        got = scores.gather(1, out.long()).sort(dim=1).values
        maxdiff = float((got - ref).abs().max())
        unique = int(out.unique().numel())
        if maxdiff != 0.0 or unique != k:
            raise SystemExit(f"correctness failed: maxdiff={maxdiff} unique={unique}")

        fn = lambda: fast_topk_ladder_cluster(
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
            replay_us = _timed(graph.replay, 30, flush)
            got = scores.gather(1, out.long()).sort(dim=1).values
            graph_diff = float((got - ref).abs().max())
            if graph_diff != 0.0:
                raise SystemExit(f"graph correctness failed: maxdiff={graph_diff}")
            graph_us = replay_us

        row = {
            "L": length,
            "topk": k,
            "refine_ctas": args.refine_ctas,
            "eager_us": eager_us,
            "graph_us": graph_us,
            "maxdiff": maxdiff,
            "unique": unique,
        }
        rows.append(row)
        print(f"L={length} k={k} eager={eager_us:.2f} us "
              f"graph={graph_us if graph_us is None else round(graph_us, 2)} us "
              f"maxdiff={maxdiff:.1e} unique={unique}", flush=True)

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
