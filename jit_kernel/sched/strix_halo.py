"""strix_halo L0: batch several topk calls into one HIP graph replay.

Minimal layer: no new kernels, no new C++. A fixed (B, L, topk) shape is
captured once with N independent output buffers; `run()` replays the whole
batch with a single `hipGraphLaunch`, which removes per-call Python/pybind
submission on WSL GPU-PV.

Correctness contract: each slot writes its own `out[i]`, so callers can verify
slot-by-slot against `torch.topk` exactly like the single-call path.

Measured envelope on gfx1151 (see csrc/sched/strix_halo/README.md): batching
helps only the single-row, latency-bound case (B=1 L=65536: 0.177 → 0.088 ms
per call). It is neutral at B=8 and slightly slower at B=128, where one call
already saturates the measured 66 GB/s. Use it for decode-style single-row
bursts, not for large batches.
"""
from __future__ import annotations

from typing import List, Optional

import torch

from jit_kernel.topk_indexer import fast_topk_v3


class BatchedTopk:
    """Capture N topk calls and replay them as one graph."""

    def __init__(
        self,
        score: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        batch: int = 8,
    ) -> None:
        if score.dim() != 2 or score.dtype != torch.float32:
            raise ValueError("score must be a 2-D float32 tensor")
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self.score = score
        self.lengths = lengths
        self.topk = int(topk)
        self.batch = int(batch)
        B = score.size(0)
        self.out: List[torch.Tensor] = [
            torch.empty((B, self.topk), dtype=torch.int32, device=score.device)
            for _ in range(self.batch)
        ]

        # Warm up outside capture: builds/loads the module and allocates the
        # cached scratch workspace, so nothing allocates during capture.
        for _ in range(2):
            for i in range(self.batch):
                fast_topk_v3(score, lengths, self.topk, out=self.out[i])
        torch.cuda.synchronize()

        if self.batch > 1:
            self.graph: Optional[torch.cuda.CUDAGraph] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                for i in range(self.batch):
                    fast_topk_v3(score, lengths, self.topk, out=self.out[i])
        else:
            self.graph = None

    def run(self) -> List[torch.Tensor]:
        if self.graph is None:
            fast_topk_v3(self.score, self.lengths, self.topk, out=self.out[0])
        else:
            self.graph.replay()
        return self.out
