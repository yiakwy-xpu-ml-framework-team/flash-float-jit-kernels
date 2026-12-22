from __future__ import annotations

import functools
import hashlib
import os
from enum import IntEnum
from pathlib import Path
from typing import Optional

import torch

from jit_kernel.utils import KERNEL_PATH

_IS_HIP = torch.version.hip is not None


class TopKBackend(IntEnum):
    DEFAULT = 0
    SAMPLED_HEAD_DIST_RADIX = 1
    SAMPLED_HEAD_DEP_LAUNCH_DIST_RADIX = 2
    CLUSTER_DIST_RADIX = 3


def _cuda_arch_code() -> str:
    """NVCC arch code, e.g. 90a (H100) / 121a (GB10)."""
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"{major}{minor}{suffix}"


def _cuda_arch_list() -> str:
    """TORCH_CUDA_ARCH_LIST entry, e.g. 9.0a / 12.1a."""
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"{major}.{minor}{suffix}"



def _source_hash_flags() -> list[str]:
    """Fingerprint every production topk source/header so JIT caches rebuild.

    tvm_ffi hashes only the translation unit passed to load_inline, and torch's
    staleness check used to glob top-level headers only.  Both silently reused
    stale modules after `strix_halo/*.cuh` edits on this WSL/ROCm box.

    Only jit_kernel/csrc/topk_indexer/** is part of the production build;
    benchmark-only wrappers are deliberately not referenced here.
    """
    digest = hashlib.sha256()
    root = KERNEL_PATH / "csrc" / "topk_indexer"
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".cu", ".cuh", ".hip", ".h"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return [f"-DFLASH_FLOAT_TOPK_SRC_HASH=0x{digest.hexdigest()[:16]}"]

# Switch with FLASH_FLOAT_TOPK_USE_TVM_FFI=1.
USE_TVM_FFI = os.environ.get("FLASH_FLOAT_TOPK_USE_TVM_FFI", "1") == "1"
# True only when the loaded module actually exposes the TVM-FFI entry point.
# On ROCm the TVM-FFI build may fail and fall back to the torch extension,
# whose fast_topk() takes a different argument list.
_USING_TVM_FFI = False

_SOURCE = str(KERNEL_PATH / "csrc" / "topk_indexer/topk_indexer_radix.cu")


# Keep in sync with kSmallKMaxB in topk_indexer_radix.cu and
# _MAX_FUSED_BATCH in the SGLang fast_topk_amdgpu adapter.  The fused
# one-CTA-per-row kernel is AMD-only; CUDA keeps the B=1 native path.
_MAX_FUSED_BATCH = 32 if _IS_HIP else 1


def can_use_small_k_fb(score: torch.Tensor, topk: int) -> bool:
    """Automatic shape gate for the native fused small-k path.

    The path is selected automatically for B <= _MAX_FUSED_BATCH (1 on CUDA,
    32 on ROCm), 0 < L <= 200000 and topk in {512, 1024} (plus k=2048 on
    ROCm); one fused CTA per row on ROCm.  k=2048 is unsorted only (the bitonic
    block would need 2048 threads).  No user flag is required.
    """
    return (
        score.dim() == 2
        and 1 <= score.size(0) <= _MAX_FUSED_BATCH
        and 0 < score.size(1) <= 200000
        and (
            int(topk) in (512, 1024)
            or (_IS_HIP and int(topk) == 2048)
        )
    )


# NOTE (yiakwy) : pip-installed CUDA toolkits (nvidia/cu13) may ship an
# nvcc whose version is newer than the toolkit headers (CUDA_VERSION).
_COMPAT_FLAG = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"


_CAND_FLAGS = []
_cand = os.environ.get("FLASH_FLOAT_TOPK_MAX_CANDIDATES")
if _cand:
    _CAND_FLAGS = [f"-DTOPK_MAX_CANDIDATES={int(_cand)}"]
elif (
    not _IS_HIP
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 9
):
    # Hopper opt-in smem is ~227 KiB (8192 candidates).  GB10 exposes only
    # ~99 KiB, so cap candidates to fit 2 * N * (float + index) <= opt-in.
    props = torch.cuda.get_device_properties(0)
    smem = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    fit = max(2048, (smem - 1024) // 16)
    if fit < 8192:
        _CAND_FLAGS = [f"-DTOPK_MAX_CANDIDATES={min(4096, fit)}"]

_SPLIT_FLAGS = []
_split = os.environ.get("FLASH_FLOAT_TOPK_HARNESSED_SPLIT")
if _split:
    _SPLIT_FLAGS = [f"-DTOPK_HARNESSED_MAX_SPLIT={int(_split)}"]

# SMALL_K_CTA_CTRL: single-CTA short-sequence (L <= 16384) small-K path.
# FLASH_FLOAT_TOPK_SMALL_K_CAP optionally shrinks its survivor capacity so the
# 16 KiB bin cache + candidates fit a smaller LDS budget (test/tuning knob).
_SMALL_K_FLAGS = []
if os.environ.get("FLASH_FLOAT_TOPK_SMALL_K_CTA", "1") != "0":
    _SMALL_K_FLAGS = ["-DSMALL_K_CTA_CTRL"]
    _small_k_cap = os.environ.get("FLASH_FLOAT_TOPK_SMALL_K_CAP")
    if _small_k_cap:
        _SMALL_K_FLAGS.append(f"-DSMALL_K_CAP={int(_small_k_cap)}")


# Thread-count override (default kThreadsPerBlock=512).
_THREADS_FLAGS = []
_threads = os.environ.get("FLASH_FLOAT_TOPK_THREADS")
if _threads:
    _THREADS_FLAGS = [f"-DTOPK_NUM_THREADS={int(_threads)}"]

# Compile-time stage tracing shared by both small-k kernels.  Disabled by
# default; enabling it compiles the clocks/printf in, otherwise they vanish.
_TRACE_FLAGS = []
if (
    os.environ.get("FLASH_FLOAT_TOPK_PROFILE", "0") == "1"
    or os.environ.get("TOPK_TRACE", "0") == "1"
    or os.environ.get("FLASH_FLOAT_TOPK_SMALL_K_PROFILE", "0") == "1"
):
    _TRACE_FLAGS = ["-DTOPK_TRACE=1"]
    if os.environ.get("FLASH_FLOAT_TOPK_TRACE_REFINE", "0") == "1":
        _TRACE_FLAGS.append("-DTOPK_TRACE_REFINE=1")


# Coarse-key variant: default is the dsv4-style ordered fp16 top byte.
# FLASH_FLOAT_TOPK_COARSE_FLOAT32=1 compiles the literal float32 top byte +
# three residual bytes (more boundary candidates on raw logits).
_COARSE_FLAGS = []
if os.environ.get("FLASH_FLOAT_TOPK_COARSE_FLOAT32", "0") == "1":
    _COARSE_FLAGS = ["-DTOPK_COMMON_COARSE_FP16=0"]


def _resolve_hist_noc() -> int:
    """Experimental JIT switch for the fused head-cluster NoC refine.

    ``auto`` keeps GB10 on the single-CTA refine and enables the NoC path on
    >64-SM parts.  This is intentionally a build-time flag, not a runtime
    branch, so the two kernels do not share an SRAM budget.
    """
    raw = os.environ.get("FLASH_FLOAT_TOPK_HIST_NOC", "auto").strip().lower()
    if raw == "auto":
        if torch.cuda.is_available():
            return 1 if torch.cuda.get_device_properties(0).multi_processor_count > 64 else 0
        return 0
    return 1 if raw not in ("0", "false", "off", "no") else 0


_HIST_NOC = _resolve_hist_noc()
_HEAD_REDUCE_ALLGATHER = int(
    os.environ.get("FLASH_FLOAT_TOPK_HEAD_REDUCE_ALLGATHER", "1") != "0"
)
# SAMPLE_TOPK=1 keeps the sampled candidate-window path as the default;
# SAMPLE_TOPK=0 selects the exact non-sampled split-KV/full-histogram path for
# A/B and profiling.
_SAMPLE_TOPK = int(os.environ.get("FLASH_FLOAT_TOPK_SAMPLE_TOPK", "1") != "0")
_CLUSTER_PDL = int(os.environ.get("FLASH_FLOAT_TOPK_CLUSTER_PDL", "0") != "0")
_MULTI_CLUSTER_BINS = int(os.environ.get("FLASH_FLOAT_TOPK_MULTI_CLUSTER_BINS", "4096"))
if _MULTI_CLUSTER_BINS != 4096:
    raise ValueError("FLASH_FLOAT_TOPK_MULTI_CLUSTER_BINS=256 failed exactness probing; use 4096")
_EXPERIMENT_FLAGS = [
    f"-DTOPK_HIST_NOC={_HIST_NOC}",
    f"-DTOPK_HEAD_REDUCE_ALLGATHER={_HEAD_REDUCE_ALLGATHER}",
    f"-DSAMPLE_TOPK={_SAMPLE_TOPK}",
    f"-DMULTI_CLUSTER_BINS={_MULTI_CLUSTER_BINS}",
]
# Sampled front-end for the v2 split kernel.  On by default; set
# FLASH_FLOAT_TOPK_V2_SAMPLE=0 for the full-histogram reference path.
_V2_SAMPLE_FLAGS = []
if os.environ.get("FLASH_FLOAT_TOPK_V2_SAMPLE", "1") == "0":
    _V2_SAMPLE_FLAGS = ["-DTOPK_V2_SAMPLE=0"]
# Source hash is part of the JIT command line; also put it in the module name
# so a long-lived process cannot reuse a stale .so after a kernel edit.
_SOURCE_HASH_TAG = _source_hash_flags()[0].split("=")[-1].replace("0x", "")
_V2_SAMPLE_TAG = "_v2s0" if _V2_SAMPLE_FLAGS else ""

# Must match kSampleBlocks in topk_indexer_radix.cu.
_HIST_SAMPLE_BLOCKS = 128

common_cuda_flags = (
    ["-O2", "-std=c++20", _COMPAT_FLAG,
     f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}"]
    + _CAND_FLAGS
    + _SPLIT_FLAGS
    + _SMALL_K_FLAGS
    + _THREADS_FLAGS
    + _TRACE_FLAGS
    + _COARSE_FLAGS
    + _EXPERIMENT_FLAGS
    + _V2_SAMPLE_FLAGS
    + _source_hash_flags()
)


def _arch_flags():
    flags = []
    if _IS_HIP:
        from jit_kernel.helper_rocm import get_hipcc_flags

        # gfx1151, wave32; helper_rocm reads the arch from rocminfo.
        return get_hipcc_flags()
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        # NOTE (yiakwy) : this kernel is featured with cluster DSMEM via NoC.
        # Use the actual device arch (90a on Hopper, 121a on GB10).
        arch = _cuda_arch_code()
        flags += ["-DENABLE_HOPPER=1", f"-arch=compute_{arch}", f"-code=sm_{arch}"]
    return flags


def _hip_flags():
    """hipcc flags for Strix Halo ROCm 7.2

    The kernel compiles the global-scratch + cooperative-grid reduction path. 
    
    MAX_CANDIDATES is fits gfx1151's 64 KiB LDS.
    """
    flags = ["-O3", "-std=c++17", f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}"]

    rocm_dev_include = os.environ.get(
        "FLASH_FLOAT_ROCM_DEV_INCLUDE", "/opt/rocm/include"
    )

    if not os.path.isfile("/opt/rocm/include/thrust/complex.h") and os.path.isfile(
        f"{rocm_dev_include}/thrust/complex.h"
    ):
        flags.append(f"-I{rocm_dev_include}")
    return flags + _CAND_FLAGS + _SPLIT_FLAGS + _SMALL_K_FLAGS + _THREADS_FLAGS + _TRACE_FLAGS + _COARSE_FLAGS + _EXPERIMENT_FLAGS + _source_hash_flags()


def _tvm_ffi_flags():
    # tvm_ffi copies the source into a temp build dir, so the relative
    # `#include "top_small_k.cuh"` / `"topk_harnessed.cuh"` need the kernel
    # directory on the include path.
    flags = (
        ["-O2", _COMPAT_FLAG, "-std=c++17"]
        + _CAND_FLAGS
        + _SPLIT_FLAGS
        + _SMALL_K_FLAGS
        + _THREADS_FLAGS
        + _TRACE_FLAGS
        + _COARSE_FLAGS
        + _EXPERIMENT_FLAGS
        + _V2_SAMPLE_FLAGS
        + _source_hash_flags()
        + [f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}"]
    )
    if _IS_HIP:
        flags += ["-D__HIP_PLATFORM_AMD__=1"]
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        flags += ["-DENABLE_HOPPER=1"]
    return flags


@functools.cache
def _jit_fast_topk_v3_module():
    global _USING_TVM_FFI
    if USE_TVM_FFI:
        from tvm_ffi.cpp import load_inline

        source = open(_SOURCE).read()
        if _IS_HIP:
            from jit_kernel.helper_rocm import target_amdgpu_arch

            os.environ.setdefault("TVM_FFI_GPU_BACKEND", "hip")
            os.environ.setdefault("TVM_FFI_ROCM_ARCH_LIST", " ".join(target_amdgpu_arch))
            ldflags = ["-lamdhip64"]
        else:
            os.environ.setdefault("TVM_FFI_CUDA_ARCH_LIST", _cuda_arch_list())

            # tvm_ffi auto-adds `-L<CUDA_HOME>/lib64`, but pip toolkits
            # (nvidia/cu13) put libcudart in `lib/`; add the real dir.
            from torch.utils.cpp_extension import CUDA_HOME

            ldflags = ["-lcuda"]
            if CUDA_HOME:
                ldflags = [f"-L{CUDA_HOME}/lib", f"-L{CUDA_HOME}/lib64"] + ldflags

        try:
            module = load_inline(
                name=f"topk_indexer_radix_tvmffi_noc{_HIST_NOC}_red{_HEAD_REDUCE_ALLGATHER}_s{_SAMPLE_TOPK}_b{_MULTI_CLUSTER_BINS}_{_SOURCE_HASH_TAG}{_V2_SAMPLE_TAG}",
                cuda_sources=[source],
                functions=[],  # entry point self-exported via TVM_FFI_DLL_EXPORT_TYPED_FUNC
                extra_cuda_cflags=_tvm_ffi_flags() + ["-DUSE_TVM_FFI"],
                extra_ldflags=ldflags,
            )
            _USING_TVM_FFI = True
            return module
        except Exception as exc:  # pragma: no cover - depends on the host
            if not _IS_HIP:
                raise
            _USING_TVM_FFI = False
            import warnings

            warnings.warn(
                f"TVM-FFI build failed on ROCm ({exc}); falling back to torch "
                "cpp_extension. Set FLASH_FLOAT_TOPK_USE_TVM_FFI=0 to silence.",
                RuntimeWarning,
            )

    from torch.utils.cpp_extension import load as load_jit

    if _IS_HIP:
        for stale in KERNEL_PATH.joinpath("csrc/topk_indexer").glob("*.hip"):
            stale.unlink()

        # NOTE (yiakwy) : WSL file system may hid source edits and silently 
        # reuses a stale artifact
        from torch.utils.cpp_extension import _get_build_directory

        build_dir = Path(_get_build_directory("topk_indexer_radix_hip", False))
        if os.environ.get("FLASH_FLOAT_TOPK_FORCE_BUILD", "0") == "1":
            import shutil

            shutil.rmtree(build_dir, ignore_errors=True)
        else:
            try:
                so = build_dir / "topk_indexer_radix_hip.so"
                srcs = [Path(_SOURCE)] + sorted(
                    KERNEL_PATH.joinpath("csrc/topk_indexer").rglob("*.cuh")
                )
                newest = max(p.stat().st_mtime for p in srcs if p.exists())
                if not so.exists() or newest >= so.stat().st_mtime:
                    os.utime(_SOURCE, None)
            except Exception:
                pass
        
        return load_jit(
            name="topk_indexer_radix_hip",
            sources=[_SOURCE],
            extra_cflags=["-O2"],
            extra_cuda_cflags=_hip_flags() + _arch_flags(),
            verbose=os.environ.get("FLASH_FLOAT_TOPK_VERBOSE", "0") == "1",
        )

    return load_jit(
        name=f"topk_indexer_radix{_V2_SAMPLE_TAG}",
        sources=[_SOURCE],
        extra_cflags=["-O2"],
        extra_cuda_cflags=common_cuda_flags + _arch_flags(),
        verbose=True,
    )


_MULTI_CLUSTER_SOURCE = KERNEL_PATH / "csrc" / "topk_indexer" / "topk_indexer_radix.cu"


@functools.cache
def _multi_cluster_module():
    """JIT-build the internal pybind module for modes 1/2/3.

    The production TVM-FFI module only exports the 9-argument public
    ``fast_topk`` ABI (score/indices/values/lengths/row_starts/flags/stream).
    The histogram, sampled-cluster, and cluster-radix experiments need the
    full ``mode/workspace/stride/cap`` ABI, which is only exposed by the
    pybind11 module built here.  Unify on ``_jit_fast_topk_v3_module`` once the
    TVM-FFI wrapper carries that ABI.
    """
    arch = _cuda_arch_code()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", _cuda_arch_list())
    from torch.utils.cpp_extension import load as load_jit

    cluster_pdl_tag = "_pdl1" if _CLUSTER_PDL else ""
    cluster_pdl_flags = ["-DTOPK_CLUSTER_PDL=1"] if _CLUSTER_PDL else []
    return load_jit(
        name=f"topk_indexer_sampled_noc{_HIST_NOC}_red{_HEAD_REDUCE_ALLGATHER}_s{_SAMPLE_TOPK}_b{_MULTI_CLUSTER_BINS}_{_SOURCE_HASH_TAG}{cluster_pdl_tag}",
        sources=[str(_MULTI_CLUSTER_SOURCE)],
        extra_cflags=["-O3", f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}"],
        extra_cuda_cflags=common_cuda_flags + [f"-arch=sm_{arch}"] + cluster_pdl_flags,
        verbose=False,
    )


_MULTI_CLUSTER_WORKSPACES: dict[tuple[int, int, int, int, int], dict[str, torch.Tensor]] = {}


def _multi_cluster_workspace(device: torch.device, stream: int,
                  num_clusters: int, split_kv: int,
                  cap: int) -> dict[str, torch.Tensor]:
    """Persistent zero-initialized workspace for the last-arrival kernel."""
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    key = (int(index), int(stream), int(num_clusters), int(split_kv), int(cap))
    ws = _MULTI_CLUSTER_WORKSPACES.get(key)
    if ws is None:
        i32 = {"dtype": torch.int32, "device": device}
        ws = {
            "lhist": torch.empty(num_clusters * _MULTI_CLUSTER_BINS, **i32),
            "lthr": torch.empty(num_clusters, **i32),
            "lcount": torch.zeros(num_clusters, **i32),
            "cval": torch.empty(num_clusters * cap, dtype=torch.float32, device=device),
            "cidx": torch.empty(num_clusters * cap, **i32),
            "done": torch.zeros(1, **i32),
            "fallback": torch.zeros(1, **i32),
            "mhist": torch.empty(split_kv * 256, **i32),
            "mctl": torch.zeros(5 + num_clusters, **i32),
        }
        _MULTI_CLUSTER_WORKSPACES[key] = ws
    return ws


def _multi_cluster_ws_list(ws: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Workspace layout for the sampled multi-cluster launcher."""
    return [
        ws["lhist"], ws["lthr"], ws["lcount"], ws["cval"], ws["cidx"],
        ws["done"], ws["fallback"], ws["mhist"], ws["mctl"],
    ]


class _SampledFallback(RuntimeError):
    """The sampled candidate set cannot guarantee an exact top-K."""


def _device_max_cluster_dim(props) -> int:
    """Mirror the C++ ``device_max_cluster_dim`` host guard."""
    return 8 if int(props.major) >= 12 else 16


def _topk_geometry(device=None) -> tuple[int, int, int, int]:
    """Return (SM count, cluster size, cluster count, active blocks).

    The NoC path always uses 8-block clusters.  GB10 has 48 SMs (6 clusters),
    H100 has 114 (14 clusters, 2 idle), H800 SuperPod has 132 (16 clusters,
    4 idle).  Set FLASH_FLOAT_TOPK_GEOMETRY=1 to print the detected shape.
    """
    props = torch.cuda.get_device_properties(device)
    sm = int(props.multi_processor_count)
    cluster_size = 8 if sm >= 8 else max(1, sm)
    clusters = max(1, sm // cluster_size)
    active = clusters * cluster_size
    if os.environ.get("FLASH_FLOAT_TOPK_GEOMETRY", "0") == "1":
        print(
            f"[topk] {props.name}: SM={sm} cluster_size={cluster_size} "
            f"clusters={clusters} active_blocks={active} idle_sm={sm - active}",
            flush=True,
        )
    return sm, cluster_size, clusters, active


def _prefer_split_v2() -> bool:
    """A/B knob: route long single rows through the CUDA split dispatcher.

    The default long-row path is the histogram/radix kernel.  Setting
    ``FLASH_FLOAT_TOPK_PREFER_SPLIT_V2=1`` selects the default CUDA dispatcher
    instead, where ``FLASH_FLOAT_TOPK_SPLIT_V2`` (default on) chooses the
    whole-device v2 split kernel and ``=0`` keeps v1.
    ``FLASH_FLOAT_TOPK_SPLIT_V2_HARNESS=1`` opts the harnessed short-row
    dispatcher into v2 as well.  Refinement always runs in the head 8-CTA
    cluster with cluster-local NoC (no cross-cluster grid.sync).
    """
    return os.environ.get("FLASH_FLOAT_TOPK_PREFER_SPLIT_V2", "0") == "1"


def _hist_radix_eligible(score, lengths, topk, row_starts) -> bool:
    """Default to the multi-cluster path only for the long single-row case."""
    if row_starts is not None:
        return False
    # The sampled path validates candidate counts on the host.  Keep the
    # default path CUDA-graph-capturable by leaving capture to the legacy
    # kernel, which uses only the persistent ``out`` buffer.
    if getattr(torch.cuda, "is_current_stream_capturing", lambda: False)():
        return False
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        return False
    if not score.is_contiguous() or torch.version.hip is not None:
        return False
    if lengths.dtype is not torch.int32 or lengths.numel() != score.size(0):
        return False
    B, L = score.shape
    if B < 1 or L < 65536:
        return False
    if int(topk) not in (512, 1024, 2048):
        return False
    props = torch.cuda.get_device_properties(score.device)
    return props.major >= 9


def _fast_topk_v3_multi_cluster(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    split_kv: int = 8,
    *,
    stride: int = 8,
    margin: int = 2,
    cap: int = 8192,
    out: Optional[torch.Tensor] = None,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sampled multi-cluster production path.

    ``split_kv`` is the CTA cluster size.  Returns
    ``(indices, counts, num_clusters)``.  The sampled histogram narrows the
    stream to a few thousand candidates, then an in-kernel 32-bit radix select
    writes the exact top-K original indices.
    """
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("_fast_topk_v3_multi_cluster requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("_fast_topk_v3_multi_cluster requires a contiguous score")
    if lengths.dtype is not torch.int32:
        raise TypeError("lengths must be int32")
    B, L = score.shape
    if validate and (int(lengths.min()) != L or int(lengths.max()) != L):
        raise ValueError("_fast_topk_v3_multi_cluster requires uniform full-length rows")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(split_kv) not in (8, 16):
        raise ValueError("split_kv (cluster size) must be 8 or 16")
    if int(cap) <= 0:
        raise ValueError("cap must be positive")

    props = torch.cuda.get_device_properties(score.device)
    max_dim = _device_max_cluster_dim(props)
    if int(split_kv) > max_dim:
        raise ValueError(
            f"split_kv={split_kv} is not supported on sm{props.major}{props.minor}; "
            f"this device supports at most {max_dim}-CTA clusters"
        )
    sm, _, _, _ = _topk_geometry(score.device)
    num_clusters = sm // int(split_kv)
    if num_clusters < 1:
        raise RuntimeError("device has too few SMs for this split_kv")

    if out is None:
        topk_indices = torch.empty(
            (B, int(topk)), dtype=torch.int32, device=score.device
        )
    else:
        if out.shape != (B, int(topk)) or out.dtype is not torch.int32:
            raise ValueError("out must be (B, topk) int32")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        topk_indices = out

    module = _multi_cluster_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _multi_cluster_workspace(score.device, stream, num_clusters,
                       int(split_kv), int(cap))
    module.fast_topk(
        score, topk_indices, None, lengths, None, False, False,
        TopKBackend.CLUSTER_DIST_RADIX, 0, 0, int(split_kv), 0, num_clusters,
        int(cap), 0, 0, int(stride), int(margin), _multi_cluster_ws_list(ws),
    )
    clusters = num_clusters if B <= num_clusters else B
    if validate:
        if int(ws["fallback"].item()):
            ws["fallback"].zero_()
            raise _SampledFallback(
                "_fast_topk_v3_multi_cluster candidate count is outside [topk, cap]; "
                "increase the candidate cap or fall back to the fallback path"
            )
    return topk_indices, ws["fallback"], clusters


class _HistRadixFallback(RuntimeError):
    """The sampled candidate set cannot guarantee an exact top-K."""


_HIST_RADIX_WORKSPACES: dict[tuple[int, int, int, int, int], dict[str, torch.Tensor]] = {}


def _hist_radix_workspace(device: torch.device, stream: int, num_cta: int,
                      cap: int, rows: int = 1) -> dict[str, torch.Tensor]:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    key = (int(index), int(stream), int(num_cta), int(cap), int(rows))
    ws = _HIST_RADIX_WORKSPACES.get(key)
    if ws is None:
        i32 = {"dtype": torch.int32, "device": device}
        i64 = {"dtype": torch.int64, "device": device}
        ws = {
            "g_candidate_buffer": torch.empty(rows * num_cta * cap, **i64),
            "cnt_lo": torch.zeros(rows * num_cta, **i32),
            "cnt_hi": torch.zeros(rows * num_cta, **i32),
            "ovf": torch.zeros(rows * num_cta, **i32),
            "arrival": torch.zeros(rows, **i64),
            "fallback": torch.zeros(rows, **i32),
            "dbg": torch.zeros(16, **i32),
            "scratch": torch.empty(rows * num_cta * cap, **i64),
            "trace": torch.zeros(rows * num_cta * 16, **i64),
            "g_cursor": torch.zeros(rows, **i32),
            "goff": torch.zeros(rows * num_cta + 1, **i32),
            "gtotal": torch.zeros(4, **i32),
            "mhist": torch.zeros(4 * 256, **i32),
            "mctl": torch.zeros(8, **i32),
            "gout_pos": torch.zeros(rows, **i32),
            "gtie_pos": torch.zeros(rows, **i32),
        }
        _HIST_RADIX_WORKSPACES[key] = ws
    return ws


def _hist_radix_ws_list(ws: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Workspace layout shared by the hist/radix and cluster launchers."""
    return [
        ws["g_candidate_buffer"], ws["cnt_lo"], ws["cnt_hi"], ws["ovf"],
        ws["arrival"], ws["fallback"], ws["dbg"], ws["scratch"],
        ws["trace"], ws["g_cursor"], ws["goff"], ws["gtotal"],
        ws["mhist"], ws["mctl"], ws["gout_pos"], ws["gtie_pos"],
    ]


def _fast_topk_hist_radix(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    cap: int = 512,
    block: int = 1024,
    num_cta: Optional[int] = None,
    phase: int = 0,
    diagnostics: int = 0,
    validate: bool = True,
) -> torch.Tensor:
    """Sampled 24-bit histogram/radix.

    One CTA-per-SM kernel.  Each CTA samples a 24-bit cutoff, scans its chunk
    to collect candidates, and the last-arriving CTA runs the exact refine in
    the same launch.  On sm90+ the candidate refine can instead run in the head
    8-CTA cluster via NoC:
    ``FLASH_FLOAT_TOPK_HIST_NOC=auto|0|1`` (auto enables it on >64-SM parts and
    keeps the single-CTA refine on GB10).
    """
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("_fast_topk_hist_radix requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("_fast_topk_hist_radix requires a contiguous score")
    B, L = score.shape
    if B < 1 or L < 65536:
        raise ValueError("_fast_topk_hist_radix requires B >= 1 and L >= 65536")
    if lengths.dtype is not torch.int32 or lengths.numel() != B:
        raise ValueError("_fast_topk_hist_radix requires one int32 length per row")
    if validate and bool((lengths != L).any()):
        raise ValueError("_fast_topk_hist_radix requires full-length rows")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(cap) <= 0:
        raise ValueError("cap must be positive")
    props = torch.cuda.get_device_properties(score.device)
    if props.major < 9:
        raise RuntimeError("_fast_topk_hist_radix requires sm90+")
    sm = int(props.multi_processor_count)
    max_cluster = _device_max_cluster_dim(props)
    split_kv = min(max(1, sm // B), max_cluster)
    if num_cta is not None:
        num_cta = min(int(num_cta), sm)
        split_kv = min(max(1, int(num_cta)), max_cluster)
    num_clusters = max(1, sm // (B * split_kv))
    num_cta = num_clusters * split_kv
    if B > 1:
        # Keep the per-CTA candidate cap above the expected ~3K/num_cta candidates.
        cap = max(int(cap), (3 * int(topk) + num_cta - 1) // num_cta)
    sample_step = (int(L) // _HIST_SAMPLE_BLOCKS // 32) * 32
    if sample_step < 32:
        raise ValueError("_fast_topk_hist_radix requires L >= 65536")
    if out is None:
        topk_indices = torch.empty((B, int(topk)), dtype=torch.int32, device=score.device)
    else:
        if out.shape != (B, int(topk)) or out.dtype is not torch.int32:
            raise ValueError("out must be (B, topk) int32")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        topk_indices = out
    module = _multi_cluster_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _hist_radix_workspace(score.device, stream, num_cta, int(cap), rows=B)
    module.fast_topk(
        score, topk_indices, None, lengths, None, False, False,
        TopKBackend.SAMPLED_HEAD_DIST_RADIX, int(diagnostics), int(phase),
        int(split_kv), 0, num_cta, int(cap), sample_step, int(block), 0, 0,
        _hist_radix_ws_list(ws),
    )
    if validate and int(ws["fallback"][0]):
        ws["fallback"].zero_()
        raise _HistRadixFallback(
            "_fast_topk_hist_radix candidate set is outside [topk, cap]; "
            "increase cap or fall back to the default exact path"
        )
    return topk_indices


def _fast_topk_cluster_radix(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    cap: int = 512,
    block: int = 1024,
    num_cta: Optional[int] = None,
    refine_ctas: int = 4,
    validate: bool = True,
) -> torch.Tensor:
    """Histogram Phase 1 + plain/cluster exact refine Phase 2.

    ``refine_ctas=1`` is a plain 1-CTA refine (works everywhere and is used for
    local correctness probing).  ``refine_ctas=4`` is a 4-CTA cluster refine
    with a cluster barrier and global ``mhist`` reduction (no NoC) for a host
    that can co-schedule four CTAs.  ``refine_ctas=8`` uses one DSMEM all-gather
    per radix round in a single 8-CTA cluster.
    """
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("_fast_topk_cluster_radix requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("_fast_topk_cluster_radix requires a contiguous score")
    B, L = score.shape
    if B != 1 or L < 65536:
        raise ValueError("_fast_topk_cluster_radix requires B=1 and L >= 65536")
    if lengths.dtype is not torch.int32 or lengths.numel() != 1:
        raise ValueError("_fast_topk_cluster_radix requires one int32 length")
    if validate and int(lengths[0]) != L:
        raise ValueError("_fast_topk_cluster_radix requires a full-length row")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(refine_ctas) not in (1, 4, 8):
        raise ValueError("refine_ctas must be 1, 4 or 8")
    props = torch.cuda.get_device_properties(score.device)
    if props.major < 9:
        raise RuntimeError("_fast_topk_cluster_radix requires sm90+")
    nc_val = min(int(num_cta) if num_cta is not None else int(props.multi_processor_count), 512)
    sample_step = (int(L) // _HIST_SAMPLE_BLOCKS // 32) * 32
    if sample_step < 32:
        raise ValueError("_fast_topk_cluster_radix requires L >= 65536")
    if out is None:
        topk_indices = torch.empty((B, int(topk)), dtype=torch.int32, device=score.device)
    else:
        if out.shape != (B, int(topk)) or out.dtype is not torch.int32:
            raise ValueError("out must be (B, topk) int32")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        topk_indices = out
    module = _multi_cluster_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _hist_radix_workspace(score.device, stream, nc_val, int(cap))
    module.fast_topk(
        score, topk_indices, None, lengths, None, False, False,
        TopKBackend.SAMPLED_HEAD_DEP_LAUNCH_DIST_RADIX, 0, 0, 0,
        int(refine_ctas), nc_val, int(cap), sample_step, int(block), 0, 0,
        _hist_radix_ws_list(ws),
    )
    if validate and int(ws["fallback"][0]):
        ws["fallback"].zero_()
        raise _HistRadixFallback(
            "_fast_topk_cluster_radix candidate set is outside [topk, cap]; "
            "increase cap or fall back to the default exact path"
        )
    return topk_indices

_EMPTY_TENSORS: dict = {}


def _empty_tensor(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Reuse 0-element TVM-FFI placeholders; avoid per-call allocation."""
    key = (dtype, device.type, device.index)
    tensor = _EMPTY_TENSORS.get(key)
    if tensor is None:
        tensor = torch.empty(0, dtype=dtype, device=device)
        _EMPTY_TENSORS[key] = tensor
    return tensor


def _apply_topk_output(score, topk_indices, sorted, values):
    if sorted:
        idx64 = topk_indices.to(torch.int64)
        gathered = torch.gather(score, 1, idx64)
        sorted_vals, perm = torch.sort(gathered, dim=1, descending=True)
        topk_indices.copy_(torch.gather(idx64, 1, perm))
        if values is not None:
            values.copy_(sorted_vals)
    elif values is not None:
        torch.gather(score, 1, topk_indices.long(), out=values)
    return topk_indices


def _launch_default(score, topk_indices, lengths, row_starts, sorted, values,
                   small_k_fb):
    """Run the fallback dispatcher for shapes not handled by hist/sampled.

    ``legacy`` is a historical name: the original three-launch top-k design
    (histogram -> threshold -> collect) lives here, but the current C++
    dispatcher may instead select the native small-k kernel, the whole-device
    split path, the harnessed short-row path, or the split-KV cluster kernel.
    Returns True only when the native small-k kernel wrote the output.
    """
    module = _jit_fast_topk_v3_module()
    if _USING_TVM_FFI:
        rs = row_starts if row_starts is not None else _empty_tensor(torch.int32, score.device)
        values_arg = values if values is not None else _empty_tensor(torch.float32, score.device)
        return bool(module.fast_topk(
            score, topk_indices, values_arg, lengths, rs,
            int(row_starts is not None), int(sorted), int(small_k_fb),
            torch.cuda.current_stream().cuda_stream,
        ))
    return bool(module.fast_topk(
        score, topk_indices, values, lengths, row_starts,
        bool(sorted), bool(small_k_fb),
        TopKBackend.DEFAULT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [],
    ))


def fast_topk_v3(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    sorted: bool = False,
    values: Optional[torch.Tensor] = None,
    *,
    cluster_size: Optional[int] = None,
    small_k_fb: Optional[bool] = None,
) -> torch.Tensor:
    """Get the top-k indices of ``score`` (exact).

    Public dispatch:
      * default: cluster=1 hierarchical histogram + exact radix merge for
        B=1 long rows (L >= 65536);
      * ``cluster_size=8|16``: original Hopper distributed-radix sampled path
        (16-CTA clusters are rejected on sm12x, which caps at 8);
      * ``small_k_fb=True``: force the native single-CTA small-K path
        (B=1, L <= 200000, topk in {512, 1024}); ``None`` selects it
        automatically when the histogram path is not eligible.

    The fallback/classic path historically used the DeepSeek V3.2 shifted
    domain ``[0, 255]``; the histogram and small-k paths use raw float32 keys.
    The histogram path is asynchronous; use the internal
    ``_fast_topk_hist_radix`` with ``validate=True`` for a one-shot
    candidate-window check.

    ``sorted=True`` is supported by the native small-k, histogram/radix, and
    sampled-cluster paths.  The default/fallback path only supports unsorted
    output and raises instead of hiding a slow ``torch.sort`` fallback.
    """
    assert topk in (512, 1024, 2048), (
        "fast_topk_v3 supports topk in {512, 1024, 2048}, " f"got {topk}"
    )
    assert score.dim() == 2
    if values is not None:
        assert values.shape == (score.size(0), topk) and values.dtype == torch.float32
        assert values.is_contiguous()
    if cluster_size is not None and small_k_fb:
        raise ValueError("cluster_size and small_k_fb are mutually exclusive")
    if cluster_size is not None and int(cluster_size) not in (8, 16):
        raise ValueError("cluster_size must be 8 or 16")

    if out is None:
        topk_indices = torch.full(
            (score.size(0), topk), -1, dtype=torch.int32, device=score.device
        )
    else:
        assert out.shape == (score.size(0), topk) and out.dtype == torch.int32
        assert out.is_contiguous()
        topk_indices = out

    if cluster_size is not None:
        if row_starts is not None:
            raise ValueError("multi-cluster fast_topk_v3 does not support row_starts")
        if score.dtype is not torch.float32 or not score.is_contiguous():
            raise TypeError("multi-cluster fast_topk_v3 requires contiguous float32")
        topk_indices, _counts, _clusters = _fast_topk_v3_multi_cluster(
            score, lengths, topk, int(cluster_size),
            stride=8, margin=2, cap=8192, out=topk_indices,
            validate=True,
        )
        return _apply_topk_output(score, topk_indices, sorted, values)

    hist_eligible = _hist_radix_eligible(score, lengths, topk, row_starts)
    native_eligible = can_use_small_k_fb(score, topk)

    # Long single rows use the histogram/radix path by default.  An explicit
    # small_k_fb=True request keeps the diagnostic native small-k path first;
    # FLASH_FLOAT_TOPK_PREFER_SPLIT_V2=1 selects the CUDA split dispatcher
    # (v2 by default) for A/B instead.
    if (hist_eligible and _SAMPLE_TOPK and small_k_fb is not True
            and not _prefer_split_v2()):
        topk_indices = _fast_topk_hist_radix(
            score, lengths, topk, out=topk_indices, validate=False,
        )
        return _apply_topk_output(score, topk_indices, sorted, values)

    use_small_k_fb = native_eligible and (
        small_k_fb is True or (small_k_fb is None and not hist_eligible)
    )
    launched = _launch_default(
        score, topk_indices, lengths, row_starts, sorted, values,
        use_small_k_fb,
    )
    if launched:
        return topk_indices

    # An explicit native request may be ineligible (e.g. topk=2048); the
    # histogram path can still handle a long row.
    if hist_eligible and small_k_fb is True:
        topk_indices = _fast_topk_hist_radix(
            score, lengths, topk, out=topk_indices, validate=False,
        )
        return _apply_topk_output(score, topk_indices, sorted, values)

    if sorted:
        raise RuntimeError(
            "fast_topk_v3(sorted=True) requires the native small-k, "
            "histogram/radix, or cluster path; the default/fallback path only "
            f"supports sorted=False (B={score.size(0)}, L={score.size(1)}, "
            f"topk={topk})."
        )

    # Unsorted fallback path: gather only when values were requested.
    if values is not None:
        torch.gather(score, 1, topk_indices.long(), out=values)
    return topk_indices
