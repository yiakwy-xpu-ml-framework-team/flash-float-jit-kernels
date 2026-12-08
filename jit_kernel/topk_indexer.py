from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Optional

import torch

from jit_kernel.utils import KERNEL_PATH

_IS_HIP = torch.version.hip is not None


def _source_hash_flags() -> list[str]:
    """Fingerprint every topk source/header so JIT caches rebuild on edits.

    tvm_ffi hashes only the translation unit passed to load_inline, and torch's
    staleness check used to glob top-level headers only.  Both silently reused
    stale modules after `strix_halo/*.cuh` edits on this WSL/ROCm box.
    """
    digest = hashlib.sha256()
    root = KERNEL_PATH / "csrc" / "topk_indexer"
    for path in sorted(root.rglob("*")):
        if path.suffix in (".cu", ".cuh", ".hip") and path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return [f"-DFLASH_FLOAT_TOPK_SRC_HASH=0x{digest.hexdigest()[:16]}"]

# Switch with FLASH_FLOAT_TOPK_USE_TVM_FFI=1.
USE_TVM_FFI = os.environ.get("FLASH_FLOAT_TOPK_USE_TVM_FFI", "1") == "1"

_SOURCE = str(KERNEL_PATH / "csrc" / "topk_indexer/topk_indexer_radix.cu")


def fb_small_k_enabled() -> bool:
    """Test flag for the B=1 long-row fallback small-k path (default off).

    Canonical name is FLASH_FLOAT_TOPK_FB_SMALL_K; the pre-refactor
    FLASH_FLOAT_TOPK_SINGLE_CTA is still honoured as an alias.
    """
    value = os.environ.get("FLASH_FLOAT_TOPK_FB_SMALL_K")
    if value is None:
        value = os.environ.get("FLASH_FLOAT_TOPK_SINGLE_CTA", "0")
    return value == "1"


# Compatibility alias for the pre-refactor library API.
single_cta_enabled = fb_small_k_enabled


def can_use_fb_small_k(score: torch.Tensor, topk: int) -> bool:
    """Shape gate shared by the library, the SGLang adapter and benchmarks."""
    return (
        score.dim() == 2
        and score.size(0) == 1
        and 0 < score.size(1) <= 200000
        and int(topk) in (512, 1024)
    )


# Compatibility alias for the pre-refactor library API.
can_use_single_cta = can_use_fb_small_k

# NOTE (yiakwy) : pip-installed CUDA toolkits (nvidia/cu13) may ship an
# nvcc whose version is newer than the toolkit headers (CUDA_VERSION).
_COMPAT_FLAG = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"


_CAND_FLAGS = []
_cand = os.environ.get("FLASH_FLOAT_TOPK_MAX_CANDIDATES")
if _cand:
    _CAND_FLAGS = [f"-DTOPK_MAX_CANDIDATES={int(_cand)}"]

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
    if os.environ.get("FLASH_FLOAT_TOPK_SMALL_K_PROFILE", "0") == "1":
        _SMALL_K_FLAGS.append("-DSMALL_K_PROFILE=1")

# Thread-count override (default kThreadsPerBlock=512).
_THREADS_FLAGS = []
_threads = os.environ.get("FLASH_FLOAT_TOPK_THREADS")
if _threads:
    _THREADS_FLAGS = [f"-DTOPK_NUM_THREADS={int(_threads)}"]

# Debug timing for the fb_small_k long-row fallback.
_PROFILE_FLAGS = []
if os.environ.get("FLASH_FLOAT_TOPK_PROFILE", "0") == "1":
    _PROFILE_FLAGS = ["-DFB_SMALL_K_PROFILE=1"]

# Coarse-key variant: default is the dsv4-style ordered fp16 top byte.
# FLASH_FLOAT_TOPK_COARSE_FLOAT32=1 compiles the literal float32 top byte +
# three residual bytes (more boundary candidates on raw logits).
_COARSE_FLAGS = []
if os.environ.get("FLASH_FLOAT_TOPK_COARSE_FLOAT32", "0") == "1":
    _COARSE_FLAGS = ["-DTOPK_COMMON_COARSE_FP16=0"]

common_cuda_flags = (
    ["-O2", "-std=c++17", _COMPAT_FLAG]
    + _CAND_FLAGS
    + _SPLIT_FLAGS
    + _SMALL_K_FLAGS
    + _THREADS_FLAGS
    + _PROFILE_FLAGS
    + _COARSE_FLAGS
    + _source_hash_flags()
)


def _arch_flags():
    flags = []
    if _IS_HIP:
        from jit_kernel.helper_rocm import get_hipcc_flags

        # gfx1151, wave32; helper_rocm reads the arch from rocminfo.
        return get_hipcc_flags()
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        # NOTE (yiakwy) : this kernel is featured with cluster DSMEM via NoC
        flags += ["-DENABLE_HOPPER=1", "-arch=compute_90a", "-code=sm_90a"]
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
    return flags + _CAND_FLAGS + _SPLIT_FLAGS + _SMALL_K_FLAGS + _THREADS_FLAGS + _PROFILE_FLAGS + _COARSE_FLAGS + _source_hash_flags()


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
        + _PROFILE_FLAGS
        + _COARSE_FLAGS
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
    if USE_TVM_FFI:
        from tvm_ffi.cpp import load_inline

        source = open(_SOURCE).read()
        if _IS_HIP:
            from jit_kernel.helper_rocm import target_amdgpu_arch

            os.environ.setdefault("TVM_FFI_GPU_BACKEND", "hip")
            os.environ.setdefault("TVM_FFI_ROCM_ARCH_LIST", " ".join(target_amdgpu_arch))
            ldflags = ["-lamdhip64"]
        else:
            os.environ.setdefault("TVM_FFI_CUDA_ARCH_LIST", "9.0a")

            # tvm_ffi auto-adds `-L<CUDA_HOME>/lib64`, but pip toolkits
            # (nvidia/cu13) put libcudart in `lib/`; add the real dir.
            from torch.utils.cpp_extension import CUDA_HOME

            ldflags = ["-lcuda"]
            if CUDA_HOME:
                ldflags = [f"-L{CUDA_HOME}/lib", f"-L{CUDA_HOME}/lib64"] + ldflags

        try:
            return load_inline(
                name="topk_indexer_radix_tvmffi",
                cuda_sources=[source],
                functions=[],  # entry point self-exported via TVM_FFI_DLL_EXPORT_TYPED_FUNC
                extra_cuda_cflags=_tvm_ffi_flags() + ["-DUSE_TVM_FFI"],
                extra_ldflags=ldflags,
            )
        except Exception as exc:  # pragma: no cover - depends on the host
            if not _IS_HIP:
                raise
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
        name="topk_indexer_radix",
        sources=[_SOURCE],
        extra_cflags=["-O2"],
        extra_cuda_cflags=common_cuda_flags + _arch_flags(),
        verbose=True,
    )


_SAMPLED_SOURCE = KERNEL_PATH / "csrc" / "topk_indexer" / "topk_indexer_radix.cu"


@functools.cache
def _sampled_module():
    """JIT-build the main radix source with the last-arrival MC binding."""
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    from torch.utils.cpp_extension import load as load_jit

    return load_jit(
        name="topk_indexer_sampled",
        sources=[str(_SAMPLED_SOURCE)],
        extra_cflags=["-O3", f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}"],
        extra_cuda_cflags=[
            "-O3", "-std=c++17", "-arch=sm_90a",
            f"-I{KERNEL_PATH / 'csrc' / 'topk_indexer'}",
        ],
        verbose=False,
    )


_SAMPLED_WORKSPACES: dict[tuple[int, int, int, int, int], dict[str, torch.Tensor]] = {}


def _sampled_workspace(device: torch.device, stream: int, nc: int, C: int,
                  cap: int) -> dict[str, torch.Tensor]:
    """Persistent zero-initialized workspace for the last-arrival kernel."""
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    key = (int(index), int(stream), int(nc), int(C), int(cap))
    ws = _SAMPLED_WORKSPACES.get(key)
    if ws is None:
        i32 = {"dtype": torch.int32, "device": device}
        ws = {
            "lhist": torch.empty(nc * 4096, **i32),
            "lthr": torch.empty(nc, **i32),
            "lcount": torch.zeros(nc, **i32),
            "cval": torch.empty(nc * cap, dtype=torch.float32, device=device),
            "cidx": torch.empty(nc * cap, **i32),
            "done": torch.zeros(1, **i32),
            "fallback": torch.zeros(1, **i32),
            "mhist": torch.empty(C * 256, **i32),
            "mctl": torch.zeros(5 + nc, **i32),
        }
        _SAMPLED_WORKSPACES[key] = ws
    return ws


class _SampledFallback(RuntimeError):
    """The sampled candidate set cannot guarantee an exact top-K."""


def _sampled_auto_eligible(score, lengths, topk, row_starts) -> bool:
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
    if B != 1 or L < 65536:
        return False
    if int(topk) not in (512, 1024, 2048):
        return False
    props = torch.cuda.get_device_properties(score.device)
    return props.major == 9


def fast_topk_sampled(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    cluster_size: int = 8,
    *,
    stride: int = 8,
    margin: int = 2,
    cap: int = 8192,
    out: Optional[torch.Tensor] = None,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """12-bit sampled multi-cluster production path.

    Returns ``(indices, counts, num_clusters)``.  The sampled histogram narrows
    the stream to a few thousand candidates, then an in-kernel 32-bit radix
    select writes the exact top-K original indices.
    """
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("fast_topk_sampled requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("fast_topk_sampled requires a contiguous score")
    if lengths.dtype is not torch.int32:
        raise TypeError("lengths must be int32")
    B, L = score.shape
    if validate and (int(lengths.min()) != L or int(lengths.max()) != L):
        raise ValueError("fast_topk_sampled requires uniform full-length rows")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(cluster_size) not in (8, 16):
        raise ValueError("cluster_size must be 8 or 16")
    if int(cap) <= 0:
        raise ValueError("cap must be positive")

    props = torch.cuda.get_device_properties(score.device)
    max_clusters = props.multi_processor_count // int(cluster_size)
    if max_clusters < 1:
        raise RuntimeError("device has too few SMs for this cluster size")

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

    module = _sampled_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _sampled_workspace(score.device, stream, max_clusters,
                       int(cluster_size), int(cap))
    module.fast_topk_sampled(
        score, topk_indices,
        ws["lhist"], ws["lthr"], ws["lcount"], ws["cval"], ws["cidx"],
        ws["done"], ws["fallback"], ws["mhist"], ws["mctl"],
        int(topk), int(cluster_size), max_clusters, int(cap),
        int(stride), int(margin),
    )
    clusters = max_clusters if B <= max_clusters else B
    if validate:
        if int(ws["fallback"].item()):
            ws["fallback"].zero_()
            raise _SampledFallback(
                "fast_topk_sampled candidate count is outside [topk, cap]; "
                "increase sample_cap or fall back to the legacy path"
            )
    return topk_indices, ws["fallback"], clusters


class _LadderFallback(RuntimeError):
    """The 16-bit ladder candidate set cannot guarantee an exact top-K."""


_LADDER_WORKSPACES: dict[tuple[int, int, int, int], dict[str, torch.Tensor]] = {}


def _ladder_workspace(device: torch.device, stream: int, nc: int,
                      cap: int) -> dict[str, torch.Tensor]:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    key = (int(index), int(stream), int(nc), int(cap))
    ws = _LADDER_WORKSPACES.get(key)
    if ws is None:
        i32 = {"dtype": torch.int32, "device": device}
        i64 = {"dtype": torch.int64, "device": device}
        ws = {
            "slab": torch.empty(nc * cap, **i64),
            "cnt_lo": torch.zeros(nc, **i32),
            "cnt_hi": torch.zeros(nc, **i32),
            "ovf": torch.zeros(nc, **i32),
            "arrival": torch.zeros(1, **i64),
            "fallback": torch.zeros(1, **i32),
            "dbg": torch.zeros(16, **i32),
            "scratch": torch.empty(nc * cap, **i64),
            "trace": torch.zeros(nc * 16, **i64),
            "g_cursor": torch.zeros(1, **i32),
            "goff": torch.zeros(nc + 1, **i32),
            "gtotal": torch.zeros(4, **i32),
            "mhist": torch.zeros(4 * 256, **i32),
            "mctl": torch.zeros(8, **i32),
            "gout_pos": torch.zeros(1, **i32),
            "gtie_pos": torch.zeros(1, **i32),
        }
        _LADDER_WORKSPACES[key] = ws
    return ws


def fast_topk_ladder(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    cap: int = 512,
    block: int = 1024,
    nc: Optional[int] = None,
    phase: int = 0,
    debug: int = 0,
    validate: bool = True,
) -> torch.Tensor:
    """16-bit sampled ladder: one plain 114-CTA kernel, no cluster/NoC."""
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("fast_topk_ladder requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("fast_topk_ladder requires a contiguous score")
    B, L = score.shape
    if B != 1 or L < 65536:
        raise ValueError("fast_topk_ladder requires B=1 and L >= 65536")
    if lengths.dtype is not torch.int32 or lengths.numel() != 1:
        raise ValueError("fast_topk_ladder requires one int32 length")
    if validate and int(lengths[0]) != L:
        raise ValueError("fast_topk_ladder requires a full-length row")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(cap) <= 0:
        raise ValueError("cap must be positive")
    props = torch.cuda.get_device_properties(score.device)
    if props.major != 9:
        raise RuntimeError("fast_topk_ladder requires sm90+")
    nc = min(int(nc) if nc is not None else int(props.multi_processor_count), 512)
    sample_step = (int(L) // 128 // 32) * 32
    if sample_step < 32:
        raise ValueError("fast_topk_ladder requires L >= 65536")
    if out is None:
        topk_indices = torch.empty((B, int(topk)), dtype=torch.int32, device=score.device)
    else:
        if out.shape != (B, int(topk)) or out.dtype is not torch.int32:
            raise ValueError("out must be (B, topk) int32")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        topk_indices = out
    module = _sampled_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _ladder_workspace(score.device, stream, nc, int(cap))
    module.fast_topk_ladder(
        score, topk_indices,
        ws["slab"], ws["cnt_lo"], ws["cnt_hi"], ws["ovf"],
        ws["arrival"], ws["fallback"], ws["dbg"], ws["scratch"], ws["trace"],
        ws["g_cursor"], int(debug), int(phase), int(topk), nc, int(cap),
        sample_step, int(block),
    )
    if validate and int(ws["fallback"][0]):
        ws["fallback"].zero_()
        raise _LadderFallback(
            "fast_topk_ladder candidate set is outside [topk, cap]; "
            "increase cap or fall back to the legacy exact path"
        )
    return topk_indices


def fast_topk_ladder_cluster(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    cap: int = 512,
    block: int = 1024,
    nc: Optional[int] = None,
    refine_ctas: int = 4,
    validate: bool = True,
) -> torch.Tensor:
    """Ladder Phase 1 + plain/cluster exact refine Phase 2.

    ``refine_ctas=1`` is a plain 1-CTA refine (works everywhere and is used for
    local correctness probing).  ``refine_ctas=4`` is the 4-CTA cluster/NoC
    refine for a host that can co-schedule four CTAs.
    """
    if score.dim() != 2 or not score.is_cuda or score.dtype is not torch.float32:
        raise TypeError("fast_topk_ladder_cluster requires a 2-D CUDA float32 score")
    if not score.is_contiguous():
        raise ValueError("fast_topk_ladder_cluster requires a contiguous score")
    B, L = score.shape
    if B != 1 or L < 65536:
        raise ValueError("fast_topk_ladder_cluster requires B=1 and L >= 65536")
    if lengths.dtype is not torch.int32 or lengths.numel() != 1:
        raise ValueError("fast_topk_ladder_cluster requires one int32 length")
    if validate and int(lengths[0]) != L:
        raise ValueError("fast_topk_ladder_cluster requires a full-length row")
    if int(topk) <= 0 or int(topk) > L:
        raise ValueError(f"invalid topk={topk} for L={L}")
    if int(refine_ctas) not in (1, 4):
        raise ValueError("refine_ctas must be 1 or 4")
    props = torch.cuda.get_device_properties(score.device)
    if props.major != 9:
        raise RuntimeError("fast_topk_ladder_cluster requires sm90+")
    nc_val = min(int(nc) if nc is not None else int(props.multi_processor_count), 512)
    sample_step = (int(L) // 128 // 32) * 32
    if sample_step < 32:
        raise ValueError("fast_topk_ladder_cluster requires L >= 65536")
    if out is None:
        topk_indices = torch.empty((B, int(topk)), dtype=torch.int32, device=score.device)
    else:
        if out.shape != (B, int(topk)) or out.dtype is not torch.int32:
            raise ValueError("out must be (B, topk) int32")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        topk_indices = out
    module = _sampled_module()
    stream = torch.cuda.current_stream(score.device).cuda_stream
    ws = _ladder_workspace(score.device, stream, nc_val, int(cap))
    module.fast_topk_ladder_cluster(
        score, topk_indices,
        ws["slab"], ws["cnt_lo"], ws["cnt_hi"], ws["ovf"],
        ws["arrival"], ws["fallback"], ws["dbg"], ws["scratch"], ws["trace"],
        ws["g_cursor"], ws["goff"], ws["gtotal"], ws["mhist"], ws["mctl"],
        ws["gout_pos"], ws["gtie_pos"],
        int(topk), nc_val, int(cap), sample_step, int(block), int(refine_ctas),
    )
    if validate and int(ws["fallback"][0]):
        ws["fallback"].zero_()
        raise _LadderFallback(
            "fast_topk_ladder_cluster candidate set is outside [topk, cap]; "
            "increase cap or fall back to the legacy exact path"
        )
    return topk_indices


def fast_topk_v3(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    sorted: bool = False,
    values: Optional[torch.Tensor] = None,
    fb_small_k: Optional[bool] = None,
    single_cta: Optional[bool] = None,
    out64: Optional[torch.Tensor] = None,
    *,
    sample_mode: Optional[str] = None,
    cluster_size: Optional[int] = None,
    ladder_cap: int = 512,
    ladder_block: int = 1024,
    ladder_refine_ctas: int = 4,
    sample_stride: int = 8,
    sample_margin: int = 2,
    sample_cap: int = 8192,
    sample_validate: bool = True,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor.

    The legacy 3-stage path expects the DeepSeek V3.2 shifted domain
    ``[0, 255]`` (the SGLang adapter applies ``x - max + 255``), because it maps
    ``int(x)`` onto an 8-bit radix key.  The fallback small-k single-CTA path
    (B=1, L<=200000, topk in {512,1024}, flag on) instead uses the raw monotonic
    float key, so it accepts arbitrary float32 scores with no normalization.

    Args:
        score: (B, L) score tensor (float32). ``stride(1)`` must be 1.
        lengths: (B) int32 row lengths.
        topk: number of indices to select; one of {512, 1024, 2048}.
        row_starts: (B) int32 per-row window start. When provided, topk applies
            to ``score[i, row_starts[i] : row_starts[i] + lengths[i]]`` and the
            returned indices are relative to that window.
        out: optional (B, topk) int32 destination. Pass a persistent buffer to
            make the call capturable by a CUDA/HIP graph: the default path
            allocates a fresh tensor on every call.
        sorted: return indices ordered by value descending. For the fallback
            small-k path (B=1, L<=200000, topk in {512,1024}) the in-kernel
            bitonic sort is used; otherwise the indices are gathered and
            torch.sort'ed here.
        values: optional (B, topk) float32 destination. When provided, the raw
            values are written in the same order as the returned indices. The
            fallback kernel fuses this (no gather).
        fb_small_k: None = follow FLASH_FLOAT_TOPK_FB_SMALL_K (which falls back
            to the legacy FLASH_FLOAT_TOPK_SINGLE_CTA alias, default off),
            True/False = force/disable the path for this call.
        single_cta: compatibility alias for ``fb_small_k``.
        out64: optional (B, topk) int64 destination. When provided, the
            fallback kernel writes the indices as int64 directly, avoiding a
            separate int32->int64 copy kernel. Ignored by the legacy path.
        cluster_size: opt into the 12-bit sampled multi-cluster path with this
            CTA cluster size (8 = 14 clusters, 16 = 7 clusters on a 114-SM
            H100). Requires uniform full-length float32 rows and no
            ``row_starts``. None auto-selects the MC path for B=1, L>=65536
            on sm90+ and otherwise keeps the legacy path.
        sample_stride: multi-cluster sampling stride (default 8).
        sample_margin: multi-cluster candidate margin over topk (default 2).
        sample_cap: multi-cluster candidate buffer capacity (default 131072).
        sample_validate: check the candidate count; auto-selected calls fall back
            to the legacy path, explicit calls raise, when the sampled histogram
            cannot guarantee an exact top-K.

    Returns:
        (B, topk) int32 topk indices.
    """
    assert topk in (512, 1024, 2048), (
        "fast_topk_v3 supports topk in {512, 1024, 2048}, " f"got {topk}"
    )
    assert score.dim() == 2
    if values is not None:
        assert values.shape == (score.size(0), topk) and values.dtype == torch.float32
        assert values.is_contiguous()
    if out64 is not None:
        assert out64.shape == (score.size(0), topk) and out64.dtype == torch.int64
        assert out64.is_contiguous()

    if sample_mode not in (None, "ladder", "ladder_cluster", "cluster"):
        raise ValueError("sample_mode must be None, 'ladder', 'ladder_cluster', or 'cluster'")
    cluster_ladder_explicit = sample_mode == "ladder_cluster"
    if sample_mode == "ladder_cluster":
        try:
            topk_indices = fast_topk_ladder_cluster(
                score, lengths, topk, out=out, cap=int(ladder_cap),
                block=int(ladder_block), refine_ctas=int(ladder_refine_ctas),
                validate=bool(sample_validate),
            )
        except (ValueError, _LadderFallback) as exc:
            if cluster_ladder_explicit:
                raise RuntimeError(str(exc)) from exc
        else:
            if sorted:
                idx64 = topk_indices.to(torch.int64)
                gathered = torch.gather(score, 1, idx64)
                sorted_vals, perm = torch.sort(gathered, dim=1, descending=True)
                topk_indices.copy_(torch.gather(idx64, 1, perm))
                if values is not None:
                    values.copy_(sorted_vals)
            elif values is not None:
                torch.gather(score, 1, topk_indices.long(), out=values)
            if out64 is not None:
                out64.copy_(topk_indices)
            return topk_indices
    ladder_explicit = sample_mode == "ladder"
    if sample_mode is None and _sampled_auto_eligible(
            score, lengths, topk, row_starts):
        sample_mode = "ladder"
    if sample_mode == "ladder":
        try:
            topk_indices = fast_topk_ladder(
                score, lengths, topk, out=out,
                cap=int(ladder_cap), block=int(ladder_block),
                validate=bool(sample_validate),
            )
        except (ValueError, _LadderFallback) as exc:
            if ladder_explicit:
                raise RuntimeError(str(exc)) from exc
        else:
            if sorted:
                idx64 = topk_indices.to(torch.int64)
                gathered = torch.gather(score, 1, idx64)
                sorted_vals, perm = torch.sort(gathered, dim=1, descending=True)
                topk_indices.copy_(torch.gather(idx64, 1, perm))
                if values is not None:
                    values.copy_(sorted_vals)
            elif values is not None:
                torch.gather(score, 1, topk_indices.long(), out=values)
            if out64 is not None:
                out64.copy_(topk_indices)
            return topk_indices
    if sample_mode == "cluster" and cluster_size is None:
        cluster_size = 8
    sample_explicit = cluster_size is not None
    if cluster_size is None and _sampled_auto_eligible(
            score, lengths, topk, row_starts):
        cluster_size = 8
    if cluster_size is not None:
        if row_starts is not None:
            raise ValueError("multi-cluster fast_topk_v3 does not support row_starts")
        if score.dtype is not torch.float32 or not score.is_contiguous():
            raise TypeError("multi-cluster fast_topk_v3 requires contiguous float32")
        try:
            topk_indices, _counts, _clusters = fast_topk_sampled(
                score,
                lengths,
                topk,
                int(cluster_size),
                stride=int(sample_stride),
                margin=int(sample_margin),
                cap=int(sample_cap),
                out=out,
                validate=bool(sample_validate),
            )
        except (ValueError, _SampledFallback) as exc:
            if sample_explicit:
                raise RuntimeError(str(exc)) from exc
            # Auto-selected sampled path could not guarantee exactness; the
            # legacy exact kernel below handles this shape.
        else:
            if sorted:
                idx64 = topk_indices.to(torch.int64)
                gathered = torch.gather(score, 1, idx64)
                sorted_vals, perm = torch.sort(gathered, dim=1, descending=True)
                topk_indices.copy_(torch.gather(idx64, 1, perm))
                if values is not None:
                    values.copy_(sorted_vals)
            elif values is not None:
                torch.gather(score, 1, topk_indices.long(), out=values)
            if out64 is not None:
                out64.copy_(topk_indices)
            return topk_indices

    if out is None:
        topk_indices = torch.full(
            (score.size(0), topk), -1, dtype=torch.int32, device=score.device
        )
    else:
        assert out.shape == (score.size(0), topk) and out.dtype == torch.int32
        assert out.is_contiguous()
        topk_indices = out

    module = _jit_fast_topk_v3_module()
    if fb_small_k is not None:
        use_fb = bool(fb_small_k)
    elif single_cta is not None:
        use_fb = bool(single_cta)
    else:
        use_fb = fb_small_k_enabled()
    fb_entry = getattr(module, "fast_topk_fb_small_k", None)
    if fb_entry is None:
        # Pre-refactor module name.
        fb_entry = getattr(module, "fast_topk_single_cta", None)
    use_fb = use_fb and can_use_fb_small_k(score, topk) and fb_entry is not None

    if use_fb:
        if USE_TVM_FFI:
            rs = (
                row_starts
                if row_starts is not None
                else torch.empty(0, dtype=torch.int32, device=score.device)
            )
            values_arg = (
                values
                if values is not None
                else torch.empty(0, dtype=torch.float32, device=score.device)
            )
            out64_arg = (
                out64
                if out64 is not None
                else torch.empty(0, dtype=torch.int64, device=score.device)
            )
            fb_entry(
                score,
                topk_indices,
                out64_arg,
                values_arg,
                lengths,
                rs,
                int(row_starts is not None),
                int(sorted),
                torch.cuda.current_stream().cuda_stream,
            )
        else:
            fb_entry(
                score, topk_indices, out64, values, lengths, row_starts, bool(sorted)
            )
        return topk_indices

    if USE_TVM_FFI:
        rs = (
            row_starts
            if row_starts is not None
            else torch.empty(0, dtype=torch.int32, device=score.device)
        )
        module.fast_topk(
            score,
            topk_indices,
            lengths,
            rs,
            int(row_starts is not None),
            torch.cuda.current_stream().cuda_stream,
        )
    else:
        module.fast_topk(score, topk_indices, lengths, row_starts)

    if not sorted:
        if values is not None:
            torch.gather(score, 1, topk_indices.long(), out=values)
        return topk_indices

    # Portable fallback: the 3-stage kernel does not write value-sorted output.
    idx64 = topk_indices.to(torch.int64)
    gathered = torch.gather(score, 1, idx64)
    sorted_vals, perm = torch.sort(gathered, dim=1, descending=True)
    sorted_idx = torch.gather(idx64, 1, perm)
    topk_indices.copy_(sorted_idx)
    if values is not None:
        values.copy_(sorted_vals)
    return topk_indices
