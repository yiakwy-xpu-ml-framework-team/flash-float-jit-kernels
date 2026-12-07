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
