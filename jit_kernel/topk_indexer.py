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

_SOURCE = str(KERNEL_PATH / "csrc" / "topk_indexer/topk_indexer_radix.cu")


def small_k_fb_enabled() -> bool:
    """Test flag for the B=1 small-k fallback path (default off).

    Canonical name is FLASH_FLOAT_TOPK_SMALL_K_FB.  The legacy
    FLASH_FLOAT_TOPK_FB_SMALL_K and FLASH_FLOAT_TOPK_SINGLE_CTA names are still
    honoured as aliases (first one set wins, canonical first).
    """
    for name in (
        "FLASH_FLOAT_TOPK_SMALL_K_FB",
        "FLASH_FLOAT_TOPK_FB_SMALL_K",
        "FLASH_FLOAT_TOPK_SINGLE_CTA",
    ):
        value = os.environ.get(name)
        if value is not None:
            return value == "1"
    return False


# Compatibility aliases for the previous library API names.
fb_small_k_enabled = small_k_fb_enabled
single_cta_enabled = small_k_fb_enabled


def can_use_small_k_fb(score: torch.Tensor, topk: int) -> bool:
    """Shape gate shared by the library, the SGLang adapter and benchmarks."""
    return (
        score.dim() == 2
        and score.size(0) == 1
        and 0 < score.size(1) <= 200000
        and int(topk) in (512, 1024)
    )


# Compatibility aliases for the previous library API names.
can_use_fb_small_k = can_use_small_k_fb
can_use_single_cta = can_use_small_k_fb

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
    + _TRACE_FLAGS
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
    return flags + _CAND_FLAGS + _SPLIT_FLAGS + _SMALL_K_FLAGS + _THREADS_FLAGS + _TRACE_FLAGS + _COARSE_FLAGS + _source_hash_flags()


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


_EMPTY_TENSORS: dict = {}


def _empty_tensor(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Reuse 0-element TVM-FFI placeholders; avoid per-call allocation."""
    key = (dtype, device.type, device.index)
    tensor = _EMPTY_TENSORS.get(key)
    if tensor is None:
        tensor = torch.empty(0, dtype=dtype, device=device)
        _EMPTY_TENSORS[key] = tensor
    return tensor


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
    small_k_fb: Optional[bool] = None,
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
        small_k_fb: None = follow FLASH_FLOAT_TOPK_SMALL_K_FB (which falls
            back to the FLASH_FLOAT_TOPK_FB_SMALL_K and legacy
            FLASH_FLOAT_TOPK_SINGLE_CTA aliases, default off), True/False =
            force/disable the small-k fallback path for this call.
        fb_small_k: compatibility alias for ``small_k_fb``.
        single_cta: compatibility alias for ``small_k_fb``.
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
    if small_k_fb is not None:
        use_small_k_fb = bool(small_k_fb)
    elif fb_small_k is not None:
        use_small_k_fb = bool(fb_small_k)
    elif single_cta is not None:
        use_small_k_fb = bool(single_cta)
    else:
        use_small_k_fb = small_k_fb_enabled()
    use_small_k_fb = use_small_k_fb and can_use_small_k_fb(score, topk)

    if USE_TVM_FFI:
        rs = (
            row_starts
            if row_starts is not None
            else _empty_tensor(torch.int32, score.device)
        )
        values_arg = (
            values
            if values is not None
            else _empty_tensor(torch.float32, score.device)
        )
        out64_arg = (
            out64
            if out64 is not None
            else _empty_tensor(torch.int64, score.device)
        )

    # One canonical module entry: it runs the small-k dispatcher (short then fb)
    # when requested and eligible, otherwise the legacy 3-stage/distributed
    # kernel.  It returns True when the small-k kernel wrote sorted/values/out64,
    # False when the legacy path ran (then Python applies gather/sort below).
    if USE_TVM_FFI:
        launched = bool(
            module.fast_topk(
                score,
                topk_indices,
                out64_arg,
                values_arg,
                lengths,
                rs,
                int(row_starts is not None),
                int(sorted),
                int(use_small_k_fb),
                torch.cuda.current_stream().cuda_stream,
            )
        )
    else:
        launched = bool(
            module.fast_topk(
                score,
                topk_indices,
                out64,
                values,
                lengths,
                row_starts,
                bool(sorted),
                bool(use_small_k_fb),
            )
        )
    if launched:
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


def fast_topk_small_k_fb(score, lengths, topk, **kwargs):
    """Convenience wrapper: ``fast_topk_v3(..., small_k_fb=True)``."""
    kwargs.setdefault("small_k_fb", True)
    return fast_topk_v3(score, lengths, topk, **kwargs)


# Compatibility aliases for the previous helper name.
fast_topk_fb_small_k = fast_topk_small_k_fb
