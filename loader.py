"""Lazy JIT loader for standalone gsplat + Deform MLP tensor_v7_ca kernels.

Structure:
- Declares supported tensor_v7_ca kernel variants and warp-split configurations.
- Compiles csrc/bindings_tensor_v7_ca.cpp and csrc/mixed_tensor_v7_ca.cu against
  csrc/include/deform_mlp_device.cuh via torch.utils.cpp_extension.load.

Usage:
  from loader import load_extension, VARIANTS
  ext = load_extension("tensor_v7_ca")
"""

from pathlib import Path

DEFAULT_VARIANT = "tensor_v7_ca"
WIDE_WARP_SPLITS = {
    "tensor_v7_ca_wide": (8, 4),
    "tensor_v7_ca_wide_r6": (6, 4),
    "tensor_v7_ca_wide_r4": (4, 4),
    "tensor_v7_ca_wide_r4_d8": (4, 8),
    "tensor_v7_ca_wide_r8_d8": (8, 8),
    "tensor_v7_ca_wide_r8_d8_3cta": (8, 8),
    "tensor_v7_ca_wide_r8_d8_reuse": (8, 8),
    "tensor_v7_ca_wide_r8_d8_lean": (8, 8),
}
VARIANTS = (DEFAULT_VARIANT, *WIDE_WARP_SPLITS)

_CACHE = {}


def load_extension(variant: str = DEFAULT_VARIANT, verbose: bool = False):
    """Compile (on first use) and return the PyBind11 module for a kernel variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of: {VARIANTS}")
    if variant in _CACHE:
        return _CACHE[variant]

    from torch.utils.cpp_extension import load as jit_load

    root = Path(__file__).resolve().parent
    csrc = root / "csrc"
    sources = [
        str(csrc / "bindings_tensor_v7_ca.cpp"),
        str(csrc / "mixed_tensor_v7_ca.cu"),
    ]
    min_blocks = {
        "tensor_v7_ca_wide_r8_d8_3cta": 3,
        "tensor_v7_ca_wide_r8_d8_reuse": 1,
        "tensor_v7_ca_wide_r8_d8_lean": 1,
    }.get(variant, 4)

    cuda_flags = [
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        f"-DGSPLAT_MIXED_MIN_BLOCKS={min_blocks}",
        "--ptxas-options=-v",
    ]
    if variant == "tensor_v7_ca_wide_r8_d8_3cta":
        cuda_flags.append("-DGSPLAT_MIXED_BACKBONE_UNROLL=8")
    if variant in ("tensor_v7_ca_wide_r8_d8_reuse", "tensor_v7_ca_wide_r8_d8_lean"):
        cuda_flags.append("-DGSPLAT_MIXED_REUSE_WEIGHTS=1")
    if variant == "tensor_v7_ca_wide_r8_d8_lean":
        cuda_flags.append("-DGSPLAT_MIXED_PAIRED_LEAN=1")
    if variant in WIDE_WARP_SPLITS:
        raster_warps, deform_warps = WIDE_WARP_SPLITS[variant]
        cuda_flags.extend([
            "-DGSPLAT_MIXED_WIDE_RASTER",
            f"-DGSPLAT_MIXED_RASTER_WARPS={raster_warps}",
        ])
        if deform_warps == 8:
            cuda_flags.append("-DGSPLAT_MIXED_DEFORM_GROUPS=2")

    _CACHE[variant] = jit_load(
        name=f"gsplat_ca_bench_{variant}",
        sources=sources,
        extra_include_paths=[str(csrc / "include")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        verbose=verbose,
    )
    return _CACHE[variant]
