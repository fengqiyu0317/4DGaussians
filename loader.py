"""Lazy JIT loader for standalone gsplat + Deform MLP tensor_v7_ca and v8 kernels.

Structure:
- Declares supported tensor_v7_ca legacy variants and v8 Deform/Raster/Fused variants.
- Compiles the corresponding C++/CUDA sources against csrc/include via
  torch.utils.cpp_extension.load.

Usage:
  from loader import load_extension, VARIANTS
  ext = load_extension("tensor_v7_ca")
  ext_v8 = load_extension("deform_v8_m32_fp16")
  ext_r8 = load_extension("raster_v8_r8_b32")
  ext_f8 = load_extension("fused_v8_static_r4_b32_m32_fp16")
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

# Mapping: variant -> (tile_rows, backbone_prec_code, reuse_weights)
# backbone_prec_code: 0 = FP32, 1 = FP16 WMMA, 2 = BF16 WMMA
DEFORM_V8_VARIANTS = {
    "deform_v8_m16_fp32": (16, 0, 1),
    "deform_v8_m32_fp32": (32, 0, 1),
    "deform_v8_m64_fp32": (64, 0, 1),
    "deform_v8_m16_fp32_noreuse": (16, 0, 0),
    "deform_v8_m16_fp16": (16, 1, 1),
    "deform_v8_m32_fp16": (32, 1, 1),
    "deform_v8_m64_fp16": (64, 1, 1),
    "deform_v8_m16_bf16": (16, 2, 1),
    "deform_v8_m32_bf16": (32, 2, 1),
    "deform_v8_m64_bf16": (64, 2, 1),
}

# Mapping: variant -> (raster_warps, batch_size, min_blocks)
RASTER_V8_VARIANTS = {
    "raster_v8_r8_b32": (8, 32, 6),
    "raster_v8_r8_b64": (8, 64, 6),
    "raster_v8_r4_b32": (4, 32, 4),
    "raster_v8_r4_b64": (4, 64, 4),
}

# Mapping: variant -> (raster_warps, batch_size, tile_rows, prec_code, sched_mode, min_blocks)
# prec_code:  0 = FP32, 1 = FP16 WMMA, 2 = BF16 WMMA
# sched_mode: 0 = Static paired, 1 = Persistent dual atomic cursors
FUSED_V8_VARIANTS = {
    # Group A: 8R+4D + M=32 FP16 (4 CTAs/SM = 48 warps, 100 KB SMEM bucket -> 156 KB L1)
    "fused_v8_static_r8_b32_m32_fp16": (8, 32, 32, 1, 0, 4),
    "fused_v8_pers_r8_b32_m32_fp16": (8, 32, 32, 1, 1, 4),
    "fused_v8_static_r8_b64_m32_fp16": (8, 64, 32, 1, 0, 4),
    "fused_v8_pers_r8_b64_m32_fp16": (8, 64, 32, 1, 1, 4),
    # Group B: 4R+4D + M=32 FP16 (4 CTAs/SM @ 64 regs vs 5 CTAs/SM @ 48 regs, 156 KB L1)
    "fused_v8_static_r4_b32_m32_fp16": (4, 32, 32, 1, 0, 4),
    "fused_v8_pers_r4_b32_m32_fp16": (4, 32, 32, 1, 1, 4),
    "fused_v8_static_r4_b32_m32_fp16_c5": (4, 32, 32, 1, 0, 5),
    "fused_v8_pers_r4_b32_m32_fp16_c5": (4, 32, 32, 1, 1, 5),
    # Group C: M=64 FP16 (minimum weight traffic vs occupancy/spill tradeoff)
    "fused_v8_pers_r8_b64_m64_fp16_c3": (8, 64, 64, 1, 1, 3),
    "fused_v8_pers_r8_b64_m64_fp16_c2": (8, 64, 64, 1, 1, 2),
    "fused_v8_static_r8_b64_m64_fp16_c3": (8, 64, 64, 1, 0, 3),
    "fused_v8_pers_r8_b32_m64_fp16_c3": (8, 32, 64, 1, 1, 3),
    "fused_v8_pers_r4_b32_m64_fp16_c3": (4, 32, 64, 1, 1, 3),
    "fused_v8_pers_r4_b32_m64_fp16_c2": (4, 32, 64, 1, 1, 2),
    # Group D: FP32 lossless controls (strict 0.00e+00 Pareto frontier)
    "fused_v8_pers_r8_b64_m32_fp32": (8, 64, 32, 0, 1, 4),
    "fused_v8_pers_r8_b64_m32_fp32_c3": (8, 64, 32, 0, 1, 3),
    "fused_v8_static_r8_b64_m32_fp32": (8, 64, 32, 0, 0, 4),
    "fused_v8_pers_r4_b32_m32_fp32": (4, 32, 32, 0, 1, 4),
    "fused_v8_pers_r4_b32_m32_fp32_c5": (4, 32, 32, 0, 1, 5),
    # Surgical Pareto follow-ups (M=64 lossless + 4R+4D 6 CTA/SM 100% occ)
    "fused_v8_pers_r8_b64_m64_fp32_c3": (8, 64, 64, 0, 1, 3),
    "fused_v8_pers_r4_b32_m32_fp16_c6": (4, 32, 32, 1, 1, 6),
    "fused_v8_static_r4_b32_m32_fp16_c6": (4, 32, 32, 1, 0, 6),
    "fused_v8_static_r4_b32_m32_fp32_c5": (4, 32, 32, 0, 0, 5),
    # P0 exploration: chunked hidden SMEM/register compression & M=64 @ 4 CTAs/SM
    "fused_v8_pers_r8_b64_m64_fp16_c4": (8, 64, 64, 1, 1, 4, 64),
    "fused_v8_pers_r8_b64_m64_fp32_c4": (8, 64, 64, 0, 1, 4, 64),
    "fused_v8_pers_r8_b32_m64_fp16_c4": (8, 32, 64, 1, 1, 4, 64),
    "fused_v8_pers_r8_b32_m64_fp32_c4": (8, 32, 64, 0, 1, 4, 64),
    "fused_v8_pers_r8_b64_m64_h32_fp16_c3": (8, 64, 64, 1, 1, 3, 32),
    "fused_v8_pers_r8_b64_m64_h32_fp16_c4": (8, 64, 64, 1, 1, 4, 32),
    "fused_v8_pers_r8_b32_m64_h32_fp16_c4": (8, 32, 64, 1, 1, 4, 32),
    "fused_v8_pers_r8_b64_m64_h32_fp32_c3": (8, 64, 64, 0, 1, 3, 32),
    "fused_v8_pers_r8_b64_m64_h32_fp32_c4": (8, 64, 64, 0, 1, 4, 32),
    "fused_v8_pers_r4_b32_m64_h32_fp16_c4": (4, 32, 64, 1, 1, 4, 32),
    "fused_v8_pers_r4_b32_m64_h32_fp16_c5": (4, 32, 64, 1, 1, 5, 32),
    "fused_v8_pers_r8_b64_m64_h16_fp16_c4": (8, 64, 64, 1, 1, 4, 16),
    "fused_v8_pers_r8_b32_m64_h16_fp16_c4": (8, 32, 64, 1, 1, 4, 16),
    "fused_v8_pers_r4_b32_m32_h16_fp16_c6": (4, 32, 32, 1, 1, 6, 16),
    # Track 1: 4R+4D FP32 higher CTA/SM exploration (full ChunkRows = TileRows weight reuse)
    "fused_v8_pers_r4_b32_m32_fp32_c6": (4, 32, 32, 0, 1, 6),
    "fused_v8_static_r4_b32_m32_fp32_c6": (4, 32, 32, 0, 0, 6),
    "fused_v8_pers_r4_b32_m64_fp32_c4": (4, 32, 64, 0, 1, 4),
    "fused_v8_pers_r4_b32_m64_fp32_c5": (4, 32, 64, 0, 1, 5),
    "fused_v8_pers_r4_b32_m64_fp32_c6": (4, 32, 64, 0, 1, 6),
    "fused_v8_static_r4_b32_m64_fp32_c5": (4, 32, 64, 0, 0, 5),
    # Track 2: cooperative 8D (256 Deform threads sharing 1 DeformScratch, bar=3)
    # Spec tuple: (raster_warps, batch_size, tile_rows, prec_code, sched_mode, min_blocks,
    #              chunk_rows, deform_warps, deform_coop_mode: 0=row-split, 1=col-split)
    "fused_v8_pers_r8_d8_b64_m64_fp32_c3": (8, 64, 64, 0, 1, 3, 64, 8, 0),
    "fused_v8_pers_r8_d8_b32_m64_fp32_c3": (8, 32, 64, 0, 1, 3, 64, 8, 0),
    "fused_v8_pers_r8_d8_b64_m64_fp32_c2": (8, 64, 64, 0, 1, 2, 64, 8, 0),
    "fused_v8_pers_r8_d8_b64_m32_fp32_c3": (8, 64, 32, 0, 1, 3, 32, 8, 0),
    "fused_v8_pers_r4_d8_b32_m64_fp32_c4": (4, 32, 64, 0, 1, 4, 64, 8, 0),
    "fused_v8_pers_r4_d8_b32_m64_fp32_c3": (4, 32, 64, 0, 1, 3, 64, 8, 0),
    "fused_v8_pers_r4_d8_b32_m32_fp32_c4": (4, 32, 32, 0, 1, 4, 32, 8, 0),
    # Track 2 A/B: col-split (N=128 split across 8 warps, strict 4x register weight reuse)
    "fused_v8_pers_r8_d8c_b64_m64_fp32_c3": (8, 64, 64, 0, 1, 3, 64, 8, 1),
    "fused_v8_pers_r8_d8c_b32_m64_fp32_c3": (8, 32, 64, 0, 1, 3, 64, 8, 1),
    "fused_v8_pers_r8_d8c_b64_m64_fp32_c2": (8, 64, 64, 0, 1, 2, 64, 8, 1),
    "fused_v8_pers_r4_d8c_b32_m64_fp32_c4": (4, 32, 64, 0, 1, 4, 64, 8, 1),
    "fused_v8_pers_r4_d8c_b32_m64_fp32_c3": (4, 32, 64, 0, 1, 3, 64, 8, 1),
    # Track 2 optional FP16 controls on 8R+8D M=64 c3
    "fused_v8_pers_r8_d8_b64_m64_fp16_c3": (8, 64, 64, 1, 1, 3, 64, 8, 0),
    "fused_v8_pers_r8_d8c_b64_m64_fp16_c3": (8, 64, 64, 1, 1, 3, 64, 8, 1),
}

VARIANTS = (
    DEFAULT_VARIANT,
    *WIDE_WARP_SPLITS,
    *DEFORM_V8_VARIANTS,
    *RASTER_V8_VARIANTS,
    *FUSED_V8_VARIANTS,
)

_CACHE = {}


def load_extension(variant: str = DEFAULT_VARIANT, verbose: bool = False):
    """Compile (on first use) and return the PyBind11 module for a kernel variant."""
    # Fig. 3 geometry-only specializations have a distinct input/output ABI.
    base = variant.removeprefix("dnerf_")
    if variant != base and base not in ("deform_v8_m64_fp32", "fused_v8_pers_r8_b32_m64_fp32_c4"):
        raise ValueError("Unsupported D-NeRF 4DGS kernel")
    flags = ["-DGSPLAT_DNERF_4D", "-DGSPLAT_DNERF_GEOMETRY"] if variant != base else []
    if base not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of: {VARIANTS}")
    if variant in _CACHE:
        return _CACHE[variant]

    from torch.utils.cpp_extension import load as jit_load

    root = Path(__file__).resolve().parent
    csrc = root / "csrc"

    if base in DEFORM_V8_VARIANTS:
        tile_rows, prec_code, reuse_weights = DEFORM_V8_VARIANTS[base]
        sources = [
            str(csrc / "bindings_v8.cpp"),
            str(csrc / "fused_v8_kernels.cu"),
        ]
        cuda_flags = [
            "-O3",
            "--use_fast_math",
            "-lineinfo",
            f"-DGSPLAT_V8_DEFORM_TILE_ROWS={tile_rows}",
            f"-DGSPLAT_V8_BACKBONE_PREC={prec_code}",
            f"-DGSPLAT_V8_REUSE_WEIGHTS={reuse_weights}",
            "--ptxas-options=-v",
        ]
        _CACHE[variant] = jit_load(
            name=f"gsplat_ca_bench_{variant}",
            sources=sources,
            extra_include_paths=[str(csrc / "include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_flags + flags,
            verbose=verbose,
        )
        return _CACHE[variant]

    if variant in RASTER_V8_VARIANTS:
        raster_warps, batch_size, min_blocks = RASTER_V8_VARIANTS[variant]
        sources = [
            str(csrc / "bindings_v8.cpp"),
            str(csrc / "fused_v8_kernels.cu"),
        ]
        cuda_flags = [
            "-O3",
            "--use_fast_math",
            "-lineinfo",
            f"-DGSPLAT_V8_RASTER_WARPS={raster_warps}",
            f"-DGSPLAT_V8_RASTER_BATCH_SIZE={batch_size}",
            f"-DGSPLAT_V8_MIN_BLOCKS={min_blocks}",
            "-DGSPLAT_V8_MODE_RASTER_SOLO=1",
            "--ptxas-options=-v",
        ]
        _CACHE[variant] = jit_load(
            name=f"gsplat_ca_bench_{variant}",
            sources=sources,
            extra_include_paths=[str(csrc / "include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_flags + flags,
            verbose=verbose,
        )
        return _CACHE[variant]

    if base in FUSED_V8_VARIANTS:
        spec = FUSED_V8_VARIANTS[base]
        raster_warps, batch_size, tile_rows, prec_code, sched_mode, min_blocks = spec[:6]
        chunk_rows = spec[6] if len(spec) > 6 else tile_rows
        deform_warps = spec[7] if len(spec) > 7 else 4
        deform_coop_mode = spec[8] if len(spec) > 8 else 0
        sources = [
            str(csrc / "bindings_v8.cpp"),
            str(csrc / "fused_v8_kernels.cu"),
        ]
        cuda_flags = [
            "-O3",
            "--use_fast_math",
            "-lineinfo",
            f"-DGSPLAT_V8_RASTER_WARPS={raster_warps}",
            f"-DGSPLAT_V8_RASTER_BATCH_SIZE={batch_size}",
            f"-DGSPLAT_V8_DEFORM_TILE_ROWS={tile_rows}",
            f"-DGSPLAT_V8_DEFORM_CHUNK_ROWS={chunk_rows}",
            f"-DGSPLAT_V8_BACKBONE_PREC={prec_code}",
            "-DGSPLAT_V8_REUSE_WEIGHTS=1",
            f"-DGSPLAT_V8_FUSED_SCHED_MODE={sched_mode}",
            f"-DGSPLAT_V8_MIN_BLOCKS={min_blocks}",
            "-DGSPLAT_V8_MODE_FUSED=1",
            "--ptxas-options=-v",
        ]
        if deform_warps != 4:
            cuda_flags.append(f"-DGSPLAT_V8_DEFORM_WARPS={deform_warps}")
        if deform_coop_mode != 0:
            cuda_flags.append(f"-DGSPLAT_V8_DEFORM_COOP_MODE={deform_coop_mode}")
        _CACHE[variant] = jit_load(
            name=f"gsplat_ca_bench_{variant}",
            sources=sources,
            extra_include_paths=[str(csrc / "include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_flags + flags,
            verbose=verbose,
        )
        return _CACHE[variant]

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
# ---------------------------------------------------------------------------
# Multi-model Deform evaluation variants (E-D3DGS & Deformable-3D-Gaussians)
# ---------------------------------------------------------------------------

# Mapping: variant -> dict of compile-time macros & flags for deform_models_kernels.cu
ED3DGS_VARIANTS = {
    # Upstream single-kernel dual-branch with PTX cp.async double-buffering (M sweep)
    "ed3dgs_fused_v2_m16": {"kind": 1, "tile_rows": 16, "fast_math": False},
    "ed3dgs_fused_v2_m32": {"kind": 1, "tile_rows": 32, "fast_math": False},
    "ed3dgs_fused_v2_m64": {"kind": 1, "tile_rows": 64, "fast_math": False},
    # Split single-branch reusing deform_mlp_v8_device.cuh + coalesced residual/activate merge
    "ed3dgs_fused_v8_split_m32_fp16_d4": {
        "kind": 2, "tile_rows": 32, "prec": 1, "warps": 4, "coop": 0, "fast_math": True,
    },
    "ed3dgs_fused_v8_split_m64_fp16_d4": {
        "kind": 2, "tile_rows": 64, "prec": 1, "warps": 4, "coop": 0, "fast_math": True,
    },
    "ed3dgs_fused_v8_split_m64_fp16_d8c": {
        "kind": 2, "tile_rows": 64, "prec": 1, "warps": 8, "coop": 1, "fast_math": True,
    },
    "ed3dgs_fused_v8_split_m64_fp32_d8c": {
        "kind": 2, "tile_rows": 64, "prec": 0, "warps": 8, "coop": 1, "fast_math": True,
    },
    # Single-kernel dual-branch reusing DeformScratchV8 + FP32 Per-CTA L2 scratch (Persistent)
    "ed3dgs_fused_v8_dual_m64_fp16_d4": {
        "kind": 6, "tile_rows": 64, "prec": 1, "warps": 4, "coop": 0, "fast_math": True,
    },
    "ed3dgs_fused_v8_dual_m64_fp16_d4_c6": {
        "kind": 6, "tile_rows": 64, "prec": 1, "warps": 4, "coop": 0, "min_blocks": 6, "fast_math": True,
    },
    "ed3dgs_fused_v8_dual_m64_fp16_d8c": {
        "kind": 6, "tile_rows": 64, "prec": 1, "warps": 8, "coop": 1, "fast_math": True,
    },
    "ed3dgs_fused_v8_dual_m64_fp16_d8c_c4": {
        "kind": 6, "tile_rows": 64, "prec": 1, "warps": 8, "coop": 1, "min_blocks": 4, "fast_math": True,
    },
    "ed3dgs_fused_v8_dual_m64_fp16_d8c_c5": {
        "kind": 6, "tile_rows": 64, "prec": 1, "warps": 8, "coop": 1, "min_blocks": 5, "fast_math": True,
    },
}

D3DGS_VARIANTS = {
    # Decoupled FP32 timenet + coalesced 10-freq sincosf PE pack -> [N, 96] FP16
    "d3dgs_prefix_solo": {"kind": 3, "fast_math": False},
    # Upstream MlpScratch + WmmaTrunkThreads + WmmaHeads (M x warps sweep)
    "d3dgs_fused_upstream_m16_d4": {"kind": 4, "tile_rows": 16, "threads": 128, "fast_math": False},
    "d3dgs_fused_upstream_m16_d8": {"kind": 4, "tile_rows": 16, "threads": 256, "fast_math": False},
    "d3dgs_fused_upstream_m32_d4": {"kind": 4, "tile_rows": 32, "threads": 128, "fast_math": False},
    "d3dgs_fused_upstream_m32_d8": {"kind": 4, "tile_rows": 32, "threads": 256, "fast_math": False},
    "d3dgs_fused_upstream_m64_d4": {"kind": 4, "tile_rows": 64, "threads": 128, "fast_math": False},
    "d3dgs_fused_upstream_m64_d8": {"kind": 4, "tile_rows": 64, "threads": 256, "fast_math": False},
    # Compact v8 (ping-pong FP16 SMEM + mma.sync register weight reuse + direct-reg head)
    "d3dgs_fused_v8_m32_d4":  {"kind": 5, "tile_rows": 32, "warps": 4, "split_layer": 0, "fast_math": True},
    "d3dgs_fused_v8_m64_d4":  {"kind": 5, "tile_rows": 64, "warps": 4, "split_layer": 0, "fast_math": True},
    "d3dgs_fused_v8_m32_d8c": {"kind": 5, "tile_rows": 32, "warps": 8, "split_layer": 0, "fast_math": True},
    "d3dgs_fused_v8_m64_d8c": {"kind": 5, "tile_rows": 64, "warps": 8, "split_layer": 0, "fast_math": True},
    # Segmented 2-stage v8 (winning m64_d8c morphology: 4+4 and 2+6 splits)
    "d3dgs_fused_v8_split_4_4": {"kind": 5, "tile_rows": 64, "warps": 8, "split_layer": 4, "fast_math": True},
    "d3dgs_fused_v8_split_2_6": {"kind": 5, "tile_rows": 64, "warps": 8, "split_layer": 2, "fast_math": True},
}

DEFORM_MODEL_VARIANTS = tuple(ED3DGS_VARIANTS.keys()) + tuple(D3DGS_VARIANTS.keys())
_DEFORM_MODEL_CACHE = {}


def load_deform_model_extension(variant: str, verbose: bool = False):
    """Compile (on first use) and return the PyBind11 module for a multi-model Deform variant."""
    all_specs = {**ED3DGS_VARIANTS, **D3DGS_VARIANTS}
    base = variant.removeprefix("dnerf_")
    if base != variant and base not in ("ed3dgs_fused_v8_dual_m64_fp16_d4_c6",
                                        "ed3dgs_coloc_v8_r4_b32_m64_fp16_c5",
                                        "ed3dgs_coloc_v8_r4_b32_m64_fp16_c6"):
        raise ValueError("Unsupported D-NeRF E-D3DGS kernel")
    if base not in all_specs:
        raise ValueError(f"Unknown deform model variant '{variant}'. Expected one of: {list(all_specs.keys())}")
    if variant in _DEFORM_MODEL_CACHE:
        return _DEFORM_MODEL_CACHE[variant]

    from torch.utils.cpp_extension import load as jit_load

    spec = all_specs[base]
    root = Path(__file__).resolve().parent
    csrc = root / "csrc"
    sources = [
        str(csrc / "bindings_deform_models.cpp"),
        str(csrc / "deform_models_kernels.cu"),
    ]
    cuda_flags = [
        "-O3",
        "-lineinfo",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        f"-DGSPLAT_DM_KIND={spec['kind']}",
        "--ptxas-options=-v",
    ]
    if spec.get("fast_math", False):
        cuda_flags.append("--use_fast_math")
    if "tile_rows" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_TILE_ROWS={spec['tile_rows']}")
    if "threads" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_THREADS={spec['threads']}")
    if "prec" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_BACKBONE_PREC={spec['prec']}")
    if "warps" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_DEFORM_WARPS={spec['warps']}")
    if "coop" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_DEFORM_COOP_MODE={spec['coop']}")
    if "split_layer" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_SPLIT_LAYER={spec['split_layer']}")
    if "min_blocks" in spec:
        cuda_flags.append(f"-DGSPLAT_DM_MIN_BLOCKS={spec['min_blocks']}")

    if variant != base:
        cuda_flags.append("-DGSPLAT_DNERF_GEOMETRY")
    _DEFORM_MODEL_CACHE[variant] = jit_load(
        name=f"gsplat_ca_bench_{variant}",
        sources=sources,
        extra_include_paths=[str(csrc / "include")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        verbose=verbose,
    )
    return _DEFORM_MODEL_CACHE[variant]


# ---------------------------------------------------------------------------
# Multi-model Colocation variants (E-D3DGS v8_dual & D3DGS v8 + Raster v8)
# ---------------------------------------------------------------------------

ED3DGS_COLOC_VARIANTS = {
    "ed3dgs_coloc_v8_r8_b64_m64_fp16_c4": {
        "model": "ed3dgs",
        "raster_warps": 8,
        "raster_batch": 64,
        "tile_rows": 64,
        "deform_warps": 4,
        "coop": 0,
        "prec": 1,
        "min_blocks": 4,
    },
    "ed3dgs_coloc_v8_r4_b32_m64_fp16_c4": {
        "model": "ed3dgs",
        "raster_warps": 4,
        "raster_batch": 32,
        "tile_rows": 64,
        "deform_warps": 4,
        "coop": 0,
        "prec": 1,
        "min_blocks": 4,
    },
    "ed3dgs_coloc_v8_r4_b32_m64_fp16_c5": {
        "model": "ed3dgs",
        "raster_warps": 4,
        "raster_batch": 32,
        "tile_rows": 64,
        "deform_warps": 4,
        "coop": 0,
        "prec": 1,
        "min_blocks": 5,
    },
    "ed3dgs_coloc_v8_r4_b32_m64_fp16_c6": {
        "model": "ed3dgs",
        "raster_warps": 4,
        "raster_batch": 32,
        "tile_rows": 64,
        "deform_warps": 4,
        "coop": 0,
        "prec": 1,
        "min_blocks": 6,
    },
}

# These fixed-grid Fig. 3 variants use a per-tile verification vector.
# Keep them out of the persistent-only operator benchmark's mode sweep.
ED3DGS_STATIC_VARIANTS = {
    f"ed3dgs_coloc_v8_static_r4_b32_m64_fp16_c{c}": {
        **ED3DGS_COLOC_VARIANTS[f"ed3dgs_coloc_v8_r4_b32_m64_fp16_c{c}"],
        "static": True,
    } for c in (5, 6)
}

D3DGS_COLOC_VARIANTS = {
    "d3dgs_coloc_v8_r4_b32_m64_d8c_c3": {
        "model": "d3dgs",
        "raster_warps": 4,
        "raster_batch": 32,
        "tile_rows": 64,
        "deform_warps": 8,
        "coop": 1,
        "min_blocks": 3,
    },
    "d3dgs_coloc_v8_r4_b32_m64_d8c_c2": {
        "model": "d3dgs",
        "raster_warps": 4,
        "raster_batch": 32,
        "tile_rows": 64,
        "deform_warps": 8,
        "coop": 1,
        "min_blocks": 2,
    },
}
COLOC_VARIANTS = tuple(ED3DGS_COLOC_VARIANTS.keys()) + tuple(D3DGS_COLOC_VARIANTS.keys())
_COLOC_CACHE = {}


def load_coloc_extension(variant: str, verbose: bool = False):
    """Compile (on first use) and return the PyBind11 module for a multi-model Colocation variant."""
    all_specs = {**ED3DGS_COLOC_VARIANTS, **ED3DGS_STATIC_VARIANTS, **D3DGS_COLOC_VARIANTS}
    base = variant.removeprefix("dnerf_")
    if base != variant and base not in (*ED3DGS_STATIC_VARIANTS,
                                        "ed3dgs_coloc_v8_r4_b32_m64_fp16_c5",
                                        "ed3dgs_coloc_v8_r4_b32_m64_fp16_c6"):
        raise ValueError("Unsupported D-NeRF E-D3DGS kernel")
    if base not in all_specs:
        raise ValueError(
            f"Unknown coloc variant '{variant}'. Expected one of: {list(all_specs.keys())}"
        )
    if variant in _COLOC_CACHE:
        return _COLOC_CACHE[variant]

    from torch.utils.cpp_extension import load as jit_load

    spec = all_specs[base]
    root = Path(__file__).resolve().parent
    csrc = root / "csrc"
    if spec["model"] == "ed3dgs":
        sources = [
            str(csrc / "bindings_ed3dgs_coloc.cpp"),
            str(csrc / "ed3dgs_coloc_v8_kernels.cu"),
        ]
    else:
        sources = [
            str(csrc / "bindings_d3dgs_coloc.cpp"),
            str(csrc / "d3dgs_coloc_v8_kernels.cu"),
        ]

    cuda_flags = [
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        f"-DGSPLAT_COLOC_RASTER_WARPS={spec['raster_warps']}",
        f"-DGSPLAT_COLOC_RASTER_BATCH_SIZE={spec['raster_batch']}",
        f"-DGSPLAT_COLOC_DEFORM_TILE_ROWS={spec['tile_rows']}",
        f"-DGSPLAT_COLOC_DEFORM_WARPS={spec['deform_warps']}",
        f"-DGSPLAT_COLOC_DEFORM_COOP_MODE={spec['coop']}",
        f"-DGSPLAT_COLOC_MIN_BLOCKS={spec['min_blocks']}",
        "--ptxas-options=-v",
    ]
    if "prec" in spec:
        cuda_flags.append(f"-DGSPLAT_COLOC_BACKBONE_PREC={spec['prec']}")
    if spec.get("static"):
        cuda_flags.append("-DGSPLAT_ED3DGS_STATIC")

    if variant != base:
        cuda_flags.append("-DGSPLAT_DNERF_GEOMETRY")
    _COLOC_CACHE[variant] = jit_load(
        name=f"gsplat_ca_bench_{variant}",
        sources=sources,
        extra_include_paths=[str(csrc / "include")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        verbose=verbose,
    )
    return _COLOC_CACHE[variant]
