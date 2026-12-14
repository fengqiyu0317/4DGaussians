"""Deterministic synthetic input/weight generators and FP32 references for multi-model Deform evaluation.

Structure:
- resolve_num_gaussians(): reads N strictly from the real raster snapshot (.pt) unless an
  explicit --num-gaussians override is provided.
- E-D3DGS (DyNeRF flame_steak spec: gaussian_emb=32, temporal_emb=256, W=128, D=1, Coarse+Fine,
  5 two-layer heads with widths [3, 3, 4, 1, 48]):
    * build_ed3dgs_inputs()
    * ed3dgs_reference_fp32()
- Deformable-3D-Gaussians (Blender D8/W256 spec: is_blender=True, is_6dof=False, multires=10,
  t_multires=6, skips=[4], Input=93 padded to 96, Heads=10 [d_xyz:3, d_rot:4, d_scale:3]):
    * build_d3dgs_inputs()
    * d3dgs_prefix_reference_fp32()
    * d3dgs_mlp_reference_fp32()
    * d3dgs_reference_fp32()

Usage (after sourcing env.sh):
  python synthetic_deform_inputs.py --raster-pt inputs/flame_steak_cam00_5f.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ED3DGS_HEAD_NAMES: Tuple[str, ...] = ("pts", "scales", "rotations", "opacity", "sh")
ED3DGS_HEAD_WIDTHS: Tuple[int, ...] = (3, 3, 4, 1, 48)
ED3DGS_GAUSSIAN_DIM = 32
ED3DGS_TEMPORAL_DIM = 256
ED3DGS_WIDTH = 128
ED3DGS_MAX_EMBEDDINGS = 150
ED3DGS_COARSE_EMBEDDINGS = 30

D3DGS_HEAD_NAMES: Tuple[str, ...] = ("d_xyz", "d_rot", "d_scale")
D3DGS_HEAD_WIDTHS: Tuple[int, ...] = (3, 4, 3)
D3DGS_DEPTH = 8
D3DGS_WIDTH = 256
D3DGS_SKIP_LAYER = 4
D3DGS_XYZ_MULTIRES = 10
D3DGS_T_MULTIRES = 6
D3DGS_XYZ_EMB_DIM = 3 * (1 + 2 * D3DGS_XYZ_MULTIRES)  # 63
D3DGS_T_EMB_DIM = 1 * (1 + 2 * D3DGS_T_MULTIRES)      # 13
D3DGS_TIMENET_OUT_DIM = 30
D3DGS_INPUT_DIM = D3DGS_XYZ_EMB_DIM + D3DGS_TIMENET_OUT_DIM  # 93
D3DGS_FEATURE_PAD_DIM = 96


def resolve_num_gaussians(
    raster_pt: Path,
    num_gaussians: Optional[int] = None,
) -> Tuple[int, int, str]:
    """Resolve N from the real snapshot .pt unless explicitly overridden."""
    payload = torch.load(raster_pt, map_location="cpu", weights_only=False)
    pt_n = int(payload["gaussians"])
    if "frames" in payload and len(payload["frames"]) > 0:
        feat_n = int(payload["frames"][0]["deform_features"].shape[0])
        if feat_n != pt_n:
            raise ValueError(
                f"Snapshot {raster_pt} mismatch: gaussians={pt_n} vs deform_features[0]={feat_n}"
            )
    if num_gaussians is None:
        return pt_n, pt_n, "snapshot_pt"
    if num_gaussians <= 0:
        raise ValueError(f"--num-gaussians must be positive, got {num_gaussians}")
    return int(num_gaussians), pt_n, "override"


def _rand_uniform(shape: Tuple[int, ...], bound: float, gen: torch.Generator) -> torch.Tensor:
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound


def _rand_normal(shape: Tuple[int, ...], mean: float, std: float, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32) * std + mean


def _kaiming_relu_normal(out_dim: int, in_dim: int, gen: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    std = scale * math.sqrt(2.0 / float(in_dim))
    return _rand_normal((out_dim, in_dim), 0.0, std, gen)


@dataclass
class ED3DGSInputs:
    num_gaussians: int
    seed: int
    device: torch.device
    # Base Gaussian parameters (unactivated)
    base_pts: torch.Tensor              # [N, 3] FP32
    base_scales: torch.Tensor           # [N, 3] FP32
    base_rotations: torch.Tensor        # [N, 4] FP32
    base_opacity: torch.Tensor          # [N, 1] FP32
    base_sh: torch.Tensor               # [N, 48] FP32
    # Per-Gaussian embedding & temporal table
    gaussian_embeddings: torch.Tensor   # [N, 32] FP32
    gaussian_embeddings_fp16: torch.Tensor  # [N, 32] FP16
    temporal_table: torch.Tensor        # [150, 256] FP32
    temporal_tables_resized: List[torch.Tensor]  # [1, 1, res, 256] FP32 x2
    sampling_grid: torch.Tensor         # [1, 1, 256, 2] FP32
    temporal_vectors: List[torch.Tensor]  # [256] FP32 x2
    timestamp: torch.Tensor             # [] FP32
    cam_offset: torch.Tensor            # [] FP32
    # FP32 network weights (2 branches: 0=coarse, 1=fine)
    backbone_w_full: torch.Tensor       # [2, 128, 288] FP32 ([time:256, gauss:32])
    backbone_w_time: torch.Tensor       # [2, 128, 256] FP32
    backbone_w_gauss: torch.Tensor      # [2, 128, 32] FP32
    backbone_b: torch.Tensor            # [2, 128] FP32
    frame_bias: torch.Tensor            # [2, 128] FP32 (W_time @ temporal + b)
    first_w: torch.Tensor               # [2, 5, 128, 128] FP32
    first_b: torch.Tensor               # [2, 5, 128] FP32
    tail_w: List[List[torch.Tensor]]    # [2][5] of [out_dim, 128] FP32
    tail_b: List[List[torch.Tensor]]    # [2][5] of [out_dim] FP32
    # Merged head1 weights for ed3dgs_serial_merged_h1
    merged_h1_w_fp32: torch.Tensor      # [2, 640, 128] FP32
    merged_h1_b_fp32: torch.Tensor      # [2, 640] FP32
    merged_h1_w_fp16: torch.Tensor      # [2, 640, 128] FP16
    merged_h1_b_fp16: torch.Tensor      # [2, 640] FP16
    # FP16 copies for serial FP16 GEMM paths
    backbone_w_full_fp16: torch.Tensor  # [2, 128, 288] FP16
    backbone_w_gauss_fp16: torch.Tensor # [2, 128, 32] FP16
    backbone_b_fp16: torch.Tensor       # [2, 128] FP16
    frame_bias_fp16: torch.Tensor       # [2, 128] FP16
    first_w_fp16: torch.Tensor          # [2, 5, 128, 128] FP16
    first_b_fp16: torch.Tensor          # [2, 5, 128] FP16
    tail_w_fp16: List[List[torch.Tensor]]  # [2][5] of [out_dim, 128] FP16
    tail_b_fp16: List[List[torch.Tensor]]  # [2][5] of [out_dim] FP16
    # Packed tensors ready for fused CUDA kernels (ed3dgs_fused_v2 & ed3dgs_fused_v8_split)
    backbone_w_gauss_t_fp32: torch.Tensor  # [2, 32, 128] FP32
    packed_tail_w_fp16: torch.Tensor       # [2, 112, 128] FP16
    tail_b_cat_fp32: torch.Tensor          # [2, 59] FP32


def build_ed3dgs_inputs(
    num_gaussians: int,
    seed: int = 42,
    device: str | torch.device = "cuda:0",
) -> ED3DGSInputs:
    """Build deterministic synthetic inputs and weights for E-D3DGS (DyNeRF W=128, D=1)."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    base_pts = _rand_normal((num_gaussians, 3), 0.0, 0.5, gen).to(dev)
    base_scales = _rand_normal((num_gaussians, 3), -3.0, 0.4, gen).to(dev)
    base_rot = _rand_normal((num_gaussians, 4), 0.0, 0.15, gen)
    base_rot[:, 0] += 1.0
    base_rotations = base_rot.to(dev)
    base_opacity = _rand_normal((num_gaussians, 1), 0.0, 1.0, gen).to(dev)
    base_sh = _rand_normal((num_gaussians, 48), 0.0, 0.2, gen).to(dev)

    gaussian_embeddings = _rand_normal((num_gaussians, ED3DGS_GAUSSIAN_DIM), 0.0, 0.5, gen).to(dev)
    temporal_table = _rand_normal(
        (ED3DGS_MAX_EMBEDDINGS, ED3DGS_TEMPORAL_DIM),
        0.0,
        0.01 / math.sqrt(float(ED3DGS_TEMPORAL_DIM)),
        gen,
    ).to(dev)
    timestamp = torch.tensor(0.25, dtype=torch.float32, device=dev)
    cam_offset = torch.tensor(0.0, dtype=torch.float32, device=dev)

    # Exact upstream temporal interpolation & grid_sample semantics
    tables_resized = [
        F.interpolate(
            temporal_table[None, None, ...],
            size=(res, ED3DGS_TEMPORAL_DIM),
            mode="bilinear",
            align_corners=True,
        ).contiguous()
        for res in (ED3DGS_COARSE_EMBEDDINGS, ED3DGS_MAX_EMBEDDINGS)
    ]
    grid = torch.empty((1, 1, ED3DGS_TEMPORAL_DIM, 2), dtype=torch.float32, device=dev)
    grid[0, 0, :, 0] = (torch.arange(ED3DGS_TEMPORAL_DIM, device=dev, dtype=torch.float32) / 255.0 - 0.5) * 2.0
    grid[0, 0, :, 1] = (timestamp + cam_offset - 0.5) * 2.0

    temporal_vectors = [
        F.grid_sample(
            tables_resized[b],
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="reflection",
        ).reshape(ED3DGS_TEMPORAL_DIM).contiguous()
        for b in range(2)
    ]

    backbone_w_full = torch.stack(
        [
            _kaiming_relu_normal(ED3DGS_WIDTH, ED3DGS_TEMPORAL_DIM + ED3DGS_GAUSSIAN_DIM, gen)
            for _ in range(2)
        ],
        dim=0,
    ).contiguous().to(dev)
    backbone_b = _rand_uniform((2, ED3DGS_WIDTH), 0.05, gen).to(dev)
    backbone_w_time = backbone_w_full[:, :, :ED3DGS_TEMPORAL_DIM].contiguous()
    backbone_w_gauss = backbone_w_full[:, :, ED3DGS_TEMPORAL_DIM:].contiguous()

    frame_bias = torch.stack(
        [F.linear(temporal_vectors[b], backbone_w_time[b], backbone_b[b]) for b in range(2)],
        dim=0,
    ).contiguous()

    first_w = torch.stack(
        [
            torch.stack(
                [_kaiming_relu_normal(ED3DGS_WIDTH, ED3DGS_WIDTH, gen) for _ in range(5)],
                dim=0,
            )
            for _ in range(2)
        ],
        dim=0,
    ).contiguous().to(dev)
    first_b = _rand_uniform((2, 5, ED3DGS_WIDTH), 0.05, gen).to(dev)

    tail_w: List[List[torch.Tensor]] = []
    tail_b: List[List[torch.Tensor]] = []
    tail_w_fp16: List[List[torch.Tensor]] = []
    tail_b_fp16: List[List[torch.Tensor]] = []
    packed_tail_branches = []
    tail_b_cat_branches = []

    for _b in range(2):
        bw_list, bb_list = [], []
        bw_h_list, bb_h_list = [], []
        packed = torch.zeros((112, ED3DGS_WIDTH), dtype=torch.float16, device=dev)
        for h_idx, width in enumerate(ED3DGS_HEAD_WIDTHS):
            # Gentle tail scale keeps residuals O(0.1) so exp(scales) and normalize stay well-conditioned.
            w = _kaiming_relu_normal(width, ED3DGS_WIDTH, gen, scale=0.15).to(dev)
            bias = _rand_uniform((width,), 0.02, gen).to(dev)
            bw_list.append(w)
            bb_list.append(bias)
            bw_h_list.append(w.half().contiguous())
            bb_h_list.append(bias.half().contiguous())
            packed[h_idx * 16 : h_idx * 16 + width].copy_(w.half())
        tail_w.append(bw_list)
        tail_b.append(bb_list)
        tail_w_fp16.append(bw_h_list)
        tail_b_fp16.append(bb_h_list)
        packed_tail_branches.append(packed)
        tail_b_cat_branches.append(torch.cat(bb_list, dim=0))

    merged_h1_w_fp32 = first_w.reshape(2, 5 * ED3DGS_WIDTH, ED3DGS_WIDTH).contiguous()
    merged_h1_b_fp32 = first_b.reshape(2, 5 * ED3DGS_WIDTH).contiguous()

    return ED3DGSInputs(
        num_gaussians=num_gaussians,
        seed=seed,
        device=dev,
        base_pts=base_pts,
        base_scales=base_scales,
        base_rotations=base_rotations,
        base_opacity=base_opacity,
        base_sh=base_sh,
        gaussian_embeddings=gaussian_embeddings,
        gaussian_embeddings_fp16=gaussian_embeddings.half().contiguous(),
        temporal_table=temporal_table,
        temporal_tables_resized=tables_resized,
        sampling_grid=grid,
        temporal_vectors=temporal_vectors,
        timestamp=timestamp,
        cam_offset=cam_offset,
        backbone_w_full=backbone_w_full,
        backbone_w_time=backbone_w_time,
        backbone_w_gauss=backbone_w_gauss,
        backbone_b=backbone_b,
        frame_bias=frame_bias,
        first_w=first_w,
        first_b=first_b,
        tail_w=tail_w,
        tail_b=tail_b,
        merged_h1_w_fp32=merged_h1_w_fp32,
        merged_h1_b_fp32=merged_h1_b_fp32,
        merged_h1_w_fp16=merged_h1_w_fp32.half().contiguous(),
        merged_h1_b_fp16=merged_h1_b_fp32.half().contiguous(),
        backbone_w_full_fp16=backbone_w_full.half().contiguous(),
        backbone_w_gauss_fp16=backbone_w_gauss.half().contiguous(),
        backbone_b_fp16=backbone_b.half().contiguous(),
        frame_bias_fp16=frame_bias.half().contiguous(),
        first_w_fp16=first_w.half().contiguous(),
        first_b_fp16=first_b.half().contiguous(),
        tail_w_fp16=tail_w_fp16,
        tail_b_fp16=tail_b_fp16,
        backbone_w_gauss_t_fp32=backbone_w_gauss.transpose(1, 2).contiguous(),
        packed_tail_w_fp16=torch.stack(packed_tail_branches, dim=0).contiguous(),
        tail_b_cat_fp32=torch.stack(tail_b_cat_branches, dim=0).contiguous(),
    )


@torch.no_grad()
def ed3dgs_reference_fp32(inp: ED3DGSInputs) -> Dict[str, torch.Tensor]:
    """Pure PyTorch FP32 reference forward for E-D3DGS (coarse + fine + activations)."""
    pts = inp.base_pts
    scales = inp.base_scales
    rotations = inp.base_rotations
    opacity = inp.base_opacity
    sh = inp.base_sh

    for b in range(2):
        t_rep = inp.temporal_vectors[b].unsqueeze(0).expand(inp.num_gaussians, -1)
        x = torch.cat([t_rep, inp.gaussian_embeddings], dim=-1)
        hidden = F.relu(F.linear(x, inp.backbone_w_full[b], inp.backbone_b[b]))

        deltas = []
        for h_idx in range(5):
            h1 = F.relu(F.linear(hidden, inp.first_w[b, h_idx], inp.first_b[b, h_idx]))
            deltas.append(F.linear(h1, inp.tail_w[b][h_idx], inp.tail_b[b][h_idx]))
        pts = pts + deltas[0]
        scales = scales + deltas[1]
        rotations = rotations + deltas[2]
        opacity = opacity + deltas[3]
        sh = sh + deltas[4]

    return {
        "pts": pts,
        "scales": torch.exp(scales),
        "rotations": F.normalize(rotations, dim=-1),
        "opacity": torch.sigmoid(opacity),
        "sh": sh,
    }


@dataclass
class D3DGSInputs:
    num_gaussians: int
    seed: int
    device: torch.device
    # Raw inputs for prefix
    xyz: torch.Tensor                     # [N, 3] FP32
    timestamp: torch.Tensor               # [] FP32
    freq_bands_xyz: Tuple[float, ...]     # 10 log-spaced powers of 2
    freq_bands_t: Tuple[float, ...]       # 6 log-spaced powers of 2
    # Timenet weights (Blender: 13 -> 256 -> 30)
    timenet_w0: torch.Tensor              # [256, 13] FP32
    timenet_b0: torch.Tensor              # [256] FP32
    timenet_w1: torch.Tensor              # [30, 256] FP32
    timenet_b1: torch.Tensor              # [30] FP32
    # Precomputed prefix outputs
    features_fp32: torch.Tensor           # [N, 93] FP32
    features_fp32_pad96: torch.Tensor     # [N, 96] FP32
    features_fp16: torch.Tensor           # [N, 93] FP16
    features_fp16_pad96: torch.Tensor     # [N, 96] FP16
    # 8-layer trunk weights & biases (skips=[4] -> L5 takes cat([features(93), h4(256)]))
    trunk_w_fp32: List[torch.Tensor]      # 8 tensors: [256, 93/256/349] FP32
    trunk_b_fp32: List[torch.Tensor]      # 8 tensors: [256] FP32
    trunk_w_fp16: List[torch.Tensor]      # 8 tensors: [256, 93/256/349] FP16
    trunk_b_fp16: List[torch.Tensor]      # 8 tensors: [256] FP16
    # Split L5 weights for nocat path: W5 = [W5_x(93), W5_h(256)]
    l5_wx_fp32: torch.Tensor              # [256, 93] FP32
    l5_wh_fp32: torch.Tensor              # [256, 256] FP32
    l5_wx_fp16: torch.Tensor              # [256, 93] FP16
    l5_wh_fp16: torch.Tensor              # [256, 256] FP16
    # Padded FP16 weights ready for WMMA fused kernels (pad 93->96, 349->352)
    trunk_w_fp16_pad: List[torch.Tensor]
    # Head weights (merged 10 = [d_xyz:3, d_rot:4, d_scale:3])
    head_merged_w_fp32: torch.Tensor      # [10, 256] FP32
    head_merged_b_fp32: torch.Tensor      # [10] FP32
    head_merged_w_fp16: torch.Tensor      # [10, 256] FP16
    head_merged_b_fp16: torch.Tensor      # [10] FP16
    head_merged_w_fp16_pad16: torch.Tensor  # [16, 256] FP16
    # Flat packed buffers for fused CUDA kernels (512000 halves, 2058 floats)
    packed_half_weights: torch.Tensor       # [512000] FP16
    packed_biases: torch.Tensor             # [2058] FP32
    timestamp_1d: torch.Tensor              # [1] FP32


def _positional_encode(x: torch.Tensor, freq_bands: Tuple[float, ...] | torch.Tensor) -> torch.Tensor:
    parts = [x]
    bands = freq_bands.tolist() if isinstance(freq_bands, torch.Tensor) else freq_bands
    for freq in bands:
        scaled = x * freq
        parts.append(torch.sin(scaled))
        parts.append(torch.cos(scaled))
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def d3dgs_prefix_reference_fp32(
    xyz: torch.Tensor,
    timestamp: torch.Tensor,
    freq_bands_xyz: torch.Tensor,
    freq_bands_t: torch.Tensor,
    timenet_w0: torch.Tensor,
    timenet_b0: torch.Tensor,
    timenet_w1: torch.Tensor,
    timenet_b1: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Blender PE + timenet in FP32 and return ([N, 93] FP32, [N, 96] FP16 padded)."""
    t_in = timestamp.reshape(1, 1)
    t_pe = _positional_encode(t_in, freq_bands_t)  # [1, 13]
    t_h = F.relu(F.linear(t_pe, timenet_w0, timenet_b0))
    t_emb = F.linear(t_h, timenet_w1, timenet_b1)  # [1, 30]

    x_emb = _positional_encode(xyz, freq_bands_xyz)  # [N, 63]
    t_rep = t_emb.expand(xyz.shape[0], -1)
    feat93 = torch.cat([x_emb, t_rep], dim=-1).contiguous()

    feat96_fp16 = torch.zeros((xyz.shape[0], D3DGS_FEATURE_PAD_DIM), dtype=torch.float16, device=xyz.device)
    feat96_fp16[:, :D3DGS_INPUT_DIM].copy_(feat93.half())
    return feat93, feat96_fp16


def build_d3dgs_inputs(
    num_gaussians: int,
    seed: int = 42,
    device: str | torch.device = "cuda:0",
) -> D3DGSInputs:
    """Build deterministic synthetic inputs and weights for Deformable-3D-Gaussians (Blender D8/W256)."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    xyz = _rand_normal((num_gaussians, 3), 0.0, 0.5, gen).to(dev)
    timestamp = torch.tensor(0.25, dtype=torch.float32, device=dev)
    freq_bands_xyz = tuple(float(2.0 ** i) for i in range(D3DGS_XYZ_MULTIRES))
    freq_bands_t = tuple(float(2.0 ** i) for i in range(D3DGS_T_MULTIRES))

    timenet_w0 = _kaiming_relu_normal(D3DGS_WIDTH, D3DGS_T_EMB_DIM, gen).to(dev)
    timenet_b0 = _rand_uniform((D3DGS_WIDTH,), 0.02, gen).to(dev)
    timenet_w1 = _kaiming_relu_normal(D3DGS_TIMENET_OUT_DIM, D3DGS_WIDTH, gen, scale=0.5).to(dev)
    timenet_b1 = _rand_uniform((D3DGS_TIMENET_OUT_DIM,), 0.02, gen).to(dev)

    features_fp32, features_fp16_pad96 = d3dgs_prefix_reference_fp32(
        xyz, timestamp, freq_bands_xyz, freq_bands_t, timenet_w0, timenet_b0, timenet_w1, timenet_b1
    )
    features_fp32_pad96 = torch.zeros((num_gaussians, D3DGS_FEATURE_PAD_DIM), dtype=torch.float32, device=dev)
    features_fp32_pad96[:, :D3DGS_INPUT_DIM].copy_(features_fp32)
    features_fp16 = features_fp16_pad96[:, :D3DGS_INPUT_DIM].contiguous()

    layer_in_dims = [
        D3DGS_INPUT_DIM,                       # L0: 93 -> 256
        D3DGS_WIDTH,                           # L1
        D3DGS_WIDTH,                           # L2
        D3DGS_WIDTH,                           # L3
        D3DGS_WIDTH,                           # L4 (skip@4 happens after L4)
        D3DGS_INPUT_DIM + D3DGS_WIDTH,         # L5: 349 -> 256
        D3DGS_WIDTH,                           # L6
        D3DGS_WIDTH,                           # L7
    ]

    trunk_w_fp32: List[torch.Tensor] = []
    trunk_b_fp32: List[torch.Tensor] = []
    trunk_w_fp16: List[torch.Tensor] = []
    trunk_b_fp16: List[torch.Tensor] = []
    trunk_w_fp16_pad: List[torch.Tensor] = []

    for in_dim in layer_in_dims:
        w = _kaiming_relu_normal(D3DGS_WIDTH, in_dim, gen).to(dev)
        b = _rand_uniform((D3DGS_WIDTH,), 0.02, gen).to(dev)
        trunk_w_fp32.append(w)
        trunk_b_fp32.append(b)
        w_h = w.half().contiguous()
        trunk_w_fp16.append(w_h)
        trunk_b_fp16.append(b.half().contiguous())

        pad_in = ((in_dim + 15) // 16) * 16
        if pad_in == in_dim:
            trunk_w_fp16_pad.append(w_h)
        else:
            wp = torch.zeros((D3DGS_WIDTH, pad_in), dtype=torch.float16, device=dev)
            if in_dim == D3DGS_INPUT_DIM + D3DGS_WIDTH:
                # Place [feat(93), pad(3), h4(256)] -> 352 so WMMA reads contiguous 96 + 256
                wp[:, :D3DGS_INPUT_DIM].copy_(w_h[:, :D3DGS_INPUT_DIM])
                wp[:, D3DGS_FEATURE_PAD_DIM : D3DGS_FEATURE_PAD_DIM + D3DGS_WIDTH].copy_(
                    w_h[:, D3DGS_INPUT_DIM:]
                )
            else:
                wp[:, :in_dim].copy_(w_h)
            trunk_w_fp16_pad.append(wp.contiguous())

    l5_wx_fp32 = trunk_w_fp32[5][:, :D3DGS_INPUT_DIM].contiguous()
    l5_wh_fp32 = trunk_w_fp32[5][:, D3DGS_INPUT_DIM:].contiguous()
    l5_wx_fp16 = trunk_w_fp16[5][:, :D3DGS_INPUT_DIM].contiguous()
    l5_wh_fp16 = trunk_w_fp16[5][:, D3DGS_INPUT_DIM:].contiguous()

    head_merged_w_fp32 = _kaiming_relu_normal(sum(D3DGS_HEAD_WIDTHS), D3DGS_WIDTH, gen, scale=0.25).to(dev)
    head_merged_b_fp32 = _rand_uniform((sum(D3DGS_HEAD_WIDTHS),), 0.02, gen).to(dev)
    head_merged_w_fp16 = head_merged_w_fp32.half().contiguous()
    head_merged_b_fp16 = head_merged_b_fp32.half().contiguous()
    head_merged_w_fp16_pad16 = torch.zeros((16, D3DGS_WIDTH), dtype=torch.float16, device=dev)
    head_merged_w_fp16_pad16[:10].copy_(head_merged_w_fp16)

    return D3DGSInputs(
        num_gaussians=num_gaussians,
        seed=seed,
        device=dev,
        xyz=xyz,
        timestamp=timestamp,
        freq_bands_xyz=freq_bands_xyz,
        freq_bands_t=freq_bands_t,
        timenet_w0=timenet_w0,
        timenet_b0=timenet_b0,
        timenet_w1=timenet_w1,
        timenet_b1=timenet_b1,
        features_fp32=features_fp32,
        features_fp32_pad96=features_fp32_pad96,
        features_fp16=features_fp16,
        features_fp16_pad96=features_fp16_pad96,
        trunk_w_fp32=trunk_w_fp32,
        trunk_b_fp32=trunk_b_fp32,
        trunk_w_fp16=trunk_w_fp16,
        trunk_b_fp16=trunk_b_fp16,
        l5_wx_fp32=l5_wx_fp32,
        l5_wh_fp32=l5_wh_fp32,
        l5_wx_fp16=l5_wx_fp16,
        l5_wh_fp16=l5_wh_fp16,
        trunk_w_fp16_pad=trunk_w_fp16_pad,
        head_merged_w_fp32=head_merged_w_fp32,
        head_merged_b_fp32=head_merged_b_fp32,
        head_merged_w_fp16=head_merged_w_fp16,
        head_merged_b_fp16=head_merged_b_fp16,
        head_merged_w_fp16_pad16=head_merged_w_fp16_pad16,
        packed_half_weights=torch.cat(
            [w.reshape(-1) for w in trunk_w_fp16_pad] + [head_merged_w_fp16_pad16.reshape(-1)],
            dim=0,
        ).contiguous(),
        packed_biases=torch.cat(trunk_b_fp32 + [head_merged_b_fp32], dim=0).contiguous(),
        timestamp_1d=timestamp.reshape(1).contiguous(),
    )


@torch.no_grad()
def d3dgs_mlp_reference_fp32(
    inp: D3DGSInputs,
    features_93: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Pure PyTorch FP32 reference forward for Deformable-3D-Gaussians D8/W256 MLP."""
    feat = inp.features_fp32 if features_93 is None else features_93.float()
    h = feat
    for i in range(D3DGS_DEPTH):
        h = F.relu(F.linear(h, inp.trunk_w_fp32[i], inp.trunk_b_fp32[i]))
        if i == D3DGS_SKIP_LAYER:
            h = torch.cat([feat, h], dim=-1)
    out10 = F.linear(h, inp.head_merged_w_fp32, inp.head_merged_b_fp32)
    return {
        "d_xyz": out10[:, 0:3].contiguous(),
        "d_rot": out10[:, 3:7].contiguous(),
        "d_scale": out10[:, 7:10].contiguous(),
    }


@torch.no_grad()
def d3dgs_reference_fp32(inp: D3DGSInputs) -> Dict[str, torch.Tensor]:
    """End-to-end FP32 reference forward (prefix + D8/W256 MLP + 10-dim head)."""
    feat93, _ = d3dgs_prefix_reference_fp32(
        inp.xyz,
        inp.timestamp,
        inp.freq_bands_xyz,
        inp.freq_bands_t,
        inp.timenet_w0,
        inp.timenet_b0,
        inp.timenet_w1,
        inp.timenet_b1,
    )
    return d3dgs_mlp_reference_fp32(inp, feat93)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raster-pt", type=Path, default=Path("inputs/flame_steak_cam00_5f.pt"))
    cli.add_argument("--num-gaussians", type=int, default=None)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()

    n, pt_n, src = resolve_num_gaussians(args.raster_pt, args.num_gaussians)
    print(f"Resolved N={n} (snapshot_pt={pt_n}, source={src})")
    ed = build_ed3dgs_inputs(n, seed=args.seed)
    ed_ref = ed3dgs_reference_fp32(ed)
    print("E-D3DGS FP32 ref:", {k: (tuple(v.shape), round(float(v.std()), 4), bool(torch.isfinite(v).all())) for k, v in ed_ref.items()})
    d3 = build_d3dgs_inputs(n, seed=args.seed)
    d3_ref = d3dgs_reference_fp32(d3)
    print("D3DGS   FP32 ref:", {k: (tuple(v.shape), round(float(v.std()), 4), bool(torch.isfinite(v).all())) for k, v in d3_ref.items()})


if __name__ == "__main__":
    main()
