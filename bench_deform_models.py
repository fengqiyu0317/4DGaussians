"""Benchmark harness for multi-model Deform evaluation (E-D3DGS & Deformable-3D-Gaussians).

Structure:
- Loads N strictly from --raster-pt (default: inputs/flame_steak_cam00_5f.pt) unless
  --num-gaussians is explicitly provided.
- Builds deterministic synthetic inputs/weights and pure PyTorch FP32 reference outputs via
  synthetic_deform_inputs.py.
- Benchmarks Serial (Eager + CUDA Graph) and Fused (JIT-compiled via loader.py) paths with:
    * per-head and overall max_abs_diff / mean_abs_diff / rmse against FP32 reference,
    * static CUDA kernel resource envelopes (regs, SMEM, local spill, active CTAs/SM),
    * CUDA-event latency statistics (median/mean/min/max over --iters after --warmup),
    * single-launch NVTX-annotated mode (--ncu-single-launch) for clean ncu profiling.

Usage (after sourcing env.sh):
  CUDA_VISIBLE_DEVICES=0 python bench_deform_models.py --model all --mode serial --json-out .cache/multi_model_eval/step1_serial.json
  CUDA_VISIBLE_DEVICES=0 python bench_deform_models.py --model all --mode fused --json-out .cache/multi_model_eval/step2_3_fused.json
  CUDA_VISIBLE_DEVICES=0 python bench_deform_models.py --model ed3dgs --mode fused --variants ed3dgs_fused_v2_m16 --ncu-single-launch
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from loader import D3DGS_VARIANTS, ED3DGS_VARIANTS, load_deform_model_extension
from synthetic_deform_inputs import (
    D3DGS_DEPTH,
    D3DGS_HEAD_NAMES,
    D3DGS_INPUT_DIM,
    D3DGS_SKIP_LAYER,
    D3DGSInputs,
    ED3DGS_HEAD_NAMES,
    ED3DGSInputs,
    build_d3dgs_inputs,
    build_ed3dgs_inputs,
    d3dgs_mlp_reference_fp32,
    d3dgs_prefix_reference_fp32,
    d3dgs_reference_fp32,
    ed3dgs_reference_fp32,
    resolve_num_gaussians,
)


@contextmanager
def _nvtx_range(name: str, enabled: bool):
    if enabled:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch.cuda.nvtx.range_pop()


def _error_metrics(
    actual: Dict[str, torch.Tensor],
    ref: Dict[str, torch.Tensor],
    head_order: Iterable[str],
) -> Dict[str, object]:
    head_metrics: Dict[str, Dict[str, object]] = {}
    total_abs_sum = 0.0
    total_sq_sum = 0.0
    total_numel = 0
    overall_max = 0.0
    all_finite = True

    for name in head_order:
        a = actual[name].float()
        r = ref[name].float()
        finite = bool(torch.isfinite(a).all().item())
        all_finite = all_finite and finite
        diff = (a - r).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
        sq_sum = float((diff * diff).sum().item())
        numel = int(diff.numel())
        rmse = math.sqrt(sq_sum / numel) if numel > 0 else 0.0
        head_metrics[name] = {
            "finite": finite,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "rmse": rmse,
        }
        overall_max = max(overall_max, max_abs)
        total_abs_sum += float(diff.sum().item())
        total_sq_sum += sq_sum
        total_numel += numel

    return {
        "all_finite": all_finite,
        "max_abs_diff": overall_max,
        "mean_abs_diff": (total_abs_sum / total_numel) if total_numel > 0 else 0.0,
        "rmse": math.sqrt(total_sq_sum / total_numel) if total_numel > 0 else 0.0,
        "heads": head_metrics,
    }


def _time_cuda(fn: Callable[[], object], warmup: int, iters: int) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        times_ms.append(float(t0.elapsed_time(t1)))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "mean_ms": round(statistics.mean(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
    }


def _capture_and_time_cuda_graph(
    fn: Callable[[], Dict[str, torch.Tensor]],
    warmup: int,
    iters: int,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side_stream):
        static_out = fn()
    torch.cuda.synchronize()

    for t in static_out.values():
        t.zero_()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    verified_out = {k: v.clone() for k, v in static_out.items()}

    timing = _time_cuda(graph.replay, warmup=warmup, iters=iters)
    return timing, verified_out


def _parse_resources(raw: List[int]) -> Dict[str, int]:
    return {
        "threads": int(raw[0]),
        "tile_rows": int(raw[1]),
        "num_regs": int(raw[2]),
        "static_smem_bytes": int(raw[3]),
        "dynamic_smem_bytes": int(raw[4]),
        "total_smem_bytes": int(raw[5]),
        "local_bytes": int(raw[6]),
        "max_threads_per_block": int(raw[7]),
        "active_blocks_per_sm": int(raw[8]),
    }


# ---------------------------------------------------------------------------
# E-D3DGS Serial Implementations
# ---------------------------------------------------------------------------

def _ed3dgs_activate(
    inp: ED3DGSInputs,
    deltas_c: List[torch.Tensor],
    deltas_f: List[torch.Tensor],
    nvtx: bool,
) -> Dict[str, torch.Tensor]:
    with _nvtx_range("residual_and_activate", nvtx):
        pts = inp.base_pts + deltas_c[0].float() + deltas_f[0].float()
        scales = torch.exp(inp.base_scales + deltas_c[1].float() + deltas_f[1].float())
        rotations = F.normalize(inp.base_rotations + deltas_c[2].float() + deltas_f[2].float(), dim=-1)
        opacity = torch.sigmoid(inp.base_opacity + deltas_c[3].float() + deltas_f[3].float())
        sh = inp.base_sh + deltas_c[4].float() + deltas_f[4].float()
    return {
        "pts": pts,
        "scales": scales,
        "rotations": rotations,
        "opacity": opacity,
        "sh": sh,
    }


def _ed3dgs_prepare_frame_bias(inp: ED3DGSInputs, use_fp16: bool, nvtx: bool) -> List[torch.Tensor]:
    biases: List[torch.Tensor] = []
    with _nvtx_range("prepare_time_prefix", nvtx):
        for b in range(2):
            t_vec = F.grid_sample(
                inp.temporal_tables_resized[b],
                inp.sampling_grid,
                mode="bilinear",
                align_corners=True,
                padding_mode="reflection",
            ).reshape(256)
            fb = F.linear(t_vec, inp.backbone_w_time[b], inp.backbone_b[b])
            biases.append(fb.half() if use_fp16 else fb)
    return biases


@torch.no_grad()
def run_ed3dgs_serial_raw(inp: ED3DGSInputs, use_fp16: bool, nvtx: bool = False) -> Dict[str, torch.Tensor]:
    g_emb = inp.gaussian_embeddings_fp16 if use_fp16 else inp.gaussian_embeddings
    w_bb = inp.backbone_w_full_fp16 if use_fp16 else inp.backbone_w_full
    b_bb = inp.backbone_b_fp16 if use_fp16 else inp.backbone_b
    w_h1 = inp.first_w_fp16 if use_fp16 else inp.first_w
    b_h1 = inp.first_b_fp16 if use_fp16 else inp.first_b
    w_tail = inp.tail_w_fp16 if use_fp16 else inp.tail_w
    b_tail = inp.tail_b_fp16 if use_fp16 else inp.tail_b

    branch_deltas: List[List[torch.Tensor]] = []
    for b, bname in enumerate(("coarse", "fine")):
        with _nvtx_range(f"{bname}_temporal_cat", nvtx):
            t_vec = F.grid_sample(
                inp.temporal_tables_resized[b],
                inp.sampling_grid,
                mode="bilinear",
                align_corners=True,
                padding_mode="reflection",
            ).reshape(1, 256)
            if use_fp16:
                t_vec = t_vec.half()
            t_rep = t_vec.expand(inp.num_gaussians, 256)
            x = torch.cat([t_rep, g_emb], dim=-1)
        with _nvtx_range(f"{bname}_backbone_288x128", nvtx):
            hidden = F.relu(F.linear(x, w_bb[b], b_bb[b]))
        deltas: List[torch.Tensor] = []
        for h_idx, hname in enumerate(ED3DGS_HEAD_NAMES):
            with _nvtx_range(f"{bname}_head1_{hname}", nvtx):
                h1 = F.relu(F.linear(hidden, w_h1[b, h_idx], b_h1[b, h_idx]))
            with _nvtx_range(f"{bname}_tail_{hname}", nvtx):
                deltas.append(F.linear(h1, w_tail[b][h_idx], b_tail[b][h_idx]))
        branch_deltas.append(deltas)

    return _ed3dgs_activate(inp, branch_deltas[0], branch_deltas[1], nvtx=nvtx)


@torch.no_grad()
def run_ed3dgs_serial_prefix(inp: ED3DGSInputs, use_fp16: bool, nvtx: bool = False) -> Dict[str, torch.Tensor]:
    frame_biases = _ed3dgs_prepare_frame_bias(inp, use_fp16=use_fp16, nvtx=nvtx)
    g_emb = inp.gaussian_embeddings_fp16 if use_fp16 else inp.gaussian_embeddings
    w_g = inp.backbone_w_gauss_fp16 if use_fp16 else inp.backbone_w_gauss
    w_h1 = inp.first_w_fp16 if use_fp16 else inp.first_w
    b_h1 = inp.first_b_fp16 if use_fp16 else inp.first_b
    w_tail = inp.tail_w_fp16 if use_fp16 else inp.tail_w
    b_tail = inp.tail_b_fp16 if use_fp16 else inp.tail_b

    branch_deltas: List[List[torch.Tensor]] = []
    for b, bname in enumerate(("coarse", "fine")):
        with _nvtx_range(f"{bname}_backbone_32x128", nvtx):
            hidden = F.relu(F.linear(g_emb, w_g[b], frame_biases[b]))
        deltas: List[torch.Tensor] = []
        for h_idx, hname in enumerate(ED3DGS_HEAD_NAMES):
            with _nvtx_range(f"{bname}_head1_{hname}", nvtx):
                h1 = F.relu(F.linear(hidden, w_h1[b, h_idx], b_h1[b, h_idx]))
            with _nvtx_range(f"{bname}_tail_{hname}", nvtx):
                deltas.append(F.linear(h1, w_tail[b][h_idx], b_tail[b][h_idx]))
        branch_deltas.append(deltas)

    return _ed3dgs_activate(inp, branch_deltas[0], branch_deltas[1], nvtx=nvtx)


@torch.no_grad()
def run_ed3dgs_serial_merged_h1_fp16(inp: ED3DGSInputs, nvtx: bool = False) -> Dict[str, torch.Tensor]:
    frame_biases = _ed3dgs_prepare_frame_bias(inp, use_fp16=True, nvtx=nvtx)
    g_emb = inp.gaussian_embeddings_fp16

    branch_deltas: List[List[torch.Tensor]] = []
    for b, bname in enumerate(("coarse", "fine")):
        with _nvtx_range(f"{bname}_backbone_32x128", nvtx):
            hidden = F.relu(F.linear(g_emb, inp.backbone_w_gauss_fp16[b], frame_biases[b]))
        with _nvtx_range(f"{bname}_merged_h1_128x640", nvtx):
            h1_all = F.relu(F.linear(hidden, inp.merged_h1_w_fp16[b], inp.merged_h1_b_fp16[b]))
        h1_slices = h1_all.split(128, dim=-1)
        deltas: List[torch.Tensor] = []
        for h_idx, hname in enumerate(ED3DGS_HEAD_NAMES):
            with _nvtx_range(f"{bname}_tail_{hname}", nvtx):
                deltas.append(F.linear(h1_slices[h_idx], inp.tail_w_fp16[b][h_idx], inp.tail_b_fp16[b][h_idx]))
        branch_deltas.append(deltas)

    return _ed3dgs_activate(inp, branch_deltas[0], branch_deltas[1], nvtx=nvtx)


# ---------------------------------------------------------------------------
# Deformable-3D-Gaussians Serial Implementations (Blender D8/W256)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_d3dgs_serial_prefix(inp: D3DGSInputs, nvtx: bool = False) -> Dict[str, torch.Tensor]:
    with _nvtx_range("prefix_pe_timenet", nvtx):
        _, feat96_fp16 = d3dgs_prefix_reference_fp32(
            inp.xyz,
            inp.timestamp,
            inp.freq_bands_xyz,
            inp.freq_bands_t,
            inp.timenet_w0,
            inp.timenet_b0,
            inp.timenet_w1,
            inp.timenet_b1,
        )
    return {"features_93": feat96_fp16[:, :D3DGS_INPUT_DIM]}


@torch.no_grad()
def run_d3dgs_serial_mlp(inp: D3DGSInputs, use_fp16: bool, nvtx: bool = False) -> Dict[str, torch.Tensor]:
    feat = inp.features_fp16_pad96[:, :D3DGS_INPUT_DIM] if use_fp16 else inp.features_fp32_pad96[:, :D3DGS_INPUT_DIM]
    weights = inp.trunk_w_fp16 if use_fp16 else inp.trunk_w_fp32
    biases = inp.trunk_b_fp16 if use_fp16 else inp.trunk_b_fp32
    head_w = inp.head_merged_w_fp16 if use_fp16 else inp.head_merged_w_fp32
    head_b = inp.head_merged_b_fp16 if use_fp16 else inp.head_merged_b_fp32

    h = feat
    for i in range(D3DGS_DEPTH):
        with _nvtx_range(f"L{i}", nvtx):
            h = F.relu(F.linear(h, weights[i], biases[i]))
        if i == D3DGS_SKIP_LAYER:
            with _nvtx_range("skip4_cat", nvtx):
                h = torch.cat([feat, h], dim=-1)
    with _nvtx_range("head_256x10", nvtx):
        out10 = F.linear(h, head_w, head_b).float()
    return {
        "d_xyz": out10[:, 0:3],
        "d_rot": out10[:, 3:7],
        "d_scale": out10[:, 7:10],
    }


@torch.no_grad()
def run_d3dgs_serial_mlp_nocat_fp16(
    inp: D3DGSInputs,
    l5_wx_pad96_fp16: torch.Tensor,
    l5_wh_t_fp16: torch.Tensor,
    nvtx: bool = False,
) -> Dict[str, torch.Tensor]:
    feat96 = inp.features_fp16_pad96
    weights = inp.trunk_w_fp16
    biases = inp.trunk_b_fp16

    with _nvtx_range("L0_pad96", nvtx):
        h = F.relu(F.linear(feat96, inp.trunk_w_fp16_pad[0], biases[0]))
    for i in range(1, D3DGS_SKIP_LAYER + 1):
        with _nvtx_range(f"L{i}", nvtx):
            h = F.relu(F.linear(h, weights[i], biases[i]))
    with _nvtx_range("L5_nocat_split", nvtx):
        out_x = F.linear(feat96, l5_wx_pad96_fp16, biases[5])
        h = F.relu(torch.addmm(out_x, h, l5_wh_t_fp16))
    for i in range(D3DGS_SKIP_LAYER + 2, D3DGS_DEPTH):
        with _nvtx_range(f"L{i}", nvtx):
            h = F.relu(F.linear(h, weights[i], biases[i]))
    with _nvtx_range("head_256x10", nvtx):
        out10 = F.linear(h, inp.head_merged_w_fp16, inp.head_merged_b_fp16).float()
    return {
        "d_xyz": out10[:, 0:3],
        "d_rot": out10[:, 3:7],
        "d_scale": out10[:, 7:10],
    }


# ---------------------------------------------------------------------------
# Fused Kernel Runners (lazy-loaded per selected variant)
# ---------------------------------------------------------------------------

def _make_ed3dgs_fused_entry(
    vid: str,
    inp: ED3DGSInputs,
    ref: Dict[str, torch.Tensor],
    verbose_build: bool,
) -> Dict[str, object]:
    spec = ED3DGS_VARIANTS[vid]
    kind = spec["kind"]
    prec = "fp16_wmma" if kind == 1 else ("fp32_bb_fp16_h" if spec["prec"] == 0 else "fp16_wmma")

    if kind == 1:
        tensors = [
            inp.base_pts,
            inp.base_scales,
            inp.base_rotations,
            inp.base_opacity,
            inp.base_sh,
            inp.gaussian_embeddings,
            inp.backbone_w_gauss_t_fp32,
            inp.first_w_fp16,
            inp.first_b,
            inp.packed_tail_w_fp16,
            inp.tail_b_cat_fp32,
            inp.frame_bias,
        ]
    else:
        tensors = [
            inp.base_pts,
            inp.base_scales,
            inp.base_rotations,
            inp.base_opacity,
            inp.base_sh,
            inp.gaussian_embeddings,
            inp.backbone_w_gauss_t_fp32,
            inp.backbone_w_gauss_fp16,
            inp.frame_bias,
            inp.first_w_fp16,
            inp.first_b,
            inp.packed_tail_w_fp16,
            inp.tail_b_cat_fp32,
        ]

    ext_box: List[object] = []

    def _get_ext():
        if not ext_box:
            ext_box.append(load_deform_model_extension(vid, verbose=verbose_build))
        return ext_box[0]

    @torch.no_grad()
    def _run(nvtx: bool = False) -> Dict[str, torch.Tensor]:
        ext = _get_ext()
        with _nvtx_range(vid, nvtx):
            outs = ext.forward(tensors)
        return {name: outs[i] for i, name in enumerate(ED3DGS_HEAD_NAMES)}

    def _res() -> Dict[str, int]:
        return _parse_resources(_get_ext().resources())

    return {
        "id": vid,
        "model": "ed3dgs",
        "category": "fused",
        "precision": prec,
        "head_names": ED3DGS_HEAD_NAMES,
        "ref": ref,
        "fn": _run,
        "resources_fn": _res,
    }


def _make_d3dgs_fused_entry(
    vid: str,
    inp: D3DGSInputs,
    ref_e2e: Dict[str, torch.Tensor],
    ref_from_fp16_feat: Dict[str, torch.Tensor],
    verbose_build: bool,
) -> Dict[str, object]:
    spec = D3DGS_VARIANTS[vid]
    kind = spec["kind"]
    ext_box: List[object] = []

    def _get_ext():
        if not ext_box:
            ext_box.append(load_deform_model_extension(vid, verbose=verbose_build))
        return ext_box[0]

    def _res() -> Dict[str, int]:
        return _parse_resources(_get_ext().resources())

    if kind == 3:
        tensors = [
            inp.xyz,
            inp.timestamp_1d,
            inp.timenet_w0,
            inp.timenet_b0,
            inp.timenet_w1,
            inp.timenet_b1,
        ]

        @torch.no_grad()
        def _run_prefix(nvtx: bool = False) -> Dict[str, torch.Tensor]:
            ext = _get_ext()
            with _nvtx_range(vid, nvtx):
                feat96 = ext.forward(tensors)[0]
            return {"features_93": feat96[:, :D3DGS_INPUT_DIM]}

        return {
            "id": vid,
            "model": "d3dgs",
            "category": "prefix_fused",
            "precision": "fp32_to_fp16",
            "head_names": ("features_93",),
            "ref": {"features_93": inp.features_fp32},
            "ref_alt_name": "pytorch_fp16_prefix",
            "ref_alt": {"features_93": inp.features_fp16_pad96[:, :D3DGS_INPUT_DIM]},
            "fn": _run_prefix,
            "resources_fn": _res,
        }

    tensors = [inp.features_fp16_pad96, inp.packed_half_weights, inp.packed_biases]

    @torch.no_grad()
    def _run_mlp(nvtx: bool = False) -> Dict[str, torch.Tensor]:
        ext = _get_ext()
        with _nvtx_range(vid, nvtx):
            outs = ext.forward(tensors)
        return {"d_xyz": outs[0], "d_rot": outs[1], "d_scale": outs[2]}

    return {
        "id": vid,
        "model": "d3dgs",
        "category": "fused",
        "precision": "fp16_fp32acc",
        "head_names": D3DGS_HEAD_NAMES,
        "ref": ref_e2e,
        "ref_alt_name": "fp32_mlp_on_fp16_feat",
        "ref_alt": ref_from_fp16_feat,
        "fn": _run_mlp,
        "resources_fn": _res,
    }


def _build_variant_registry(
    models: List[str],
    mode: str,
    n: int,
    seed: int,
    device: torch.device,
    verbose_build: bool,
) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []

    if "ed3dgs" in models:
        ed_inp = build_ed3dgs_inputs(n, seed=seed, device=device)
        ed_ref = ed3dgs_reference_fp32(ed_inp)
        if mode in ("serial", "all"):
            entries.extend(
                [
                    {
                        "id": "ed3dgs_serial_raw_fp32",
                        "model": "ed3dgs",
                        "category": "serial",
                        "precision": "fp32",
                        "head_names": ED3DGS_HEAD_NAMES,
                        "ref": ed_ref,
                        "fn": lambda nvtx=False, _i=ed_inp: run_ed3dgs_serial_raw(_i, use_fp16=False, nvtx=nvtx),
                    },
                    {
                        "id": "ed3dgs_serial_raw_fp16",
                        "model": "ed3dgs",
                        "category": "serial",
                        "precision": "fp16_fp32acc",
                        "head_names": ED3DGS_HEAD_NAMES,
                        "ref": ed_ref,
                        "fn": lambda nvtx=False, _i=ed_inp: run_ed3dgs_serial_raw(_i, use_fp16=True, nvtx=nvtx),
                    },
                    {
                        "id": "ed3dgs_serial_prefix_fp32",
                        "model": "ed3dgs",
                        "category": "serial",
                        "precision": "fp32",
                        "head_names": ED3DGS_HEAD_NAMES,
                        "ref": ed_ref,
                        "fn": lambda nvtx=False, _i=ed_inp: run_ed3dgs_serial_prefix(_i, use_fp16=False, nvtx=nvtx),
                    },
                    {
                        "id": "ed3dgs_serial_prefix_fp16",
                        "model": "ed3dgs",
                        "category": "serial",
                        "precision": "fp16_fp32acc",
                        "head_names": ED3DGS_HEAD_NAMES,
                        "ref": ed_ref,
                        "fn": lambda nvtx=False, _i=ed_inp: run_ed3dgs_serial_prefix(_i, use_fp16=True, nvtx=nvtx),
                    },
                    {
                        "id": "ed3dgs_serial_merged_h1_fp16",
                        "model": "ed3dgs",
                        "category": "serial",
                        "precision": "fp16_fp32acc",
                        "head_names": ED3DGS_HEAD_NAMES,
                        "ref": ed_ref,
                        "fn": lambda nvtx=False, _i=ed_inp: run_ed3dgs_serial_merged_h1_fp16(_i, nvtx=nvtx),
                    },
                ]
            )
        if mode in ("fused", "all"):
            for vid in ED3DGS_VARIANTS:
                entries.append(_make_ed3dgs_fused_entry(vid, ed_inp, ed_ref, verbose_build=verbose_build))

    if "d3dgs" in models:
        d3_inp = build_d3dgs_inputs(n, seed=seed, device=device)
        d3_ref = d3dgs_reference_fp32(d3_inp)
        d3_ref_from_fp16_feat = d3dgs_mlp_reference_fp32(d3_inp, d3_inp.features_fp16_pad96[:, :D3DGS_INPUT_DIM])
        l5_wx_pad96_fp16 = d3_inp.trunk_w_fp16_pad[5][:, :96].contiguous()
        l5_wh_t_fp16 = d3_inp.l5_wh_fp16.t().contiguous()

        if mode in ("serial", "all"):
            entries.extend(
                [
                    {
                        "id": "d3dgs_serial_prefix_fp32",
                        "model": "d3dgs",
                        "category": "prefix",
                        "precision": "fp32_to_fp16",
                        "head_names": ("features_93",),
                        "ref": {"features_93": d3_inp.features_fp32},
                        "fn": lambda nvtx=False, _i=d3_inp: run_d3dgs_serial_prefix(_i, nvtx=nvtx),
                    },
                    {
                        "id": "d3dgs_serial_mlp_fp32",
                        "model": "d3dgs",
                        "category": "serial",
                        "precision": "fp32",
                        "head_names": D3DGS_HEAD_NAMES,
                        "ref": d3_ref,
                        "fn": lambda nvtx=False, _i=d3_inp: run_d3dgs_serial_mlp(_i, use_fp16=False, nvtx=nvtx),
                    },
                    {
                        "id": "d3dgs_serial_mlp_fp16",
                        "model": "d3dgs",
                        "category": "serial",
                        "precision": "fp16_fp32acc",
                        "head_names": D3DGS_HEAD_NAMES,
                        "ref": d3_ref,
                        "ref_alt_name": "fp32_mlp_on_fp16_feat",
                        "ref_alt": d3_ref_from_fp16_feat,
                        "fn": lambda nvtx=False, _i=d3_inp: run_d3dgs_serial_mlp(_i, use_fp16=True, nvtx=nvtx),
                    },
                    {
                        "id": "d3dgs_serial_mlp_nocat_fp16",
                        "model": "d3dgs",
                        "category": "serial",
                        "precision": "fp16_fp32acc",
                        "head_names": D3DGS_HEAD_NAMES,
                        "ref": d3_ref,
                        "ref_alt_name": "fp32_mlp_on_fp16_feat",
                        "ref_alt": d3_ref_from_fp16_feat,
                        "fn": lambda nvtx=False, _i=d3_inp, _wx=l5_wx_pad96_fp16, _wh=l5_wh_t_fp16: (
                            run_d3dgs_serial_mlp_nocat_fp16(_i, _wx, _wh, nvtx=nvtx)
                        ),
                    },
                ]
            )
        if mode in ("fused", "all"):
            for vid in D3DGS_VARIANTS:
                entries.append(
                    _make_d3dgs_fused_entry(
                        vid, d3_inp, d3_ref, d3_ref_from_fp16_feat, verbose_build=verbose_build
                    )
                )

    return entries


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("ed3dgs", "d3dgs", "all"), default="all")
    cli.add_argument("--raster-pt", type=Path, default=Path("inputs/flame_steak_cam00_5f.pt"))
    cli.add_argument("--num-gaussians", type=int, default=None, help="Optional N override (default: disabled)")
    cli.add_argument("--mode", choices=("serial", "fused", "all"), default="all")
    cli.add_argument("--variants", type=str, default=None, help="Comma-separated variant IDs to run")
    cli.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--verbose-build", action="store_true")
    cli.add_argument("--json-out", type=Path, default=None)
    cli.add_argument(
        "--ncu-single-launch",
        action="store_true",
        help="Run warmup=3 then exactly one NVTX-scoped forward ('bench_target') for ncu profiling",
    )
    args = cli.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required")
    device = torch.device("cuda:0")

    n, pt_n, n_src = resolve_num_gaussians(args.raster_pt, args.num_gaussians)
    models = ["ed3dgs", "d3dgs"] if args.model == "all" else [args.model]
    registry = _build_variant_registry(
        models, args.mode, n=n, seed=args.seed, device=device, verbose_build=args.verbose_build
    )

    if args.variants is not None:
        wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
        by_id = {e["id"]: e for e in registry}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"Unknown variants {missing}; available: {list(by_id.keys())}")
        registry = [by_id[w] for w in wanted]

    if not registry:
        raise ValueError(f"No variants matched model={args.model}, mode={args.mode}")

    if args.ncu_single_launch:
        if len(registry) != 1:
            raise ValueError(
                f"--ncu-single-launch requires exactly 1 variant via --variants, got {[e['id'] for e in registry]}"
            )
        entry = registry[0]
        fn = entry["fn"]
        for _ in range(3):
            fn(nvtx=False)
        torch.cuda.synchronize()
        with _nvtx_range("bench_target", True):
            fn(nvtx=True)
        torch.cuda.synchronize()
        print(f"Completed single NVTX launch for {entry['id']} (N={n}, source={n_src})")
        return

    meta = {
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_fp16_reduced_precision_reduction": bool(
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        ),
        "raster_pt": str(args.raster_pt),
        "snapshot_pt_gaussians": pt_n,
        "num_gaussians": n,
        "num_gaussians_source": n_src,
        "seed": args.seed,
        "warmup": args.warmup,
        "iters": args.iters,
        "cuda_graph_enabled": bool(args.graph),
    }

    print(
        f"Device={meta['device']} (sm_{meta['capability'][0]}{meta['capability'][1]}) "
        f"| N={n} (snapshot_pt={pt_n}, source={n_src}) | seed={args.seed} "
        f"| warmup={args.warmup} iters={args.iters} | tf32={meta['allow_tf32']} "
        f"fp16_red={meta['allow_fp16_reduced_precision_reduction']}"
    )
    print("-" * 144)
    print(
        f"{'Variant':<34} {'Prec':<14} {'Eager(ms)':>9} {'Graph(ms)':>9} "
        f"{'MaxAbs':>10} {'RMSE':>10} {'Regs':>5} {'SMEM(B)':>8} {'Loc(B)':>6} {'CTA/SM':>6} {'Fin':>5}"
    )
    print("-" * 144)

    results = []
    for entry in registry:
        vid = str(entry["id"])
        fn = entry["fn"]
        ref = entry["ref"]
        head_names = entry["head_names"]

        out_eager = fn(nvtx=False)
        torch.cuda.synchronize()
        err_eager = _error_metrics(out_eager, ref, head_names)
        res_info = entry["resources_fn"]() if "resources_fn" in entry else None
        eager_timing = _time_cuda(lambda _fn=fn: _fn(nvtx=False), warmup=args.warmup, iters=args.iters)

        graph_timing = None
        err_graph = None
        launch_overhead_ms = None
        if args.graph:
            graph_timing, out_graph = _capture_and_time_cuda_graph(
                lambda _fn=fn: _fn(nvtx=False), warmup=args.warmup, iters=args.iters
            )
            err_graph = _error_metrics(out_graph, ref, head_names)
            launch_overhead_ms = round(eager_timing["median_ms"] - graph_timing["median_ms"], 4)

        err_alt = None
        if "ref_alt" in entry:
            err_alt = {
                "reference": entry["ref_alt_name"],
                "metrics": _error_metrics(out_eager, entry["ref_alt"], head_names),
            }

        row = {
            "id": vid,
            "model": entry["model"],
            "category": entry["category"],
            "precision": entry["precision"],
            "resources": res_info,
            "eager": eager_timing,
            "cuda_graph": graph_timing,
            "launch_overhead_ms": launch_overhead_ms,
            "accuracy_vs_fp32_ref": err_eager,
            "accuracy_graph_vs_fp32_ref": err_graph,
            "accuracy_alt": err_alt,
        }
        results.append(row)

        g_str = f"{graph_timing['median_ms']:9.4f}" if graph_timing is not None else f"{'n/a':>9}"
        regs_s = f"{res_info['num_regs']:5d}" if res_info else f"{'-':>5}"
        smem_s = f"{res_info['total_smem_bytes']:8d}" if res_info else f"{'-':>8}"
        loc_s = f"{res_info['local_bytes']:6d}" if res_info else f"{'-':>6}"
        cta_s = f"{res_info['active_blocks_per_sm']:6d}" if res_info else f"{'-':>6}"
        print(
            f"{vid:<34} {str(entry['precision']):<14} {eager_timing['median_ms']:9.4f} {g_str} "
            f"{err_eager['max_abs_diff']:10.3e} {err_eager['rmse']:10.3e} "
            f"{regs_s} {smem_s} {loc_s} {cta_s} {str(err_eager['all_finite']):>5}"
        )

    print("-" * 144)

    payload = {"meta": meta, "results": results}
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
