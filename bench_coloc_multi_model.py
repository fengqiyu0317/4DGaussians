"""Unified multi-model Deform + Raster Colocation benchmark and verification harness.

Structure:
- Loads real 5-frame Raster snapshots from --input (default: inputs/flame_steak_cam00_5f.pt)
  and deterministic synthetic Deform inputs aligned to snapshot N (seed=42) via
  synthetic_deform_inputs.py.
- Supports E-D3DGS v8_dual and D3DGS v8 Colocation extensions compiled via
  loader.load_coloc_extension(variant).
- Verification suite (--verify):
    * validates early_stop_mode in {0, 1, 2, 3} with C++-side output fill_(NaN) and
      2-int done_tiles checksums against expected (raster_tiles, deform_tiles),
    * checks Raster RGB+D bit-exact 0.00e+00 vs tensor_v7_ca and mode=3,
    * checks Deform outputs against FP32 reference and mode=3,
    * validates CUDA Graph capture, NaN-filled static buffer overwrite, and multi-replay
      stability across all early_stop_mode values.
- Benchmark suite (--bench):
    * measures whole-sequence CUDA Graph median latency (warmup=10, iters=50) for
      mode in {0..5} (quantifying alpha_R and alpha_D) and configured
      (early_stop_mode, min_stop_tiles) sweeps with verify_counts=False, profile=False,
    * optionally queries Kernel 1 clock64() overlap ratio outside timed loops.
- Single-launch NVTX mode (--ncu-single-launch) for clean ncu Kernel 1 + tail breakdown.

Usage (after sourcing env.sh):
  CUDA_VISIBLE_DEVICES=0 python bench_coloc_multi_model.py --variant ed3dgs_coloc_v8_r8_b64_m64_fp16_c4 --verify --bench
  CUDA_VISIBLE_DEVICES=0 ncu --clock-control none --nvtx --nvtx-include "bench_target/" --csv ... \
      python bench_coloc_multi_model.py --variant ed3dgs_coloc_v8_r8_b64_m64_fp16_c4 \
      --ncu-single-launch --ncu-mode 2 --ncu-early-stop 1 --ncu-min-stop 0
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
from typing import Dict, List, Optional, Tuple

import torch

from loader import COLOC_VARIANTS, D3DGS_COLOC_VARIANTS, ED3DGS_COLOC_VARIANTS, load_coloc_extension, load_extension
from synthetic_deform_inputs import (
    D3DGS_HEAD_NAMES,
    ED3DGS_HEAD_NAMES,
    build_d3dgs_inputs,
    build_ed3dgs_inputs,
    d3dgs_reference_fp32,
    ed3dgs_reference_fp32,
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


def _parse_es_configs(raw: str) -> List[Tuple[int, int]]:
    configs: List[Tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid early-stop config '{item}'; expected 'mode:min_stop_tiles'")
        configs.append((int(parts[0]), int(parts[1])))
    return configs


def _time_cuda_events(fn, warmup: int, iters: int) -> Dict[str, float]:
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


def _deform_error_metrics(
    actual_tensors: List[torch.Tensor],
    ref_dict: Dict[str, torch.Tensor],
    head_names: Tuple[str, ...],
) -> Dict[str, object]:
    heads = {}
    tot_sq = 0.0
    tot_n = 0
    max_all = 0.0
    all_finite = True
    for name, act in zip(head_names, actual_tensors):
        a = act.float()
        r = ref_dict[name].float()
        fin = bool(torch.isfinite(a).all().item())
        all_finite = all_finite and fin
        diff = (a - r).abs()
        m_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        sq = float((diff * diff).sum().item())
        n = int(diff.numel())
        heads[name] = {
            "finite": fin,
            "max_abs": m_abs,
            "rmse": math.sqrt(sq / n) if n > 0 else 0.0,
        }
        max_all = max(max_all, m_abs)
        tot_sq += sq
        tot_n += n
    return {
        "all_finite": all_finite,
        "max_abs": max_all,
        "rmse": math.sqrt(tot_sq / tot_n) if tot_n > 0 else 0.0,
        "heads": heads,
    }


def _compute_overlap(timing_tensor: torch.Tensor) -> Dict[str, float]:
    t = timing_tensor.cpu()
    r0 = t[:, 0].to(torch.int64)
    r1 = t[:, 1].to(torch.int64)
    d0 = t[:, 2].to(torch.int64)
    d1 = t[:, 3].to(torch.int64)
    r_dur = (r1 - r0).clamp_min(0)
    d_dur = (d1 - d0).clamp_min(0)
    ov = (torch.minimum(r1, d1) - torch.maximum(r0, d0)).clamp_min(0)
    union = (r_dur + d_dur - ov).clamp_min(0)
    tot_union = float(union.sum().item())
    if tot_union <= 0.0:
        return {"overlap_pct": 0.0, "r_only_pct": 0.0, "d_only_pct": 0.0}
    tot_ov = float(ov.sum().item())
    tot_r_only = float((r_dur - ov).sum().item())
    tot_d_only = float((d_dur - ov).sum().item())
    return {
        "overlap_pct": round(100.0 * tot_ov / tot_union, 2),
        "r_only_pct": round(100.0 * tot_r_only / tot_union, 2),
        "d_only_pct": round(100.0 * tot_d_only / tot_union, 2),
    }


def _build_deform_bundle(model: str, n: int, device: torch.device, seed: int):
    if model == "ed3dgs":
        inp = build_ed3dgs_inputs(n, device=device, seed=seed)
        ref = ed3dgs_reference_fp32(inp)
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
        return tensors, ref, ED3DGS_HEAD_NAMES, (2.5e-4, 3.0e-5)
    elif model == "d3dgs":
        inp = build_d3dgs_inputs(n, device=device, seed=seed)
        ref = d3dgs_reference_fp32(inp)
        tensors = [
            inp.features_fp16_pad96,
            inp.packed_half_weights,
            inp.packed_biases,
        ]
        return tensors, ref, D3DGS_HEAD_NAMES, (9.0e-4, 1.6e-4)
    raise ValueError(f"Unsupported model '{model}'")


def _capture_graph_and_time(
    ext,
    raster_in: List[torch.Tensor],
    deform_in: List[torch.Tensor],
    width: int,
    height: int,
    blocks: int,
    mode: int,
    early_stop_mode: int,
    min_stop_tiles: int,
    warmup: int,
    iters: int,
) -> Dict[str, float]:
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = ext.forward(
                raster_in, deform_in, width, height,
                blocks, mode, early_stop_mode, min_stop_tiles, False, False,
            )
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, stream=side_stream):
        _ = ext.forward(
            raster_in, deform_in, width, height,
            blocks, mode, early_stop_mode, min_stop_tiles, False, False,
        )
    torch.cuda.synchronize()
    with torch.no_grad():
        return _time_cuda_events(graph.replay, warmup=warmup, iters=iters)


def _verify_variant(
    ext,
    ref_raster_ext,
    model: str,
    tile_rows: int,
    raster_in: List[torch.Tensor],
    deform_in: List[torch.Tensor],
    deform_ref: Dict[str, torch.Tensor],
    head_names: Tuple[str, ...],
    deform_gates: Tuple[float, float],
    width: int,
    height: int,
    blocks: int,
    n_gaussians: int,
) -> Dict[str, object]:
    raster_tiles = ((width + 15) // 16) * ((height + 15) // 16)
    deform_tiles = (n_gaussians + tile_rows - 1) // tile_rows
    num_d_heads = len(head_names)

    with torch.no_grad():
        v7_r = ref_raster_ext.raster_forward(raster_in, width, height)
        mode3_out = ext.forward(
            raster_in, deform_in, width, height, blocks, 3, 0, 0, False, True
        )
        torch.cuda.synchronize()

    m3_counts = [int(x) for x in mode3_out[3 + num_d_heads + 1].cpu().tolist()]
    assert m3_counts == [raster_tiles, deform_tiles], (
        f"mode=3 done_tiles mismatch: got {m3_counts}, expected [{raster_tiles}, {deform_tiles}]"
    )

    results = {}
    for es in (0, 1, 2, 3):
        with torch.no_grad():
            # 1. Eager verify with C++-side fill_(NaN) and 2-int done_tiles checksum
            out_e = ext.forward(
                raster_in, deform_in, width, height, blocks, 2, es, 0, False, True
            )
            torch.cuda.synchronize()

            counts = [int(x) for x in out_e[3 + num_d_heads + 1].cpu().tolist()]
            assert counts == [raster_tiles, deform_tiles], (
                f"es={es} done_tiles mismatch: got {counts}, expected [{raster_tiles}, {deform_tiles}]"
            )

            r_out = out_e[:3]
            d_out = out_e[3 : 3 + num_d_heads]
            r_finite = all(torch.isfinite(t.float()).all().item() for t in r_out[:2])
            r_vs_v7 = max((a - b).abs().max().item() for a, b in zip(r_out, v7_r))
            r_vs_m3 = max((a - b).abs().max().item() for a, b in zip(r_out, mode3_out[:3]))
            d_vs_m3 = max((a - b).abs().max().item() for a, b in zip(d_out, mode3_out[3 : 3 + num_d_heads]))
            d_err = _deform_error_metrics(d_out, deform_ref, head_names)

            assert r_finite and r_vs_v7 == 0.0 and r_vs_m3 == 0.0, (
                f"es={es} Raster verify failed: finite={r_finite}, vs_v7={r_vs_v7}, vs_m3={r_vs_m3}"
            )
            assert d_err["all_finite"] and d_vs_m3 == 0.0, (
                f"es={es} Deform vs mode=3 failed: finite={d_err['all_finite']}, vs_m3={d_vs_m3}"
            )
            assert d_err["max_abs"] <= deform_gates[0] and d_err["rmse"] <= deform_gates[1], (
                f"es={es} Deform accuracy gate failed: max={d_err['max_abs']:.3e}, rmse={d_err['rmse']:.3e}"
            )

            # 2. CUDA Graph capture + fill_(NaN) on static buffers + 3x multi-replay check
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                _ = ext.forward(
                    raster_in, deform_in, width, height, blocks, 2, es, 0, False, False
                )
            torch.cuda.current_stream().wait_stream(side_stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side_stream):
                g_out = ext.forward(
                    raster_in, deform_in, width, height, blocks, 2, es, 0, False, False
                )
            torch.cuda.synchronize()

            for replay_idx in range(3):
                for t in g_out[:2]:
                    t.fill_(float("nan"))
                g_out[2].fill_(-1)
                for t in g_out[3 : 3 + num_d_heads]:
                    t.fill_(float("nan"))
                torch.cuda.synchronize()
                graph.replay()
                torch.cuda.synchronize()
                g_r_diff = max((a - b).abs().max().item() for a, b in zip(g_out[:3], v7_r))
                g_d_diff = max(
                    (a - b).abs().max().item()
                    for a, b in zip(g_out[3 : 3 + num_d_heads], mode3_out[3 : 3 + num_d_heads])
                )
                g_fin = all(
                    torch.isfinite(t.float()).all().item()
                    for t in (list(g_out[:2]) + list(g_out[3 : 3 + num_d_heads]))
                )
                assert g_fin and g_r_diff == 0.0 and g_d_diff == 0.0, (
                    f"es={es} Graph replay {replay_idx} failed: fin={g_fin}, r={g_r_diff}, d={g_d_diff}"
                )

            results[f"es_{es}"] = {
                "done_tiles": counts,
                "raster_vs_v7_max": r_vs_v7,
                "deform_vs_mode3_max": d_vs_m3,
                "deform_vs_fp32": d_err,
                "graph_3x_nan_replay_ok": True,
            }
    return results


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("inputs/flame_steak_cam00_5f.pt"))
    cli.add_argument("--variant", type=str, required=True, choices=COLOC_VARIANTS)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--blocks", type=int, default=0)
    cli.add_argument("--frames", type=str, default="all", help="'all' or comma-separated frame indices e.g. '0'")
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--bench", action="store_true")
    cli.add_argument("--modes", type=str, default="0,1,2,3,4,5")
    cli.add_argument("--early-stop-configs", type=str, default="0:0,1:0,1:200,1:400,1:871,3:0")
    cli.add_argument("--profile-overlap", action="store_true")
    cli.add_argument("--verbose-build", action="store_true")
    cli.add_argument("--json-out", type=Path, default=None)
    cli.add_argument("--ncu-single-launch", action="store_true")
    cli.add_argument("--ncu-mode", type=int, default=2)
    cli.add_argument("--ncu-early-stop", type=int, default=0)
    cli.add_argument("--ncu-min-stop", type=int, default=0)
    opts = cli.parse_args()

    all_specs = {**ED3DGS_COLOC_VARIANTS, **D3DGS_COLOC_VARIANTS}
    spec = all_specs[opts.variant]
    model = spec["model"]
    tile_rows = int(spec["tile_rows"])

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    payload = torch.load(opts.input, map_location="cpu", weights_only=False)
    n_gaussians = int(payload["gaussians"])
    all_frames = payload["frames"]
    if opts.frames == "all":
        frame_indices = list(range(len(all_frames)))
    else:
        frame_indices = [int(x.strip()) for x in opts.frames.split(",") if x.strip()]

    ext = load_coloc_extension(opts.variant, verbose=opts.verbose_build)
    deform_in, deform_ref, head_names, deform_gates = _build_deform_bundle(
        model, n_gaussians, device, opts.seed
    )

    if opts.ncu_single_launch:
        f0 = all_frames[0]
        r_in = [t.to(device=device, non_blocking=False) for t in f0["raster"]]
        w, h = int(f0["width"]), int(f0["height"])
        # Warm up workspace outside NVTX range so ncu captures only steady-state kernels.
        with torch.no_grad():
            _ = ext.forward(
                r_in, deform_in, w, h, opts.blocks, opts.ncu_mode,
                opts.ncu_early_stop, opts.ncu_min_stop, False, False,
            )
            torch.cuda.synchronize()
            with _nvtx_range("bench_target", True):
                _ = ext.forward(
                    r_in, deform_in, w, h, opts.blocks, opts.ncu_mode,
                    opts.ncu_early_stop, opts.ncu_min_stop, False, False,
                )
            torch.cuda.synchronize()
        print(
            f"Completed single NVTX launch for {opts.variant} "
            f"(mode={opts.ncu_mode}, es={opts.ncu_early_stop}, min_stop={opts.ncu_min_stop})"
        )
        return

    res = [int(x) for x in ext.resources()]
    solo_res = [[int(x) for x in row] for row in ext.standalone_resources()]
    print(f"=== {opts.variant} (N={n_gaussians}) ===")
    print(f"  fused resources [regs, smem, local, max_thr, active_cta]: {res}")
    print(f"  standalone resources [raster_static, deform_pers, raster_tail]: {solo_res}")

    report: Dict[str, object] = {
        "variant": opts.variant,
        "model": model,
        "num_gaussians": n_gaussians,
        "blocks": opts.blocks,
        "resources": res,
        "standalone_resources": solo_res,
    }

    if opts.verify:
        ref_raster_ext = load_extension("tensor_v7_ca", verbose=False)
        f0 = all_frames[0]
        r_in = [t.to(device=device, non_blocking=False) for t in f0["raster"]]
        w, h = int(f0["width"]), int(f0["height"])
        v_res = _verify_variant(
            ext, ref_raster_ext, model, tile_rows, r_in, deform_in, deform_ref,
            head_names, deform_gates, w, h, opts.blocks, n_gaussians,
        )
        report["verify"] = v_res
        for k, v in v_res.items():
            de = v["deform_vs_fp32"]
            print(
                f"  [VERIFY {k}] done_tiles={v['done_tiles']} "
                f"R_v7={v['raster_vs_v7_max']:.1e} D_m3={v['deform_vs_mode3_max']:.1e} "
                f"D_fp32_max={de['max_abs']:.3e} D_fp32_rmse={de['rmse']:.3e} "
                f"graph_3x_nan={v['graph_3x_nan_replay_ok']}"
            )

    if opts.bench:
        modes = [int(x.strip()) for x in opts.modes.split(",") if x.strip()]
        es_configs = _parse_es_configs(opts.early_stop_configs)
        per_mode_frames: Dict[int, List[float]] = {m: [] for m in modes}
        per_es_frames: Dict[str, List[float]] = {f"es{e}_min{t}": [] for e, t in es_configs}
        overlap_records: Dict[str, List[Dict[str, float]]] = {}

        for fidx in frame_indices:
            f = all_frames[fidx]
            r_in = [t.to(device=device, non_blocking=False) for t in f["raster"]]
            w, h = int(f["width"]), int(f["height"])
            for m in modes:
                st = _capture_graph_and_time(
                    ext, r_in, deform_in, w, h, opts.blocks, m, 0, 0, opts.warmup, opts.iters
                )
                per_mode_frames[m].append(st["median_ms"])
            for e, t in es_configs:
                key = f"es{e}_min{t}"
                st = _capture_graph_and_time(
                    ext, r_in, deform_in, w, h, opts.blocks, 2, e, t, opts.warmup, opts.iters
                )
                per_es_frames[key].append(st["median_ms"])
                if opts.profile_overlap:
                    with torch.no_grad():
                        p_out = ext.forward(
                            r_in, deform_in, w, h, opts.blocks, 2, e, t, True, False
                        )
                        torch.cuda.synchronize()
                    ov = _compute_overlap(p_out[3 + len(head_names)])
                    overlap_records.setdefault(key, []).append(ov)

        mode_summary = {
            f"mode_{m}": {
                "median_ms": round(statistics.median(vals), 4),
                "per_frame_ms": vals,
            }
            for m, vals in per_mode_frames.items()
        }
        es_summary = {
            key: {
                "median_ms": round(statistics.median(vals), 4),
                "per_frame_ms": vals,
            }
            for key, vals in per_es_frames.items()
        }
        if overlap_records:
            for key, ov_list in overlap_records.items():
                es_summary[key]["kernel1_overlap_pct"] = round(
                    statistics.median(x["overlap_pct"] for x in ov_list), 2
                )
                es_summary[key]["kernel1_r_only_pct"] = round(
                    statistics.median(x["r_only_pct"] for x in ov_list), 2
                )
                es_summary[key]["kernel1_d_only_pct"] = round(
                    statistics.median(x["d_only_pct"] for x in ov_list), 2
                )

        derived: Dict[str, float] = {}
        if 0 in per_mode_frames and 4 in per_mode_frames:
            derived["alpha_R"] = round(
                mode_summary["mode_0"]["median_ms"] / mode_summary["mode_4"]["median_ms"], 4
            )
        if 1 in per_mode_frames and 5 in per_mode_frames:
            derived["alpha_D"] = round(
                mode_summary["mode_1"]["median_ms"] / mode_summary["mode_5"]["median_ms"], 4
            )
        if 3 in per_mode_frames and 2 in per_mode_frames:
            derived["speedup_fullN_vs_mode3"] = round(
                mode_summary["mode_3"]["median_ms"] / mode_summary["mode_2"]["median_ms"], 4
            )
            best_key = min(es_summary.keys(), key=lambda k: es_summary[k]["median_ms"])
            derived["best_es_config"] = best_key
            derived["best_es_ms"] = es_summary[best_key]["median_ms"]
            derived["speedup_best_es_vs_mode3"] = round(
                mode_summary["mode_3"]["median_ms"] / es_summary[best_key]["median_ms"], 4
            )

        report["modes"] = mode_summary
        report["early_stop"] = es_summary
        report["derived"] = derived

        print("  [MODES Graph median ms]:", {k: v["median_ms"] for k, v in mode_summary.items()})
        print("  [EARLY-STOP Graph median ms]:", {k: v["median_ms"] for k, v in es_summary.items()})
        if overlap_records:
            print(
                "  [KERNEL 1 OVERLAP%]:",
                {k: f"{v['kernel1_overlap_pct']}% (R:{v['kernel1_r_only_pct']}% D:{v['kernel1_d_only_pct']}%)"
                 for k, v in es_summary.items() if "kernel1_overlap_pct" in v},
            )
        print("  [DERIVED]:", derived)

    if opts.json_out is not None:
        opts.json_out.parent.mkdir(parents=True, exist_ok=True)
        opts.json_out.write_text(json.dumps(report, indent=2))
        print(f"  Saved report to {opts.json_out}")


if __name__ == "__main__":
    main()
