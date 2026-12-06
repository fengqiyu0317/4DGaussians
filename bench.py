"""Standalone microbenchmark for gsplat_ca fused vs solo raster + solo MLP kernels.

Structure:
- Loads a .pt snapshot produced by dump_inputs.py (no 4DGaussians/gsplat runtime dependency).
- Loads the requested kernel variant via loader.load_extension().
- Verifies numerical agreement between ext.forward() and (ext.raster_forward(), ext.mlp_forward()),
  and optionally compares outputs against a reference variant (--ref-variant) with per-head
  Deform MLP error metrics (max_abs_diff, mean_abs_diff, rmse).
- Measures median CUDA-event latency for fused, solo raster, and solo MLP across snapshot frames.

Usage (after sourcing env.sh):
  CUDA_VISIBLE_DEVICES=0 python bench.py --input inputs/flame_steak_cam00_5f.pt --variant tensor_v7_ca
  CUDA_VISIBLE_DEVICES=0 python bench.py --input inputs/flame_steak_cam00_5f.pt --variant tensor_v7_ca_wide --ref-variant tensor_v7_ca
  CUDA_VISIBLE_DEVICES=0 python bench.py --input inputs/flame_steak_cam00_5f.pt --variant deform_v8_m32_fp16 --solo-mlp-only --ref-variant tensor_v7_ca
"""

import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from loader import DEFAULT_VARIANT, VARIANTS, load_extension

DEFORM_HEAD_NAMES = ("d_xyz", "d_scale", "d_rot", "d_opacity", "d_sh")


def _time_cuda(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        times_ms.append(t0.elapsed_time(t1))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "mean_ms": round(statistics.mean(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
    }


def _mlp_error_metrics(actual_list, ref_list):
    head_metrics = {}
    total_abs_sum = 0.0
    total_sq_sum = 0.0
    total_numel = 0
    overall_max = 0.0
    for name, actual, ref in zip(DEFORM_HEAD_NAMES, actual_list, ref_list):
        diff = (actual.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        sq_sum = float((diff * diff).sum().item())
        numel = diff.numel()
        rmse = math.sqrt(sq_sum / numel) if numel > 0 else 0.0
        head_metrics[name] = {
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "rmse": rmse,
        }
        overall_max = max(overall_max, max_abs)
        total_abs_sum += float(diff.sum().item())
        total_sq_sum += sq_sum
        total_numel += numel
    return {
        "max_abs_diff": overall_max,
        "mean_abs_diff": (total_abs_sum / total_numel) if total_numel > 0 else 0.0,
        "rmse": math.sqrt(total_sq_sum / total_numel) if total_numel > 0 else 0.0,
        "heads": head_metrics,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Path to snapshot .pt file")
    cli.add_argument("--variant", type=str, default=DEFAULT_VARIANT, choices=VARIANTS)
    cli.add_argument("--ref-variant", type=str, default=None, choices=VARIANTS)
    cli.add_argument("--solo-mlp-only", action="store_true", help="Benchmark only mlp_forward")
    cli.add_argument("--solo-raster-only", action="store_true", help="Benchmark only raster_forward")
    cli.add_argument("--blocks", type=int, default=0)
    cli.add_argument("--mode", type=int, default=2)
    cli.add_argument("--candidate-aware", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    cli.add_argument("--json-out", type=Path, default=None)
    opts = cli.parse_args()

    if opts.solo_mlp_only and opts.solo_raster_only:
        raise ValueError("--solo-mlp-only and --solo-raster-only are mutually exclusive")

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    ext = load_extension(opts.variant)
    ref_ext = load_extension(opts.ref_variant) if opts.ref_variant is not None else None
    payload = torch.load(opts.input, map_location="cpu", weights_only=False)
    mlp_weights = [t.to(device=device, non_blocking=False) for t in payload["mlp_weights"]]

    results = []
    with torch.no_grad():
        for frame in payload["frames"]:
            raster = [t.to(device=device, non_blocking=False) for t in frame["raster"]]
            features = frame["deform_features"].to(device=device, non_blocking=False)
            mlp = [features, *mlp_weights]
            width, height = int(frame["width"]), int(frame["height"])

            entry = {
                "frame_index": frame["index"],
                "resolution": [width, height],
            }

            if opts.solo_mlp_only:
                solo_mlp_out = ext.mlp_forward(mlp, opts.blocks)
                torch.cuda.synchronize()
                mlp_stats = _time_cuda(
                    lambda: ext.mlp_forward(mlp, opts.blocks),
                    opts.warmup,
                    opts.iters,
                )
                entry["solo_mlp"] = mlp_stats
                ref_msg = ""
                if ref_ext is not None:
                    ref_mlp_out = ref_ext.mlp_forward(mlp, 0)
                    torch.cuda.synchronize()
                    ref_err = _mlp_error_metrics(solo_mlp_out, ref_mlp_out)
                    entry["ref_mlp_error"] = ref_err
                    ref_msg = (
                        f" ref_mlp_max={ref_err['max_abs_diff']:.2e}"
                        f" ref_mlp_rmse={ref_err['rmse']:.2e}"
                    )
                print(
                    f"frame={frame['index']:03d} solo_mlp={mlp_stats['median_ms']:.3f}ms{ref_msg}"
                )
            elif opts.solo_raster_only:
                solo_raster_out = ext.raster_forward(raster, width, height)
                torch.cuda.synchronize()
                raster_stats = _time_cuda(
                    lambda: ext.raster_forward(raster, width, height),
                    opts.warmup,
                    opts.iters,
                )
                entry["solo_raster"] = raster_stats
                ref_msg = ""
                if ref_ext is not None:
                    ref_raster_out = ref_ext.raster_forward(raster, width, height)
                    torch.cuda.synchronize()
                    ref_rgb_diff = float(
                        (solo_raster_out[0] - ref_raster_out[0]).abs().max().item()
                    )
                    entry["ref_rgb_max_abs_diff"] = ref_rgb_diff
                    ref_msg = f" ref_rgb_diff={ref_rgb_diff:.2e}"
                print(
                    f"frame={frame['index']:03d} solo_raster={raster_stats['median_ms']:.3f}ms{ref_msg}"
                )
            else:
                fused_out = ext.forward(
                    raster, mlp, width, height, opts.blocks, opts.mode, False, opts.candidate_aware
                )
                solo_raster_out = ext.raster_forward(raster, width, height)
                solo_mlp_out = ext.mlp_forward(mlp, opts.blocks)
                torch.cuda.synchronize()

                rgb_max_diff = float((fused_out[0] - solo_raster_out[0]).abs().max().item())
                mlp_max_diff = max(
                    float((fused_out[3 + k] - solo_mlp_out[k]).abs().max().item())
                    for k in range(len(solo_mlp_out))
                )

                fused_stats = _time_cuda(
                    lambda: ext.forward(
                        raster, mlp, width, height, opts.blocks, opts.mode, False, opts.candidate_aware
                    ),
                    opts.warmup,
                    opts.iters,
                )
                raster_stats = _time_cuda(
                    lambda: ext.raster_forward(raster, width, height),
                    opts.warmup,
                    opts.iters,
                )
                mlp_stats = _time_cuda(
                    lambda: ext.mlp_forward(mlp, opts.blocks),
                    opts.warmup,
                    opts.iters,
                )
                solo_sum = raster_stats["median_ms"] + mlp_stats["median_ms"]
                speedup = solo_sum / fused_stats["median_ms"] if fused_stats["median_ms"] > 0 else 0.0

                entry.update(
                    {
                        "rgb_max_abs_diff": rgb_max_diff,
                        "mlp_max_abs_diff": mlp_max_diff,
                        "fused": fused_stats,
                        "solo_raster": raster_stats,
                        "solo_mlp": mlp_stats,
                        "solo_sum_median_ms": round(solo_sum, 4),
                        "fused_speedup_vs_solo_sum": round(speedup, 4),
                    }
                )
                ref_msg = ""
                if ref_ext is not None:
                    ref_raster_out = ref_ext.raster_forward(raster, width, height)
                    ref_mlp_out = ref_ext.mlp_forward(mlp, 0)
                    torch.cuda.synchronize()
                    ref_rgb_diff = float(
                        (fused_out[0] - ref_raster_out[0]).abs().max().item()
                    )
                    ref_mlp_err = _mlp_error_metrics(fused_out[3:8], ref_mlp_out)
                    entry["ref_rgb_max_abs_diff"] = ref_rgb_diff
                    entry["ref_mlp_error"] = ref_mlp_err
                    ref_msg = (
                        f" ref_rgb={ref_rgb_diff:.2e}"
                        f" ref_mlp_max={ref_mlp_err['max_abs_diff']:.2e}"
                    )
                print(
                    f"frame={frame['index']:03d} fused={fused_stats['median_ms']:.3f}ms "
                    f"solo_raster={raster_stats['median_ms']:.3f}ms "
                    f"solo_mlp={mlp_stats['median_ms']:.3f}ms "
                    f"speedup={speedup:.3f}x "
                    f"rgb_diff={rgb_max_diff:.2e} mlp_diff={mlp_max_diff:.2e}{ref_msg}"
                )

            results.append(entry)

    summary = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "variant": opts.variant,
        "ref_variant": opts.ref_variant,
        "solo_mlp_only": opts.solo_mlp_only,
        "solo_raster_only": opts.solo_raster_only,
        "blocks": opts.blocks,
        "mode": opts.mode,
        "candidate_aware": opts.candidate_aware,
        "resources": ext.resources(),
        "standalone_resources": ext.standalone_resources(),
        "input": str(opts.input),
        "frames": results,
    }
    if opts.solo_mlp_only:
        summary["median_solo_mlp_ms"] = round(
            statistics.median(r["solo_mlp"]["median_ms"] for r in results), 4
        )
    elif opts.solo_raster_only:
        summary["median_solo_raster_ms"] = round(
            statistics.median(r["solo_raster"]["median_ms"] for r in results), 4
        )
    else:
        summary["median_fused_ms"] = round(
            statistics.median(r["fused"]["median_ms"] for r in results), 4
        )
        summary["median_solo_raster_ms"] = round(
            statistics.median(r["solo_raster"]["median_ms"] for r in results), 4
        )
        summary["median_solo_mlp_ms"] = round(
            statistics.median(r["solo_mlp"]["median_ms"] for r in results), 4
        )

    if opts.json_out is not None:
        opts.json_out.parent.mkdir(parents=True, exist_ok=True)
        opts.json_out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2))


if __name__ == "__main__":
    main()
