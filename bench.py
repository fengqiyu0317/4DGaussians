"""Standalone microbenchmark for gsplat_ca fused vs solo raster + solo MLP kernels.

Structure:
- Loads a .pt snapshot produced by dump_inputs.py (no 4DGaussians/gsplat runtime dependency).
- Loads the requested tensor_v7_ca kernel variant via loader.load_extension().
- Verifies numerical agreement between ext.forward() and (ext.raster_forward(), ext.mlp_forward()).
- Measures median CUDA-event latency for fused vs solo raster + solo MLP across snapshot frames.

Usage (after sourcing env.sh):
  CUDA_VISIBLE_DEVICES=0 python bench.py --input inputs/flame_steak_cam00.pt --variant tensor_v7_ca
"""

import argparse
import json
from pathlib import Path
import statistics

import torch

from loader import DEFAULT_VARIANT, VARIANTS, load_extension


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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Path to snapshot .pt file")
    cli.add_argument("--variant", type=str, default=DEFAULT_VARIANT, choices=VARIANTS)
    cli.add_argument("--blocks", type=int, default=0)
    cli.add_argument("--mode", type=int, default=2)
    cli.add_argument("--candidate-aware", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    cli.add_argument("--json-out", type=Path, default=None)
    opts = cli.parse_args()

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    ext = load_extension(opts.variant)
    payload = torch.load(opts.input, map_location="cpu", weights_only=False)
    mlp_weights = [t.to(device=device, non_blocking=False) for t in payload["mlp_weights"]]

    results = []
    with torch.no_grad():
        for frame in payload["frames"]:
            raster = [t.to(device=device, non_blocking=False) for t in frame["raster"]]
            features = frame["deform_features"].to(device=device, non_blocking=False)
            mlp = [features, *mlp_weights]
            width, height = int(frame["width"]), int(frame["height"])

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

            entry = {
                "frame_index": frame["index"],
                "resolution": [width, height],
                "rgb_max_abs_diff": rgb_max_diff,
                "mlp_max_abs_diff": mlp_max_diff,
                "fused": fused_stats,
                "solo_raster": raster_stats,
                "solo_mlp": mlp_stats,
                "solo_sum_median_ms": round(solo_sum, 4),
                "fused_speedup_vs_solo_sum": round(speedup, 4),
            }
            results.append(entry)
            print(
                f"frame={frame['index']:03d} fused={fused_stats['median_ms']:.3f}ms "
                f"solo_raster={raster_stats['median_ms']:.3f}ms "
                f"solo_mlp={mlp_stats['median_ms']:.3f}ms "
                f"speedup={speedup:.3f}x "
                f"rgb_diff={rgb_max_diff:.2e} mlp_diff={mlp_max_diff:.2e}"
            )

    summary = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "variant": opts.variant,
        "blocks": opts.blocks,
        "mode": opts.mode,
        "candidate_aware": opts.candidate_aware,
        "resources": ext.resources(),
        "standalone_resources": ext.standalone_resources(),
        "input": str(opts.input),
        "frames": results,
    }
    if opts.json_out is not None:
        opts.json_out.parent.mkdir(parents=True, exist_ok=True)
        opts.json_out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2))


if __name__ == "__main__":
    main()
