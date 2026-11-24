"""Capture real raster + Deform MLP input snapshots from the sibling 4DGaussians repo.

Structure:
- Loads a 4DGaussians checkpoint and dataset using the sibling 4DGaussians codebase.
- Runs prepare_gsplat() for frame t and HexPlane feature extraction for frame t+1,
  plus packs Deform MLP weights via pack_deform_tail_weights_v3.
- Saves CPU tensors and frame metadata to a .pt file for standalone benchmarking.

Usage (after sourcing env.sh):
  CUDA_VISIBLE_DEVICES=0 python dump_inputs.py \
    --model /data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak \
    --source /data/gsplat-wide-thor-20261103/assets/datasets/n3dv/flame_steak_4dgs_min \
    --iteration 14000 \
    --indices 0 12 24 36 48 \
    --output inputs/flame_steak_cam00.pt
"""

import argparse
import ast
from pathlib import Path
import sys

import torch


def _add_four_dgs_to_path(repo_dir: Path):
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _to_cpu_list(tensors):
    return [t.detach().cpu().contiguous() for t in tensors]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--four-dgs-repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "4DGaussians",
    )
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--iteration", type=int, default=14000)
    cli.add_argument("--indices", type=int, nargs="+", default=[0, 12, 24, 36, 48])
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()

    _add_four_dgs_to_path(opts.four_dgs_repo)

    from arguments import ModelHiddenParams, ModelParams, PipelineParams
    from gaussian_renderer import deform_for_render, prepare_render_context
    from gaussian_renderer.gsplat_mixed import prepare_gsplat
    from gaussian_renderer.tacker_pipeline import _cache_full_mlp_parameters
    from scene import GaussianModel, Scene
    from tacker_4dgs_head import pack_deform_tail_weights_v3

    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser)
    hidden_params = ModelHiddenParams(parser)
    pipeline_params = PipelineParams(parser)
    args = parser.parse_args([])
    saved = ast.parse((opts.model / "cfg_args").read_text().strip(), mode="eval").body
    for kw in saved.keywords:
        if hasattr(args, kw.arg):
            setattr(args, kw.arg, ast.literal_eval(kw.value))
    args.model_path = str(opts.model)
    args.source_path = str(opts.source)
    args.raster_backend = "gsplat"
    args.gsplat_packed = False
    args.data_device = "cuda"

    torch.cuda.set_device(0)
    pipe = pipeline_params.extract(args)

    with torch.no_grad():
        gaussians = GaussianModel(args.sh_degree, hidden_params.extract(args))
        scene = Scene(
            model_params.extract(args), gaussians, load_iteration=opts.iteration, shuffle=False
        )
        gaussians._deformation.eval()
        cameras = scene.getTestCameras()
        background = torch.tensor(
            [1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0],
            device="cuda",
        )

        cached = _cache_full_mlp_parameters(gaussians)
        leaf_weights = (*cached[:4], pack_deform_tail_weights_v3(cached[4]), cached[5])
        network = gaussians._deformation.deformation_net

        frames = []
        for idx in opts.indices:
            if idx + 1 >= len(cameras):
                raise ValueError(f"Index {idx} requires frame {idx + 1} for next-frame features")
            ctx_cur = prepare_render_context(
                cameras[idx], gaussians, pipe, background, cam_type=scene.dataset_type
            )
            state_cur = deform_for_render(ctx_cur, gaussians)
            prepared = prepare_gsplat(ctx_cur, state_cur)

            ctx_next = prepare_render_context(
                cameras[idx + 1], gaussians, pipe, background, cam_type=scene.dataset_type
            )
            deform_features = network.grid(
                ctx_next.means3D[:, :3], ctx_next.timestamp[:, :1]
            ).to(dtype=torch.float32).contiguous()

            frames.append({
                "index": int(idx),
                "next_index": int(idx + 1),
                "time": float(cameras[idx].time),
                "next_time": float(cameras[idx + 1].time),
                "width": int(prepared.width),
                "height": int(prepared.height),
                "raster": _to_cpu_list(prepared.inputs),
                "deform_features": deform_features.detach().cpu().contiguous(),
            })

    payload = {
        "schema": "gsplat_ca_bench_snapshot_v1",
        "model": str(opts.model),
        "source": str(opts.source),
        "iteration": int(opts.iteration),
        "gaussians": int(gaussians.get_xyz.shape[0]),
        "mlp_weights": _to_cpu_list(leaf_weights),
        "frames": frames,
    }
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, opts.output)
    print(f"Saved {len(frames)} frame snapshot(s) to {opts.output}")


if __name__ == "__main__":
    main()
