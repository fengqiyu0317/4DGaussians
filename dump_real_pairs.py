"""Export trusted E-D3DGS / non-Blender Deformable 3DGS checkpoints as prepared pairs."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from plyfile import PlyData
from torch.nn import functional as F

from real_inputs import SCHEMA, d_operands, ed_operands, spatial_features, tensor_hash


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cloud(path, model):
    v = PlyData.read(str(path))["vertex"]
    def cols(names):
        return torch.from_numpy(np.stack([v[k] for k in names], axis=1).astype("float32")).cuda()
    def series(prefix, n):
        return cols([prefix + str(i) for i in range(n)])
    xyz = cols(["x", "y", "z"])
    sh = torch.cat([series("f_dc_", 3).unsqueeze(1),
                    series("f_rest_", 45).view(-1, 3, 15).transpose(1, 2)], dim=1)
    base = [xyz, series("scale_", 3), series("rot_", 4), cols(["opacity"]), sh.flatten(1)]
    if model == "ed3dgs":
        base.append(series("embedding_", 32))
    return base


def load_source(root, ed, cfg, weights):
    sys.path.insert(0, str(root.resolve()))
    path = root / ("scene/deformation.py" if ed else "utils/time_utils.py")
    spec = importlib.util.spec_from_file_location("source_deformation", path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    if ed:
        if any(getattr(cfg, k) for k in ("no_coarse_deform", "no_fine_deform", "no_ds",
                                         "no_dr", "no_do", "no_dc")):
            raise ValueError("Expected both branches and all five residual heads")
        net = source.deform_network(D=cfg.defor_depth, W=cfg.net_width,
                                    min_embeddings=cfg.min_embeddings,
                                    max_embeddings=cfg.max_embeddings,
                                    num_frames=cfg.total_num_frames, args=cfg)
    else:
        if cfg.is_blender or cfg.is_6dof:
            raise ValueError("Expected non-Blender, non-6DoF")
        net = source.DeformNetwork(is_blender=False, is_6dof=False)
    net.load_state_dict(weights, strict=True)
    return net.cuda().eval(), sha(path)


def project(state, camera, background):
    from gsplat.cuda._wrapper import (fully_fused_projection, spherical_harmonics,
                                      isect_tiles, isect_offset_encode)
    xyz, scales, quats, opacity, sh = state
    w, h = camera["width"], camera["height"]
    rt = np.eye(4)
    rt[:3, :3] = np.array(camera["R"]).T
    rt[:3, 3] = camera["T"]
    view = torch.tensor(np.linalg.inv(np.linalg.inv(rt)), device="cuda", dtype=torch.float32)[None]
    fx, fy = [a / (2 * math.tan(camera[k] / 2)) for a, k in ((w, "FoVx"), (h, "FoVy"))]
    K = xyz.new_tensor([[[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]]])
    opacity = opacity.flatten().contiguous()
    radii, means, depths, conics, _ = fully_fused_projection(
        xyz, None, quats, scales, view, K, w, h, near_plane=0.2, far_plane=1e10,
        eps2d=0.3, packed=False, radius_clip=0, opacities=opacity)
    directions = xyz[None] - torch.inverse(view)[:, None, :3, 3]
    colors = spherical_harmonics(3, directions, sh.reshape(1, -1, 16, 3),
                                 masks=(radii > 0).all(dim=-1))
    rgbd = torch.cat([(colors + 0.5).clamp_min(0), depths[..., None]], dim=-1)
    tw, th = (w + 15) // 16, (h + 15) // 16
    _, hits, ids = isect_tiles(means, radii, depths, 16, tw, th, packed=False)
    offsets = isect_offset_encode(hits, 1, tw, th).reshape(1, th, tw)
    # Unprojected rows can contain unspecified device memory. Clear only rows
    # that the tile lists never reference. Preserve all original row indices.
    used = torch.zeros(len(xyz), dtype=torch.bool, device="cuda")
    used[ids.long()] = True
    for v in (means, conics, rgbd):
        v[0, ~used] = 0
    bg = xyz.new_tensor([[background] * 3 + [0]])
    return [x.contiguous().cpu() for x in (means, conics, rgbd, opacity[None], offsets, ids, bg)]


@torch.no_grad()
def export(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    ed = args.model == "ed3dgs"
    camera = json.loads(args.camera.read_text())
    if camera["camera"] != "cam00" or len(camera["times"]) != 300:
        raise ValueError("Expected N3DV cam00 and 300 source times")
    cfg_path = args.checkpoint / "cfg_args"
    expr = ast.parse(cfg_path.read_text().strip(), mode="eval").body
    cfg = argparse.Namespace(**{kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords})
    if cfg.sh_degree != 3:
        raise ValueError("Expected degree-3 spherical harmonics")
    it = f"iteration_{args.iteration}"
    cloud = args.checkpoint / "point_cloud" / it / "point_cloud.ply"
    checkpoint = (cloud.with_name("deformation.pth") if ed else
                  args.checkpoint / "deform" / it / "deform.pth")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net, source_sha = load_source(args.source, ed, cfg, weights)
    base = read_cloud(cloud, args.model)
    xyz, scale, rot, opacity, sh = base[:5]
    n = len(xyz)
    state = net.state_dict()
    captured = []
    if ed:
        def save_embedding(module, inputs):
            captured.append(inputs[0][0, :256].clone())
        net.feature_out_c.register_forward_pre_hook(save_embedding)
        net.feature_out_f.register_forward_pre_hook(save_embedding)
    else:
        spatial = spatial_features(xyz)
        if not torch.equal(spatial, net.embed_fn(xyz)):
            raise ValueError("Spatial encoding mismatch")

    def forward(t):
        ts = xyz.new_tensor(t).repeat(n, 1)
        if ed:
            captured.clear()
            p, s, r, a, c, _ = net(
                xyz, scale, rot, opacity, ts, cam_no=None, embeddings=base[5],
                sh_coefs=sh.view(n, 16, 3), iter=args.iteration,
                num_down_emb_c=cfg.min_embeddings, num_down_emb_f=cfg.min_embeddings)
            return p, s.exp(), F.normalize(r, dim=-1), a.sigmoid(), c.flatten(1)
        return net(xyz, ts)

    meta = dict(schema=SCHEMA, model=args.model, iteration=args.iteration,
                gaussians=n, width=camera["width"], height=camera["height"],
                scene=camera["scene"], camera=camera["camera"], background=int(cfg.white_background),
                source_sha256=source_sha,
                sha256={k: sha(p) for k, p in (("camera", args.camera), ("cloud", cloud),
                                               ("weights", checkpoint), ("config", cfg_path))})
    print(json.dumps(meta), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    shared = args.out / "common.pt"
    torch.save(dict(base=[x.cpu() for x in (base if ed else [xyz])], weights=weights), shared)
    meta.update(common_sha256=sha(shared), frames=[])
    frame_biases = {}
    for idx in args.indices:
        t, t1 = camera["times"][idx:idx+2]
        denom = 300 if ed else 299
        if (t, t1) != (idx / denom, (idx + 1) / denom):
            raise ValueError(f"Unexpected timestamps at {idx}")
        current = forward(t)
        if not ed:
            dx, dr, ds = current
            current = (xyz + dx, scale.exp() + ds, F.normalize(rot, dim=-1) + dr,
                       opacity.sigmoid(), sh)
        raster = project(current, camera, int(cfg.white_background))
        del current
        source_outputs = forward(t1)
        if ed:
            time_features = torch.stack(captured)
            operands, ref = ed_operands(base, state, time_features)
            # The GEMV reduction order can differ between GPU architectures.
            frame_biases[idx] = operands[8].cpu()
        else:
            time_features = net.embed_time_fn(xyz.new_tensor([[t1]]))
            operands, ref = d_operands(spatial, state, time_features)
        actual = ref()
        errors = [(a - b).abs().max().item() for a, b in zip(actual, source_outputs)]
        if len(actual) != len(source_outputs) or any(e != 0 for e in errors):
            raise ArithmeticError(f"FP32 reference differs from source: {errors}")
        name = f"pair-{idx:03d}.pt"
        torch.save(dict(raster=raster, time_features=time_features.cpu()), args.out / name)
        entry = dict(index=idx, next_index=idx+1, time=t, next_time=t1,
                     intersections=raster[5].numel(), file=name, sha256=sha(args.out / name),
                     deform_sha256=tensor_hash(operands), reference_max_abs=errors)
        meta["frames"].append(entry)
        print(json.dumps(entry), flush=True)
        del raster, operands, actual, source_outputs, ref
    if ed:
        torch.save(frame_biases, args.out / "frame_bias.pt")
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("ed3dgs", "d3dgs"), required=True)
    for name in ("checkpoint", "source", "camera", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--iteration", type=int, required=True)
    cli.add_argument("--indices", type=int, nargs="+", default=[0, 12, 24, 36, 48])
    export(cli.parse_args())
