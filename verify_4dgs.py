"""Audit a dense 4DGS snapshot against its trained HexPlane and full FP32 MLP."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
import torch
import torch.nn.functional as F

from bench_fig3 import LEGACY, snapshot
from bench_real_pairs import errors
from loader import load_extension

HEADS = ("pos_deform", "scales_deform", "rotations_deform", "opacity_deform", "shs_deform")


def extract_features(weights, xyz, t):
    lo, hi = weights["grid.aabb"]
    norm = (xyz - lo) * (2.0 / (hi - lo)) - 1.0
    coords = torch.cat([norm, xyz.new_full((len(xyz), 1), t)], -1)
    levels = []
    while f"grid.grids.{len(levels)}.0" in weights:
        level = 1.
        for i, xy in enumerate(itertools.combinations(range(4), 2)):
            plane = weights[f"grid.grids.{len(levels)}.{i}"]
            samples = F.grid_sample(plane, coords[:, xy][None, None],
                                    padding_mode="border", align_corners=True)
            level = level * samples[0, :, 0].T
        levels.append(level)
    return torch.cat(levels, -1)


def pack(weights):
    first = torch.stack([weights[k+".1.weight"] for k in HEADS]).half()
    bias = torch.stack([weights[k+".1.bias"] for k in HEADS])
    tail = first.new_zeros((112, 128))
    for i, k in enumerate(HEADS):
        w = weights[k+".3.weight"]
        tail[i*16:i*16+len(w)] = w
    last = torch.cat([weights[k+".3.bias"] for k in HEADS])
    return [weights["feature_out.0.weight"].T.contiguous(), weights["feature_out.0.bias"],
            first, bias, tail, last]


def reference(x, weights, *, geometry=False):
    def linear(h, key):
        return F.linear(h, weights[key+".weight"], weights[key+".bias"])
    trunk = linear(x, "feature_out.0").relu()
    return tuple(linear(linear(trunk, k+".1").relu(), k+".3") for k in (HEADS[:3] if geometry else HEADS))


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "checkpoint", "json-out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    data, sha = snapshot(args.input)
    root = args.checkpoint / "point_cloud" / f"iteration_{data['iteration']}"
    cloud, model = root / "point_cloud.ply", root / "deformation.pth"
    vertex = PlyData.read(str(cloud))["vertex"]
    xyz = torch.from_numpy(np.stack([vertex[k] for k in "xyz"], axis=1).astype("float32")).cuda()
    if len(xyz) != data["gaussians"]:
        raise ValueError("Point count mismatch")
    state = torch.load(model, map_location="cpu", weights_only=True)
    w = {k.split(".", 1)[1]: v.cuda() for k, v in state.items() if k.startswith("deformation_net.")}
    packed = pack(w)
    for a, b in zip(packed, data["mlp_weights"]):
        if a.dtype != b.dtype or not torch.equal(a.cpu().view(torch.uint8), b.view(torch.uint8)):
            raise ValueError("Packed checkpoint mismatch")
    ext = load_extension(LEGACY)
    report = dict(input_sha256=sha, packed_weights_exact=True, device=torch.cuda.get_device_name(),
                  model=data["model"], source=data["source"], gaussians=len(xyz),
                  sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                          for k, p in (("cloud", cloud), ("weights", model),
                                       ("config", args.checkpoint / "cfg_args"))}, frames=[])
    for f in data["frames"]:
        features = f["deform_features"].cuda()
        rebuilt = extract_features(w, xyz, f["next_time"])
        torch.testing.assert_close(features, rebuilt, atol=1e-5, rtol=1e-5)
        actual = ext.mlp_forward([features, *packed], 0)
        fp32 = reference(features, w)
        if len(actual) != len(HEADS) or any(a.shape != b.shape for a, b in zip(actual, fp32)):
            raise ValueError("Unexpected 4DGS outputs")
        stats = errors(actual, fp32, HEADS)
        row = {k: f[k] for k in ("index", "next_index", "time", "next_time", "width", "height")}
        row.update(intersections=f["raster"][5].numel(), v8_vs_fp32=stats,
                   features_max_abs=(features - rebuilt).abs().max().item())
        report["frames"].append(row)
        print(f["index"], row["features_max_abs"], {k: v["max_abs"] for k, v in stats.items()})
    with args.json_out.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
