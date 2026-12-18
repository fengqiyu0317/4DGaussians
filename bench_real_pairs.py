"""Benchmark a real E-D3DGS or non-Blender Deformable 3DGS snapshot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

import torch

from bench_fig3 import LEGACY, ROOT, capture, measure
from loader import load_coloc_extension, load_extension
from real_inputs import (SCHEMA, D_HEADS, E_HEADS, d_operands, ed_operands,
                         spatial_features, tensor_hash)

VARIANTS = {
    "ed3dgs": "ed3dgs_coloc_v8_r4_b32_m64_fp16_c6",
    "d3dgs": "d3dgs_coloc_v8_r4_b32_m64_d8c_c3",
}


def checked_load(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"File hash mismatch: {path}")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=True)


def check_outputs(actual, expected, names):
    if len(actual) != len(expected) or len(actual) != len(names):
        raise ValueError("Unexpected number of outputs")
    for name, x, y in zip(names, actual, expected):
        if x.shape != y.shape or x.dtype != torch.float32 or y.dtype != torch.float32:
            raise ValueError(f"{name}: output shape or dtype mismatch")
        if not torch.isfinite(x).all().item():
            raise ArithmeticError(f"{name}: nonfinite or unwritten output")
        if not torch.equal(x.view(torch.int32), y.view(torch.int32)):
            raise ArithmeticError(f"{name}: bit mismatch, max abs {(x-y).abs().max().item()}")


def errors(candidate, source, names):
    metrics = {}
    for name, x, y in zip(names, candidate, source):
        diff = (x - y).double()
        metrics[name] = dict(max_abs=diff.abs().max().item(), count=diff.numel(),
                             squared_error=diff.square().sum().item(),
                             squared_reference=y.double().square().sum().item(),
                             rmse=diff.square().mean().sqrt().item())
    return metrics


def run_frame(snapshot, meta, entry, base, weights, spatial, extensions, args, frame_biases):
    legacy, ext = extensions
    ed = meta["model"] == "ed3dgs"
    names = ("rgbd", *(E_HEADS if ed else D_HEADS))
    w, h, n = meta["width"], meta["height"], meta["gaussians"]
    frame = checked_load(snapshot / entry["file"], entry["sha256"])
    rs = frame["raster"]
    offsets, ids = rs[4].flatten(), rs[5]
    if (rs[0].size(1) != n or ids.numel() != entry["intersections"] or
            not offsets.numel() or offsets[0] != 0 or offsets[-1] > ids.numel() or
            (offsets[1:] < offsets[:-1]).any() or
            (ids.numel() and (ids.min() < 0 or ids.max() >= n))):
        raise ValueError("Invalid dense raster IDs or tile offsets")
    r = [x.cuda() for x in rs]
    time = frame["time_features"].cuda()
    d, reference = ed_operands(base, weights, time) if ed else d_operands(spatial, weights, time)
    bias_diff = None
    if ed and frame_biases is not None:
        frozen = frame_biases[entry["index"]].cuda()
        bias_diff = (d[8] - frozen).abs().max().item()
        d[8] = frozen
    # The complete digest covers the frozen bias along with all other operands.
    digest = tensor_hash(d)
    if digest != entry["deform_sha256"]:
        raise ValueError(f"Packed deformation hash mismatch at {entry['index']}: {digest}")

    def forward(mode, verify=False):
        return ext.forward(r, d, w, h, 0, mode, 0, 0, False, verify)

    def image():
        return legacy.raster_forward(r, w, h)[0]

    def pair(out):
        return out[0], *out[3:-2]

    origin, worker = torch.cuda.Stream(), torch.cuda.Stream()

    def dual():
        stream = torch.cuda.current_stream()
        worker.wait_stream(stream)
        with torch.cuda.stream(worker):
            heads = forward(5)[3:-2]
        rgbd = forward(4)[0]
        stream.wait_stream(worker)
        return (rgbd, *heads)

    launchers = {
        "A": lambda: (image(), *reference()),
        "B": lambda: (image(), *forward(5)[3:-2]),
        "C": lambda: pair(forward(3)),
        "D": dual,
        "F": lambda: pair(forward(2)),
    }
    source = launchers["A"]()
    check_outputs(source, source, names)
    expected = [math.ceil(w / 16) * math.ceil(h / 16), math.ceil(n / 64)]
    counts = {}
    for mode in (3, 2):
        out = forward(mode, True)
        counts[mode] = out[-1].tolist()
        if counts[mode] != expected:
            raise ValueError(f"Mode {mode}: unexpected tile counts {counts[mode]} vs {expected}")
        if mode == 3:
            serial = (source[0], *out[3:-2])
        check_outputs(pair(out), serial, names)
    metrics = errors(serial, source, names)
    torch.cuda.synchronize()
    graphs = {key: capture(launch, origin) for key, launch in launchers.items()}

    def verify():
        for key, (graph, outputs) in graphs.items():
            for x in outputs:
                x.fill_(float("nan"))
            graph.replay()
            check_outputs(outputs, source if key == "A" else serial, names)
        return {key: True for key in graphs}

    with torch.cuda.stream(origin):
        before = verify()
        samples = measure(graphs, args.warmup, args.iters)
        after = verify()
    origin.synchronize()
    result = dict(entry, width=w, height=h, counts=counts, v8_vs_fp32=metrics,
                  local_bias_max_abs=bias_diff, verified_deform_sha256=digest)
    result["arms"] = {k: dict(samples_ms=s, median_ms=statistics.median(s),
                              before_exact=before[k], after_exact=after[k])
                      for k, s in samples.items()}
    return result


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Directory from dump_real_pairs.py")
    cli.add_argument("--json-out", type=Path, required=True)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    args = cli.parse_args()
    if min(args.warmup, args.iters) < 1 or args.json_out.exists():
        cli.error("Use positive replay counts and a new output path")
    manifest = (args.input / "manifest.json").read_bytes()
    meta = json.loads(manifest)
    frames = meta["frames"]
    if (meta["schema"] != SCHEMA or not frames or
            len({f["index"] for f in frames}) != len(frames) or
            any(f["next_index"] != f["index"]+1 or any(f["reference_max_abs"]) for f in frames)):
        raise ValueError("Expected distinct, source-validated consecutive pairs")
    model = meta["model"]
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    arch = ".".join(map(str, torch.cuda.get_device_capability()))
    report = dict(schema="fig3_real_v1", model=model, gaussians=meta["gaussians"],
                  iteration=meta["iteration"], input_sha256=hashlib.sha256(manifest).hexdigest(),
                  config=dict(legacy=LEGACY, persistent=VARIANTS[model], early_stop=0,
                              warmup=args.warmup, iters=args.iters),
                  device=torch.cuda.get_device_name(), torch=torch.__version__, sm=arch,
                  cuda=torch.version.cuda, commit=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), frames=[])
    extensions = load_extension(LEGACY), load_coloc_extension(VARIANTS[model])
    common = checked_load(args.input / "common.pt", meta["common_sha256"])
    base = [x.cuda() for x in common["base"]]
    if len(base[0]) != meta["gaussians"]:
        raise ValueError("Unexpected Gaussian count")
    weights = {k: v.cuda() for k, v in common["weights"].items()}
    spatial = spatial_features(base[0]) if model == "d3dgs" else None
    frame_biases = None
    bias_path = args.input / "frame_bias.pt"
    if model == "ed3dgs" and bias_path.is_file():
        frame_biases = torch.load(bias_path, map_location="cpu", weights_only=True)
        report["bias_sha256"] = hashlib.sha256(bias_path.read_bytes()).hexdigest()
    for entry in frames:
        print("Checking", model, entry["index"], flush=True)
        row = run_frame(args.input, meta, entry, base, weights, spatial, extensions, args,
                        frame_biases)
        report["frames"].append(row)
        print(entry["index"], {k: v["median_ms"] for k, v in row["arms"].items()},
              {k: v["max_abs"] for k, v in row["v8_vs_fp32"].items()}, flush=True)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with args.json_out.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved", args.json_out)


if __name__ == "__main__":
    main()
