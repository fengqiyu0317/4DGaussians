"""Fig. 3: time one prepared Raster(t) + Deform(t+1) pair per CUDA Graph replay."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import torch

from loader import load_extension
from summarize_fig3 import ARMS, OUTPUTS, SCHEMA, write_csv

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "inputs/flame_steak_cam00_5f.pt"
# The backbone stays FP32. The five heads use the same packed FP16 weights
# and FP32 accumulation across all six arms.
LEGACY = "tensor_v7_ca_wide"
STATIC = "fused_v8_static_r8_b64_m32_fp32"
PERSISTENT = "fused_v8_pers_r8_b64_m32_fp32"


def snapshot(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)
    if data["schema"] != "gsplat_ca_bench_snapshot_v1" or not data["frames"]:
        raise ValueError("Expected a non-empty dump_inputs.py v1 snapshot")
    n = data["gaussians"]
    if n <= 0 or len(data["mlp_weights"]) != 6:
        raise ValueError("Invalid Gaussian count or packed MLP weights")
    seen = set()
    for f in data["frames"]:
        idx = f["index"]
        if idx in seen or f["next_index"] != idx + 1:
            raise ValueError(f"Invalid or duplicate frame pair at {idx}")
        seen.add(idx)
        if tuple(f["deform_features"].shape) != (n, 32) or len(f["raster"]) != 7:
            raise ValueError(f"Incompatible 4DGS inputs at frame {idx}")
        # Reject out-of-bounds indices before handing input tensors to raw CUDA kernels.
        means, _, _, _, offsets, ids, _ = f["raster"]
        flat = offsets.flatten()
        if (not flat.numel() or flat[0] != 0 or flat[-1] > ids.numel()
                or (flat[1:] < flat[:-1]).any()
                or (ids.numel() and (ids.min() < 0 or ids.max() >= means.shape[1]))):
            raise ValueError(f"Invalid raster tile ranges or IDs at frame {idx}")
    return data, digest.hexdigest()


def checked_outputs(actual, reference, label):
    if len(actual) != len(OUTPUTS) or len(reference) != len(OUTPUTS):
        raise ValueError(f"{label}: expected RGB+D and five deformation heads")
    metrics = {}
    for name, x, ref in zip(OUTPUTS, actual, reference):
        if x.shape != ref.shape or x.dtype != ref.dtype or x.dtype != torch.float32:
            raise ValueError(f"{label}/{name}: unexpected shape or dtype")
        if not torch.isfinite(x).all().item() or not torch.isfinite(ref).all().item():
            raise ArithmeticError(f"{label}/{name}: non-finite or unwritten output")
        exact = torch.equal(x.view(torch.int32), ref.view(torch.int32))
        peak = (x - ref).abs().max().item()
        if not exact:
            raise ArithmeticError(f"{label}/{name}: bit mismatch vs v7, max_abs={peak}")
        metrics[name] = {"max_abs": peak, "bit_exact": exact}
    return metrics


def make_launchers(extensions, raster, mlp, width, height, candidate_aware, worker):
    legacy, static, persistent = extensions

    def separate(raster_ext, deform_ext):
        image = raster_ext.raster_forward(raster, width, height)[0]
        return (image, *deform_ext.mlp_forward(mlp, 0))

    def pair(ext, mode):
        out = ext.forward(raster, mlp, width, height, 0, mode, False, candidate_aware)
        return (out[0], *out[3:8])

    def dual():
        # Fork BEFORE either leaf. Capture a join back to the graph's origin
        # stream, so the stop event can never precede either kernel's completion.
        origin = torch.cuda.current_stream()
        worker.wait_stream(origin)
        with torch.cuda.stream(worker):
            heads = static.mlp_forward(mlp, 0)
        image = static.raster_forward(raster, width, height)[0]
        origin.wait_stream(worker)
        return (image, *heads)

    launchers = {
        "A": lambda: pair(legacy, 3),
        "B": lambda: separate(legacy, static),
        "C": lambda: pair(static, 3),
        "D": dual,
        "E": lambda: pair(static, 2),
        "F": lambda: pair(persistent, 2),
    }
    return separate(legacy, legacy), launchers


def capture(launch, stream):
    # Initialize extension caches, occupancy queries and persistent cursors
    # outside capture. Each arm owns its graph memory pool and live outputs.
    with torch.cuda.stream(stream):
        for _ in range(3):
            launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = launch()
    return graph, outputs


def verify(graphs, reference, frame_index):
    checks = {}
    for arm, (graph, outputs) in graphs.items():
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        checks[arm] = checked_outputs(outputs, reference, f"frame {frame_index} arm {arm}")
    return checks


def measure(graphs, warmup, iters):
    # Rotate the first arm to limit ordering bias. Pre-initialize event handles.
    order = list(graphs)
    events = {k: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(iters)] for k in order}
    for pairs in events.values():
        for start, stop in pairs:
            start.record()
            stop.record()
    for _ in range(warmup):
        for graph, _ in graphs.values():
            graph.replay()
    torch.cuda.current_stream().synchronize()
    for i in range(iters):
        for arm in order:
            start, stop = events[arm][i]
            start.record()
            graphs[arm][0].replay()
            stop.record()
        order = order[1:] + order[:1]
    torch.cuda.current_stream().synchronize()
    samples = {k: [a.elapsed_time(b) for a, b in pairs] for k, pairs in events.items()}
    if not all(math.isfinite(ms) and ms > 0 for seq in samples.values() for ms in seq):
        raise ValueError("Invalid CUDA event durations")
    return samples


def run_frame(frame, weights, extensions, config):
    raster = [v.cuda() for v in frame["raster"]]
    mlp = [frame["deform_features"].cuda(), *weights]
    origin, worker = torch.cuda.Stream(), torch.cuda.Stream()
    # Retain inputs, output tensors, both streams and all graphs to the last join.
    reference, launchers = make_launchers(
        extensions, raster, mlp, frame["width"], frame["height"],
        config["candidate_aware"], worker,
    )
    torch.cuda.synchronize()
    graphs = {arm: capture(launchers[arm], origin) for arm in ARMS}
    idx = frame["index"]
    with torch.cuda.stream(origin):
        before = verify(graphs, reference, idx)
        samples = measure(graphs, config["warmup"], config["iters"])
        after = verify(graphs, reference, idx)
    origin.synchronize()
    result = {k: frame[k] for k in ("index", "next_index", "width", "height")}
    result["arms"] = {
        arm: {"samples_ms": seq, "median_ms": statistics.median(seq),
              "before": before[arm], "after": after[arm]}
        for arm, seq in samples.items()
    }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    cli.add_argument("--warmup", type=int, default=10)
    cli.add_argument("--iters", type=int, default=50)
    cli.add_argument("--candidate-aware", action=argparse.BooleanOptionalAction, default=True,
                     help="Enable candidate-aware pairing for static arm E")
    cli.add_argument("--json-out", type=Path)
    cli.add_argument("--csv-out", type=Path)
    opts = cli.parse_args()
    if opts.warmup < 1 or opts.iters < 1:
        cli.error("warmup and iters must be positive")
    if not opts.input.is_file():
        cli.error(f"Missing snapshot: {opts.input}")
    data, digest = snapshot(opts.input)
    torch.cuda.set_device(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"{major}.{minor}"
    if os.getenv("TORCH_CUDA_ARCH_LIST", arch) != arch:
        cli.error(f"Expected TORCH_CUDA_ARCH_LIST={arch} for visible device 0")
    default_path = ROOT / ".cache" / "fig3" / f"sm_{major}{minor}.json"
    json_out = opts.json_out or default_path
    csv_out = opts.csv_out or json_out.with_suffix(".csv")
    if len({p.resolve() for p in (opts.input, json_out, csv_out)}) != 3:
        cli.error("Input, JSON and CSV must be different paths")
    config = {
        "legacy": LEGACY, "static": STATIC, "persistent": PERSISTENT,
        "candidate_aware": opts.candidate_aware, "warmup": opts.warmup, "iters": opts.iters,
    }
    report = {
        "schema": SCHEMA, "config": config, "input_sha256": digest,
        "gaussians": data["gaussians"], "iteration": data["iteration"],
        "device": torch.cuda.get_device_name(0), "sm": arch, "torch": torch.__version__,
        "cuda": torch.version.cuda, "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "frames": [],
    }
    extensions = [load_extension(v) for v in (LEGACY, STATIC, PERSISTENT)]
    with torch.no_grad():
        weights = [v.cuda() for v in data["mlp_weights"]]
        for frame in data["frames"]:
            result = run_frame(frame, weights, extensions, config)
            report["frames"].append(result)
            print(frame["index"], {k: v["median_ms"] for k, v in result["arms"].items()})
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv([report], csv_out)
    print(f"Saved {json_out} and {csv_out}")


if __name__ == "__main__":
    main()
