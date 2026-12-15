"""Device-independent contracts for Fig. 3 end-to-end runs. No CUDA imports."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

MODELS = {
    "4dgs": ("4d", 14000, 111525, "deform_v8_m32_fp32"),
    "ed3dgs": ("e", 80000, 158431, "ed3dgs_fused_v8_dual_m64_fp16_d4_c6"),
    "d3dgs": ("d", 40000, 1663300, "d3dgs_fused_v8_m64_d8c"),
}
RASTER = "raster_v8_r8_b64"
STATIC = "fused_v8_static_r8_b64_m32_fp32"
NATIVE = "gsplat.rasterize_to_pixels"
PARENT = dict(A=None, B="A", C="B", D="C", E="D", F="D")
SCHEMA = "fig3.e2e.v1"


def groups(model, requested=None, pose=False):
    supported = ("CEF" if pose else "ABCDEF").removesuffix("F" if model != "4dgs" else "")
    if requested is None:
        return supported
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(supported):
        raise ValueError(f"Expected unique groups from {supported} for {model}. F requires static fusion.")
    return requested


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--model", choices=MODELS, default="4dgs")
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--camera", type=Path, required=True)
    cli.add_argument("--groups", help="Subset as one string, e.g. CEF")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prebuilt-gsplat", action="store_true",
                     help="Use an existing gsplat_cuda on PYTHONPATH")
    return cli


def write(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(payload + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def order(arms, round_index):
    i = round_index % len(arms)
    return arms[i:] + arms[:i]


def validate_trace(model, arm, indices, trace):
    """Compare the dispatch log, including edge calls, with the prescribed DAG."""
    groups(model, arm)
    if len(arm) != 1 or not indices or trace["fallbacks"]:
        raise ValueError("Missing sequence or unexpected fallback")
    main, worker = trace["streams"]
    if main == worker:
        raise ValueError("Streams alias")
    prefix = {"4dgs": "hexplane.graph", "ed3dgs": "temporal", "d3dgs": "encoding"}[model]
    deform = "torch.fp32" if arm == "A" else MODELS[model][3]
    raster = NATIVE if arm in "AB" else RASTER
    expected = []
    pairs = []
    for i, t in enumerate(indices):
        later = i + 1 < len(indices)
        if i == 0 or arm in "ABC":
            expected += [[i, t, prefix, main], [i, t, deform, main]]
        expected.append([i, t, "state", main])
        if later and arm in "DEF":
            nt = indices[i+1]
            expected.append([i+1, nt, prefix, worker])
            pairs.append([i, i+1])
            if arm == "E":
                expected.append([i+1, nt, deform, worker])
        expected.append([i, t, "project.sort", main])
        if later and arm == "F":
            expected.append([i, t, STATIC, main])
        else:
            expected.append([i, t, raster, main])
            if later and arm == "D":
                expected.append([i+1, nt, deform, main])
        expected.append([i, t, "output", main])
    if (trace["ops"] != expected or trace["pairs"] != pairs or
            trace["output_indices"] != list(indices)):
        raise ValueError(f"{arm}: invalid dispatch, streams, pairing or output order")
    return dict(outputs=len(indices), pairs=len(pairs), fallbacks=0,
                graph_replays=sum(op[2] == "hexplane.graph" for op in expected),
                static_calls=sum(op[2] == STATIC for op in expected))


def summarize(times):
    rows = {}
    for arm, series in times.items():
        ms = statistics.median(series)
        parent = PARENT[arm]
        prev = statistics.median(times[parent]) if parent in times else None
        rows[arm] = dict(ms=ms, fps=1000/ms, parent=parent,
                         saved_ms=prev-ms if prev else None,
                         step_speedup=prev/ms if prev else None,
                         speedup_vs_A=statistics.median(times["A"])/ms if "A" in times else None)
    return rows
