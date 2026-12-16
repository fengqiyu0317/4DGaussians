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
PARENT = dict(A=None, B="A", C="B", D="C", E="D", F="D", G="D")
SCHEMA = "fig3.e2e.v1"


def sequence_length(meta):
    return 20 if meta.get("dataset") == "dnerf" else 50


def dynamic_config(model, profile, precision=None, dnerf=False):
    """Guide §3. Keep the launch ABI and the exact choice together in each report."""
    if profile not in ("orin", "thor") or model not in MODELS:
        raise ValueError("Unknown G profile or model")
    orin = profile == "orin"
    launch = dict(blocks=0, mode=2, profile=False)
    solo = MODELS[model][3]
    if model == "4dgs":
        precision = precision or "fp32"
        if precision not in ("fp32", "fp16"):
            raise ValueError("Unsupported 4DGS backbone precision")
        solo = f"deform_v8_m64_{precision}"
        variant = ("fused_v8_pers_r8_b32_m64_fp32_c4" if precision == "fp32" else
                   f"fused_v8_pers_r8_b64_m64_fp16_c{3 if orin else 4}")
        launch["candidate_aware"] = False
    else:
        if precision is not None:
            raise ValueError("--g-4d-precision only applies to 4dgs")
        if model == "ed3dgs":
            variant = f"ed3dgs_coloc_v8_r4_b32_m64_fp16_c{5 if orin else 6}"
        else:
            variant = f"d3dgs_coloc_v8_r4_b32_m64_d8c_c{2 if orin else 3}"
        launch.update(early_stop_mode=3 if model == "d3dgs" and orin else 0,
                      min_stop_tiles=0, verify_counts=False)
    if dnerf:
        if model not in ("4dgs", "ed3dgs") or precision == "fp16":
            raise ValueError("Unsupported D-NeRF model or precision")
        variant, solo = "dnerf_"+variant, "dnerf_"+solo
    return dict(profile=profile, variant=variant, solo=solo, raster=RASTER,
                backbone_4d=precision, launch=launch)


def ed3dgs_static_config(profile, dnerf=False, *, verify_tiles=False):
    """One F schedule with the same device-specific launch bounds as E-D3DGS G."""
    if profile not in ("orin", "thor"):
        raise ValueError("Unknown E-D3DGS F profile")
    prefix = "dnerf_" if dnerf else ""
    variant = f"ed3dgs_coloc_v8_static_r4_b32_m64_fp16_c{5 if profile == 'orin' else 6}"
    return dict(profile=profile, variant=prefix+variant, solo=prefix+MODELS["ed3dgs"][3],
                raster=RASTER, candidate_aware=True,
                launch=dict(blocks=0, mode=2, early_stop_mode=0, min_stop_tiles=0,
                            profile=False, verify_counts=verify_tiles))


def static_tile_counts(meta):
    raster = ((meta["width"]+15)//16) * ((meta["height"]+15)//16)
    return [raster, (meta["gaussians"]+63)//64]


def groups(model, requested=None, pose=False):
    supported = "CEFG" if pose else "ABCDEFG"
    if model not in ("4dgs", "ed3dgs"):
        supported = supported.replace("F", "")
    if requested is None:
        return supported
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(supported):
        raise ValueError(f"Expected unique groups from {supported} for {model}. F requires static fusion.")
    return requested


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--model", choices=MODELS, default="4dgs")
    cli.add_argument("--dataset", choices=("n3dv", "dnerf"), default="n3dv")
    cli.add_argument("--scene", default="flame_steak")
    cli.add_argument("--gaussians", type=int, help="Expected checkpoint size for other scenes")
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--camera", type=Path, required=True)
    cli.add_argument("--groups", help="Subset as one string, e.g. DEG")
    cli.add_argument("--g-profile", choices=("auto", "thor", "orin"), default="auto",
                     help="Device preset for G and E-D3DGS F, auto selects by device capability")
    cli.add_argument("--g-4d-precision", choices=("fp32", "fp16"),
                     help="G only, 4DGS backbone precision (default fp32)")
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


def validate_trace(model, arm, indices, trace, *, verify_tiles=False):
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
    static = STATIC
    if arm == "F" and model == "ed3dgs":
        config = trace.get("static", {})
        dnerf = config.get("variant", "").startswith("dnerf_")
        if config != ed3dgs_static_config(config.get("profile"), dnerf, verify_tiles=verify_tiles):
            raise ValueError("E-D3DGS F kernel or launch arguments differ from the static preset")
        static, deform = config["variant"], config["solo"]
        if verify_tiles and len(trace.get("tile_visits", [])) != len(indices)-1:
            raise ValueError("Missing static tile coverage")
        if not verify_tiles and "tile_visits" in trace:
            raise ValueError("Unexpected tile verification during a regular launch")
    elif model == "ed3dgs" and arm in "BCDE" and trace.get("geometry"):
        deform = "dnerf_" + deform
    if arm == "G":
        config = trace.get("dynamic", {})
        dnerf = config.get("variant", "").startswith("dnerf_")
        if config != dynamic_config(model, config.get("profile"), config.get("backbone_4d"), dnerf):
            raise ValueError("G kernel or launch parameters differ from the requested preset")
        deform = config["solo"]
    expected = []
    pairs = []
    for i, t in enumerate(indices):
        later = i + 1 < len(indices)
        if i == 0 or arm in "ABC":
            expected += [[i, t, prefix, main], [i, t, deform, main]]
        expected.append([i, t, "state", main])
        if later and arm in "DEFG":
            nt = indices[i+1]
            expected.append([i+1, nt, prefix, worker])
            pairs.append([i, i+1])
            if arm == "E":
                expected.append([i+1, nt, deform, worker])
        expected.append([i, t, "project.sort", main])
        if later and arm in "FG":
            expected.append([i, t, static if arm == "F" else config["variant"], main])
        else:
            expected.append([i, t, raster, main])
            if later and arm == "D":
                expected.append([i+1, nt, deform, main])
        expected.append([i, t, "output", main])
    if (trace["ops"] != expected or trace["pairs"] != pairs or
            trace["output_indices"] != list(indices)):
        raise ValueError(f"{arm}: invalid dispatch, streams, pairing or output order")
    counts = dict(outputs=len(indices), pairs=len(pairs), fallbacks=0,
                  graph_replays=sum(op[2] == "hexplane.graph" for op in expected),
                  static_calls=sum(op[2] == static for op in expected))
    if arm == "G":
        counts["dynamic_calls"] = sum(op[2] == config["variant"] for op in trace["ops"])
    return counts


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
        if arm == "G":
            for ref in ("E", "F"):
                if ref in times:
                    rows[arm][f"speedup_vs_{ref}"] = statistics.median(times[ref])/ms
    return rows
