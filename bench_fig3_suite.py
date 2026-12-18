"""Verified G sequences and optional dual-reference pose capture from a local input manifest."""
import argparse
import gc
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
import uuid

import torch

from bench_fig3_e2e import run
from bench_pose_latency import capture, digest, fixed_check, trajectory
from fig3_adapter import Adapter
from fig3_protocol import SCHEMA, sequence_length, write
from fig3_renderer import Renderer
from summarize_fig3_e2e import analyze


def inputs(case, staged):
    dataset, scene, model = case["key"].split("/")
    if (dataset not in ("n3dv", "dnerf") or model not in ("4dgs", "ed3dgs")
            or not scene.replace("_", "").isalnum()):
        raise ValueError("Unexpected case key")
    files = case["files"]
    root = staged / case["key"] if staged else Path(files["cfg_args"][0]).parent
    cam = root/"camera.json" if staged else Path(files["camera.json"][0])
    return SimpleNamespace(dataset=dataset, scene=scene, model=model, groups="G",
                           checkpoint=root, camera=cam, gaussians=case["gaussians"], prebuilt_gsplat=True)


def audit_pose(renderer, out):
    a = renderer.a
    count, seed, shift, period_ms = 300, 731, .04, 33.333
    poses, mapping = trajectory(a.view_cpu, count, seed, shift)
    indices = [i % sequence_length(a.meta) for i in range(count)]
    fixed = fixed_check(renderer, "G", poses, mapping)
    trial = capture(renderer, "G", indices, poses, mapping, None, round(period_ms*1e6), False, audit=True)
    rows = trial["samples"]
    flags = dict(v8_mismatches=[r["expected_id"] for r in rows if not r["v8_exact"]],
                 native_mismatches=[r["expected_id"] for r in rows if not r["native"]["exact"]])
    print("Pose audit", flags, flush=True)
    write(out, dict(schema=SCHEMA, kind="pose", run_id=uuid.uuid4().hex, meta=a.meta, groups="G",
                    dual_reference=True, **flags, period_ms=period_ms, queue_depth=1, display=False,
                    seed=seed, shift=shift, views=[dict(id=i+1, matrix=p.tolist(), sha256=digest(p))
                                                 for i,p in enumerate(poses)],
                    clock="perf_counter_ns", sync="CUDA Event.synchronize after RGB+D",
                    trials={"G":dict(fixed=fixed, **trial)}))


@torch.no_grad()
def measure(case, args):
    spec = inputs(case, args.staged)
    root = args.out / case["key"]
    perf, pose = root/"throughput.json", root/"pose.json"
    renderer = Renderer(Adapter(spec), "G")
    meta = renderer.a.meta
    folder = f"point_cloud/iteration_{case['iteration']}/"
    paths = dict(camera="camera.json", config="cfg_args", weights=folder+"deformation.pth",
                 cloud=folder+"point_cloud.ply")
    if meta["iteration"] != case["iteration"] or meta["sha256"] != {
            k: case["files"][path][2] for k, path in paths.items()}:
        raise ValueError("Input manifest does not match the checkpoint and camera")
    for record in (perf, pose):
        if record.exists():
            previous = json.loads(record.read_text())
            old = previous["meta"]
            for key in ("model", "scene", "sha256", "device", "pipeline", "iteration", "gaussians"):
                if old[key] != meta[key]:
                    raise ValueError(f"Cannot resume with a different {key}")
            if previous["groups"] != "G":
                raise ValueError("Expected group G")
            analyze(previous)
    if not perf.exists():
        run(renderer, "G", 1, perf)
    print("Throughput", analyze(json.loads(perf.read_text()))["results"]["G"], flush=True)
    if not pose.exists():
        audit_pose(renderer, pose)
    print("Ready", analyze(json.loads(pose.read_text()))["results"]["G"]["Pose-to-Render-Ready"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--staged", type=Path, help="Root with local copies under dataset/scene/model/")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", help="Subset of dataset/scene/model keys")
    args = cli.parse_args()
    cases = json.loads(args.manifest.read_text())
    keys = [case["key"] for case in cases]
    if not cases or len(set(keys)) != len(keys) or set(args.cases or []) - set(keys):
        cli.error("Empty, duplicated or unknown cases")
    failed = []
    for case in cases:
        key = case["key"]
        if args.cases and key not in args.cases:
            continue
        print(time.strftime("%T"), "START", key, flush=True)
        try:
            measure(case, args)
            print(time.strftime("%T"), "PASS", key, flush=True)
        except Exception:
            traceback.print_exc()
            print(time.strftime("%T"), "REVIEW", key, flush=True)
            failed.append(key)
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Needs review: {failed}")


if __name__ == "__main__":
    main()
