"""Offline verification, waterfall and optical/ready latency summaries for Fig. 3."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct

from fig3_protocol import (MODELS, sequence_length, SCHEMA, ed3dgs_static_config, groups, order,
                           sha256, static_tile_counts, summarize, validate_trace, write)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trace_check(meta, arm, indices, trace, *, verification=False):
    ed_static = arm == "F" and meta["model"] == "ed3dgs"
    expected = validate_trace(meta["model"], arm, indices, trace,
                              verify_tiles=ed_static and verification)
    if ed_static:
        pipeline = meta["pipeline"]
        profile = trace["static"]["profile"]
        preset = ed3dgs_static_config(profile, meta["dataset"] == "dnerf")
        require(pipeline.get("static") == preset and pipeline.get("candidate_aware") is True and
                pipeline["fusion_by_arm"]["F"] == preset["variant"], "Inconsistent static preset")
        if pipeline.get("dynamic"):
            require(profile == pipeline["dynamic"]["profile"], "F and G device presets differ")
        if verification:
            require(trace.get("tile_visits") == [static_tile_counts(meta)] * (len(indices)-1),
                    "Incorrect static tile coverage")
    if arm == "G":
        pipeline = meta.get("pipeline", {})
        require(trace["dynamic"]["variant"].startswith("dnerf_") == (meta.get("dataset")=="dnerf"),
                "G kernel does not match dataset")
        require(pipeline.get("dynamic_scheduler") is True and
                trace["dynamic"] == pipeline.get("dynamic"), "Inconsistent G preset or precision")
    require(expected == trace["counts"], "Inconsistent frame, graph, pair or fallback counts")


def check_metrics(metric):
    for k in ("max_abs", "rmse"):
        require(math.isfinite(metric[k]) and metric[k] >= 0, "Invalid error metric")


def accuracy(report):
    result = {}
    model = report["meta"]["model"]
    for arm in report["groups"]:
        check = report["checks"][arm]
        frames = check["frames"]
        indices = list(range(len(frames)))
        require([r["frame"] for r in frames] == indices, "Wrong frame order")
        trace_check(report["meta"], arm, indices, check["trace"], verification=True)
        for row in frames:
            for data in (row, row["vs_fp32"]):
                require(len(data["heads"]) == (3 if model == "d3dgs" or report["meta"].get("dataset") == "dnerf" else 5), "Wrong head count")
                for metric in [data["rgb"], data["depth"], *data["heads"]]:
                    check_metrics(metric)
            require(all(m["max_abs"] == 0 for m in row["heads"]), "Residual mismatch")
        result[arm] = dict(outputs=len(frames), **{
            key: max(row[key]["max_abs"] for row in frames) for key in ("rgb", "depth")},
            vs_fp32={key: max(row["vs_fp32"][key]["max_abs"] for row in frames)
                     for key in ("rgb", "depth")})
    return result


def waterfall(report):
    arms = report["groups"]
    checks = accuracy(report)
    length = sequence_length(report["meta"])
    require(all(c["outputs"] == length for c in checks.values()), "Incomplete verification")
    require(len(report["rounds"]) == 6 and report["warmup"] > 0, "Missing warmup or trials")
    times = {k: [] for k in arms}
    for i, trials in enumerate(report["rounds"]):
        require([r["arm"] for r in trials] == list(order(arms, i)), "Wrong trial rotation")
        for trial in trials:
            arm, ns = trial["arm"], trial["total_ns"]
            require(type(ns) is int and ns > 0, "Invalid sequence duration")
            trace_check(report["meta"], arm, list(range(length)), trial["trace"])
            times[arm].append(ns/(length*1e6))
    return dict(waterfall=[k for k in "ABCDF" if k in arms], dual_control="E" if "E" in arms else None,
                dynamic_control="G" if "G" in arms else None,
                checks=checks, ms_per_frame=times, results=summarize(times))


def percentile(values, q):
    values = sorted(values)
    index = (len(values)-1)*q
    left = int(index)
    return values[left]+(index-left)*(values[math.ceil(index)]-values[left])


def distribution(values):
    return {f"p{p}_ms": percentile(values, p/100) for p in (50, 95, 99)}


def optical_rows(report, path, anchors):
    require(report["kind"] == "pose" and report["display"], "Optical import requires a display run")
    # Two hardware sync edges bracketing the entire sensor acquisition.
    # Fractions avoid losing ns in absolute timestamps from an independent clock.
    if anchors:
        (s0, h0), (s1, h1) = anchors
        require(0 <= s0 < s1 and 0 <= h0 < h1, "Clock anchors must increase")
    events = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            require(row["run_id"] == report["run_id"], "Wrong optical capture ID")
            key = row["arm"], int(row["sample"])
            require(key not in events, "Duplicate optical event")
            ns = int(row["sensor_ns"])
            if anchors:
                require(s0 <= ns <= s1, "Optical sample outside clock calibration interval")
                ns = h0 + round(Fraction((ns-s0)*(h1-h0), s1-s0))
            events[key] = (ns, int(row["level"]))
    require(events, "Empty optical capture")
    return events


def pose(report, optical=None, anchors=None, same_clock=False):
    timed = report["kind"] == "pose"
    require(report["queue_depth"] == 1 and report["clock"] == "perf_counter_ns", "Wrong pose clock or queue")
    require(not optical or (bool(anchors) != same_clock), "Declare exactly one clock mapping")
    require(not anchors or len(anchors) == 2, "Need two (sensor_ns, host_ns) sync edges")
    require(optical or not (anchors or same_clock), "Clock mapping needs an optical capture")
    events = optical_rows(report, optical, anchors) if optical else {}
    expected = []
    for i, view in enumerate(report["views"]):
        matrix = [x for row in view["matrix"][0] for x in row]
        require(len(matrix) == 16 and all(math.isfinite(x) for x in matrix), "Invalid view")
        digest = hashlib.sha256(struct.pack("<16f", *matrix)).hexdigest()
        require(i+1 == view["id"] and digest == view["sha256"], "Invalid target pose")
        expected.append(digest)
    n = len(expected)
    length = sequence_length(report["meta"])
    require(2 <= n <= 300 and len(set(expected)) == n, "Missing or repeated target matrices")
    require(set(report["groups"]) == set(report["trials"]), "Missing pose group")
    result, previous = {}, -1
    for arm in report["groups"]:
        trial = report["trials"][arm]
        fixed = trial["fixed"]
        require(fixed["views"] == [1, 2, 1] and fixed["max_rgb_gap"] > 1e-4, "Fixed-time check failed")
        trace_check(report["meta"], arm, [0]*3, fixed["trace"])
        trace_check(report["meta"], arm, [i % length for i in range(n)], trial["trace"])
        require(len(trial["samples"]) == n, "Missing pose samples")
        ready, photons, times, aligned = [], [], [], []
        last_light = -1
        for i, row in enumerate(trial["samples"]):
            require(row["expected_id"] == row["actual_id"] == i+1 and row["frame"] == i % length and
                    row["actual_view_sha256"] == expected[i], "Incorrect pose or time index")
            if report.get("dual_reference"):
                require(row["v8_exact"] and row["native"]["exact"], "Pose reference mismatch")
                for key in ("rgb", "depth"):
                    check_metrics(row["native"][key])
                    require(row["native"][key]["max_abs"] == 0, "Native pose mismatch")
            for key in ("rgb", "depth"):
                check_metrics(row[key])
                require(row[key]["max_abs"] == 0, "Output differs from same-time serial reference")
            if not timed:
                continue
            start, end = row["injected_ns"], row["ready_ns"]
            require(type(start) is int and type(end) is int and previous < start <= end, "Invalid queue or clock")
            ready.append((end-start)/1e6)
            times.append(start)
            previous = end
            aligned.append(dict(sample=i+1, expected_id=row["expected_id"],
                                actual_id=row["actual_id"], injected_ns=start, ready_ns=end))
            if report["display"]:
                require(row["submit_ns"] >= end and row["level"] == 1-i%2, "Invalid marker submission")
                previous = row["submit_ns"]
            if optical:
                event = events.pop((arm, i+1), None)
                require(event is not None, "Missing optical event")
                light, level = event
                require(level == row["level"] and light >= previous and light > last_light,
                        "Wrong optical polarity, order or clock mapping")
                last_light = light
                aligned[-1]["photon_ns"] = light
                photons.append((light-start)/1e6)
        result[arm] = dict(samples=n, pose_mismatches=0)
        if timed:
            result[arm]["aligned"] = aligned
            result[arm]["Pose-to-Render-Ready"] = distribution(ready)
            result[arm]["injection_intervals"] = distribution([(b-a)/1e6 for a,b in zip(times,times[1:])])
        if photons:
            result[arm]["Pose-to-Photon"] = distribution(photons)
    require(not events, "Unmatched optical events")
    if optical:
        return dict(results=result, optical_sha256=sha256(optical), clock_anchors=anchors,
                    same_clock=same_clock)
    return dict(results=result)


def analyze(report, optical=None, anchors=None, same_clock=False):
    require(report["schema"] == SCHEMA, "Wrong schema (operator snapshots use different groups)")
    kind, meta = report["kind"], report["meta"]
    require(kind in ("throughput", "verification", "pose", "pose_check"), "Unknown run type")
    require(meta["model"] in MODELS and meta["tf32"] is False, "Unexpected precision or model")
    groups(meta["model"], report["groups"], pose=kind.startswith("pose"))
    if kind.startswith("pose"):
        return pose(report, optical, anchors, same_clock)
    require(not (optical or anchors or same_clock), "Optical arguments require a timed display run")
    return waterfall(report) if kind == "throughput" else dict(checks=accuracy(report))


def sheet_rows(report, summary):
    """Columns for the template's throughput or raw pose tabs, in milliseconds."""
    if report["kind"] == "throughput":
        yield ["group", "change", *[f"round_{i}" for i in range(1,7)], "median_ms",
               "range_ms", "max_rgb_vs_fp32", "fallbacks", "path_verified"]
        names = dict(zip("ABCDEFG", ("native", "v8 deform", "v8 raster", "prefix overlap",
                                      "dual stream", "static fusion", "persistent fusion")))
        for arm in names:
            if arm in report["groups"]:
                values = summary["ms_per_frame"][arm]
                yield [arm, names[arm], *values, summary["results"][arm]["ms"],
                       max(values)-min(values), summary["checks"][arm]["vs_fp32"]["rgb"],
                       sum(t["trace"]["counts"]["fallbacks"] for r in report["rounds"]
                           for t in r if t["arm"] == arm), True]
    elif report["kind"] == "pose":
        yield ["group", "sample", "expected", "actual", "inject_ms", "ready_ms",
               "photon_ms", "to_ready_ms", "to_photon_ms", "mismatch"]
        t0 = min(r["aligned"][0]["injected_ns"] for r in summary["results"].values())
        for arm in "CEFG":
            if arm not in report["groups"]:
                continue
            for sample in summary["results"][arm]["aligned"]:
                start, end = sample["injected_ns"], sample["ready_ns"]
                light = sample.get("photon_ns")
                yield [arm, sample["sample"], sample["expected_id"], sample["actual_id"],
                       (start-t0)/1e6, (end-t0)/1e6, (light-t0)/1e6 if light else None,
                       (end-start)/1e6, (light-start)/1e6 if light else None, 0]
    else:
        raise ValueError("Verification-only records cannot populate measurement tabs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--csv-out", type=Path, help="Template columns for timed runs")
    cli.add_argument("--optical", type=Path)
    cli.add_argument("--same-clock", action="store_true")
    cli.add_argument("--anchor", type=int, nargs=2, action="append",
                     metavar=("SENSOR_NS", "HOST_NS"))
    args = cli.parse_args()
    report = json.loads(args.input.read_text())
    summary = analyze(report, args.optical, args.anchor, args.same_clock)
    if args.csv_out:
        if args.out.exists() or args.csv_out.resolve() == args.out.resolve():
            cli.error("Use separate new JSON and CSV output paths")
        rows = list(sheet_rows(report, summary))
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("x", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
    write(args.out, dict(kind=report["kind"], meta=report["meta"],
                         source_sha256=sha256(args.input), **summary))
    for data in summary.get("results", {}).values():
        data.pop("aligned", None)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
