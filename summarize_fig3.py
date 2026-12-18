"""Validate Fig. 3 CUDA Graph reports and export frame-pair and aggregate CSV rows."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

SCHEMA = "gsplat-ca-bench.fig3.v1"
# The two concurrency alternatives D and E share the same serial reference.
ARMS = {
    "A": ("v7_serial", None),
    "B": ("v7_raster_v8_deform", "A"),
    "C": ("v8_serial", "B"),
    "D": ("v8_dual_stream", "C"),
    "E": ("v8_static", "C"),
    "F": ("v8_persistent", "E"),
}
OUTPUTS = ("rgbd", "d_xyz", "d_scale", "d_rot", "d_opacity", "d_sh")


def report_rows(report):
    if report["schema"] != SCHEMA or not report["frames"]:
        raise ValueError("Expected a non-empty Fig. 3 report")
    config = report["config"]
    common = {
        "device": report["device"], "sm": report["sm"], "commit": report["commit"],
        "input_sha256": report["input_sha256"], "gaussians": report["gaussians"],
        "legacy": config["legacy"], "static": config["static"],
        "persistent": config["persistent"], "candidate_aware": config["candidate_aware"],
        "warmup": config["warmup"], "iters": config["iters"],
    }
    times = {arm: [] for arm in ARMS}

    def rows_for_pair(pair, values):
        for arm, (name, base) in ARMS.items():
            ms = values[arm]
            yield {
                **common, "frame_pair": pair, "arm": arm, "execution": name,
                "median_ms": ms, "reference": base or "",
                "saved_ms": values[base] - ms if base else "",
                "step_speedup": values[base] / ms if base else "",
                "speedup_vs_A": values["A"] / ms,
                "speedup_vs_C": values["C"] / ms,
                "speedup_vs_D": values["D"] / ms,
            }

    seen = set()
    for frame in report["frames"]:
        pair = f"{frame['index']}->{frame['next_index']}"
        if pair in seen or set(frame["arms"]) != set(ARMS):
            raise ValueError(f"Duplicate or incomplete frame pair {pair}")
        seen.add(pair)
        for arm, result in frame["arms"].items():
            samples = result["samples_ms"]
            if (not samples or len(samples) != config["iters"]
                    or not all(math.isfinite(x) and x > 0 for x in samples)):
                raise ValueError(f"{pair} {arm}: invalid CUDA time series")
            for key in ("before", "after"):
                checks = result[key]
                if set(checks) != set(OUTPUTS) or not all(
                    c["bit_exact"] is True and c["max_abs"] == 0 for c in checks.values()
                ):
                    raise ValueError(f"{pair} {arm}: invalid {key} verification")
            times[arm].append(median(samples))
        yield from rows_for_pair(pair, {k: v[-1] for k, v in times.items()})
    yield from rows_for_pair("all_median", {k: median(v) for k, v in times.items()})


def write_csv(reports, path):
    rows = []
    first = None
    for report in reports:
        signature = (
            report["input_sha256"], report["config"], report["gaussians"],
            [(f["index"], f["next_index"], f["width"], f["height"]) for f in report["frames"]],
        )
        if first is not None and signature != first:
            raise ValueError("Use the same input, frame pairs and settings across devices")
        first = signature
        rows.extend(report_rows(report))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--csv-out", required=True, type=Path)
    args = parser.parse_args()
    if args.csv_out.resolve() in {p.resolve() for p in args.reports}:
        parser.error("The CSV output must differ from input reports")
    write_csv([json.loads(p.read_text(encoding="utf-8")) for p in args.reports], args.csv_out)


if __name__ == "__main__":
    main()
