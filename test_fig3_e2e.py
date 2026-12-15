"""Offline protocol tests with dispatch records only. No PyTorch or GPU required."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import struct
import unittest

from fig3_protocol import (MODELS, NATIVE, RASTER, SCHEMA, STATIC, groups, order,
                           summarize, validate_trace)
from summarize_fig3_e2e import analyze, distribution, sheet_rows


def trace(arm, indices):
    ops, pairs = [], []
    for i, t in enumerate(indices):
        def add(offset, name, stream=0):
            ops.append([i+offset, indices[i+offset], name, stream])
        deform = "torch.fp32" if arm == "A" else MODELS["4dgs"][3]
        if not i or arm in "ABC":
            add(0, "hexplane.graph")
            add(0, deform)
        add(0, "state")
        pair = arm in "DEF" and i+1 < len(indices)
        if pair:
            pairs.append([i, i+1])
            add(1, "hexplane.graph", 1)
            if arm == "E":
                add(1, deform, 1)
        add(0, "project.sort")
        add(0, STATIC if pair and arm == "F" else (NATIVE if arm in "AB" else RASTER))
        if arm == "D" and pair:
            add(1, deform)
        add(0, "output")
    record = dict(ops=ops, pairs=pairs, output_indices=indices, streams=[0, 1], fallbacks=[])
    record["counts"] = validate_trace("4dgs", arm, indices, record)
    return record


def metric():
    return dict(max_abs=0., rmse=0.)


def pose_fixture():
    fixed = dict(views=[1, 2, 1], max_rgb_gap=.5, trace=trace("C", [0,0,0]))
    views, samples = [], []
    for i in range(2):
        data = [float(k % 5 == 0) for k in range(16)]
        data[3] = .25*i
        sha = hashlib.sha256(struct.pack("<16f", *data)).hexdigest()
        views.append(dict(id=i+1, matrix=[[data[j:j+4] for j in range(0,16,4)]], sha256=sha))
        samples.append(dict(frame=i, expected_id=i+1, actual_id=i+1, actual_view_sha256=sha,
                            rgb=metric(), depth=metric(), injected_ns=100+i*1000,
                            ready_ns=200+i*1000, submit_ns=250+i*1000, level=1-i))
    trial = dict(fixed=fixed, samples=samples, trace=trace("C", [0, 1]))
    return dict(schema=SCHEMA, meta=dict(model="4dgs", tf32=False), kind="pose", run_id="trial",
                queue_depth=1, clock="perf_counter_ns", display=True, groups="C", views=views,
                trials={"C":trial})


class TestFig3(unittest.TestCase):
    def test_group_contract(self):
        self.assertEqual(groups("4dgs"), "ABCDEF")
        for model in ("ed3dgs", "d3dgs"):
            self.assertEqual(groups(model, pose=True), "CE")
            with self.assertRaises(ValueError):
                groups(model, "F")
        for bad in ("", "AA", "G"):
            with self.assertRaises(ValueError):
                groups("4dgs", bad)

    def test_edge_calls_and_counters(self):
        for n in (1, 2, 50):
            indices = list(range(n))
            for arm in "ABCDEF":
                log = trace(arm, indices)
                self.assertEqual(log["counts"]["pairs"], n-1 if arm in "DEF" else 0)
                self.assertEqual(log["counts"]["static_calls"], n-1 if arm=="F" else 0)
                self.assertEqual(log["counts"]["graph_replays"], n)
                self.assertEqual(log["counts"]["outputs"], n)
                self.assertEqual(log["ops"][-2][2], NATIVE if arm in "AB" else RASTER)

    def test_reject_bad_paths(self):
        for key in ("stream", "fusion", "fallback", "order", "pair"):
            arm = "E" if key=="stream" else "F"
            log = trace(arm, [0,1])
            if key=="stream":
                log["ops"][4][-1] = 0
            elif key=="fusion":
                log["ops"][5][2] = "persistent"
            elif key=="fallback":
                log["fallbacks"].append("test")
            elif key=="order":
                log["output_indices"] = [1,0]
            else:
                log["pairs"].clear()
            with self.assertRaises(ValueError):
                validate_trace("4dgs", arm, [0,1], log)

    def test_waterfall_and_six_rounds(self):
        arms = "ABCDEF"
        times = dict(zip(arms, [20,16,14,12,9,8]))
        seq = list(range(50))
        checks = {}
        for arm in arms:
            ref = dict(rgb=metric(), depth=metric(), heads=[metric() for _ in range(5)])
            checks[arm] = dict(trace=trace(arm,seq), frames=[
                dict(frame=i, vs_fp32=ref, **ref) for i in seq])
        rounds = [[dict(arm=k, total_ns=times[k]*50_000_000, trace=trace(k,seq))
                   for k in order(arms,i)] for i in range(6)]
        data = dict(schema=SCHEMA, kind="throughput", groups=arms, warmup=1,
                    checks=checks, rounds=rounds, meta=dict(model="4dgs",tf32=False))
        out = analyze(data)
        self.assertEqual(out["waterfall"], list("ABCDF"))
        self.assertEqual(out["results"]["E"]["saved_ms"], 3)
        self.assertEqual(out["results"]["F"]["saved_ms"], 4)
        self.assertEqual(out["results"]["F"]["fps"], 125)
        self.assertEqual(out["results"]["F"]["step_speedup"], 1.5)
        self.assertEqual(list(sheet_rows(data, out))[-1][2:8], [8]*6)
        self.assertEqual(summarize({"F":[1]})["F"]["step_speedup"], None)
        rounds[-1].reverse()
        with self.assertRaises(ValueError):
            analyze(data)

    def test_ready_only_and_percentiles(self):
        report=pose_fixture()
        self.assertNotIn("Pose-to-Photon", analyze(report)["results"]["C"])
        row = list(sheet_rows(report, analyze(report)))[1]
        self.assertIsNone(row[6])
        self.assertIsNone(row[8])
        self.assertEqual(distribution(list(range(101))), dict(p50_ms=50,p95_ms=95,p99_ms=99))
        report["kind"]="pose_check"
        self.assertNotIn("Pose-to-Render-Ready", analyze(report)["results"]["C"])
        with self.assertRaises(ValueError):
            list(sheet_rows(report, analyze(report)))

    def test_pose_lag_mismatch_and_queue(self):
        for key, value in (("actual_id",1),("ready_ns",50),("actual_view_sha256","stale"),
                           ("frame",0),("injected_ns",199),("rgb",dict(max_abs=1,rmse=.1))):
            report = pose_fixture()
            report["trials"]["C"]["samples"][1][key] = value
            with self.assertRaises(ValueError):
                analyze(report)

    def test_optical_import(self):
        report = pose_fixture()
        header = "run_id,arm,sample,level,sensor_ns\n"
        with TemporaryDirectory() as d:
            path = Path(d)/"events.csv"
            path.write_text(header+"trial,C,1,1,300\ntrial,C,2,0,1300\n")
            result = analyze(report, path, same_clock=True)
            self.assertAlmostEqual(result["results"]["C"]["Pose-to-Photon"]["p95_ms"], .0002)
            self.assertAlmostEqual(list(sheet_rows(report, result))[1][8], .0002)
            mapped = analyze(report, path, [(0,10),(2000,2010)])
            self.assertAlmostEqual(mapped["results"]["C"]["Pose-to-Photon"]["p50_ms"], .00021)
            for args in ([], [[0,10]], [[0,10],[1000,1010]], [[0,10],[1000,5]]):
                with self.assertRaises(ValueError):
                    analyze(report, path, args)
            screenless = deepcopy(report)
            screenless["display"] = False
            with self.assertRaises(ValueError):
                analyze(screenless, path, same_clock=True)
            for bad in ("", "trial,C,1,1,310", "trial,C,2,1,1300", "other,C,2,0,1300",
                        "trial,C,2,0,1101"):
                path.write_text(header+"trial,C,1,1,300\n"+bad+"\n")
                with self.assertRaises(ValueError):
                    analyze(report, path, same_clock=True)

    def test_no_operator_data_or_unverified_results(self):
        report = pose_fixture()
        for key, value in (("schema", "gsplat-ca-bench.fig3.v1"), ("queue_depth", 2),
                           ("groups", "CE"), ("kind", "invalid")):
            with self.assertRaises(ValueError):
                analyze(dict(report, **{key:value}))
        report["trials"]["C"]["trace"]["counts"]["fallbacks"] = 1
        with self.assertRaises(ValueError):
            analyze(report)


if __name__ == "__main__":
    unittest.main()
