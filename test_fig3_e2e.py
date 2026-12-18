"""Offline protocol and dispatch tests. No PyTorch, extensions or GPU required."""
from contextlib import contextmanager
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import hashlib
import shutil
import struct
import subprocess
import unittest

import loader
from fig3_protocol import (MODELS, NATIVE, RASTER, SCHEMA, STATIC, dynamic_config,
                           ed3dgs_static_config, groups, order, static_tile_counts,
                           summarize, validate_trace)
from summarize_fig3_e2e import analyze, distribution, sheet_rows, trace_check


def trace(arm, indices):
    ops, pairs = [], []
    g = dynamic_config("4dgs", "thor")
    for i, t in enumerate(indices):
        def add(offset, name, stream=0):
            ops.append([i+offset, indices[i+offset], name, stream])
        deform = "torch.fp32" if arm == "A" else MODELS["4dgs"][3]
        if arm == "G":
            deform = g["solo"]
        if not i or arm in "ABC":
            add(0, "hexplane.graph")
            add(0, deform)
        add(0, "state")
        pair = arm in "DEFG" and i+1 < len(indices)
        if pair:
            pairs.append([i, i+1])
            add(1, "hexplane.graph", 1)
            if arm == "E":
                add(1, deform, 1)
        add(0, "project.sort")
        if pair and arm in "FG":
            add(0, STATIC if arm == "F" else g["variant"])
        else:
            add(0, NATIVE if arm in "AB" else RASTER)
        if arm == "D" and pair:
            add(1, deform)
        add(0, "output")
    record = dict(ops=ops, pairs=pairs, output_indices=indices, streams=[0, 1], fallbacks=[])
    if arm == "G":
        record["dynamic"] = g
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


class TestDispatch(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "Host C++ compiler unavailable")
    def test_static_tile_assignment(self):
        root = Path(__file__).resolve().parent
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "pairing"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I",
                            root/"csrc/include", root/"tests/static_pairing.cpp", "-o", exe],
                           check=True)
            subprocess.run([exe], check=True, timeout=10)

    def test_static_build_flags(self):
        jit = MagicMock()
        with patch.dict("sys.modules", {"torch.utils.cpp_extension": jit}), \
                patch.object(loader, "_COLOC_CACHE", {}):
            for profile, bounds in (("orin", 5), ("thor", 6)):
                for geometry in (False, True):
                    f = ed3dgs_static_config(profile, geometry)
                    g = dynamic_config("ed3dgs", profile, dnerf=geometry)
                    self.assertEqual(f["solo"], g["solo"])
                    self.assertNotEqual(f["variant"], g["variant"])
                    for config in (f, g):
                        loader.load_coloc_extension(config["variant"])
                        flags = jit.load.call_args.kwargs["extra_cuda_cflags"]
                        self.assertEqual("-DGSPLAT_ED3DGS_STATIC" in flags, config is f)
                        self.assertEqual("-DGSPLAT_DNERF_GEOMETRY" in flags, geometry)
                        for k, v in dict(RASTER_WARPS=4, RASTER_BATCH_SIZE=32,
                                         DEFORM_TILE_ROWS=64, DEFORM_WARPS=4,
                                         BACKBONE_PREC=1, MIN_BLOCKS=bounds).items():
                            self.assertIn(f"-DGSPLAT_COLOC_{k}={v}", flags)
            self.assertEqual(jit.load.call_count, 8)

    def test_guide_variants(self):
        for profile, orin in (("orin", True), ("thor", False)):
            for precision in ("fp32", "fp16"):
                g = dynamic_config("4dgs", profile, precision)
                spec = loader.FUSED_V8_VARIANTS[g["variant"]]
                fp16 = precision == "fp16"
                self.assertEqual(spec[:6], (8, 64 if fp16 else 32, 64, int(fp16), 1,
                                            3 if fp16 and orin else 4))
                self.assertEqual(loader.DEFORM_V8_VARIANTS[g["solo"]][:2], (64, int(fp16)))
                self.assertEqual(g["launch"], dict(mode=2, blocks=0, profile=False,
                                                   candidate_aware=False))
            for model in ("ed3dgs", "d3dgs"):
                g = dynamic_config(model, profile)
                ed = model == "ed3dgs"
                specs = loader.ED3DGS_COLOC_VARIANTS if ed else loader.D3DGS_COLOC_VARIANTS
                spec = specs[g["variant"]]
                self.assertEqual(spec["model"], model)
                self.assertEqual(spec["min_blocks"], (5 if orin else 6) if ed else (2 if orin else 3))
                self.assertIn(g["solo"], loader.DEFORM_MODEL_VARIANTS)
                self.assertEqual(g["launch"], dict(mode=2, blocks=0, profile=False,
                    early_stop_mode=3 if orin and not ed else 0, min_stop_tiles=0, verify_counts=False))
        with self.assertRaises(ValueError):
            dynamic_config("d3dgs", "thor", "fp16")

    def test_renderer_calls_with_mocked_extensions(self):
        # Test the real Python dispatch with opaque tokens in place of all tensors.
        for model in MODELS:
            for sm, profile in (((8, 7), "orin"), ((11, 0), "thor")):
                with self.subTest(model=model, profile=profile):
                    self.check_dispatch(model, sm, profile)

    def test_dnerf_dispatch(self):
        for model in ("4dgs", "ed3dgs"):
            self.check_dispatch(model, (8, 7), "orin", True)
            self.check_dispatch(model, (11, 0), "thor", True)
        for args in [("4dgs","orin","fp16"), ("d3dgs","thor",None)]:
            with self.assertRaises(ValueError):
                dynamic_config(*args, dnerf=True)

    def test_ed3dgs_static_dispatch(self):
        for sm, profile in (((8, 7), "orin"), ((11, 0), "thor")):
            for dnerf in (False, True):
                self.check_dispatch("ed3dgs", sm, profile, dnerf, arm="F")

    def check_dispatch(self, model, sm, profile, dnerf=False, arm="G"):
        main, worker = MagicMock(cuda_stream=11), MagicMock(cuda_stream=22)
        cuda = MagicMock()
        cuda.current_stream.return_value = main
        cuda.Stream.return_value = worker
        cuda.get_device_capability.return_value = sm

        @contextmanager
        def stream(s):
            with patch.object(cuda, "current_stream", return_value=s):
                yield

        cuda.stream = stream
        fake_torch = SimpleNamespace(cuda=cuda, Tensor=object, is_grad_enabled=lambda: False)
        spec = spec_from_file_location("test_renderer", Path(__file__).with_name("fig3_renderer.py"))
        renderer = module_from_spec(spec)
        with patch.dict("sys.modules", torch=fake_torch):
            spec.loader.exec_module(renderer)
        calls = {}

        def load(name):
            return calls.setdefault(name, MagicMock())

        renderer.load_extension = renderer.load_deform_model_extension = load
        renderer.load_coloc_extension = MagicMock(side_effect=load)
        prefix = {"4dgs":"hexplane.graph", "ed3dgs":"temporal", "d3dgs":"encoding"}[model]
        features = [[MagicMock()] for _ in range(3)]
        adapter = SimpleNamespace(model=model, meta={"dataset":"dnerf" if dnerf else "n3dv"}, views=["a","b","c"], width=1352, height=1014,
            variant=MODELS[model][3], times=range(3), view="view",
            prefix=lambda t, slot, native: (prefix, features[t]),
            finish=lambda heads: heads[0], project=lambda state, view: (state, view))
        if arm == "F":
            self.check_static_calls(renderer, adapter, profile, dnerf, calls, features)
            return
        engine = renderer.Renderer(adapter, "G")
        g = dynamic_config(model, profile, dnerf=dnerf)
        self.assertEqual(engine.g, g)
        self.assertEqual(renderer.load_coloc_extension.call_count, int(model != "4dgs"))
        self.assertEqual(set(calls), {RASTER, g["variant"], g["solo"]})
        n = 3 if dnerf or model == "d3dgs" else 5
        solo = calls[g["solo"]]
        leaf = solo.mlp_forward if model == "4dgs" else solo.forward
        leaf.return_value = ["state0"]*n
        launch = calls[g["variant"]].forward
        launch.side_effect = [[MagicMock(), None, None]+[f"state{i}"]*n+["timing", "debug"]
                              for i in (1, 2)]
        images = list(engine.sequence("G", [0,1,2]))
        if dnerf:
            self.assertEqual([out.view for out in images], ["a","b","c"])
        self.assertEqual([out.residuals for out in images], [(f"state{i}",)*n for i in range(3)])
        self.assertEqual(engine.trace["counts"]["dynamic_calls"], 2)
        self.assertEqual(leaf.call_count, 1)
        self.assertEqual(launch.call_count, 2)
        for i, call in enumerate(launch.call_args_list):
            self.assertEqual(call.args, (f"state{i}", features[i+1], 1352, 1014))
            self.assertEqual(call.kwargs, g["launch"])
        calls[RASTER].raster_forward.assert_called_once_with("state2", 1352, 1014)
        self.assertEqual(worker.wait_stream.call_count, 2)
        self.assertEqual(main.wait_stream.call_count, 3)  # Two joins plus final drain.
        list(engine.pose_reference("G", [0,1,2], lambda i: i))
        self.assertEqual(leaf.call_count, 4)
        self.assertEqual(launch.call_count, 2)

    def check_static_calls(self, renderer, adapter, profile, dnerf, calls, features):
        width, height, rows = (800, 800, 9499) if dnerf else (1352, 1014, 158431)
        adapter.width, adapter.height = width, height
        adapter.meta.update(model="ed3dgs", width=width, height=height, gaussians=rows)
        f = ed3dgs_static_config(profile, dnerf)
        engine = renderer.Renderer(adapter, "F")
        self.assertEqual(set(calls), {RASTER, f["variant"], f["solo"]})
        self.assertIsNone(engine.g)
        n = 3 if dnerf else 5
        calls[f["solo"]].forward.return_value = ["state0"] * n
        launch = calls[f["variant"]].forward
        sizes = static_tile_counts(adapter.meta)
        self.assertEqual(sizes, [2500,149] if dnerf else [5440,2476])
        visits = MagicMock()
        visits.numel.return_value = sum(sizes)
        visits.__eq__.return_value = MagicMock()
        valid = visits.__eq__.return_value.all.return_value.item
        valid.return_value = True
        seq = [0,1,2]
        for debug in (True, False):
            launch.reset_mock()
            launch.side_effect = [[MagicMock(), None, None]+[f"state{i}"]*n+[None, visits]
                                  for i in (1,2)]
            outputs = list(engine.sequence("F", seq, verify_tiles=debug))
            self.assertEqual([o.residuals for o in outputs], [(f"state{i}",)*n for i in seq])
            self.assertEqual([o.view for o in outputs], adapter.views if dnerf else ["view"]*3)
            self.assertEqual(engine.trace["counts"]["static_calls"], 2)
            self.assertEqual(launch.call_count, 2)
            for i, call in enumerate(launch.call_args_list):
                self.assertEqual(call.args, (f"state{i}", features[i+1], width, height))
                self.assertEqual(call.kwargs, dict(f["launch"], verify_counts=debug))
            trace_check(adapter.meta, "F", seq, engine.trace, verification=debug)
            with self.assertRaises(ValueError):
                trace_check(adapter.meta, "F", seq, engine.trace, verification=not debug)
            if debug:
                self.assertEqual(engine.trace["tile_visits"], [sizes, sizes])
                engine.trace["tile_visits"][0][0] -= 1
                with self.assertRaises(ValueError):
                    trace_check(adapter.meta, "F", seq, engine.trace, verification=True)
        self.assertEqual(valid.call_count, 2)
        self.assertEqual(calls[f["solo"]].forward.call_count, 2)
        calls[RASTER].raster_forward.assert_called_with("state2", width, height)
        log = deepcopy(engine.trace)
        log["ops"][5][2] = dynamic_config("ed3dgs", profile, dnerf=dnerf)["variant"]
        with self.assertRaises(ValueError):
            validate_trace("ed3dgs", "F", seq, log)
        valid.return_value = False
        launch.side_effect = [[MagicMock(), None, None]+["state1"]*n+[None, visits]]
        with self.assertRaisesRegex(ValueError, "tile missing"):
            list(engine.sequence("F", [0,1], verify_tiles=True))

        combined = renderer.Renderer(adapter, "CFG")
        self.assertEqual(combined.f, f)
        self.assertEqual(combined.g["profile"], profile)
        self.assertIsNot(combined.static, combined.persistent)
        list(combined.pose_reference("F", [0,1], lambda i: i))


class TestFig3(unittest.TestCase):
    def test_benchmark_rounds_without_cli(self):
        fake = MagicMock()
        spec = spec_from_file_location("test_benchmark", Path(__file__).with_name("bench_fig3_e2e.py"))
        bench = module_from_spec(spec)
        with patch.dict("sys.modules", torch=fake, fig3_adapter=MagicMock(),
                        fig3_renderer=MagicMock(), verify_fig3_e2e=MagicMock()):
            spec.loader.exec_module(bench)
        for dataset, length in [("n3dv", 50), ("dnerf", 20)]:
            engine = MagicMock()
            engine.a.meta = {"dataset":dataset}
            engine.a.model = "4dgs"
            engine.sequence.return_value = list(range(length))
            bench.validate_trace = MagicMock(return_value={})
            bench.write = MagicMock()
            with patch("builtins.print"):
                bench.run(engine, "G", 1, Path("unused"))
            self.assertEqual(engine.sequence.call_count, 7)
            self.assertEqual(bench.validate_trace.call_count, 6)
            self.assertEqual(bench.validate_trace.call_args.args[:3], ("4dgs", "G", list(range(length))))
            self.assertEqual(len(bench.write.call_args.args[1]["rounds"]), 6)

    def test_group_contract(self):
        self.assertEqual(groups("4dgs"), "ABCDEFG")
        self.assertEqual(groups("4dgs", pose=True), "CEFG")
        self.assertEqual(groups("ed3dgs"), "ABCDEFG")
        self.assertEqual(groups("ed3dgs", pose=True), "CEFG")
        self.assertEqual(groups("d3dgs"), "ABCDEG")
        self.assertEqual(groups("d3dgs", pose=True), "CEG")
        with self.assertRaises(ValueError):
            groups("d3dgs", "F")
        for bad in ("", "AA", "H"):
            with self.assertRaises(ValueError):
                groups("4dgs", bad)

    def test_edge_calls_and_counters(self):
        for n in (1, 2, 50):
            indices = list(range(n))
            for arm in "ABCDEFG":
                log = trace(arm, indices)
                self.assertEqual(log["counts"]["pairs"], n-1 if arm in "DEFG" else 0)
                self.assertEqual(log["counts"].get("dynamic_calls", 0), n-1 if arm=="G" else 0)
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
        arms = "ABCDEFG"
        times = dict(zip(arms, [20,16,14,12,9,8,6]))
        seq = list(range(50))
        checks = {}
        for arm in arms:
            ref = dict(rgb=metric(), depth=metric(), heads=[metric() for _ in range(5)])
            checks[arm] = dict(trace=trace(arm,seq), frames=[
                dict(frame=i, vs_fp32=ref, **ref) for i in seq])
        rounds = [[dict(arm=k, total_ns=times[k]*50_000_000, trace=trace(k,seq))
                   for k in order(arms,i)] for i in range(6)]
        data = dict(schema=SCHEMA, kind="throughput", groups=arms, warmup=1,
                    checks=checks, rounds=rounds, meta=dict(model="4dgs",tf32=False,
                    pipeline=dict(dynamic_scheduler=True, dynamic=dynamic_config("4dgs", "thor"))))
        out = analyze(data)
        self.assertEqual(out["waterfall"], list("ABCDF"))
        self.assertEqual(out["results"]["E"]["saved_ms"], 3)
        self.assertEqual(out["results"]["F"]["saved_ms"], 4)
        self.assertEqual(out["results"]["F"]["fps"], 125)
        self.assertEqual(out["results"]["F"]["step_speedup"], 1.5)
        self.assertEqual(out["dynamic_control"], "G")
        self.assertEqual(out["results"]["G"]["step_speedup"], 2)
        self.assertEqual(out["results"]["G"]["speedup_vs_E"], 1.5)
        self.assertEqual(out["results"]["G"]["speedup_vs_F"], 8/6)
        self.assertEqual(list(sheet_rows(data, out))[-1][:8], ["G", "persistent fusion"]+[6]*6)
        self.assertEqual(summarize({"F":[1]})["F"]["step_speedup"], None)
        rounds[-1].reverse()
        with self.assertRaises(ValueError):
            analyze(data)

    def test_dynamic_pose_and_config_mismatch(self):
        report = pose_fixture()
        report["groups"] = "G"
        trial = report["trials"]["G"] = report["trials"].pop("C")
        trial["fixed"]["trace"] = trace("G", [0,0,0])
        trial["trace"] = trace("G", [0,1])
        pipeline = dict(dynamic_scheduler=True, dynamic=dynamic_config("4dgs", "thor"))
        report["meta"]["pipeline"] = pipeline
        self.assertEqual(list(sheet_rows(report, analyze(report)))[1][0], "G")
        pipeline["dynamic"] = dynamic_config("4dgs", "thor", "fp16")
        with self.assertRaises(ValueError):
            analyze(report)

    def test_dynamic_rejects_static_and_incorrect_launch(self):
        for fault in ("static", "serial", "pair", "count"):
            log = trace("G", [0,1])
            if fault == "static":
                log["ops"][5][2] = STATIC
            if fault == "serial":
                log["dynamic"]["launch"]["mode"] = 3
            if fault == "pair":
                log["pairs"] = [[0, 0]]
            if fault == "count":
                log["ops"].pop(5)
            with self.assertRaises(ValueError):
                validate_trace("4dgs", "G", [0,1], log)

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
