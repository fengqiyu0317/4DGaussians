"""CPU contracts for the v13 Graph prefix and ABI-v12 mixed raster path."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from tests.test_tacker_pipeline import (
    FakeEvent,
    FakeStream,
    FakeTensor,
    GaussianRenderState,
    Linear,
    _exact_model,
    RenderResult,
    Sequential,
    _load_module,
    _template_profile,
)


def _resources():
    return {
        "block_threads": 384,
        "registers_per_thread": 73,
        "static_shared_memory_bytes": 14592,
        "max_threads_per_block": 1024,
        "active_blocks_per_sm": 1,
        "occupancy": 0.25,
    }


def _full_profile(module, persistent_blocks=0):
    profile = _template_profile(module)
    candidate = module.full_mlp_overlap_graph_candidate_contract(
        "full_mlp_pb{}".format(persistent_blocks),
        module.HEAD_ORDER,
        worker_groups=1,
        persistent_blocks=persistent_blocks,
        resources=_resources(),
    )
    profile["candidates"][2] = candidate
    profile["selected_variant_id"] = candidate["variant_id"]
    profile["manifest"]["persistent_blocks"] = persistent_blocks
    profile["manifest_sha256"] = module.manifest_sha256(profile["manifest"])
    profile["selection"] = None
    profile["deployment"] = {"enabled": False, "valid": False}
    profile["profile_sha256"] = module.profile_sha256(profile)
    return profile, candidate


class TransposableTensor(FakeTensor):
    def to(self, dtype=None, **_kwargs):
        return TransposableTensor(
            self.value, self.shape, dtype or self.dtype, self.name
        )

    def t(self):
        return FakeTensor(
            self.value, tuple(reversed(self.shape)), self.dtype, self.name
        )


class Grid:
    def __init__(self, log):
        self.log = log
        self.feat_dim = 32

    def __call__(self, points, timestamp):
        self.log.append(("grid", points.shape, timestamp.shape))
        return FakeTensor(9.0, (points.shape[0], 32), "float32", "features")


def _install_tensor_packing(module):
    def stack(values, dim=0):
        if dim != 0:
            raise AssertionError("test packing only supports dim=0")
        return FakeTensor(
            0.0,
            (len(values),) + tuple(values[0].shape),
            values[0].dtype,
            "stacked",
        )

    def cat(values, dim=0):
        if dim != 0:
            raise AssertionError("test packing only supports dim=0")
        return FakeTensor(
            0.0,
            (sum(value.shape[0] for value in values),)
            + tuple(values[0].shape[1:]),
            values[0].dtype,
            "concatenated",
        )

    module._test_torch.stack = stack
    module._test_torch.cat = cat


def _model_and_context(module, log):
    pc = _exact_model()
    network = pc._deformation.deformation_net
    context = types.SimpleNamespace(
        means3D=FakeTensor(2.0, (2, 3)),
        scales=FakeTensor(3.0, (2, 3)),
        rotations=FakeTensor(4.0, (2, 4)),
        opacity=FakeTensor(6.0, (2, 1)),
        shs=FakeTensor(8.0, (2, 16, 3)),
        timestamp=FakeTensor(0.25, (2, 1)),
    )
    backbone = Linear(
        32,
        128,
        value_fn=lambda _value: (_ for _ in ()).throw(
            AssertionError("selected backbone ran in Python")
        ),
        log=log,
        label="backbone",
    )
    backbone.weight = TransposableTensor(0.0, (128, 32), "float32")
    network.feature_out = Sequential(backbone)
    network.grid = Grid(log)
    network.no_grid = False
    network.grid_pe = 0
    network.W = 128
    network.D = 0
    pc._deformation.training = False
    pc.get_xyz = FakeTensor(shape=(111525, 3))
    context.means2D = FakeTensor(shape=(2, 3))
    context.colors_precomp = None
    context.cov3D_precomp = None
    context.screenspace_points = FakeTensor(shape=(2, 3))
    network.grid.forward_cuda_graph = network.grid
    return pc, context, network, backbone


class CandidateContractTest(unittest.TestCase):
    def test_native_v13_dispatches_packed_v12_without_flags(self):
        module = _load_module()
        task, prepared, launch, pack = mock.Mock(), object(), mock.Mock(), mock.Mock()
        rasterizer = types.SimpleNamespace(render_prepared_with_deform_mlp_tensor_tail_split_raster_overlap=launch)
        head = types.SimpleNamespace(pack_deform_tail_weights_v3=pack)
        with mock.patch.dict("sys.modules", {"tacker_4dgs_head": head}), mock.patch.dict(os.environ, {}, clear=True):
            result = module.layers.tensor_tail._forward_prepared_with_deform_mlp(
                types.SimpleNamespace(rasterizer=rasterizer), prepared, task, persistent_blocks=4, raster_start=7
            )
        self.assertIs(result, launch.return_value)
        pack.assert_called_once_with(task.full_tail_weights)
        launch.assert_called_once_with(
            prepared=prepared, deform_features=task.deform_features, backbone_weight=task.backbone_weight,
            backbone_bias=task.backbone_bias, first_weights=task.full_first_weights, first_biases=task.full_first_biases,
            packed_tail_weights=pack.return_value, tail_biases=task.full_tail_biases, persistent_blocks=4, raster_start=7,
        )

    def test_contract_registry_and_frozen_manifests(self):
        module = _load_module()
        profile, candidate = _full_profile(module)
        self.assertIs(module.validate_tacker_profile(profile), profile)
        partition = module.FullMlpOverlapGraphPartition(module.fusion_variant_from_candidate(candidate))
        self.assertIsInstance(partition, module.FullMlpOverlapGraphPartition)
        self.assertEqual(partition.variant.abi_version, 5)
        self.assertEqual(partition.variant.worker_groups, 1)
        self.assertEqual(partition.variant.selected_heads, module.HEAD_ORDER)
        self.assertEqual(candidate["physical_cta_threads"], 384)
        self.assertEqual(candidate["persistent_blocks_zero_policy"], "direct_logical_grid")

        root = Path(__file__).resolve().parents[1]
        mixed_path = (
            root
            / "submodules"
            / "depth-diff-gaussian-rasterization"
            / "abi"
            / "tacker_mixed_render_deform_mlp_v5.json"
        )
        deform_path = root / "tacker_ext" / "abi" / "deform_mlp_v1.json"
        self.assertEqual(
            hashlib.sha256(mixed_path.read_bytes()).hexdigest(),
            module.FULL_MLP_MIXED_ABI_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(deform_path.read_bytes()).hexdigest(),
            module.layers.contracts.DEFORM_MLP_ABI_SHA256,
        )
        manifest = json.loads(mixed_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["backend_family"], module.FULL_MLP_ABI_FAMILY)
        self.assertEqual(manifest["physical_launch"]["threads"], 384)

    def test_contract_rejects_partial_heads_and_extra_worker_groups(self):
        module = _load_module()
        with self.assertRaisesRegex(ValueError, "all heads"):
            module.full_mlp_overlap_graph_candidate_contract("partial", ("pos",))
        with self.assertRaisesRegex(ValueError, "worker_groups == 1"):
            module.full_mlp_overlap_graph_candidate_contract(
                "workers", module.HEAD_ORDER, worker_groups=2
            )


    def test_graph_profile_describes_slot_owned_prefix(self):
        module = _load_module()
        profile, candidate = _full_profile(module)
        self.assertIs(module.validate_tacker_profile(profile), profile)
        partition = module.FullMlpOverlapGraphPartition(module.fusion_variant_from_candidate(candidate))
        self.assertIsInstance(
            partition, module.FullMlpOverlapGraphPartition
        )
        self.assertEqual(
            candidate["partition"]["kind"], "full_mlp_overlap_graph"
        )
        self.assertEqual(
            candidate["prefix_submission"],
            {
                "backend": "torch.cuda.CUDAGraph",
                "capture_version": 1,
                "slot_count": 2,
                "static_input_copies": ["xyz", "timestamp"],
                "output_dtype": "float32",
                "output_width": 32,
            },
        )
        self.assertEqual(candidate["cuda_symbol"], "tacker_mix_render_deform_mlp_v5")

    def test_v12_default_split_pairs_one_raster_cta_with_two_deform_tiles(self):
        module = _load_module()
        settings = types.SimpleNamespace(image_width=1352, image_height=1014)
        context = types.SimpleNamespace(
            rasterizer=types.SimpleNamespace(raster_settings=settings)
        )
        prepared_raster = types.SimpleNamespace(
            radii=types.SimpleNamespace(numel=lambda: 111525)
        )
        real_get = os.environ.get

        def without_split_override(name, default=None):
            if name in {
                "TACKER_MIXED_V12_SPLIT_TILE",
                "TACKER_MIXED_V12_SPLIT_FRACTION",
            }:
                return None
            return real_get(name, default)

        with mock.patch.object(
            os.environ,
            "get",
            side_effect=without_split_override,
        ):
            split_tile = module.layers.overlap_v13._split_raster_v12_tile(
                context,
                prepared_raster,
                deform_rows=111525,
            )

        raster_blocks = 85 * 64
        deform_tiles = (111525 + 15) // 16
        self.assertEqual(deform_tiles, 6971)
        self.assertEqual(split_tile, 1954)
        self.assertEqual(raster_blocks - split_tile, 3486)
        self.assertEqual(2 * (raster_blocks - split_tile), deform_tiles + 1)

    def test_v12_small_raster_starts_mixed_at_tile_zero(self):
        module = _load_module()
        prepared = types.SimpleNamespace(radii=types.SimpleNamespace(numel=lambda: 111525))
        with mock.patch.dict(os.environ, {}, clear=True):
            for width, height in ((800, 800), (676, 507), (1, 1)):
                with self.subTest(width=width, height=height):
                    settings = types.SimpleNamespace(image_width=width, image_height=height)
                    context = types.SimpleNamespace(rasterizer=types.SimpleNamespace(raster_settings=settings))
                    self.assertEqual(module.layers.overlap_v13._split_raster_v12_tile(context, prepared, 111525), 0)

    def test_old_rasterizer_cannot_run_undersized_two_pass_grid(self):
        module = _load_module()
        settings = types.SimpleNamespace(image_width=32, image_height=32)
        rasterizer = mock.Mock(raster_settings=settings)
        context = types.SimpleNamespace(rasterizer=rasterizer)
        prepared = types.SimpleNamespace(radii=types.SimpleNamespace(numel=lambda: 4))
        task = types.SimpleNamespace(deform_features=FakeTensor(shape=(161, 32)))
        with mock.patch.dict(os.environ, {"TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V12": "1"}):
            with self.assertRaisesRegex(RuntimeError, "rebuild the rasterizer"):
                module.layers.tensor_tail._forward_prepared_with_deform_mlp(context, prepared, task, 0, raster_start=0)
            rasterizer.render_prepared_with_deform_mlp_tensor_tail_split_raster_overlap.assert_not_called()

    def test_deform_then_raster_profile_schedule_is_an_opt_in_boundary(self):
        module = _load_module()
        log = []
        renderer = object.__new__(module.TackerRenderer)
        slot = types.SimpleNamespace(
            split_profile_prefix_end=FakeEvent("deform_end", log)
        )
        schedule = {"TACKER_PROFILE_MIXED_PIPELINE_SCHEDULE": "both"}
        with mock.patch.dict(os.environ, schedule, clear=False):
            renderer._isolate_profile_deform_side(slot)
        self.assertEqual(log, [])

        schedule["TACKER_PROFILE_MIXED_PIPELINE_SCHEDULE"] = (
            "deform_then_raster"
        )
        with mock.patch.dict(
            os.environ, schedule, clear=False
        ), mock.patch.object(
            module.layers.schedule_diagnostics,
            "_mixed_pipeline_profile_path",
            return_value="timeline.jsonl",
        ):
            renderer._isolate_profile_deform_side(slot)
        self.assertEqual(log, [("synchronize_event", "deform_end")])


class PartitionExecutionTest(unittest.TestCase):
    def test_cache_feature_prefix_and_finish_never_run_python_mlp(self):
        module = _load_module(available=True, grad_enabled=False)
        _install_tensor_packing(module)
        log = []
        pc, context, network, backbone = _model_and_context(module, log)
        _profile, candidate = _full_profile(module)
        partition = module.FullMlpOverlapGraphPartition(module.fusion_variant_from_candidate(candidate))
        cached = partition.cache_parameters(pc)
        self.assertEqual(cached[0].shape, (32, 128))
        self.assertEqual(cached[1].shape, (128,))
        self.assertEqual(cached[2].shape, (5, 128, 128))
        self.assertEqual(cached[3].shape, (5, 128))
        self.assertEqual(cached[4].shape, (59, 128))
        self.assertEqual(cached[5].shape, (59,))

        stream = module._test_torch.cuda.Stream(device="cuda:0")
        prefix_graph = types.SimpleNamespace(enqueue=lambda points, timestamp, stream: network.grid(points, timestamp))
        task = partition.prepare_graph(
            context, pc, stream, cached, prefix_graph, FakeEvent("prefix", log)
        )
        self.assertEqual(task.deform_features.shape, (2, 32))
        self.assertEqual(backbone.calls, 0)
        self.assertIn(("event", "prefix", stream.name), log)

        outputs = tuple(
            FakeTensor(20.0 + index, (2, width), "float32")
            for index, width in enumerate(module.HEAD_OUTPUT_WIDTHS.values())
        )
        state = partition.finish(task, pc, outputs)
        self.assertEqual(state.means3D.value, 22.0)
        self.assertEqual(state.scales.value, 24.0)
        self.assertEqual(backbone.calls, 0)
        for head_name in module.HEAD_ORDER:
            head = getattr(network, module.layers.contracts.HEAD_MODULES[head_name])
            self.assertEqual(head[1].calls, 0)
            self.assertEqual(head[3].calls, 0)
        wrong_rows = list(outputs)
        wrong_rows[0] = FakeTensor(0.0, (3, 3), "float32")
        with self.assertRaisesRegex(ValueError, "row count"):
            partition.finish(task, pc, tuple(wrong_rows))


class RuntimeAndSchedulerTest(unittest.TestCase):
    @staticmethod
    def _capabilities(module, candidate):
        result = deepcopy(module._test_capabilities)
        result.update(
            {
                "resource_query_family_aware": True,
                "mixed_render_deform_mlp_abi": 5,
                "mixed_render_deform_mlp": True,
                "mixed_deform_mlp_family": module.FULL_MLP_ABI_FAMILY,
                "mixed_deform_mlp_symbol": candidate["cuda_symbol"],
                "mixed_deform_mlp_manifest": candidate["abi_manifest"],
                "mixed_deform_mlp_manifest_sha256": candidate[
                    "abi_manifest_sha256"
                ],
                "deform_mlp_manifest_sha256": candidate[
                    "deform_mlp_abi_manifest_sha256"
                ],
                "deform_mlp_threads": 128,
                "deform_mlp_named_barrier_id": 2,
                "deform_mlp_direct_grid_default": True,
                "supported_backend_families": [module.FULL_MLP_ABI_FAMILY],
                "supported_mixed_abis": [5],
                "prepared_raster_deform_mlp_overlap": True,
                "mixed_render_deform_mlp_tensor_tail_split_raster_abi": 12,
                "prepared_raster_deform_mlp_tensor_tail_split_raster_overlap": True,
            }
        )
        return result

    @staticmethod
    def _runtime_resources(module):
        result = module._test_resource_requirements(5, 1, module.FULL_MLP_ABI_FAMILY)
        result.update(
            {
                "backend_abi_version": 5,
                "backend_family": module.FULL_MLP_ABI_FAMILY,
                "block_threads": 384,
                "registers_per_thread": 73,
                "static_shared_bytes": 14592,
                "static_shared_memory_bytes": 14592,
                "max_threads_per_block": 1024,
                "active_blocks_per_sm": 1,
                "occupancy": 0.25,
            }
        )
        return result

    def test_runtime_capability_resource_and_model_contracts_fail_closed(self):
        module = _load_module(available=True, grad_enabled=False)
        _install_tensor_packing(module)
        pc, _context, network, _backbone = _model_and_context(module, [])
        pipe = types.SimpleNamespace(
            debug=False, compute_cov3D_python=False, convert_SHs_python=False
        )
        profile, candidate = _full_profile(module)
        capabilities = self._capabilities(module, candidate)
        resources = self._runtime_resources(module)
        self.addCleanup(mock.patch.stopall)
        for name in ("prepare_for_deform_mlp_overlap", "render_prepared_raster_fast_range",
                     "render_prepared_with_deform_mlp_tensor_tail_split_raster_overlap", "render_prepared_overlap"):
            mock.patch.object(module.layers.support.GaussianRasterizer, name, create=True).start()
        module._test_torch.cuda.CUDAGraph = mock.Mock()
        module._test_torch.cuda.graph = mock.Mock()
        common = dict(
            stage="fine",
            cam_type="dynerf",
            qualification_mode=True,
        )
        with mock.patch.object(
            module.layers.support, "_query_rasterizer_capabilities", return_value=capabilities
        ), mock.patch.object(
            module.layers.support, "_query_rasterizer_variant_resources", return_value=resources
        ):
            self.assertIsNone(
                module.tacker_support_reason(pc, pipe, profile, **common)
            )
            caps = dict(capabilities)
            del caps["mixed_render_deform_mlp_tensor_tail_split_raster_abi"]
            with mock.patch.object(module.layers.support, "_query_rasterizer_capabilities", return_value=caps):
                self.assertIn("split_raster_abi", module.tacker_support_reason(pc, pipe, profile, **common))
                self.assertIsNone(module.tacker_support_reason(pc, pipe, profile, require_native_raster=False, **common))
            for key, value in (("active_blocks_per_sm", 0), ("launch_supported", False), ("registers_per_thread", 1)):
                with self.subTest(key=key), mock.patch.object(
                    module.layers.support, "_query_rasterizer_variant_resources", return_value=dict(resources, **{key: value})
                ):
                    self.assertIsNotNone(module.tacker_support_reason(pc, pipe, profile, **common))
            network.grid_pe = 2
            self.assertIn(
                "grid_pe == 0",
                module.tacker_support_reason(pc, pipe, profile, **common),
            )
            network.grid_pe = 0
            bad = deepcopy(capabilities)
            bad["mixed_deform_mlp_manifest_sha256"] = "f" * 64
            with mock.patch.object(
                module.layers.support, "_query_rasterizer_capabilities", return_value=bad
            ):
                self.assertIn(
                    "mixed_deform_mlp_manifest_sha256",
                    module.tacker_support_reason(pc, pipe, profile, **common),
                )

    def test_two_slot_counts_cover_one_two_and_many_frames(self):
        module = _load_module(available=True, grad_enabled=False)
        _install_tensor_packing(module)
        pc, _context, _network, _backbone = _model_and_context(module, [])
        pipe = types.SimpleNamespace(
            debug=False, compute_cov3D_python=False, convert_SHs_python=False
        )
        profile, _candidate = _full_profile(module)
        with mock.patch.object(
            module.layers.scheduler, "tacker_support_reason", return_value=None
        ):
            for frame_count in (0, 1, 2, 5):
                renderer = module.TackerRenderer(
                    pc,
                    pipe,
                    FakeTensor(),
                    cam_type="dynerf",
                    profile_override=profile,
                    qualification_mode=True,
                )

                def store_view(view, slot):
                    slot.context = view

                def result(slot):
                    value = FakeTensor(name=slot.context)
                    return RenderResult(value, value, value, value, value)

                def mixed(current, following):
                    self.assertNotEqual(current.context, following.context)
                    renderer._last_execution_counts["raster_prepasses"] += 1
                    return result(current)

                renderer._enqueue_full_deformation = store_view
                renderer._enqueue_prefix = store_view
                renderer._enqueue_raster_prepare = lambda *_args: None
                renderer._enqueue_prepared_mixed = mixed
                renderer._enqueue_suffix = lambda _slot: None
                renderer._enqueue_prepared_solo_raster = result
                outputs = list(
                    renderer.render_sequence(
                        iter(str(index) for index in range(frame_count))
                    )
                )
                counts = renderer.last_execution_counts
                self.assertEqual(len(outputs), frame_count)
                self.assertEqual([out["render"].name for out in outputs], list(map(str, range(frame_count))))
                if not frame_count:
                    self.assertFalse(any(counts.values()))
                    continue
                self.assertEqual(counts["full_deformation"], 1)
                self.assertEqual(counts["prefix"], frame_count - 1)
                self.assertEqual(counts["mixed_launches"], frame_count - 1)
                self.assertEqual(counts["suffix"], frame_count - 1)
                self.assertEqual(counts["solo_raster"], 1)
                self.assertEqual(
                    counts["selected_head_evaluations_per_head"], frame_count
                )

    def test_mixed_failure_replays_only_before_first_output(self):
        module = _load_module(available=True)
        _install_tensor_packing(module)
        pc, _, _, _ = _model_and_context(module, [])
        profile, _ = _full_profile(module)
        value = FakeTensor()
        result = RenderResult(value, value, value, value, value)
        with mock.patch.object(module.layers.scheduler, "tacker_support_reason", return_value=None):
            for published in (False, True):
                with self.subTest(published=published):
                    renderer = module.TackerRenderer(pc, types.SimpleNamespace(), value, profile_override=profile,
                                                     qualification_mode=True, cam_type="dynerf")
                    renderer._enqueue_full_deformation = mock.Mock()
                    renderer._enqueue_prefix = mock.Mock()
                    renderer._enqueue_suffix = mock.Mock()
                    error = RuntimeError("failed native launch")
                    renderer._raster_frame_pair = mock.Mock(side_effect=[result, error] if published else [error])
                    frames = renderer.render_sequence(iter(("first", "second", "third")))
                    if published:
                        self.assertIs(next(frames)["render"], value)
                        with self.assertRaisesRegex(RuntimeError, "after output was published"):
                            next(frames)
                    else:
                        self.assertEqual(list(frames), [{"two_stream": v} for v in ("first", "second", "third")])
                        self.assertIn("failed native launch", renderer.last_fallback_reason)
                        self.assertFalse(renderer.last_used_tacker)
                    self.assertFalse(renderer._active)

    def test_overlap_waits_for_deform_prefix_only_after_raster_prepare(self):
        module = _load_module(available=True, grad_enabled=False)
        log = module._test_log

        class Task:
            def __init__(self):
                self.mixed_outputs = None

            def record_stream(self, stream):
                log.append(("task_record", stream.name))

        class Partition:
            def prepare_raster(self, _context, _state):
                log.append(("prepare_raster", module._test_torch.cuda.current.name))
                return (FakeTensor(name="prepared"),)

            def split_raster_tile(self, _context, _prepared, _task):
                return 0

            def launch_prepared_mixed(
                self, _context, _prepared, _task, raster_start=None
            ):
                assert raster_start == 0
                log.append(("launch_mixed", module._test_torch.cuda.current.name))
                return "mixed"

            def result_from_mixed(self, _context, _mixed):
                value = FakeTensor()
                outputs = tuple(FakeTensor() for _ in module.HEAD_ORDER)
                return RenderResult(value, value, value, value, value), outputs

        renderer = object.__new__(module.TackerRenderer)
        renderer.raster_stream = FakeStream("raster", 10, log)
        renderer.raster_prefix_stream = renderer.raster_stream
        renderer._green_contexts = None
        renderer._last_execution_counts = {"raster_prepasses": 0}
        renderer.partition = Partition()
        current = module.layers.cuda_resources._TackerSlot(
            ready=FakeEvent("current_ready", log),
            prefix_ready=FakeEvent("unused_prefix", log),
            mixed_done=FakeEvent("unused_mixed", log),
            raster_done=FakeEvent("raster_done", log),
            context=types.SimpleNamespace(),
            state=GaussianRenderState(
                FakeTensor(), FakeTensor(), FakeTensor(), FakeTensor(), FakeTensor()
            ),
        )
        following = module.layers.cuda_resources._TackerSlot(
            ready=FakeEvent("unused_ready", log),
            prefix_ready=FakeEvent("next_prefix", log),
            mixed_done=FakeEvent("mixed_done", log),
            raster_done=FakeEvent("unused_raster", log),
            task=Task(),
        )

        renderer._enqueue_raster_prepare(current)
        renderer._enqueue_prepared_mixed(current, following)

        wait_current = log.index(("wait_event", "raster", "current_ready"))
        prepare = log.index(("prepare_raster", "raster"))
        wait_prefix = log.index(("wait_event", "raster", "next_prefix"))
        launch = log.index(("launch_mixed", "raster"))
        self.assertLess(wait_current, prepare)
        self.assertLess(prepare, wait_prefix)
        self.assertLess(wait_prefix, launch)

    def test_zero_tile_prepass_submits_only_the_mixed_range(self):
        module = _load_module(available=True)
        stream = module._test_torch.cuda.current_stream()
        event = module._test_torch.cuda.Event
        current = module.layers.cuda_resources._TackerSlot(event(), event(), event(), event())
        following = module.layers.cuda_resources._TackerSlot(event(), event(), event(), event(), task=mock.Mock())
        renderer = object.__new__(module.TackerRenderer)
        renderer._green_contexts = None
        renderer.raster_stream = stream
        renderer._last_execution_counts = {"raster_prepasses": 0}
        renderer.partition = mock.Mock()
        renderer.partition.split_raster_tile.return_value = 0
        renderer.partition.result_from_mixed.return_value = (mock.Mock(), ())

        renderer._enqueue_prepared_mixed(current, following)

        renderer.partition.launch_prepared_raster_prefix.assert_not_called()
        renderer.partition.launch_prepared_mixed.assert_called_once_with(
            current.context, current.prepared_raster, following.task, raster_start=0
        )
        self.assertEqual(renderer._last_execution_counts, {"raster_prepasses": 0, "empty_raster_prepasses": 1})
        self.assertTrue(current.has_raster_done)

    def test_graph_prefix_capture_is_owned_and_reused_by_each_slot(self):
        module = _load_module(available=True, grad_enabled=False)
        log = module._test_log

        class Task:
            def record_stream(self, stream):
                log.append(("task_record", stream.name))

        class Partition:

            def create_prefix_graph(self, context, pc, stream):
                del context, pc
                graph = object()
                log.append(("create_graph", stream.name, graph))
                return graph

            def prepare_graph(
                self,
                context,
                pc,
                stream,
                cached,
                graph,
                prefix_ready,
            ):
                del context, pc, cached
                log.append(
                    (
                        "prepare_graph",
                        stream.name,
                        graph,
                        prefix_ready.name,
                    )
                )
                return Task()

        renderer = object.__new__(module.TackerRenderer)
        renderer.deform_stream = FakeStream("deform", 11, log)
        renderer.deform_prefix_stream = renderer.deform_stream
        renderer._last_execution_counts = {"raster_prepasses": 0}
        renderer.partition = Partition()
        renderer.pc = object()
        renderer.cached_mlp_parameters = object()
        renderer._wait_slot_reuse = lambda _slot, _stream=None: None
        context = types.SimpleNamespace()
        renderer._prepare_context = lambda _view: context
        slot = module.layers.cuda_resources._TackerSlot(
            ready=FakeEvent("ready", log),
            prefix_ready=FakeEvent("prefix", log),
            mixed_done=FakeEvent("mixed", log),
            raster_done=FakeEvent("raster", log),
        )

        renderer._enqueue_prefix("view0", slot)
        first_graph = slot.hexplane_graph
        renderer._enqueue_prefix("view1", slot)

        self.assertIs(slot.hexplane_graph, first_graph)
        self.assertEqual(
            len([entry for entry in log if entry[0] == "create_graph"]),
            1,
        )
        prepares = [entry for entry in log if entry[0] == "prepare_graph"]
        self.assertEqual(len(prepares), 2)
        self.assertIs(prepares[0][2], first_graph)
        self.assertIs(prepares[1][2], first_graph)


class RasterHexPlaneExperimentTest(unittest.TestCase):
    def test_mixed_plane_count_defaults_to_all_and_is_bounded(self):
        module = _load_module()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(module.layers.overlap_v13._raster_hexplane_mixed_planes(), 12)
        for value in ("1", "3", "6", "9", "12"):
            with mock.patch.dict(os.environ, {
                "TACKER_RASTER_HEXPLANE_MIXED_PLANES": value,
            }, clear=True):
                self.assertEqual(module.layers.overlap_v13._raster_hexplane_mixed_planes(), int(value))
        for value in ("0", "13", "abc", "6.5"):
            with mock.patch.dict(os.environ, {
                "TACKER_RASTER_HEXPLANE_MIXED_PLANES": value,
            }, clear=True), self.assertRaises(ValueError):
                module.layers.overlap_v13._raster_hexplane_mixed_planes()

    def test_mode_is_opt_in_and_rejects_invalid_ratios(self):
        module = _load_module()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(module.layers.overlap_v13._raster_hexplane_experiment(), (None, 17))
        for mode, ratio in (("unknown", "17"), ("fused", "0"),
                            ("separate", "2147483648"), ("fused", "abc")):
            with mock.patch.dict(os.environ, {
                "TACKER_EXPERIMENTAL_RASTER_HEXPLANE": mode,
                "TACKER_RASTER_HEXPLANE_TASKS_PER_CTA": ratio,
            }, clear=True), self.assertRaises(ValueError):
                module.layers.overlap_v13._raster_hexplane_experiment()

    def test_batched_and_block_fused_require_complete_single_task_domains(self):
        module = _load_module()
        for mode in ("batched", "block_fused"):
            with mock.patch.dict(os.environ, {
                "TACKER_EXPERIMENTAL_RASTER_HEXPLANE": mode,
            }, clear=True):
                self.assertEqual(module.layers.overlap_v13._raster_hexplane_experiment(), (mode, 1))
            for extra in ({"TACKER_RASTER_HEXPLANE_TASKS_PER_CTA": "17"},
                          {"TACKER_RASTER_HEXPLANE_MIXED_PLANES": "6"}):
                with mock.patch.dict(os.environ, {
                    "TACKER_EXPERIMENTAL_RASTER_HEXPLANE": mode, **extra,
                }, clear=True), self.assertRaises(ValueError):
                    module.layers.overlap_v13._raster_hexplane_experiment()

    def test_deferred_prefix_does_not_publish_unsampled_features(self):
        module = _load_module(available=True, grad_enabled=False)
        _install_tensor_packing(module)
        pc, context, _network, _backbone = _model_and_context(module, [])
        _profile, candidate = _full_profile(module)
        partition = module.FullMlpOverlapGraphPartition(module.fusion_variant_from_candidate(candidate))
        cached = partition.cache_parameters(pc)
        stream = FakeStream("deform", 11, module._test_log)
        prefix_ready = FakeEvent("prefix_ready", module._test_log)
        graph = types.SimpleNamespace(
            deferred_sampling=True,
            enqueue=lambda *_args: FakeTensor(0, (2, 32)),
        )
        task = module.prepare_full_mlp_graph_task(
            context, pc, stream, partition.variant, cached, graph, prefix_ready,
        )
        self.assertIs(task.prefix_ready, prefix_ready)
        self.assertNotIn(("event", "prefix_ready", "deform"), module._test_log)
        graph.deferred_sampling = False
        module.prepare_full_mlp_graph_task(
            context, pc, stream, partition.variant, cached, graph, prefix_ready,
        )
        self.assertIn(("event", "prefix_ready", "deform"), module._test_log)

    def test_fused_tiles_are_excluded_from_remaining_prepass(self):
        module = _load_module(available=True, grad_enabled=False)
        log = module._test_log

        class Graph:
            deferred_sampling = True
            mode = "fused"

            def complete_sampling(self, _context, _prepared, split_tile,
                                  _raster_stream, deform_stream, prefix_ready,
                                  _prefix_end):
                assert split_tile == 1954
                log.append(("fused_prefix", 0, 308))
                prefix_ready.record(deform_stream)
                return 308

        class Partition:
            def split_raster_tile(self, *_args):
                return 1954

            def launch_prepared_mixed(self, *_args, raster_start=None):
                log.append(("mlp_mixed", raster_start))
                return "mixed"

            def result_from_mixed(self, *_args):
                value = FakeTensor()
                return RenderResult(value, value, value, value, value), (value,)

        renderer = object.__new__(module.TackerRenderer)
        renderer.raster_stream = FakeStream("raster", 10, log)
        renderer.deform_stream = FakeStream("deform", 11, log)
        renderer._green_contexts = None
        renderer._last_execution_counts = {"raster_prepasses": 0}
        renderer.partition = Partition()
        renderer._last_execution_counts = {"raster_prepasses": 0}
        rasterizer = types.SimpleNamespace(render_prepared_raster_fast_range=
            lambda _prepared, start, end: log.append(("remaining_prefix", start, end)))
        current = module.layers.cuda_resources._TackerSlot(
            FakeEvent("ready", log), FakeEvent("unused", log),
            FakeEvent("unused_mixed", log), FakeEvent("raster_done", log),
            context=types.SimpleNamespace(rasterizer=rasterizer),
            prepared_raster=(FakeTensor(),),
        )
        following = module.layers.cuda_resources._TackerSlot(
            FakeEvent("next_ready", log), FakeEvent("prefix_ready", log),
            FakeEvent("mixed_done", log), FakeEvent("next_raster", log),
            hexplane_graph=Graph(), task=types.SimpleNamespace(
                record_stream=lambda _stream: None, mixed_outputs=None),
        )
        renderer._enqueue_prepared_mixed(current, following)
        self.assertIn(("remaining_prefix", 308, 1954), log)
        self.assertIn(("mlp_mixed", 1954), log)
        self.assertLess(log.index(("event", "prefix_ready", "deform")),
                        log.index(("wait_event", "raster", "prefix_ready")))
        self.assertEqual(renderer._last_execution_counts["raster_hexplane_fused_launches"], 1)
        self.assertEqual(renderer._last_execution_counts["raster_hexplane_sampling_graph_replays"], 0)

    def test_unqualified_experiment_is_rejected_before_stream_creation(self):
        module = _load_module()
        renderer = object.__new__(module.TackerRenderer)
        renderer.raster_stream = None
        renderer._closed = False
        renderer._green_config = None
        renderer.qualification_mode = False
        with mock.patch.dict(os.environ, {
            "TACKER_EXPERIMENTAL_RASTER_HEXPLANE": "fused",
        }, clear=True), self.assertRaisesRegex(RuntimeError, "qualification mode"):
            renderer._ensure_cuda_resources()


if __name__ == "__main__":
    unittest.main()
