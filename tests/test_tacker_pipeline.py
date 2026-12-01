"""CPU-only contracts for the physical 4DGS Tacker pipeline."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION_PROFILE_PATH = ROOT / "profiles" / "flame_steak_sm86.qualification.json"


class FakeTensor:
    def __init__(self, value=0.0, shape=(2, 1), dtype="float32", name=None):
        self.value = value
        self.shape = shape
        self.dtype = dtype
        self.name = name or str(value)
        self.device = "cuda:0"
        self.is_cuda = True
        self.recorded_streams = []

    def detach(self):
        return self

    def to(self, dtype=None, **_kwargs):
        return FakeTensor(self.value, self.shape, dtype or self.dtype, self.name)

    def contiguous(self):
        return self

    def record_stream(self, stream):
        self.recorded_streams.append(stream.name)

    def unsqueeze(self, _dimension):
        return FakeTensor(self.value, self.shape + (1,), self.dtype, self.name)

    def flatten(self, _dimension):
        return self

    def sin(self):
        return self

    def cos(self):
        return self

    def reshape(self, shape):
        return FakeTensor(self.value, tuple(shape), self.dtype, self.name)

    def __getitem__(self, key):
        del key
        return FakeTensor(self.value, self.shape, self.dtype, self.name)

    def __mul__(self, other):
        value = other.value if isinstance(other, FakeTensor) else other
        return FakeTensor(self.value * value, self.shape, self.dtype)

    def __add__(self, other):
        value = other.value if isinstance(other, FakeTensor) else other
        return FakeTensor(self.value + value, self.shape, self.dtype)

    def __gt__(self, other):
        value = other.value if isinstance(other, FakeTensor) else other
        return FakeTensor(float(self.value > value), self.shape, "bool")


class FakeStream:
    def __init__(self, name, handle, log, device="cuda:0"):
        self.name = name
        self.cuda_stream = handle
        self.device = device
        self.log = log

    def wait_stream(self, stream):
        self.log.append(("wait_stream", self.name, stream.name))

    def wait_event(self, event):
        self.log.append(("wait_event", self.name, event.name))

    def synchronize(self):
        self.log.append(("synchronize", self.name))


class FakeEvent:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def record(self, stream):
        self.log.append(("event", self.name, stream.name))

    def synchronize(self):
        self.log.append(("synchronize_event", self.name))


class FakeCuda:
    def __init__(
        self,
        log,
        available=False,
        capability=(8, 6),
        device_name="NVIDIA RTX A6000",
    ):
        self.log = log
        self.available = available
        self.capability = capability
        self.device_name = device_name
        self.current = FakeStream("consumer", 1, log)
        self.stream_count = 0
        self.event_count = 0

    def is_available(self):
        return self.available

    def get_device_capability(self, _device=None):
        return self.capability

    def get_device_name(self, _device=None):
        return self.device_name

    def current_stream(self, _device=None):
        return self.current

    def Stream(self, device=None):
        name = "private{}".format(self.stream_count)
        result = FakeStream(name, 100 + self.stream_count, self.log, device)
        self.stream_count += 1
        self.log.append(("create_stream", name))
        return result

    def Event(self, blocking=False, enable_timing=False):
        del blocking
        del enable_timing
        name = "event{}".format(self.event_count)
        self.event_count += 1
        return FakeEvent(name, self.log)

    @contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous


class GaussianRenderState:
    def __init__(self, means3D, scales, rotations, opacities, shs):
        self.means3D = means3D
        self.scales = scales
        self.rotations = rotations
        self.opacities = opacities
        self.shs = shs

    def record_stream(self, stream):
        for value in vars(self).values():
            if hasattr(value, "record_stream"):
                value.record_stream(stream)


class RenderResult:
    def __init__(self, render, viewspace_points, visibility_filter, radii, depth):
        self.render = render
        self.viewspace_points = viewspace_points
        self.visibility_filter = visibility_filter
        self.radii = radii
        self.depth = depth

    def record_stream(self, stream):
        for value in vars(self).values():
            if hasattr(value, "record_stream"):
                value.record_stream(stream)

    def as_dict(self):
        return {
            "render": self.render,
            "viewspace_points": self.viewspace_points,
            "visibility_filter": self.visibility_filter,
            "radii": self.radii,
            "depth": self.depth,
        }


class DummyTwoStreamRenderer:
    def __init__(self, *_args, **_kwargs):
        self.last_fallback_reason = None
        self.synchronize_calls = 0

    def render_sequence(self, views):
        for view in views:
            yield {"two_stream": view}

    def synchronize(self):
        self.synchronize_calls += 1


class GaussianRasterizer:
    pass


def _load_module(available=False, grad_enabled=False, capability=(8, 6)):
    log = []
    torch_stub = types.ModuleType("torch")
    torch_stub.Tensor = FakeTensor
    torch_stub.float16 = "float16"
    torch_stub.float32 = "float32"
    torch_stub.cuda = FakeCuda(log, available=available, capability=capability)
    torch_stub.is_grad_enabled = lambda: grad_enabled
    torch_stub.ones_like = lambda value: FakeTensor(1.0, value.shape, value.dtype)
    torch_stub.zeros_like = lambda value: FakeTensor(0.0, value.shape, value.dtype)
    torch_stub.cat = lambda values, _dimension: values[0]

    capabilities = {
        "stream_aware": True,
        "sm_target": "sm_86",
        "raster_threads": 256,
        "raster_named_barrier_id": 1,
        "rasterizer_commit": "e49506654e8e11ed8a62d22bcb693e943fdecacf",
        "resource_query": "tacker_resource_requirements",
    }
    diff_stub = types.ModuleType("diff_gaussian_rasterization")
    diff_stub.GaussianRasterizer = GaussianRasterizer
    diff_stub.tacker_capabilities = lambda: dict(capabilities)

    def resource_requirements(abi_version, worker_groups, family):
        physical_threads = 384
        return {
            "abi_version": abi_version,
            "backend_family": family,
            "backend_abi_version": abi_version,
            "worker_groups": worker_groups,
            "physical_threads": physical_threads,
            "device_ordinal": 0,
            "compute_capability_major": 8,
            "compute_capability_minor": 6,
            "multiprocessor_count": 84,
            "device_max_threads_per_block": 1024,
            "device_max_threads_per_multiprocessor": 1536,
            "warp_size": 32,
            "kernel_max_threads_per_block": 1024,
            "registers_per_thread": 32,
            "static_shared_bytes": 0,
            "local_bytes_per_thread": 0,
            "max_dynamic_shared_bytes": 0,
            "active_blocks_per_multiprocessor": 1,
            "active_warps_per_multiprocessor": physical_threads // 32,
            "max_warps_per_multiprocessor": 48,
            "occupancy": 0.5,
            "launch_supported": True,
        }

    diff_stub.tacker_resource_requirements = resource_requirements
    renderer_stub = types.ModuleType("gaussian_renderer")
    renderer_stub.GaussianRasterizer = GaussianRasterizer
    renderer_stub.GaussianRenderState = GaussianRenderState
    renderer_stub.RenderResult = RenderResult
    renderer_stub.TwoStreamRenderer = DummyTwoStreamRenderer
    renderer_stub._record_context_stream = lambda _context, _stream: None
    renderer_stub.deform_for_render = lambda *_args, **_kwargs: None
    renderer_stub.prepare_render_context = lambda *_args, **_kwargs: None
    renderer_stub.rasterize_state = lambda *_args, **_kwargs: None

    renderer_stub.__path__ = [str(ROOT / "gaussian_renderer")]
    stubs = {
        "torch": torch_stub,
        "diff_gaussian_rasterization": diff_stub,
        "gaussian_renderer": renderer_stub,
    }
    with mock.patch.dict(sys.modules, stubs):
        for name in tuple(sys.modules):
            if name == "gaussian_renderer.tacker_pipeline" or name.startswith("gaussian_renderer.tacker."):
                del sys.modules[name]
        sys.modules.pop("gaussian_renderer.tacker", None)
        module = importlib.import_module("gaussian_renderer.tacker_pipeline")
        module.layers = renderer_stub.tacker
    module._test_log = log
    module._test_torch = torch_stub
    module._test_capabilities = capabilities
    module._test_resource_requirements = resource_requirements
    return module


def _template_profile(module):
    return module.load_tacker_profile(QUALIFICATION_PROFILE_PATH)


def _valid_profile(module):
    profile = _template_profile(module)
    trials = {
        "serial": [80.0] * 10,
        "two_stream": [90.0] * 10,
        "full_mlp_overlap_graph_pb0": [100.0] * 10,
    }
    for candidate in profile["candidates"]:
        variant_id = candidate["variant_id"]
        candidate["benchmark_candidate_name"] = (
            "current_tacker" if variant_id == "full_mlp_overlap_graph_pb0" else variant_id
        )
        candidate["correctness"] = {
            "valid": True,
            "actual_execution_mode": candidate["execution_mode"],
            "fallback_reason": None,
        }
        if candidate["execution_mode"] == "tacker":
            candidate["resources"] = {
                "block_threads": 384,
                "registers_per_thread": 32,
                "static_shared_memory_bytes": 0,
                "max_threads_per_block": 1024,
                "active_blocks_per_sm": 1,
                "occupancy": 0.5,
            }
            candidate["correctness"].update(
                {
                    "psnr_drop_db": 0.05,
                    "ssim_drop": 0.0001,
                    "lpips_increase": 0.0001,
                }
            )
            # Explicitly diagnostic: neither value may veto this fastest,
            # correctness-valid candidate.
            candidate["diagnostics"] = {
                "raster_slowdown_pct": 25.0,
                "mixed_p50_ms": 6.0,
                "solo_raster_p50_ms": 4.0,
                "solo_head_p50_ms": 1.0,
            }
        candidate["performance"] = {
            "trial_count": len(trials[variant_id]),
            "round_indices": list(range(len(trials[variant_id]))),
            "throughput_fps_trials": trials[variant_id],
            "median_throughput_fps": trials[variant_id][0],
        }
    profile["selection"] = {
        "eligible_variant_ids": ["full_mlp_overlap_graph_pb0", "two_stream", "serial"],
        "ineligible_variant_ids": [],
        "global_median_fps_ranking": [
            "full_mlp_overlap_graph_pb0",
            "two_stream",
            "serial",
        ],
        "experimental_winner_variant_id": "full_mlp_overlap_graph_pb0",
        "deployment_winner_variant_id": "full_mlp_overlap_graph_pb0",
        "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
        "equivalence": {
            "fraction": 0.005,
            "candidate_variant_ids_in_preference_order": ["full_mlp_overlap_graph_pb0"],
            "preferred_variant_id": "full_mlp_overlap_graph_pb0",
        },
        "promotion": {
            "challenger_variant_id": "full_mlp_overlap_graph_pb0",
            "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
            "minimum_median_fps_ratio": 1.01,
            "minimum_bootstrap_lower_exclusive": 1.0,
            "required": False,
            "passed": True,
            "decision": "incumbent_is_global_winner",
            "candidate_evaluations": [],
        },
    }
    profile["deployment"] = {"enabled": True, "valid": True}
    profile["provenance"] = {
        "template": False,
        "input_sha256": {"synthetic": "0" * 64},
    }
    profile["profile_sha256"] = module.profile_sha256(profile)
    return profile


def _paired_comparison(
    module,
    challenger,
    incumbent,
    resamples=10000,
    seed=0,
):
    challenger_performance = challenger["performance"]
    incumbent_performance = incumbent["performance"]
    challenger_trials = challenger_performance["throughput_fps_trials"]
    incumbent_trials = incumbent_performance["throughput_fps_trials"]
    label = "{}-vs-{}".format(
        challenger["benchmark_candidate_name"],
        incumbent["benchmark_candidate_name"],
    )
    lower, upper = module.layers.selection._paired_bootstrap_interval(
        challenger_trials,
        incumbent_trials,
        resamples,
        seed,
        label,
    )
    ratios = [
        challenger_fps / incumbent_fps
        for challenger_fps, incumbent_fps in zip(
            challenger_trials, incumbent_trials
        )
    ]
    return {
        "candidate": challenger["benchmark_candidate_name"],
        "reference": incumbent["benchmark_candidate_name"],
        "round_indices": list(challenger_performance["round_indices"]),
        "paired_fps_ratios": ratios,
        "median_paired_fps_ratio": statistics.median(ratios),
        "median_fps_ratio": (
            challenger_performance["median_throughput_fps"]
            / incumbent_performance["median_throughput_fps"]
        ),
        "paired_bootstrap_95_ci": {
            "lower": lower,
            "upper": upper,
            "confidence": 0.95,
            "resamples": resamples,
            "seed": seed,
            "statistic": "median(candidate_fps)/median(reference_fps)",
            "resampling_unit": "paired_round",
            "percentile_method": "linear_type_7",
        },
    }


def _promotion_evaluation(module, challenger, incumbent, two_stream):
    comparison = _paired_comparison(module, challenger, incumbent)
    ratio = comparison["median_fps_ratio"]
    lower = comparison["paired_bootstrap_95_ci"]["lower"]
    challenger_fps = challenger["performance"]["median_throughput_fps"]
    floor_ratios = {
        "two_stream": (
            challenger_fps
            / two_stream["performance"]["median_throughput_fps"]
        ),
        incumbent["variant_id"]: (
            challenger_fps
            / incumbent["performance"]["median_throughput_fps"]
        ),
    }
    ratio_passed = ratio >= 1.01
    ci_passed = lower > 1.0
    floor_passed = all(value >= 1.0 for value in floor_ratios.values())
    return {
        "candidate_variant_id": challenger["variant_id"],
        "passed": ratio_passed and ci_passed and floor_passed,
        "paired_comparison": comparison,
        "criteria": {
            "median_fps_ratio": {
                "observed": ratio,
                "required_min": 1.01,
                "passed": ratio_passed,
            },
            "paired_bootstrap_95_ci_lower": {
                "observed": lower,
                "required_strictly_greater_than": 1.0,
                "passed": ci_passed,
            },
            "baseline_fps_ratios": {
                "observed": floor_ratios,
                "required_min": 1.0,
                "passed": floor_passed,
            },
        },
    }


def _profile_with_challenger(module, challenger_trials):
    """Build admission-shaped evidence for one current-ABI challenger."""

    profile = _valid_profile(module)
    incumbent = profile["candidates"][2]
    two_stream = profile["candidates"][1]
    challenger = deepcopy(incumbent)
    challenger["variant_id"] = "future"
    challenger["benchmark_candidate_name"] = "future"
    challenger["persistent_blocks"] = 80
    challenger["performance"] = {
        "trial_count": len(challenger_trials),
        "round_indices": list(range(len(challenger_trials))),
        "throughput_fps_trials": list(challenger_trials),
        "median_throughput_fps": statistics.median(challenger_trials),
    }
    profile["candidates"].append(challenger)
    ranking = sorted(
        profile["candidates"],
        key=lambda candidate: (
            -candidate["performance"]["median_throughput_fps"],
            candidate["benchmark_candidate_name"],
        ),
    )
    top_fps = ranking[0]["performance"]["median_throughput_fps"]
    equivalent = [
        candidate
        for candidate in ranking
        if (
            top_fps - candidate["performance"]["median_throughput_fps"]
        )
        / top_fps
        <= 0.005
    ]
    equivalent.sort(key=lambda candidate: candidate["benchmark_candidate_name"])
    equivalent_ids = [candidate["variant_id"] for candidate in equivalent]
    evaluation = _promotion_evaluation(
        module, challenger, incumbent, two_stream
    )
    selected = challenger if evaluation["passed"] else incumbent
    profile["selected_variant_id"] = selected["variant_id"]
    profile["manifest"]["persistent_blocks"] = selected["persistent_blocks"]
    profile["manifest_sha256"] = module.manifest_sha256(profile["manifest"])
    promotion = {
        "challenger_variant_id": challenger["variant_id"],
        "incumbent_variant_id": incumbent["variant_id"],
        "minimum_median_fps_ratio": 1.01,
        "minimum_bootstrap_lower_exclusive": 1.0,
        "required": True,
        "passed": evaluation["passed"],
        "decision": (
            "promoted_equivalent_challenger"
            if evaluation["passed"]
            else "retained_incumbent"
        ),
        "candidate_evaluations": [evaluation],
        "paired_comparison": evaluation["paired_comparison"],
        "median_fps_ratio": evaluation["criteria"]["median_fps_ratio"][
            "observed"
        ],
        "paired_bootstrap_95_ci_lower": evaluation["criteria"]
        ["paired_bootstrap_95_ci_lower"]["observed"],
        "criteria": evaluation["criteria"],
    }
    profile["selection"] = {
        "eligible_variant_ids": [candidate["variant_id"] for candidate in ranking],
        "ineligible_variant_ids": [],
        "global_median_fps_ranking": [
            candidate["variant_id"] for candidate in ranking
        ],
        "experimental_winner_variant_id": ranking[0]["variant_id"],
        "deployment_winner_variant_id": selected["variant_id"],
        "incumbent_variant_id": incumbent["variant_id"],
        "equivalence": {
            "fraction": 0.005,
            "candidate_variant_ids_in_preference_order": equivalent_ids,
            "preferred_variant_id": equivalent_ids[0],
        },
        "promotion": promotion,
    }
    profile["profile_sha256"] = module.profile_sha256(profile)
    return profile


class ReLU:
    def __init__(self, log=None, label="relu"):
        self.log = log
        self.label = label

    def __call__(self, value):
        if self.log is not None:
            self.log.append((self.label, value.value))
        return value


class Linear:
    def __init__(self, in_features, out_features, value_fn=None, log=None, label="linear"):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = FakeTensor(0, (out_features, in_features), "float32")
        self.bias = FakeTensor(0, (out_features,), "float32")
        self.value_fn = value_fn or (lambda value: value)
        self.log = log
        self.label = label
        self.calls = 0

    def __call__(self, value):
        self.calls += 1
        if self.log is not None:
            self.log.append((self.label, value.value))
        return FakeTensor(self.value_fn(value.value), value.shape, "float32")


class Sequential:
    def __init__(self, *modules):
        self.modules = list(modules)

    def __iter__(self):
        return iter(self.modules)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return Sequential(*self.modules[item])
        return self.modules[item]

    def __call__(self, value):
        for module in self.modules:
            value = module(value)
        return value


def _exact_head(output_width):
    return Sequential(
        ReLU(),
        Linear(128, 128),
        ReLU(),
        Linear(128, output_width),
    )


def _exact_model(training=False):
    args = types.SimpleNamespace(
        no_dx=False,
        no_ds=False,
        no_dr=False,
        no_do=False,
        no_dshs=False,
        apply_rotation=False,
        static_mlp=False,
        empty_voxel=False,
    )
    network = types.SimpleNamespace(
        W=128,
        D=0,
        args=args,
        pos_deform=_exact_head(3),
        scales_deform=_exact_head(3),
        rotations_deform=_exact_head(4),
        opacity_deform=_exact_head(1),
        shs_deform=_exact_head(48),
    )
    deformation = types.SimpleNamespace(
        training=training,
        deformation_net=network,
        pos_poc=FakeTensor(),
        rotation_scaling_poc=FakeTensor(),
    )
    return types.SimpleNamespace(
        _deformation=deformation,
        get_xyz=FakeTensor(shape=(111525, 3)),
        scaling_activation=lambda value: value,
        rotation_activation=lambda value: value,
        opacity_activation=lambda value: value,
    )


class ProfileContractTest(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()

    def test_repository_profiles_are_explicit_hashed_and_fail_closed(self):
        for arch, gpu in (("sm_86", "NVIDIA RTX A6000"), ("sm_87", "Orin")):
            with self.subTest(arch=arch), mock.patch.dict(os.environ, {
                "TACKER_CUDA_ARCH": arch, "TACKER_GPU_NAME": gpu,
            }):
                module = _load_module()
                path = ROOT / "profiles" / ("flame_steak_" + arch.replace("_", "") + ".qualification.json")
                original = path.read_bytes()
                profile, digest, resolved = module.load_tacker_profile_snapshot(path)
                self.assertEqual(profile["selected_variant_id"], "full_mlp_overlap_graph_pb0")
                self.assertNotIn("legacy_pos_l1", [c["variant_id"] for c in profile["candidates"]])
                self.assertEqual(module.manifest_sha256(profile["manifest"]), profile["manifest_sha256"])
                self.assertEqual(digest, hashlib.sha256(original).hexdigest())
                self.assertEqual(resolved, path.resolve())
                self.assertEqual(module.tacker_profile_admission_reason(profile),
                                 "Tacker profile deployment is disabled")
                self.assertEqual(original, path.read_bytes())

    def test_omitted_profile_never_reads_an_implicit_file(self):
        with mock.patch.object(self.module.layers.profiles, "_stable_profile_bytes") as read:
            for loader in (self.module.load_tacker_profile, self.module.load_tacker_profile_snapshot):
                with self.assertRaisesRegex(self.module.TackerProfileError, "explicit Tacker profile is required"):
                    loader()
            read.assert_not_called()

    def test_renderer_profile_returns_variant_only_for_selected_tacker_candidate(self):
        profile = _template_profile(self.module)
        tacker_id = profile["selected_variant_id"]
        for selected_id in (tacker_id, "serial", "two_stream"):
            with self.subTest(selected_id=selected_id):
                profile["selected_variant_id"] = selected_id
                profile["profile_sha256"] = self.module.profile_sha256(profile)
                loaded, variant, _, _, error = self.module.layers.profiles.load_renderer_profile(
                    profile_override=profile, profile_path=None,
                    profile_snapshot_error=None, qualification_mode=True,
                )
                self.assertIsNone(error)
                self.assertEqual(loaded, profile)
                if selected_id == tacker_id:
                    self.assertEqual(variant.variant_id, selected_id)
                    self.assertEqual(variant.persistent_blocks, profile["manifest"]["persistent_blocks"])
                else:
                    self.assertIsNone(variant)

    def test_explicit_override_is_validated_and_copied_without_file_access(self):
        source = self.module.load_tacker_profile(QUALIFICATION_PROFILE_PATH)
        with mock.patch.object(self.module.layers.profiles, "_stable_profile_bytes") as read:
            profile, digest, path = self.module.load_tacker_profile_snapshot(profile_override=source)
            self.assertEqual(profile, source)
            self.assertIsNot(profile, source)
            self.assertIsNone(digest)
            self.assertIsNone(path)
            profile["deployment"]["enabled"] = True
            self.assertFalse(source["deployment"]["enabled"])
            with self.assertRaisesRegex(self.module.TackerProfileError, "mutually exclusive"):
                self.module.load_tacker_profile(QUALIFICATION_PROFILE_PATH, profile_override=source)
            source["profile_sha256"] = "0" * 64
            with self.assertRaisesRegex(self.module.TackerProfileError, "SHA-256"):
                self.module.load_tacker_profile(profile_override=source)
            read.assert_not_called()

    def test_profile_file_uses_one_stable_regular_file_snapshot(self):
        source = QUALIFICATION_PROFILE_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_bytes(source)
            profile, digest, resolved = self.module.load_tacker_profile_snapshot(
                path
            )
            self.assertEqual(digest, hashlib.sha256(source).hexdigest())
            self.assertEqual(resolved, path.resolve())
            self.assertEqual(profile["schema_version"], 2)

            symlink = Path(directory) / "profile-link.json"
            symlink.symlink_to(path)
            with self.assertRaisesRegex(
                self.module.TackerProfileError, "symbolic link"
            ):
                self.module.load_tacker_profile(symlink)

    def test_old_schema_and_partition_are_rejected(self):
        profile = _template_profile(self.module)
        with self.assertRaisesRegex(self.module.TackerProfileError, "schema_version"):
            self.module.validate_tacker_profile(dict(profile, schema_version=1))
        candidate = profile["candidates"][2]
        candidate["partition"]["kind"] = "first_linear_heads"
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        with self.assertRaises(self.module.TackerProfileError):
            self.module.validate_tacker_profile(profile)

    def test_missing_profile_has_visible_fail_closed_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            with self.assertRaisesRegex(
                self.module.TackerProfileError, "cannot load Tacker profile"
            ):
                self.module.load_tacker_profile(missing)

    def test_hash_mismatch_and_weakened_correctness_gate_are_rejected(self):
        profile = _valid_profile(self.module)
        profile["manifest"]["persistent_blocks"] = 3
        with self.assertRaisesRegex(self.module.TackerProfileError, "SHA-256"):
            self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        profile["correctness_thresholds"]["psnr_drop_db_max"] = 0.051
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        with self.assertRaisesRegex(self.module.TackerProfileError, "weakens"):
            self.module.validate_tacker_profile(profile)

    def test_v2_profile_accepts_any_exact_canonical_workload(self):
        profile = _valid_profile(self.module)
        workload_key = "coffee_martini:14000:123456:1352x1014:sm_86"
        profile["workload_key"] = workload_key
        profile["manifest"].update(
            {
                "workload_key": workload_key,
                "workload": "coffee_martini",
                "iteration": 14000,
                "gaussian_count": 123456,
                "resolution": [1352, 1014],
            }
        )
        profile["manifest_sha256"] = self.module.manifest_sha256(
            profile["manifest"]
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        self.assertIs(self.module.validate_tacker_profile(profile), profile)

    def test_v2_workload_key_and_manifest_must_match(self):
        profile = _valid_profile(self.module)
        profile["workload_key"] = (
            "coffee_martini:14000:123456:1352x1014:sm_86"
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError, "manifest.workload_key"
        ):
            self.module.validate_tacker_profile(profile)

    def test_v2_requires_tile_resource_and_equivalence_contracts(self):
        for field, message in (
            ("tile_shape", "tile_shape"),
            ("resources", "resources"),
        ):
            profile = _valid_profile(self.module)
            del profile["candidates"][2][field]
            profile["profile_sha256"] = self.module.profile_sha256(profile)
            with self.assertRaisesRegex(self.module.TackerProfileError, message):
                self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        del profile["selection"]["equivalence"]
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        with self.assertRaisesRegex(
            self.module.TackerProfileError, "selection.equivalence"
        ):
            self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        profile["note"] = float("nan")
        with self.assertRaisesRegex(
            self.module.TackerProfileError, "non-canonical data"
        ):
            self.module.validate_tacker_profile(profile)

    def test_oversized_json_integer_fails_closed_without_overflowing(self):
        profile = _valid_profile(self.module)
        profile["candidates"][2]["performance"]["throughput_fps_trials"][
            0
        ] = 10**309
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        reason = self.module.tacker_profile_admission_reason(profile)

        self.assertIsInstance(reason, str)
        self.assertIn("finite", reason)

    def test_qos_diagnostics_are_not_runtime_gates_but_quality_is(self):
        profile = _valid_profile(self.module)
        self.assertIsNone(self.module.tacker_profile_admission_reason(profile))

        selected = next(
            item
            for item in profile["candidates"]
            if item["variant_id"] == "full_mlp_overlap_graph_pb0"
        )
        selected["diagnostics"].update(
            {
                "raster_slowdown_pct": 500.0,
                "mixed_p50_ms": 50.0,
                "solo_raster_p50_ms": 1.0,
                "solo_head_p50_ms": 1.0,
            }
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        self.assertIsNone(self.module.tacker_profile_admission_reason(profile))

        for key, value in (
            ("psnr_drop_db", 0.051),
            ("ssim_drop", 0.00011),
            ("lpips_increase", 0.00011),
        ):
            failing = deepcopy(profile)
            failing_selected = next(
                item
                for item in failing["candidates"]
                if item["variant_id"] == "full_mlp_overlap_graph_pb0"
            )
            failing_selected["correctness"][key] = value
            failing["profile_sha256"] = self.module.profile_sha256(failing)
            self.assertIn("correctness threshold", self.module.tacker_profile_admission_reason(failing))


    def test_selection_and_measurement_tampering_breaks_profile_hash(self):
        profile = _valid_profile(self.module)
        profile["provenance"]["input_sha256"]["synthetic"] = "1" * 64
        with self.assertRaisesRegex(self.module.TackerProfileError, "selection SHA-256"):
            self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        profile["selected_variant_id"] = "two_stream"
        profile["selection"]["deployment_winner_variant_id"] = "two_stream"
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        with self.assertRaisesRegex(
            self.module.TackerProfileError,
            "cannot select a baseline|experimental FPS argmax",
        ):
            self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        profile["candidates"][2]["performance"]["throughput_fps_trials"][0] = 999.0
        with self.assertRaisesRegex(
            self.module.TackerProfileError,
            "median_throughput_fps|selection SHA-256",
        ):
            self.module.validate_tacker_profile(profile)

        profile = _valid_profile(self.module)
        profile["candidates"][2]["performance"] = {
            "trial_count": 10,
            "round_indices": list(range(10)),
            "throughput_fps_trials": [85.0] * 10,
            "median_throughput_fps": 85.0,
        }
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        with self.assertRaisesRegex(
            self.module.TackerProfileError,
            "ranking disagrees",
        ):
            self.module.validate_tacker_profile(profile)

    def test_v2_selects_one_of_multiple_current_abi_candidates(self):
        profile = _valid_profile(self.module)
        alternative = deepcopy(profile["candidates"][2])
        alternative["variant_id"] = "graph_pb80"
        alternative["benchmark_candidate_name"] = "future"
        alternative["persistent_blocks"] = 80
        alternative["performance"] = {
            "trial_count": 10,
            "round_indices": list(range(10)),
            "throughput_fps_trials": [101.0] * 10,
            "median_throughput_fps": 101.0,
        }
        profile["candidates"].append(alternative)
        profile["selected_variant_id"] = alternative["variant_id"]
        profile["manifest"]["persistent_blocks"] = 80
        profile["manifest_sha256"] = self.module.manifest_sha256(
            profile["manifest"]
        )
        profile["selection"]["experimental_winner_variant_id"] = alternative[
            "variant_id"
        ]
        profile["selection"]["eligible_variant_ids"] = [
            "graph_pb80",
            "full_mlp_overlap_graph_pb0",
            "two_stream",
            "serial",
        ]
        profile["selection"]["global_median_fps_ranking"] = list(
            profile["selection"]["eligible_variant_ids"]
        )
        profile["selection"]["deployment_winner_variant_id"] = alternative[
            "variant_id"
        ]
        profile["selection"]["equivalence"] = {
            "fraction": 0.005,
            "candidate_variant_ids_in_preference_order": [
                alternative["variant_id"]
            ],
            "preferred_variant_id": alternative["variant_id"],
        }
        incumbent = profile["candidates"][2]
        two_stream = profile["candidates"][1]
        evaluation = _promotion_evaluation(
            self.module, alternative, incumbent, two_stream
        )
        profile["selection"]["promotion"] = {
            "challenger_variant_id": alternative["variant_id"],
            "incumbent_variant_id": incumbent["variant_id"],
            "minimum_median_fps_ratio": 1.01,
            "minimum_bootstrap_lower_exclusive": 1.0,
            "required": True,
            "passed": True,
            "decision": "promoted_equivalent_challenger",
            "candidate_evaluations": [evaluation],
            "paired_comparison": evaluation["paired_comparison"],
            "median_fps_ratio": evaluation["criteria"]["median_fps_ratio"][
                "observed"
            ],
            "paired_bootstrap_95_ci_lower": evaluation["criteria"]
            ["paired_bootstrap_95_ci_lower"]["observed"],
            "criteria": evaluation["criteria"],
        }
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        self.assertIs(self.module.validate_tacker_profile(profile), profile)
        self.assertEqual(
            self.module.selected_tacker_candidate(profile)["persistent_blocks"],
            80,
        )

    def test_runtime_uses_benchmark_name_for_exact_and_equivalence_ties(self):
        profile = _valid_profile(self.module)
        incumbent = profile["candidates"][2]
        two_stream = profile["candidates"][1]
        challengers = []
        for benchmark_name, variant_id, persistent_blocks in (
            ("alpha", "zz_variant", 80),
            ("zeta", "aa_variant", 96),
        ):
            challenger = deepcopy(incumbent)
            challenger["benchmark_candidate_name"] = benchmark_name
            challenger["variant_id"] = variant_id
            challenger["persistent_blocks"] = persistent_blocks
            challenger["performance"] = {
                "trial_count": 10,
                "round_indices": list(range(10)),
                "throughput_fps_trials": [102.0] * 10,
                "median_throughput_fps": 102.0,
            }
            profile["candidates"].append(challenger)
            challengers.append(challenger)

        preferred = challengers[0]
        evaluations = [
            _promotion_evaluation(
                self.module, challenger, incumbent, two_stream
            )
            for challenger in challengers
        ]
        selected_evaluation = evaluations[0]
        profile["selected_variant_id"] = preferred["variant_id"]
        profile["manifest"]["persistent_blocks"] = preferred[
            "persistent_blocks"
        ]
        profile["manifest_sha256"] = self.module.manifest_sha256(
            profile["manifest"]
        )
        profile["selection"] = {
            "eligible_variant_ids": [
                "zz_variant",
                "aa_variant",
                "full_mlp_overlap_graph_pb0",
                "two_stream",
                "serial",
            ],
            "ineligible_variant_ids": [],
            "global_median_fps_ranking": [
                "zz_variant",
                "aa_variant",
                "full_mlp_overlap_graph_pb0",
                "two_stream",
                "serial",
            ],
            "experimental_winner_variant_id": "zz_variant",
            "deployment_winner_variant_id": "zz_variant",
            "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
            "equivalence": {
                "fraction": 0.005,
                "candidate_variant_ids_in_preference_order": [
                    "zz_variant",
                    "aa_variant",
                ],
                "preferred_variant_id": "zz_variant",
            },
            "promotion": {
                "challenger_variant_id": "zz_variant",
                "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
                "minimum_median_fps_ratio": 1.01,
                "minimum_bootstrap_lower_exclusive": 1.0,
                "required": True,
                "passed": True,
                "decision": "promoted_equivalent_challenger",
                "candidate_evaluations": evaluations,
                "paired_comparison": selected_evaluation[
                    "paired_comparison"
                ],
                "median_fps_ratio": selected_evaluation["criteria"][
                    "median_fps_ratio"
                ]["observed"],
                "paired_bootstrap_95_ci_lower": selected_evaluation[
                    "criteria"
                ]["paired_bootstrap_95_ci_lower"]["observed"],
                "criteria": selected_evaluation["criteria"],
            },
        }
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        self.assertIs(self.module.validate_tacker_profile(profile), profile)
        self.assertEqual(
            self.module.selected_tacker_candidate(profile)[
                "benchmark_candidate_name"
            ],
            "alpha",
        )

    def test_runtime_recomputes_promotion_and_rejects_forged_incumbent_retention(self):
        profile = _profile_with_challenger(self.module, [102.0] * 10)
        incumbent = profile["candidates"][2]
        evaluation = profile["selection"]["promotion"][
            "candidate_evaluations"
        ][0]
        self.assertTrue(evaluation["passed"])

        # Forge a self-consistent-looking retained-incumbent decision while
        # leaving the raw trials and paired evidence untouched.  Runtime must
        # derive the actual passing challenger instead of trusting `passed`.
        profile["selected_variant_id"] = incumbent["variant_id"]
        profile["selection"]["deployment_winner_variant_id"] = incumbent[
            "variant_id"
        ]
        profile["selection"]["promotion"]["passed"] = False
        profile["selection"]["promotion"]["decision"] = "retained_incumbent"
        profile["manifest"]["persistent_blocks"] = incumbent[
            "persistent_blocks"
        ]
        profile["manifest_sha256"] = self.module.manifest_sha256(
            profile["manifest"]
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError,
            "deployment winner disagrees with recomputed incumbent promotion",
        ):
            self.module.validate_tacker_profile(profile)

    def test_runtime_recomputes_bootstrap_and_rejects_forged_ci(self):
        trials = [80.0] * 4 + [102.0] * 6
        one_sample_lower, _ = self.module.layers.selection._paired_bootstrap_interval(
            trials,
            [100.0] * 10,
            1,
            3,
            "future-vs-current_tacker",
        )
        self.assertGreater(one_sample_lower, 1.0)
        profile = _profile_with_challenger(self.module, trials)
        promotion = profile["selection"]["promotion"]
        evaluation = promotion["candidate_evaluations"][0]
        self.assertGreaterEqual(
            evaluation["criteria"]["median_fps_ratio"]["observed"], 1.01
        )
        self.assertLessEqual(
            evaluation["criteria"]["paired_bootstrap_95_ci_lower"]["observed"],
            1.0,
        )

        # Forge every recorded CI-derived decision field, including the top
        # summary.  The original trials still determine a failing lower bound.
        fake_lower = 1.001
        comparison = evaluation["paired_comparison"]
        comparison["paired_bootstrap_95_ci"]["lower"] = fake_lower
        evaluation["criteria"]["paired_bootstrap_95_ci_lower"].update(
            {"observed": fake_lower, "passed": True}
        )
        evaluation["passed"] = True
        challenger = profile["candidates"][-1]
        profile["selected_variant_id"] = challenger["variant_id"]
        profile["selection"]["deployment_winner_variant_id"] = challenger[
            "variant_id"
        ]
        promotion.update(
            {
                "passed": True,
                "decision": "promoted_equivalent_challenger",
                "paired_bootstrap_95_ci_lower": fake_lower,
            }
        )
        profile["manifest"]["persistent_blocks"] = challenger[
            "persistent_blocks"
        ]
        profile["manifest_sha256"] = self.module.manifest_sha256(
            profile["manifest"]
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError,
            "paired bootstrap lower.*whole-run trials",
        ):
            self.module.validate_tacker_profile(profile)

    def test_runtime_rejects_nonformal_bootstrap_configuration(self):
        profile = _profile_with_challenger(self.module, [102.0] * 10)
        interval = profile["selection"]["promotion"][
            "candidate_evaluations"
        ][0]["paired_comparison"]["paired_bootstrap_95_ci"]
        interval["resamples"] = 1
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError, "10000 resamples and seed 0"
        ):
            self.module.validate_tacker_profile(profile)

    def test_valid_incumbent_retention_cannot_waive_two_stream_floor(self):
        profile = _valid_profile(self.module)
        incumbent = profile["candidates"][2]
        two_stream = profile["candidates"][1]
        two_stream["performance"] = {
            "trial_count": 10,
            "round_indices": list(range(10)),
            "throughput_fps_trials": [100.5] * 10,
            "median_throughput_fps": 100.5,
        }
        evaluation = _promotion_evaluation(
            self.module, two_stream, incumbent, two_stream
        )
        self.assertFalse(evaluation["passed"])
        profile["selection"].update(
            {
                "eligible_variant_ids": [
                    "two_stream",
                    "full_mlp_overlap_graph_pb0",
                    "serial",
                ],
                "global_median_fps_ranking": [
                    "two_stream",
                    "full_mlp_overlap_graph_pb0",
                    "serial",
                ],
                "experimental_winner_variant_id": "two_stream",
                "deployment_winner_variant_id": "full_mlp_overlap_graph_pb0",
                "equivalence": {
                    "fraction": 0.005,
                    "candidate_variant_ids_in_preference_order": [
                        "full_mlp_overlap_graph_pb0",
                        "two_stream",
                    ],
                    "preferred_variant_id": "full_mlp_overlap_graph_pb0",
                },
                "promotion": {
                    "challenger_variant_id": "two_stream",
                    "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
                    "minimum_median_fps_ratio": 1.01,
                    "minimum_bootstrap_lower_exclusive": 1.0,
                    "required": False,
                    "passed": False,
                    "decision": "retained_incumbent",
                    "candidate_evaluations": [evaluation],
                    "paired_comparison": evaluation["paired_comparison"],
                    "median_fps_ratio": evaluation["criteria"]
                    ["median_fps_ratio"]["observed"],
                    "paired_bootstrap_95_ci_lower": evaluation["criteria"]
                    ["paired_bootstrap_95_ci_lower"]["observed"],
                    "criteria": evaluation["criteria"],
                },
            }
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError, "slower than two_stream"
        ):
            self.module.validate_tacker_profile(profile)

    def test_v2_incumbent_variant_is_not_hard_coded_to_legacy_id(self):
        profile = _valid_profile(self.module)
        incumbent = profile["candidates"][2]
        incumbent["variant_id"] = "pos_l1_pb7000_v2"
        profile["selected_variant_id"] = incumbent["variant_id"]
        profile["selection"].update(
            {
                "eligible_variant_ids": [
                    incumbent["variant_id"],
                    "two_stream",
                    "serial",
                ],
                "global_median_fps_ranking": [
                    incumbent["variant_id"],
                    "two_stream",
                    "serial",
                ],
                "experimental_winner_variant_id": incumbent["variant_id"],
                "deployment_winner_variant_id": incumbent["variant_id"],
                "incumbent_variant_id": incumbent["variant_id"],
                "equivalence": {
                    "fraction": 0.005,
                    "candidate_variant_ids_in_preference_order": [
                        incumbent["variant_id"]
                    ],
                    "preferred_variant_id": incumbent["variant_id"],
                },
                "promotion": {
                    "challenger_variant_id": incumbent["variant_id"],
                    "incumbent_variant_id": incumbent["variant_id"],
                    "minimum_median_fps_ratio": 1.01,
                    "minimum_bootstrap_lower_exclusive": 1.0,
                    "required": False,
                    "passed": True,
                    "decision": "incumbent_is_global_winner",
                    "candidate_evaluations": [],
                },
            }
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        self.assertIs(self.module.validate_tacker_profile(profile), profile)

    def test_invalid_incumbent_does_not_waive_two_stream_fps_floor(self):
        profile = _valid_profile(self.module)
        incumbent = profile["candidates"][2]
        incumbent["correctness"] = {"valid": False}
        incumbent["performance"] = None

        challenger = deepcopy(incumbent)
        challenger["variant_id"] = "replacement"
        challenger["benchmark_candidate_name"] = "replacement"
        challenger["correctness"] = {
            "valid": True,
            "actual_execution_mode": "tacker",
            "fallback_reason": None,
            "psnr_drop_db": 0.0,
            "ssim_drop": 0.0,
            "lpips_increase": 0.0,
        }
        challenger["performance"] = {
            "trial_count": 10,
            "round_indices": list(range(10)),
            "throughput_fps_trials": [89.6] * 10,
            "median_throughput_fps": 89.6,
        }
        challenger["selection_metadata"] = {"abi_complexity": 0.0}
        profile["candidates"][1]["selection_metadata"] = {
            "abi_complexity": 1.0
        }
        profile["candidates"].append(challenger)
        profile["selected_variant_id"] = "replacement"
        profile["selection"] = {
            "eligible_variant_ids": ["two_stream", "replacement", "serial"],
            "ineligible_variant_ids": ["full_mlp_overlap_graph_pb0"],
            "global_median_fps_ranking": [
                "two_stream",
                "replacement",
                "serial",
            ],
            "experimental_winner_variant_id": "two_stream",
            "deployment_winner_variant_id": "replacement",
            "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
            "equivalence": {
                "fraction": 0.005,
                "candidate_variant_ids_in_preference_order": [
                    "replacement",
                    "two_stream",
                ],
                "preferred_variant_id": "replacement",
            },
            "promotion": {
                "challenger_variant_id": "replacement",
                "incumbent_variant_id": "full_mlp_overlap_graph_pb0",
                "minimum_median_fps_ratio": 1.01,
                "minimum_bootstrap_lower_exclusive": 1.0,
                "required": True,
                "passed": True,
                "decision": "selected_best_valid_candidate_incumbent_invalid",
                "candidate_evaluations": [],
            },
        }
        profile["profile_sha256"] = self.module.profile_sha256(profile)

        with self.assertRaisesRegex(
            self.module.TackerProfileError, "slower than two_stream"
        ):
            self.module.validate_tacker_profile(profile)

        # The invalid-incumbent path deliberately waives the 1%/bootstrap
        # stability gates, but accepts the same preferred replacement once it
        # clears the physical two-stream fallback's measured throughput.
        challenger["performance"].update(
            {
                "throughput_fps_trials": [90.1] * 10,
                "median_throughput_fps": 90.1,
            }
        )
        profile["selection"].update(
            {
                "eligible_variant_ids": ["replacement", "two_stream", "serial"],
                "global_median_fps_ranking": [
                    "replacement",
                    "two_stream",
                    "serial",
                ],
                "experimental_winner_variant_id": "replacement",
            }
        )
        profile["profile_sha256"] = self.module.profile_sha256(profile)
        self.assertIs(self.module.validate_tacker_profile(profile), profile)


class SupportGateContractTest(unittest.TestCase):

    def test_measurement_requires_exact_workload(self):
        module = _load_module()
        profile = _template_profile(module)
        manifest = profile["manifest"]
        matching = dict(workload_name=manifest["workload"], iteration=manifest["iteration"],
                        gaussian_count=manifest["gaussian_count"])
        validate = module.layers.profiles.validate_profile_workload
        validate(profile, **matching)
        for field, change in (("workload_name", "another_scene"), ("iteration", 7000), ("gaussian_count", 1234)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(profile, **dict(matching, **{field: change}))

    def test_measurement_resolution_check_covers_every_view(self):
        module = _load_module()
        profile = _valid_profile(module)
        matching = types.SimpleNamespace(image_width=1352, image_height=1014)
        mismatch = types.SimpleNamespace(image_width=800, image_height=800)
        validate = module.layers.profiles.validate_profile_view_resolutions
        validate([matching, matching], profile)
        with self.assertRaisesRegex(ValueError, "view 0 is 800x800"):
            validate([mismatch, matching], profile)
        with self.assertRaisesRegex(ValueError, "view 1 is 800x800"):
            validate([matching, mismatch], profile)


class PipelineOrderingContractTest(unittest.TestCase):

    def test_admission_failure_delegates_and_reports_reason(self):
        module = _load_module(available=False, grad_enabled=False)
        delegated = []

        class Fallback:
            def __init__(self, *_args, **_kwargs):
                self.last_fallback_reason = "CUDA is unavailable"
                self.synchronize_calls = 0

            def render_sequence(self, views):
                for view in views:
                    delegated.append(view)
                    yield {"fallback": view}

            def synchronize(self):
                self.synchronize_calls += 1

        pc = _exact_model(training=False)
        pipe = types.SimpleNamespace(
            debug=False,
            compute_cov3D_python=False,
            convert_SHs_python=False,
        )
        reason = "measured profile did not pass admission"
        with mock.patch.object(module.layers.scheduler, "TwoStreamRenderer", Fallback), mock.patch.object(
            module.layers.scheduler, "tacker_support_reason", return_value=reason
        ):
            renderer = module.TackerRenderer(
                pc,
                pipe,
                bg_color=FakeTensor(),
                cam_type="dynerf",
                profile_override=_template_profile(module),
            )
            outputs = list(renderer.render_sequence(iter(("0", "1"))))

        self.assertEqual(outputs, [{"fallback": "0"}, {"fallback": "1"}])
        self.assertEqual(delegated, ["0", "1"])
        self.assertEqual(renderer.last_fallback_reason, reason)
        self.assertFalse(renderer.last_used_tacker)
        self.assertEqual(module._test_torch.cuda.stream_count, 0)
        self.assertEqual(renderer.fallback_backend_reason, "CUDA is unavailable")
        self.assertEqual(renderer.actual_execution_mode, "serial")
        renderer.synchronize()
        self.assertEqual(renderer._fallback_renderer.synchronize_calls, 1)

    def test_omitted_profile_delegates_without_caching(self):
        module = _load_module(available=True)
        with mock.patch.object(module.layers.profiles, "_stable_profile_bytes") as read:
            renderer = module.TackerRenderer(_exact_model(), types.SimpleNamespace(), FakeTensor())
            outputs = list(renderer.render_sequence(("0", "1")))
            read.assert_not_called()
        self.assertIsNone(renderer.cached_mlp_parameters)
        self.assertIsNone(renderer._cache_ready)
        self.assertIsNone(renderer.partition)
        self.assertEqual(outputs, [{"two_stream": "0"}, {"two_stream": "1"}])
        self.assertIn("explicit Tacker profile is required", renderer.last_fallback_reason)

    def test_missing_profile_delegates_with_a_visible_profile_reason(self):
        module = _load_module(available=False, grad_enabled=False)
        pc = _exact_model(training=False)
        pipe = types.SimpleNamespace(
            debug=False,
            compute_cov3D_python=False,
            convert_SHs_python=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing-profile.json"
            renderer = module.TackerRenderer(
                pc,
                pipe,
                bg_color=FakeTensor(),
                cam_type="dynerf",
                profile_path=missing,
            )
            outputs = list(renderer.render_sequence(iter(("0", "1"))))

        self.assertEqual(outputs, [{"two_stream": "0"}, {"two_stream": "1"}])
        self.assertIn("cannot load Tacker profile", renderer.last_fallback_reason)
        self.assertEqual(renderer.actual_execution_mode, "two_stream")
        self.assertIsNone(renderer.profile_file_sha256)
        self.assertIsNone(renderer.profile_source_path)

    def test_sealed_profile_error_never_reopens_the_profile_path(self):
        module = _load_module(available=False, grad_enabled=False)
        pc = _exact_model(training=False)
        pipe = types.SimpleNamespace(
            debug=False,
            compute_cov3D_python=False,
            convert_SHs_python=False,
        )
        sealed_error = (
            "cannot load Tacker profile /sealed/missing.json: profile was "
            "absent from the sealed pre-import snapshot"
        )
        with mock.patch.object(
            module.layers.profiles,
            "load_tacker_profile_snapshot",
            side_effect=AssertionError("profile path was reopened"),
        ):
            renderer = module.TackerRenderer(
                pc,
                pipe,
                bg_color=FakeTensor(),
                cam_type="dynerf",
                profile_snapshot_error=sealed_error,
            )
            outputs = list(renderer.render_sequence(iter(("0", "1"))))

        self.assertEqual(outputs, [{"two_stream": "0"}, {"two_stream": "1"}])
        self.assertIn(sealed_error, renderer.last_fallback_reason)
        self.assertEqual(renderer.actual_execution_mode, "two_stream")

    def test_qualification_mode_requires_explicit_override(self):
        module = _load_module(available=False, grad_enabled=False)
        pc = _exact_model(training=False)
        pipe = types.SimpleNamespace(
            debug=False,
            compute_cov3D_python=False,
            convert_SHs_python=False,
        )
        renderer = module.TackerRenderer(
            pc, pipe, FakeTensor(), cam_type="dynerf", qualification_mode=True
        )

        self.assertIn("explicit profile_override", renderer.fallback_reason)
        self.assertFalse(renderer.last_qualification_mode)
        self.assertEqual(renderer.actual_execution_mode, "not_run")
        renderer.synchronize()
        self.assertIsNone(renderer._cache_ready)


if __name__ == "__main__":
    unittest.main()
