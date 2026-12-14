"""Inference-only Raster(t) + deformation-head(t+1) Tacker pipeline.

The production path is deliberately fail closed.  It is enabled only by a
hashed schema-v2 profile whose selected candidate passed correctness
qualification and offline whole-run FPS selection, plus an exact
model/rasterizer contract.  Read-only schema-v1 profiles remain runnable
during migration, but their historical Raster-QoS diagnostics are not
reinterpreted as runtime gates.
When any part of that contract is missing, :class:`TackerRenderer` delegates
the complete sequence to ``TwoStreamRenderer`` and exposes the reason.

Schema-v1 and the deployed Phase-1 candidate still use the original positional
head ABI.  Schema-v2 candidates may select the first ``Linear(128, 128)``, a
complete subset of deformation heads, or the full backbone-plus-five-head MLP.
A partition object owns the prefix, physical mixed launch, parallel work,
suffix, and stream-lifetime contract, so fused nodes are never executed a
second time by PyTorch.
"""

from copy import deepcopy
from dataclasses import dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import statistics

import torch

import diff_gaussian_rasterization as _rasterizer_module

try:
    from . import (
        GaussianRasterizer,
        GaussianRenderState,
        RenderResult,
        TwoStreamRenderer,
        _record_context_stream,
        deform_for_render,
        prepare_render_context,
        rasterize_state,
    )
except (ImportError, ValueError):  # Supports direct import in CPU contract tests.
    from gaussian_renderer import (  # type: ignore
        GaussianRasterizer,
        GaussianRenderState,
        RenderResult,
        TwoStreamRenderer,
        _record_context_stream,
        deform_for_render,
        prepare_render_context,
        rasterize_state,
    )


PROFILE_SCHEMA_VERSION = 2
LEGACY_PROFILE_SCHEMA_VERSION = 1
RASTERIZER_COMMIT = "e49506654e8e11ed8a62d22bcb693e943fdecacf"
PAIR_KEY = "raster.render_leaf+deformation.pos_deform[1].linear_128x128"
LEGACY_VARIANT_ID = "legacy_pos_l1"
LEGACY_ABI_FAMILY = "legacy_pos_l1_v1"
SELECTION_OBJECTIVE = "median_throughput_fps"


def _deployment_target_from_environment():
    """Return the exact CUDA deployment target for schema-v2 profiles.

    The qualified A6000 target remains the default.  A separately built
    deployment (for example Jetson AGX Orin) must opt in before importing this
    module so an A6000 profile can never be admitted accidentally on another
    architecture.
    """

    cuda_arch = os.environ.get("TACKER_CUDA_ARCH", "sm_86").strip().lower()
    if (
        len(cuda_arch) not in (5, 6)
        or not cuda_arch.startswith("sm_")
        or not cuda_arch[3:].isdigit()
    ):
        raise RuntimeError("TACKER_CUDA_ARCH must use the form sm_XX or sm_XXX")
    compute_capability = [int(cuda_arch[3:-1]), int(cuda_arch[-1])]
    default_gpu_name = (
        "NVIDIA RTX A6000" if cuda_arch == "sm_86" else None
    )
    gpu_name = os.environ.get("TACKER_GPU_NAME", default_gpu_name or "").strip()
    if not gpu_name:
        raise RuntimeError(
            "TACKER_GPU_NAME is required for non-default Tacker targets"
        )
    return cuda_arch, compute_capability, gpu_name


(
    DEPLOYMENT_CUDA_ARCH,
    DEPLOYMENT_COMPUTE_CAPABILITY,
    DEPLOYMENT_GPU_NAME,
) = _deployment_target_from_environment()
WORKLOAD_KEY = "flame_steak:14000:111525:1352x1014:{}".format(
    DEPLOYMENT_CUDA_ARCH
)
EQUIVALENCE_FRACTION = 0.005
PROMOTION_MIN_FPS_RATIO = 1.01
PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE = 1.0
FORMAL_BOOTSTRAP_RESAMPLES = 10000
FORMAL_BOOTSTRAP_SEED = 0
MIN_SELECTION_TRIALS = 10
MIXED_ABI_SHA256 = (
    "231c90c429321b2673b88ecd09efb40b6aedda7a23f3e061a2bcedec06d44426"
)
HEAD_ABI_SHA256 = (
    "24570aa6e67e8b9b10fa94524fec4dc03a4eb3fdc3bf822af34c2c52ce4937ac"
)
# Updated after hashing ``abi/tacker_mixed_render_heads_v2.json``.  Keeping the
# digest in the application contract makes a source/profile mismatch fail
# closed before the first physical launch.
MIXED_MULTI_ABI_SHA256 = (
    "310b15957c5920773bb03a61a37c5771f6d4570393061ece4e1805fd20989056"
)
HEAD_MULTI_ABI_SHA256 = (
    "9d6a1558acd6b642b975bcabe22abcbe3fd7242e4c9e0d635636ef4d2eb5da7f"
)
MIXED_MULTI_ABI_VERSION = 2
FIRST_LINEAR_PARTITION_KIND = "first_linear_heads"
PACKED_FIRST_LINEAR_PARTITION_KIND = "packed_first_linear_heads"
WHOLE_HEAD_PARTITION_KIND = "whole_heads"
FULL_MLP_PARTITION_KIND = "full_mlp"
FULL_MLP_OVERLAP_PARTITION_KIND = "full_mlp_overlap"
FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND = "full_mlp_overlap_graph"
FIRST_LINEAR_ABI_FAMILY = "first_linear_heads_v2"
PACKED_FIRST_LINEAR_ABI_FAMILY = "packed_first_linear_v3"
WHOLE_HEAD_ABI_FAMILY = "whole_heads_v4"
FULL_MLP_ABI_FAMILY = "full_deform_mlp_v5"
FIRST_LINEAR_BACKEND = "first_linear"
PACKED_FIRST_LINEAR_BACKEND = "packed_first_linear"
WHOLE_HEAD_BACKEND = "whole_head"
FULL_MLP_BACKEND = "full_deform_mlp"
PACKED_MIXED_ABI_MANIFEST = "abi/tacker_mixed_render_packed_heads_v3.json"
WHOLE_HEAD_MIXED_ABI_MANIFEST = "abi/tacker_mixed_render_whole_heads_v4.json"
FULL_MLP_MIXED_ABI_MANIFEST = "abi/tacker_mixed_render_deform_mlp_v5.json"
PACKED_MIXED_ABI_SHA256 = (
    "c98ed90853308179443146d3022e5da072c4f507975193f7a01f4fbe4400cf40"
)
WHOLE_HEAD_MIXED_ABI_SHA256 = (
    "293b8471fc9397070f1d1ebbe1297420f24f49e6882369e2e6cf8dcd9d49b7a1"
)
FULL_MLP_MIXED_ABI_SHA256 = (
    "0472fca3de2ff8c6c37a70220a3e751918603203b0367bf321fb67f35c09c531"
)
DEFORM_MLP_ABI_SHA256 = (
    "1c8112a30ce8c5075689d3bd5ed03b8aaadbdcdf29f86cf92ee0a725af3b4900"
)
PACKED_MIXED_ABI_VERSION = 3
WHOLE_HEAD_MIXED_ABI_VERSION = 4
FULL_MLP_MIXED_ABI_VERSION = 5
PARTITION_KIND_REGISTRY = {}
HEAD_ORDER = ("pos", "scales", "rotations", "opacity", "shs")
HEAD_MODULES = {
    "pos": "pos_deform",
    "scales": "scales_deform",
    "rotations": "rotations_deform",
    "opacity": "opacity_deform",
    "shs": "shs_deform",
}
HEAD_DISABLE_FLAGS = {
    "pos": "no_dx",
    "scales": "no_ds",
    "rotations": "no_dr",
    "opacity": "no_do",
    "shs": "no_dshs",
}
HEAD_DELTA_OUTPUTS = {
    "pos": "deformation.pos_delta",
    "scales": "deformation.scales_delta",
    "rotations": "deformation.rotations_delta",
    "opacity": "deformation.opacity_delta",
    "shs": "deformation.shs_delta",
}
HEAD_OUTPUT_WIDTHS = {
    "pos": 3,
    "scales": 3,
    "rotations": 4,
    "opacity": 1,
    "shs": 48,
}
_CORRECTNESS_LIMITS = {
    "psnr_drop_db_max": 0.05,
    "ssim_drop_max": 0.0001,
    "lpips_increase_max": 0.0001,
}

# Schema-v1 profiles remain readable during migration.  Their old performance
# limits are checked for structural compatibility only; Phase 1 deliberately
# does not use them as runtime admission gates.
_LEGACY_LOCKED_LIMITS = {
    "raster_slowdown_pct_max": 5.0,
    "end_to_end_ratio_max": 1.0,
    **_CORRECTNESS_LIMITS,
}

_MEASUREMENT_KEYS = (
    "raster_slowdown_pct",
    "mixed_p50_ms",
    "solo_raster_p50_ms",
    "solo_head_p50_ms",
    "tacker_end_to_end_p50_ms",
    "two_stream_end_to_end_p50_ms",
    "psnr_drop_db",
    "ssim_drop",
    "lpips_increase",
)


class TackerProfileError(ValueError):
    """Raised when an admission profile is malformed or has a bad hash."""


def _canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def manifest_sha256(manifest):
    """Return the stable SHA-256 used by the profile's sealed manifest."""

    return hashlib.sha256(_canonical_json(manifest)).hexdigest()


_PROFILE_SEALED_KEYS = (
    "schema_version",
    "workload_key",
    "selection_objective",
    "selected_variant_id",
    "manifest",
    "manifest_sha256",
    "correctness_thresholds",
    "candidates",
    "selection",
    "deployment",
    "provenance",
)


def profile_sha256(profile):
    """Hash every schema-v2 field that can change dispatch or selection.

    Human notes and generation timestamps are intentionally outside this
    payload.  Candidate trials, correctness results, input hashes, the chosen
    variant, and the sealed workload/ABI manifest are all covered.
    """

    if not isinstance(profile, dict):
        raise TackerProfileError("profile must be a JSON object")
    payload = {key: profile.get(key) for key in _PROFILE_SEALED_KEYS}
    provenance = payload.get("provenance")
    if isinstance(provenance, dict):
        provenance = dict(provenance)
        provenance.pop("generated_at_utc", None)
        payload["provenance"] = provenance
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _is_finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _require_exact(mapping, key, expected, section):
    if key not in mapping:
        raise TackerProfileError("{}.{} is required".format(section, key))
    if mapping[key] != expected:
        raise TackerProfileError(
            "{}.{} must be {!r}".format(section, key, expected)
        )


def _workload_contract(workload_key):
    """Decode one canonical schema-v2 workload identity.

    Schema-v2 profiles are sealed to an exact scene/checkpoint/shape, but the
    validator must not hard-code one scene.  Runtime admission separately
    compares these decoded manifest fields with the loaded model and views.
    """

    if not isinstance(workload_key, str):
        raise TackerProfileError("profile.workload_key must be a string")
    parts = workload_key.split(":")
    if len(parts) != 5 or parts[4] != DEPLOYMENT_CUDA_ARCH:
        raise TackerProfileError(
            "profile.workload_key must use "
            "scene:iteration:gaussian_count:WIDTHxHEIGHT:{}".format(
                DEPLOYMENT_CUDA_ARCH
            )
        )
    workload = parts[0]
    if (
        not workload
        or workload != workload.strip().replace("-", "_").lower()
        or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789_"
            for character in workload
        )
    ):
        raise TackerProfileError(
            "profile.workload_key scene must be canonical lowercase snake_case"
        )
    try:
        iteration = int(parts[1])
        gaussian_count = int(parts[2])
        resolution_parts = parts[3].split("x")
        if len(resolution_parts) != 2:
            raise ValueError
        width, height = (int(value) for value in resolution_parts)
    except (TypeError, ValueError):
        raise TackerProfileError(
            "profile.workload_key contains invalid integer fields"
        )
    if any(
        value <= 0 for value in (iteration, gaussian_count, width, height)
    ):
        raise TackerProfileError(
            "profile.workload_key integer fields must be positive"
        )
    canonical = "{}:{}:{}:{}x{}:{}".format(
        workload,
        iteration,
        gaussian_count,
        width,
        height,
        DEPLOYMENT_CUDA_ARCH,
    )
    if workload_key != canonical:
        raise TackerProfileError(
            "profile.workload_key must use canonical integer formatting"
        )
    return {
        "workload": workload,
        "iteration": iteration,
        "gaussian_count": gaussian_count,
        "resolution": [width, height],
    }


def _validate_legacy_tacker_profile(profile):
    """Validate the read-only schema-v1 profile contract."""

    if not isinstance(profile, dict):
        raise TackerProfileError("profile must be a JSON object")
    _require_exact(
        profile,
        "schema_version",
        LEGACY_PROFILE_SCHEMA_VERSION,
        "profile",
    )

    manifest = profile.get("manifest")
    if not isinstance(manifest, dict):
        raise TackerProfileError("profile.manifest must be an object")
    digest = profile.get("manifest_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise TackerProfileError("profile.manifest_sha256 must be a SHA-256 hex string")
    expected_digest = manifest_sha256(manifest)
    if digest.lower() != expected_digest:
        raise TackerProfileError("profile manifest SHA-256 mismatch")

    _require_exact(manifest, "rasterizer_commit", RASTERIZER_COMMIT, "manifest")
    _require_exact(manifest, "pair_key", PAIR_KEY, "manifest")
    _require_exact(manifest, "cuda_arch", "sm_86", "manifest")
    _require_exact(manifest, "compute_capability", [8, 6], "manifest")
    _require_exact(manifest, "gpu_name", "NVIDIA RTX A6000", "manifest")
    _require_exact(manifest, "workload", "flame_steak", "manifest")
    _require_exact(manifest, "iteration", 14000, "manifest")
    _require_exact(manifest, "gaussian_count", 111525, "manifest")
    _require_exact(manifest, "resolution", [1352, 1014], "manifest")
    _require_exact(manifest, "physical_cta_threads", 384, "manifest")
    _require_exact(manifest, "raster_thread_range_inclusive", [0, 255], "manifest")
    _require_exact(manifest, "head_thread_range_inclusive", [256, 383], "manifest")
    _require_exact(manifest, "raster_named_barrier_id", 1, "manifest")
    _require_exact(manifest, "head_named_barrier_ids", [], "manifest")
    _require_exact(manifest, "head_input_dtype", "float16", "manifest")
    _require_exact(manifest, "head_weight_dtype", "float16", "manifest")
    _require_exact(manifest, "head_bias_dtype", "float32", "manifest")
    _require_exact(manifest, "head_accumulation_dtype", "float32", "manifest")
    _require_exact(manifest, "head_output_dtype", "float32", "manifest")

    persistent_blocks = manifest.get("persistent_blocks")
    if (
        not isinstance(persistent_blocks, int)
        or isinstance(persistent_blocks, bool)
        or persistent_blocks < 0
    ):
        raise TackerProfileError("manifest.persistent_blocks must be an int >= 0")

    thresholds = profile.get("thresholds")
    if not isinstance(thresholds, dict):
        raise TackerProfileError("profile.thresholds must be an object")
    for key, locked_limit in _LEGACY_LOCKED_LIMITS.items():
        value = thresholds.get(key)
        if not _is_finite_number(value):
            raise TackerProfileError("thresholds.{} must be finite".format(key))
        if float(value) > locked_limit:
            raise TackerProfileError(
                "thresholds.{} weakens the locked limit {}".format(
                    key, locked_limit
                )
            )
    _require_exact(
        thresholds,
        "mixed_p50_strictly_less_than_solo_sum",
        True,
        "thresholds",
    )

    admission = profile.get("admission")
    if not isinstance(admission, dict):
        raise TackerProfileError("profile.admission must be an object")
    for key in ("enabled", "valid"):
        if type(admission.get(key)) is not bool:
            raise TackerProfileError("admission.{} must be boolean".format(key))

    measurements = profile.get("measurements")
    if measurements is not None and not isinstance(measurements, dict):
        raise TackerProfileError("profile.measurements must be null or an object")
    if admission["enabled"] or admission["valid"]:
        if not isinstance(measurements, dict):
            raise TackerProfileError(
                "enabled/valid profiles require measured admission data"
            )
        for key in _MEASUREMENT_KEYS:
            if not _is_finite_number(measurements.get(key)):
                raise TackerProfileError(
                    "measurements.{} must be finite".format(key)
                )
        for key in (
            "mixed_p50_ms",
            "solo_raster_p50_ms",
            "solo_head_p50_ms",
            "tacker_end_to_end_p50_ms",
            "two_stream_end_to_end_p50_ms",
        ):
            if float(measurements[key]) <= 0.0:
                raise TackerProfileError(
                    "measurements.{} must be greater than zero".format(key)
                )
    return profile


def _require_sha256(value, label):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TackerProfileError("{} must be a lowercase SHA-256".format(label))


def _validate_v2_manifest(manifest, workload_key):
    if not isinstance(manifest, dict):
        raise TackerProfileError("profile.manifest must be an object")
    workload = _workload_contract(workload_key)
    expected = {
        "workload_key": workload_key,
        "rasterizer_commit": RASTERIZER_COMMIT,
        "cuda_arch": DEPLOYMENT_CUDA_ARCH,
        "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
        "gpu_name": DEPLOYMENT_GPU_NAME,
        "workload": workload["workload"],
        "iteration": workload["iteration"],
        "gaussian_count": workload["gaussian_count"],
        "resolution": workload["resolution"],
    }
    for key, value in expected.items():
        _require_exact(manifest, key, value, "manifest")
    persistent_blocks = manifest.get("persistent_blocks")
    if (
        type(persistent_blocks) is not int
        or persistent_blocks < 0
    ):
        raise TackerProfileError("manifest.persistent_blocks must be an int >= 0")


def _first_linear_node(head_name):
    return "deformation.{}[1].linear_128x128".format(HEAD_MODULES[head_name])


def _full_head_node(head_name):
    return "deformation.{}".format(HEAD_MODULES[head_name])


def _backbone_node():
    return "deformation.feature_out[0].linear_32x128"


def _suffix_head_nodes(head_name):
    module_name = HEAD_MODULES[head_name]
    return [
        "deformation.{}[2]".format(module_name),
        "deformation.{}[3]".format(module_name),
    ]


def _canonical_head_names(value, section):
    if not isinstance(value, list) or not value:
        raise TackerProfileError("{}.selected_heads must be a non-empty array".format(section))
    if any(not isinstance(name, str) or name not in HEAD_ORDER for name in value):
        raise TackerProfileError(
            "{}.selected_heads contains an unsupported deformation head".format(section)
        )
    if len(set(value)) != len(value):
        raise TackerProfileError("{}.selected_heads contains duplicates".format(section))
    canonical = [name for name in HEAD_ORDER if name in value]
    if value != canonical:
        raise TackerProfileError(
            "{}.selected_heads must use canonical head order".format(section)
        )
    return tuple(canonical)


def _validate_candidate_resources(candidate, section, require_measured=False):
    if "resources" not in candidate:
        raise TackerProfileError("{}.resources is required".format(section))
    resources = candidate["resources"]
    if resources is None:
        if require_measured:
            raise TackerProfileError(
                "{}.resources must be measured for a correctness-valid v2 ABI candidate"
                .format(section)
            )
        return
    if not isinstance(resources, dict):
        raise TackerProfileError("{}.resources must be null or an object".format(section))
    for name, value in resources.items():
        if value is not None and (
            not _is_finite_number(value) or float(value) < 0.0
        ):
            raise TackerProfileError(
                "{}.resources.{} must be null or a finite non-negative number"
                .format(section, name)
            )
    if require_measured:
        for name in (
            "registers_per_thread",
            "static_shared_memory_bytes",
            "max_threads_per_block",
            "active_blocks_per_sm",
        ):
            if not _is_finite_number(resources.get(name)):
                raise TackerProfileError(
                    "{}.resources.{} is required for runtime filtering".format(
                        section, name
                    )
                )
        if int(resources["active_blocks_per_sm"]) < 1:
            raise TackerProfileError(
                "{}.resources.active_blocks_per_sm must be >= 1".format(section)
            )


def _validate_pos_l1_v2_candidate(candidate):
    """Validate a current-ABI pos-L1 variant (including block-count scans)."""

    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    expected = {
        "execution_mode": "tacker",
        "pair_key": PAIR_KEY,
        "cuda_symbol": "tacker_mix_render_head_v1",
        "abi_manifest_sha256": MIXED_ABI_SHA256,
        "physical_cta_threads": 384,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "persistent_blocks": candidate.get("persistent_blocks"),
    }
    for key, value in expected.items():
        _require_exact(candidate, key, value, section)
    persistent_blocks = candidate.get("persistent_blocks")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise TackerProfileError(
            "{}.persistent_blocks must be an int >= 0".format(section)
        )
    fused_nodes = candidate.get("fused_nodes")
    if fused_nodes != [
        "raster.render_leaf",
        "deformation.pos_deform[1].linear_128x128",
    ]:
        raise TackerProfileError("{}.fused_nodes changed".format(section))
    task_graph = {
        "parallel_nodes": [
            "deformation.scales_deform",
            "deformation.rotations_deform",
            "deformation.opacity_deform",
            "deformation.shs_deform",
        ],
        "suffix_nodes": [
            "deformation.pos_deform[2]",
            "deformation.pos_deform[3]",
            "deformation.apply_residuals",
        ],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
            "deformation.pos_delta",
        ],
    }
    for key, value in task_graph.items():
        _require_exact(candidate, key, value, section)
    subgroups = candidate.get("backend_subgroups")
    if subgroups != [
        {
            "name": "pos_deform_l1",
            "thread_range_inclusive": [256, 383],
            "threads": 128,
            "named_barrier_ids": [],
        }
    ]:
        raise TackerProfileError("{}.backend_subgroups changed".format(section))
    tensor_contract = candidate.get("tensor_contract")
    if not isinstance(tensor_contract, dict):
        raise TackerProfileError("{}.tensor_contract must be an object".format(section))
    expected_dtypes = {
        "input_dtype": "float16",
        "weight_dtype": "float16",
        "bias_dtype": "float32",
        "accumulation_dtype": "float32",
        "output_dtype": "float32",
    }
    for key, value in expected_dtypes.items():
        _require_exact(tensor_contract, key, value, "{}.tensor_contract".format(section))
    capability = candidate.get("capability_requirements")
    if not isinstance(capability, dict):
        raise TackerProfileError(
            "{}.capability_requirements must be an object".format(section)
        )
    _require_exact(capability, "cuda_arch", DEPLOYMENT_CUDA_ARCH, "{}.capability_requirements".format(section))
    _require_exact(capability, "compute_capability", DEPLOYMENT_COMPUTE_CAPABILITY, "{}.capability_requirements".format(section))
    _require_exact(candidate, "tile_shape", [16, 16], section)
    _validate_candidate_resources(candidate, section)


def _validate_first_linear_v2_candidate(candidate):
    """Validate the generic C1/C2 first-linear mixed ABI contract."""

    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", FIRST_LINEAR_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(partition.get("selected_heads"), "{}.partition".format(section))
    worker_groups = partition.get("worker_groups")
    if (
        type(worker_groups) is not int
        or worker_groups < 1
        or worker_groups > len(selected_heads)
        or worker_groups > len(HEAD_ORDER)
    ):
        raise TackerProfileError(
            "{}.partition.worker_groups must be in [1, selected head count]"
            .format(section)
        )

    expected = {
        "execution_mode": "tacker",
        "cuda_symbol": "tacker_mix_render_heads_v2",
        "abi_manifest_sha256": MIXED_MULTI_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "persistent_blocks": candidate.get("persistent_blocks"),
        "fused_nodes": ["raster.render_leaf"]
        + [_first_linear_node(name) for name in selected_heads],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in selected_heads
        ],
        "suffix_nodes": sum(
            (_suffix_head_nodes(name) for name in selected_heads), []
        )
        + ["deformation.apply_residuals"],
        "skipped_python_nodes": [
            _first_linear_node(name) for name in selected_heads
        ],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "head_inputs:deform_prefix->mixed_done",
            "head_parameters:cache_ready->mixed_done",
            "head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128 * worker_groups,
                "purpose": "head_descriptor_broadcast",
            }
        ],
        "tile_shape": [16, 16],
    }
    for key, value in expected.items():
        _require_exact(candidate, key, value, section)

    persistent_blocks = candidate.get("persistent_blocks")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise TackerProfileError(
            "{}.persistent_blocks must be an int >= 0".format(section)
        )
    expected_subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        expected_subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        )
    _require_exact(candidate, "backend_subgroups", expected_subgroups, section)

    tensor_contract = candidate.get("tensor_contract")
    if not isinstance(tensor_contract, dict):
        raise TackerProfileError("{}.tensor_contract must be an object".format(section))
    expected_dtypes = {
        "input_dtype": "float16",
        "weight_dtype": "float16",
        "bias_dtype": "float32",
        "accumulation_dtype": "float32",
        "output_dtype": "float32",
        "features": 128,
        "max_heads": 5,
    }
    for key, value in expected_dtypes.items():
        _require_exact(
            tensor_contract, key, value, "{}.tensor_contract".format(section)
        )

    capability = candidate.get("capability_requirements")
    if not isinstance(capability, dict):
        raise TackerProfileError(
            "{}.capability_requirements must be an object".format(section)
        )
    capability_section = "{}.capability_requirements".format(section)
    _require_exact(capability, "cuda_arch", DEPLOYMENT_CUDA_ARCH, capability_section)
    _require_exact(capability, "compute_capability", DEPLOYMENT_COMPUTE_CAPABILITY, capability_section)
    _require_exact(
        capability, "mixed_render_heads_abi", MIXED_MULTI_ABI_VERSION, capability_section
    )
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def first_linear_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
):
    """Build the deterministic structural half of a C1/C2 candidate.

    Offline qualification fills correctness, performance, diagnostics, and
    measured resources before deployment.  Keeping contract generation here
    prevents the tuner and runtime validator from drifting apart.
    """

    if not isinstance(variant_id, str) or not variant_id:
        raise ValueError("variant_id must be a non-empty string")
    names = _canonical_head_names(list(selected_heads), "candidate.partition")
    if (
        type(worker_groups) is not int
        or worker_groups < 1
        or worker_groups > len(names)
    ):
        raise ValueError("worker_groups must be in [1, selected head count]")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise ValueError("persistent_blocks must be an int >= 0")
    subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "partition": {
            "kind": FIRST_LINEAR_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
        },
        "fused_nodes": ["raster.render_leaf"]
        + [_first_linear_node(name) for name in names],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in names
        ],
        "suffix_nodes": sum((_suffix_head_nodes(name) for name in names), [])
        + ["deformation.apply_residuals"],
        "skipped_python_nodes": [_first_linear_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "head_inputs:deform_prefix->mixed_done",
            "head_parameters:cache_ready->mixed_done",
            "head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128 * worker_groups,
                "purpose": "head_descriptor_broadcast",
            }
        ],
        "cuda_symbol": "tacker_mix_render_heads_v2",
        "abi_manifest_sha256": MIXED_MULTI_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "weight_dtype": "float16",
            "bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": subgroups,
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_heads_abi": MIXED_MULTI_ABI_VERSION,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def _phase31_worker_subgroups(worker_groups, whole_head=False):
    subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        barrier_ids = []
        if whole_head:
            barrier_ids = [2 + worker_index, 7]
        subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": barrier_ids,
            }
        )
    return subgroups


def _validate_phase31_builder_arguments(
    variant_id, selected_heads, worker_groups, persistent_blocks
):
    if not isinstance(variant_id, str) or not variant_id:
        raise ValueError("variant_id must be a non-empty string")
    names = _canonical_head_names(list(selected_heads), "candidate.partition")
    if (
        type(worker_groups) is not int
        or worker_groups < 1
        or worker_groups > len(names)
    ):
        raise ValueError("worker_groups must be in [1, selected head count]")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise ValueError("persistent_blocks must be an int >= 0")
    return names


def packed_first_linear_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=PACKED_FIRST_LINEAR_BACKEND,
):
    """Build the deterministic C3 shared-input packed-head contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if backend != PACKED_FIRST_LINEAR_BACKEND:
        raise ValueError("packed first-linear backend must be {!r}".format(
            PACKED_FIRST_LINEAR_BACKEND
        ))
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
        "partition": {
            "kind": PACKED_FIRST_LINEAR_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf"]
        + [_first_linear_node(name) for name in names],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in names
        ],
        "suffix_nodes": sum((_suffix_head_nodes(name) for name in names), [])
        + ["deformation.apply_residuals"],
        "skipped_python_nodes": [_first_linear_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "shared_head_input:deform_prefix->mixed_done",
            "packed_head_parameters:cache_ready->mixed_done",
            "packed_head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [],
        "cuda_symbol": "tacker_mix_render_packed_heads_v3",
        "abi_manifest": PACKED_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": PACKED_MIXED_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "weight_dtype": "float16",
            "bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
            "shared_input": True,
            "weight_layout": "packed_head_out_in",
            "bias_layout": "packed_head",
            "output_layout": "packed_head_row_major",
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": _phase31_worker_subgroups(worker_groups),
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_packed_heads_abi": PACKED_MIXED_ABI_VERSION,
            "backend_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def whole_head_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=WHOLE_HEAD_BACKEND,
):
    """Build the deterministic C4 complete-head mixed contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if backend != WHOLE_HEAD_BACKEND:
        raise ValueError(
            "whole-head backend must be {!r}".format(WHOLE_HEAD_BACKEND)
        )
    backend_barriers = [
        {
            "id": 2 + worker_index,
            "participants": 128,
            "purpose": "whole_head_hidden_{}".format(worker_index),
        }
        for worker_index in range(worker_groups)
    ]
    backend_barriers.append(
        {
            "id": 7,
            "participants": 128 * worker_groups,
            "purpose": "whole_head_descriptor_broadcast",
        }
    )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": WHOLE_HEAD_ABI_FAMILY,
        "partition": {
            "kind": WHOLE_HEAD_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf"]
        + [_full_head_node(name) for name in names],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in names
        ],
        "suffix_nodes": ["deformation.apply_residuals"],
        "skipped_python_nodes": [_full_head_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "shared_head_input:deform_prefix->mixed_done",
            "whole_head_parameters:cache_ready->mixed_done",
            "whole_head_outputs:mixed_done->residual_ready",
            "render_state:residual_ready->raster_done",
        ],
        "backend_named_barriers": backend_barriers,
        "backend_shared_scratch_bytes": 512 * worker_groups,
        "cuda_symbol": "tacker_mix_render_whole_heads_v4",
        "abi_manifest": WHOLE_HEAD_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": WHOLE_HEAD_MIXED_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "first_weight_dtype": "float16",
            "first_bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "tail_weight_dtype": "float32",
            "tail_bias_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
            "shared_input": True,
            "output_widths": [HEAD_OUTPUT_WIDTHS[name] for name in names],
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": _phase31_worker_subgroups(
            worker_groups, whole_head=True
        ),
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_whole_heads_abi": WHOLE_HEAD_MIXED_ABI_VERSION,
            "backend_family": WHOLE_HEAD_ABI_FAMILY,
            "shared_scratch_bytes_per_worker_group": 512,
            "named_barriers_per_worker_group": 1,
            "descriptor_named_barrier_id": 7,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def full_mlp_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the deterministic Raster + complete deformation-MLP contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if names != HEAD_ORDER:
        raise ValueError("full MLP partition requires all heads in canonical order")
    if worker_groups != 1:
        raise ValueError("full MLP partition requires worker_groups == 1")
    if backend != FULL_MLP_BACKEND:
        raise ValueError(
            "full MLP backend must be {!r}".format(FULL_MLP_BACKEND)
        )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": FULL_MLP_ABI_FAMILY,
        "partition": {
            "kind": FULL_MLP_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": 1,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf", _backbone_node()]
        + [_full_head_node(name) for name in names],
        "parallel_nodes": [],
        "suffix_nodes": ["deformation.apply_residuals"],
        "skipped_python_nodes": [_backbone_node()]
        + [_full_head_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in names],
        "stream_lifetimes": [
            "deform_features:deform_prefix->mixed_done",
            "full_mlp_parameters:cache_ready->mixed_done",
            "deform_deltas:mixed_done->residual_ready",
            "render_state:residual_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128,
                "purpose": "full_deform_mlp",
            }
        ],
        "backend_shared_scratch_bytes": 14592,
        "cuda_symbol": "tacker_mix_render_deform_mlp_v5",
        "abi_manifest": FULL_MLP_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": FULL_MLP_MIXED_ABI_SHA256,
        "deform_mlp_abi_manifest_sha256": DEFORM_MLP_ABI_SHA256,
        "tensor_contract": {
            "feature_dtype": "float32",
            "feature_width": 32,
            "backbone_weight_dtype": "float32",
            "backbone_weight_layout": "input_output",
            "first_weight_dtype": "float16",
            "first_bias_dtype": "float32",
            "tail_weight_dtype": "float32",
            "tail_bias_dtype": "float32",
            "output_dtype": "float32",
            "output_widths": [HEAD_OUTPUT_WIDTHS[name] for name in names],
            "head_order": list(names),
        },
        "physical_cta_threads": 384,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": [
            {
                "name": "full_deform_mlp",
                "thread_range_inclusive": [256, 383],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        ],
        "persistent_blocks": persistent_blocks,
        "persistent_blocks_zero_policy": "direct_logical_grid",
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_deform_mlp_abi": FULL_MLP_MIXED_ABI_VERSION,
            "backend_family": FULL_MLP_ABI_FAMILY,
            "deform_mlp_threads": 128,
            "deform_mlp_named_barrier_id": 2,
            "direct_grid_default": True,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def full_mlp_overlap_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the opt-in split-prefix schedule for the unchanged ABI-v5 leaf."""

    candidate = full_mlp_candidate_contract(
        variant_id,
        selected_heads=selected_heads,
        worker_groups=worker_groups,
        persistent_blocks=persistent_blocks,
        resources=resources,
        backend=backend,
    )
    candidate["partition"]["kind"] = FULL_MLP_OVERLAP_PARTITION_KIND
    candidate["parallel_nodes"] = [
        "raster.prepare",
        "deformation.hexplane_prefix",
    ]
    candidate["stream_lifetimes"].append(
        "prepared_raster_state:raster_prepare->raster_done"
    )
    candidate["capability_requirements"][
        "prepared_raster_deform_mlp_overlap"
    ] = True
    return candidate


def full_mlp_overlap_graph_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the opt-in two-slot CUDA-Graph HexPlane prefix schedule."""

    candidate = full_mlp_overlap_candidate_contract(
        variant_id,
        selected_heads=selected_heads,
        worker_groups=worker_groups,
        persistent_blocks=persistent_blocks,
        resources=resources,
        backend=backend,
    )
    candidate["partition"]["kind"] = FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
    candidate["prefix_submission"] = {
        "backend": "torch.cuda.CUDAGraph",
        "capture_version": 1,
        "slot_count": 2,
        "static_input_copies": ["xyz", "timestamp"],
        "output_dtype": "float32",
        "output_width": 32,
    }
    candidate["stream_lifetimes"].append(
        "hexplane_graph_state:slot_capture->raster_done"
    )
    return candidate


_CANDIDATE_MEASUREMENT_KEYS = ("correctness", "performance", "diagnostics")


def _validate_deterministic_candidate_contract(candidate, expected, section):
    for key, value in expected.items():
        if key in _CANDIDATE_MEASUREMENT_KEYS:
            continue
        _require_exact(candidate, key, value, section)


def _validate_packed_first_linear_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        PACKED_FIRST_LINEAR_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    expected = packed_first_linear_candidate_contract(
        candidate["variant_id"],
        selected_heads,
        worker_groups=partition.get("worker_groups"),
        persistent_blocks=candidate.get("persistent_blocks"),
        resources=candidate.get("resources"),
        backend=partition.get("backend"),
    )
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_whole_head_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", WHOLE_HEAD_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    expected = whole_head_candidate_contract(
        candidate["variant_id"],
        selected_heads,
        worker_groups=partition.get("worker_groups"),
        persistent_blocks=candidate.get("persistent_blocks"),
        resources=candidate.get("resources"),
        backend=partition.get("backend"),
    )
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_full_mlp_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", FULL_MLP_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_candidate_contract(
            candidate["variant_id"],
            selected_heads,
            worker_groups=partition.get("worker_groups"),
            persistent_blocks=candidate.get("persistent_blocks"),
            resources=candidate.get("resources"),
            backend=partition.get("backend"),
        )
    except ValueError as error:
        raise TackerProfileError("{}: {}".format(section, error))
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_full_mlp_overlap_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        FULL_MLP_OVERLAP_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_overlap_candidate_contract(
            candidate["variant_id"],
            selected_heads,
            worker_groups=partition.get("worker_groups"),
            persistent_blocks=candidate.get("persistent_blocks"),
            resources=candidate.get("resources"),
            backend=partition.get("backend"),
        )
    except ValueError as error:
        raise TackerProfileError("{}: {}".format(section, error))
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_full_mlp_overlap_graph_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_overlap_graph_candidate_contract(
            candidate["variant_id"],
            selected_heads,
            worker_groups=partition.get("worker_groups"),
            persistent_blocks=candidate.get("persistent_blocks"),
            resources=candidate.get("resources"),
            backend=partition.get("backend"),
        )
    except ValueError as error:
        raise TackerProfileError("{}: {}".format(section, error))
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


PARTITION_KIND_REGISTRY.update(
    {
        FIRST_LINEAR_PARTITION_KIND: {
            "abi_family": FIRST_LINEAR_ABI_FAMILY,
            "backend": FIRST_LINEAR_BACKEND,
            "abi_version": MIXED_MULTI_ABI_VERSION,
            "validator": _validate_first_linear_v2_candidate,
            "partition_class": None,
        },
        PACKED_FIRST_LINEAR_PARTITION_KIND: {
            "abi_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
            "backend": PACKED_FIRST_LINEAR_BACKEND,
            "abi_version": PACKED_MIXED_ABI_VERSION,
            "validator": _validate_packed_first_linear_v2_candidate,
            "partition_class": None,
        },
        WHOLE_HEAD_PARTITION_KIND: {
            "abi_family": WHOLE_HEAD_ABI_FAMILY,
            "backend": WHOLE_HEAD_BACKEND,
            "abi_version": WHOLE_HEAD_MIXED_ABI_VERSION,
            "validator": _validate_whole_head_v2_candidate,
            "partition_class": None,
        },
        FULL_MLP_PARTITION_KIND: {
            "abi_family": FULL_MLP_ABI_FAMILY,
            "backend": FULL_MLP_BACKEND,
            "abi_version": FULL_MLP_MIXED_ABI_VERSION,
            "validator": _validate_full_mlp_v2_candidate,
            "partition_class": None,
        },
        FULL_MLP_OVERLAP_PARTITION_KIND: {
            "abi_family": FULL_MLP_ABI_FAMILY,
            "backend": FULL_MLP_BACKEND,
            "abi_version": FULL_MLP_MIXED_ABI_VERSION,
            "validator": _validate_full_mlp_overlap_v2_candidate,
            "partition_class": None,
        },
        FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND: {
            "abi_family": FULL_MLP_ABI_FAMILY,
            "backend": FULL_MLP_BACKEND,
            "abi_version": FULL_MLP_MIXED_ABI_VERSION,
            "validator": _validate_full_mlp_overlap_graph_v2_candidate,
            "partition_class": None,
        },
    }
)


def _validate_v2_candidate(candidate, correctness_limits):
    if not isinstance(candidate, dict):
        raise TackerProfileError("profile.candidates entries must be objects")
    variant_id = candidate.get("variant_id")
    if not isinstance(variant_id, str) or not variant_id:
        raise TackerProfileError("candidate.variant_id must be a non-empty string")
    execution_mode = candidate.get("execution_mode")
    if execution_mode not in ("serial", "two_stream", "tacker"):
        raise TackerProfileError(
            "candidate {} has an invalid execution_mode".format(variant_id)
        )
    correctness = candidate.get("correctness")
    if not isinstance(correctness, dict) or type(correctness.get("valid")) is not bool:
        raise TackerProfileError(
            "candidate {} correctness.valid must be boolean".format(variant_id)
        )
    if correctness["valid"]:
        if correctness.get("actual_execution_mode") != execution_mode:
            raise TackerProfileError(
                "candidate {} did not execute its declared physical mode".format(
                    variant_id
                )
            )
        if correctness.get("fallback_reason") is not None:
            raise TackerProfileError(
                "candidate {} correctness recorded a fallback".format(variant_id)
            )
        if execution_mode == "tacker":
            quality_keys = {
                "psnr_drop_db": "psnr_drop_db_max",
                "ssim_drop": "ssim_drop_max",
                "lpips_increase": "lpips_increase_max",
            }
            for measurement, limit_name in quality_keys.items():
                value = correctness.get(measurement)
                if not _is_finite_number(value):
                    raise TackerProfileError(
                        "candidate {} correctness.{} must be finite".format(
                            variant_id, measurement
                        )
                    )
                if float(value) > correctness_limits[limit_name]:
                    raise TackerProfileError(
                        "candidate {} exceeds correctness threshold {}".format(
                            variant_id, limit_name
                        )
                    )

    performance = candidate.get("performance")
    if performance is not None:
        if not isinstance(performance, dict):
            raise TackerProfileError(
                "candidate {} performance must be null or an object".format(
                    variant_id
                )
            )
        trials = performance.get("throughput_fps_trials")
        if not isinstance(trials, list) or not trials:
            raise TackerProfileError(
                "candidate {} requires whole-run FPS trials".format(variant_id)
            )
        if any(not _is_finite_number(value) or float(value) <= 0.0 for value in trials):
            raise TackerProfileError(
                "candidate {} FPS trials must be finite and > 0".format(variant_id)
            )
        median_fps = performance.get("median_throughput_fps")
        expected_median = statistics.median(float(value) for value in trials)
        if (
            not _is_finite_number(median_fps)
            or not math.isclose(
                float(median_fps), expected_median, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise TackerProfileError(
                "candidate {} median_throughput_fps disagrees with trials".format(
                    variant_id
                )
            )
    diagnostics = candidate.get("diagnostics")
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise TackerProfileError(
            "candidate {} diagnostics must be null or an object".format(variant_id)
        )
    if execution_mode == "tacker":
        if candidate.get("partition") is None:
            _validate_pos_l1_v2_candidate(candidate)
        else:
            partition = candidate.get("partition")
            kind = partition.get("kind") if isinstance(partition, dict) else None
            registration = PARTITION_KIND_REGISTRY.get(kind)
            if registration is None:
                raise TackerProfileError(
                    "candidate {} has an unsupported partition kind {!r}".format(
                        variant_id, kind
                    )
                )
            registration["validator"](candidate)
    return candidate


def _same_finite_number(actual, expected, label):
    if not _is_finite_number(actual) or not math.isclose(
        float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12
    ):
        raise TackerProfileError("{} disagrees with whole-run trials".format(label))
    return float(actual)


def _percentile(sorted_values, probability):
    if not sorted_values:
        raise TackerProfileError("cannot compute an empty bootstrap percentile")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight
    )


class _DeterministicGenerator(object):
    """Version-independent SHA-256 sampler shared with Phase-1 admission."""

    def __init__(self, seed, label):
        self._key = _canonical_json({"seed": seed, "label": label})
        self._counter = 0

    def index(self, stop):
        material = self._key + self._counter.to_bytes(16, byteorder="big")
        self._counter += 1
        return int.from_bytes(hashlib.sha256(material).digest(), "big") % stop


def _paired_bootstrap_interval(
    candidate_values, reference_values, resamples, seed, label
):
    """Recompute the paired-round ratio-of-medians bootstrap interval."""

    if (
        not candidate_values
        or len(candidate_values) != len(reference_values)
        or type(resamples) is not int
        or resamples <= 0
        or type(seed) is not int
    ):
        raise TackerProfileError("paired bootstrap metadata is invalid")
    generator = _DeterministicGenerator(seed, label)
    count = len(candidate_values)
    values = []
    for _ in range(resamples):
        indices = [generator.index(count) for _ in range(count)]
        values.append(
            statistics.median(candidate_values[index] for index in indices)
            / statistics.median(reference_values[index] for index in indices)
        )
    values.sort()
    return _percentile(values, 0.025), _percentile(values, 0.975)


def _performance_by_round(candidate):
    """Return a sealed round -> FPS mapping for one eligible candidate."""

    variant_id = candidate["variant_id"]
    performance = candidate["performance"]
    trials = [float(value) for value in performance["throughput_fps_trials"]]
    trial_count = performance.get("trial_count")
    if type(trial_count) is not int or trial_count != len(trials):
        raise TackerProfileError(
            "candidate {} trial_count disagrees with FPS trials".format(variant_id)
        )
    if trial_count < MIN_SELECTION_TRIALS:
        raise TackerProfileError(
            "candidate {} requires at least {} whole-run trials".format(
                variant_id, MIN_SELECTION_TRIALS
            )
        )
    rounds = performance.get("round_indices")
    if (
        not isinstance(rounds, list)
        or len(rounds) != trial_count
        or any(type(value) is not int or value < 0 for value in rounds)
        or len(set(rounds)) != len(rounds)
    ):
        raise TackerProfileError(
            "candidate {} requires one unique round index per FPS trial".format(
                variant_id
            )
        )
    return list(rounds), dict(zip(rounds, trials))


def _validate_paired_promotion_evidence(comparison, challenger, incumbent):
    """Validate and independently recompute one challenger comparison."""

    if not isinstance(comparison, dict):
        raise TackerProfileError("promotion paired_comparison must be an object")
    challenger_name = challenger.get("benchmark_candidate_name")
    incumbent_name = incumbent.get("benchmark_candidate_name")
    if not isinstance(challenger_name, str) or not challenger_name:
        raise TackerProfileError(
            "candidate {} benchmark_candidate_name is required".format(
                challenger["variant_id"]
            )
        )
    if not isinstance(incumbent_name, str) or not incumbent_name:
        raise TackerProfileError(
            "candidate {} benchmark_candidate_name is required".format(
                incumbent["variant_id"]
            )
        )
    if (
        comparison.get("candidate") != challenger_name
        or comparison.get("reference") != incumbent_name
    ):
        raise TackerProfileError(
            "promotion paired comparison names the wrong candidate/reference"
        )

    challenger_rounds, challenger_by_round = _performance_by_round(challenger)
    incumbent_rounds, incumbent_by_round = _performance_by_round(incumbent)
    rounds = comparison.get("round_indices")
    if rounds != challenger_rounds or rounds != incumbent_rounds:
        raise TackerProfileError(
            "promotion paired comparison must cover every shared FPS round"
        )
    challenger_values = [challenger_by_round[index] for index in rounds]
    incumbent_values = [incumbent_by_round[index] for index in rounds]
    expected_ratios = [
        challenger_value / incumbent_value
        for challenger_value, incumbent_value in zip(
            challenger_values, incumbent_values
        )
    ]
    ratios = comparison.get("paired_fps_ratios")
    if (
        not isinstance(ratios, list)
        or len(ratios) != len(expected_ratios)
        or any(not _is_finite_number(value) or float(value) <= 0.0 for value in ratios)
        or any(
            not math.isclose(
                float(actual), expected, rel_tol=1e-12, abs_tol=1e-12
            )
            for actual, expected in zip(ratios, expected_ratios)
        )
    ):
        raise TackerProfileError(
            "promotion paired FPS ratios disagree with whole-run trials"
        )
    expected_ratio = (
        float(challenger["performance"]["median_throughput_fps"])
        / float(incumbent["performance"]["median_throughput_fps"])
    )
    ratio = _same_finite_number(
        comparison.get("median_fps_ratio"),
        expected_ratio,
        "promotion median_fps_ratio",
    )
    _same_finite_number(
        comparison.get("median_paired_fps_ratio"),
        statistics.median(expected_ratios),
        "promotion median_paired_fps_ratio",
    )

    interval = comparison.get("paired_bootstrap_95_ci")
    if not isinstance(interval, dict):
        raise TackerProfileError(
            "promotion paired_bootstrap_95_ci must be an object"
        )
    lower = interval.get("lower")
    upper = interval.get("upper")
    if (
        not _is_finite_number(lower)
        or float(lower) <= 0.0
        or not _is_finite_number(upper)
        or float(upper) <= 0.0
        or float(lower) > float(upper)
    ):
        raise TackerProfileError("promotion paired bootstrap interval is invalid")
    if not _is_finite_number(interval.get("confidence")) or not math.isclose(
        float(interval["confidence"]), 0.95, rel_tol=0.0, abs_tol=1e-15
    ):
        raise TackerProfileError("promotion paired bootstrap confidence must be 0.95")
    for key, expected in (
        ("statistic", "median(candidate_fps)/median(reference_fps)"),
        ("resampling_unit", "paired_round"),
        ("percentile_method", "linear_type_7"),
    ):
        if interval.get(key) != expected:
            raise TackerProfileError(
                "promotion paired bootstrap {} changed".format(key)
            )
    resamples = interval.get("resamples")
    seed = interval.get("seed")
    if (
        resamples != FORMAL_BOOTSTRAP_RESAMPLES
        or seed != FORMAL_BOOTSTRAP_SEED
    ):
        raise TackerProfileError(
            "promotion paired bootstrap must use 10000 resamples and seed 0"
        )
    if comparison.get("derived_by_inverting_reported_comparison") is True:
        reverse_lower, reverse_upper = _paired_bootstrap_interval(
            incumbent_values,
            challenger_values,
            resamples,
            seed,
            "{}-vs-{}".format(incumbent_name, challenger_name),
        )
        expected_lower = 1.0 / reverse_upper
        expected_upper = 1.0 / reverse_lower
    else:
        expected_lower, expected_upper = _paired_bootstrap_interval(
            challenger_values,
            incumbent_values,
            resamples,
            seed,
            "{}-vs-{}".format(challenger_name, incumbent_name),
        )
    lower = _same_finite_number(
        lower, expected_lower, "promotion paired bootstrap lower"
    )
    _same_finite_number(
        upper, expected_upper, "promotion paired bootstrap upper"
    )
    return ratio, lower


def _validate_promotion_criterion(criterion, observed, required_key, required):
    if not isinstance(criterion, dict):
        raise TackerProfileError("promotion criterion must be an object")
    _same_finite_number(
        criterion.get("observed"), observed, "promotion criterion observed value"
    )
    _same_finite_number(
        criterion.get(required_key), required, "promotion criterion requirement"
    )


def _validate_promotion_evaluation(
    evaluation, challenger, incumbent, two_stream
):
    if not isinstance(evaluation, dict):
        raise TackerProfileError("promotion candidate evaluation must be an object")
    if evaluation.get("candidate_variant_id") != challenger["variant_id"]:
        raise TackerProfileError("promotion candidate evaluation changed order")
    if type(evaluation.get("passed")) is not bool:
        raise TackerProfileError("promotion candidate evaluation passed must be boolean")
    ratio, ci_lower = _validate_paired_promotion_evidence(
        evaluation.get("paired_comparison"), challenger, incumbent
    )
    challenger_fps = float(
        challenger["performance"]["median_throughput_fps"]
    )
    incumbent_fps = float(incumbent["performance"]["median_throughput_fps"])
    two_stream_fps = float(two_stream["performance"]["median_throughput_fps"])
    ratio_passed = ratio >= PROMOTION_MIN_FPS_RATIO
    ci_passed = ci_lower > PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE
    floor_ratios = {
        "two_stream": challenger_fps / two_stream_fps,
        incumbent["variant_id"]: challenger_fps / incumbent_fps,
    }
    floor_passed = all(value >= 1.0 for value in floor_ratios.values())
    expected_passed = ratio_passed and ci_passed and floor_passed
    if evaluation["passed"] != expected_passed:
        raise TackerProfileError(
            "promotion candidate pass result disagrees with recomputed gates"
        )

    criteria = evaluation.get("criteria")
    if not isinstance(criteria, dict):
        raise TackerProfileError("promotion evaluation criteria must be an object")
    ratio_criterion = criteria.get("median_fps_ratio")
    _validate_promotion_criterion(
        ratio_criterion, ratio, "required_min", PROMOTION_MIN_FPS_RATIO
    )
    if ratio_criterion.get("passed") is not ratio_passed:
        raise TackerProfileError("promotion ratio criterion result changed")
    ci_criterion = criteria.get("paired_bootstrap_95_ci_lower")
    _validate_promotion_criterion(
        ci_criterion,
        ci_lower,
        "required_strictly_greater_than",
        PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE,
    )
    if ci_criterion.get("passed") is not ci_passed:
        raise TackerProfileError("promotion bootstrap criterion result changed")
    floor_criterion = criteria.get("baseline_fps_ratios")
    if not isinstance(floor_criterion, dict):
        raise TackerProfileError(
            "promotion baseline_fps_ratios criterion must be an object"
        )
    observed_floor = floor_criterion.get("observed")
    if not isinstance(observed_floor, dict) or set(observed_floor) != set(floor_ratios):
        raise TackerProfileError("promotion baseline FPS ratio set changed")
    for baseline_id, expected in floor_ratios.items():
        _same_finite_number(
            observed_floor.get(baseline_id),
            expected,
            "promotion baseline {} FPS ratio".format(baseline_id),
        )
    _same_finite_number(
        floor_criterion.get("required_min"),
        1.0,
        "promotion baseline FPS requirement",
    )
    if floor_criterion.get("passed") is not floor_passed:
        raise TackerProfileError("promotion baseline FPS criterion result changed")
    return expected_passed, ratio, ci_lower


def _validate_v2_selection(selection, candidates, selected_variant_id):
    """Recompute ranking, equivalence and every incumbent-promotion gate."""

    by_id = {candidate["variant_id"]: candidate for candidate in candidates}
    eligible = [
        candidate
        for candidate in candidates
        if candidate["correctness"]["valid"]
    ]
    if not eligible:
        raise TackerProfileError("selection has no correctness-valid candidate")
    if any(candidate.get("performance") is None for candidate in eligible):
        raise TackerProfileError(
            "every correctness-valid candidate requires whole-run performance"
        )

    benchmark_names = []
    shared_rounds = None
    for candidate in eligible:
        benchmark_name = candidate.get("benchmark_candidate_name")
        if not isinstance(benchmark_name, str) or not benchmark_name:
            raise TackerProfileError(
                "candidate {} benchmark_candidate_name is required".format(
                    candidate["variant_id"]
                )
            )
        benchmark_names.append(benchmark_name)
        rounds, _ = _performance_by_round(candidate)
        if shared_rounds is None:
            shared_rounds = rounds
        elif rounds != shared_rounds:
            raise TackerProfileError(
                "correctness-valid candidates must share the same paired rounds"
            )
    if len(benchmark_names) != len(set(benchmark_names)):
        raise TackerProfileError(
            "correctness-valid candidates require unique benchmark_candidate_name values"
        )

    ranking = sorted(
        eligible,
        key=lambda candidate: (
            -float(candidate["performance"]["median_throughput_fps"]),
            candidate["benchmark_candidate_name"],
        ),
    )
    ranking_ids = [candidate["variant_id"] for candidate in ranking]
    if selection.get("global_median_fps_ranking") != ranking_ids:
        raise TackerProfileError(
            "selection ranking disagrees with correctness-valid median FPS"
        )
    if selection.get("eligible_variant_ids") != ranking_ids:
        raise TackerProfileError(
            "selection eligible_variant_ids disagrees with ranking"
        )
    ineligible = selection.get("ineligible_variant_ids")
    expected_ineligible = {
        candidate["variant_id"]
        for candidate in candidates
        if not candidate["correctness"]["valid"]
    }
    if (
        not isinstance(ineligible, list)
        or len(ineligible) != len(set(ineligible))
        or set(ineligible) != expected_ineligible
    ):
        raise TackerProfileError(
            "selection ineligible_variant_ids disagrees with correctness"
        )
    experimental_id = selection.get("experimental_winner_variant_id")
    if experimental_id != ranking_ids[0]:
        raise TackerProfileError(
            "experimental winner is not the global median FPS argmax"
        )
    top_fps = float(ranking[0]["performance"]["median_throughput_fps"])
    equivalent_ids = [
        candidate["variant_id"]
        for candidate in ranking
        if (
            top_fps
            - float(candidate["performance"]["median_throughput_fps"])
        )
        / top_fps
        <= EQUIVALENCE_FRACTION
    ]
    equivalence = selection.get("equivalence")
    if not isinstance(equivalence, dict):
        raise TackerProfileError("selection.equivalence must be an object")
    fraction = equivalence.get("fraction")
    if not _is_finite_number(fraction) or not math.isclose(
        float(fraction), EQUIVALENCE_FRACTION, rel_tol=0.0, abs_tol=1e-15
    ):
        raise TackerProfileError("selection equivalence fraction must be 0.005")

    def preference_key(candidate):
        metadata = candidate.get("selection_metadata", {})
        if not isinstance(metadata, dict):
            raise TackerProfileError(
                "candidate selection_metadata must be an object"
            )
        key = []
        for name in (
            "abi_complexity",
            "peak_memory_bytes",
            "registers_per_thread",
            "shared_memory_bytes",
        ):
            value = metadata.get(name)
            if value is not None and (
                not _is_finite_number(value) or float(value) < 0.0
            ):
                raise TackerProfileError(
                    "candidate selection metadata must be finite and non-negative"
                )
            key.append((1, 0.0) if value is None else (0, float(value)))
        key.append(candidate["benchmark_candidate_name"])
        return tuple(key)

    preferred_equivalent = sorted(
        (by_id[variant_id] for variant_id in equivalent_ids),
        key=preference_key,
    )
    preferred_ids = [candidate["variant_id"] for candidate in preferred_equivalent]
    recorded_equivalent = equivalence.get(
        "candidate_variant_ids_in_preference_order",
        equivalence.get("candidates", equivalence.get("equivalent_variant_ids")),
    )
    if recorded_equivalent != preferred_ids:
        raise TackerProfileError(
            "selection equivalence preference disagrees with candidate resources"
        )
    preferred_id = equivalence.get(
        "preferred_variant_id", equivalence.get("preferred_candidate")
    )
    if preferred_id != preferred_ids[0]:
        raise TackerProfileError("selection preferred equivalent candidate changed")
    if selection.get("deployment_winner_variant_id") != selected_variant_id:
        raise TackerProfileError(
            "selected_variant_id disagrees with deployment winner"
        )

    incumbent_id = selection.get("incumbent_variant_id")
    if (
        not isinstance(incumbent_id, str)
        or incumbent_id not in by_id
        or by_id[incumbent_id]["execution_mode"] != "tacker"
    ):
        raise TackerProfileError(
            "selection incumbent_variant_id must identify a Tacker candidate"
        )
    promotion = selection.get("promotion")
    if not isinstance(promotion, dict) or type(promotion.get("passed")) is not bool:
        raise TackerProfileError("selection.promotion.passed must be boolean")
    _same_finite_number(
        promotion.get("minimum_median_fps_ratio"),
        PROMOTION_MIN_FPS_RATIO,
        "selection promotion minimum_median_fps_ratio",
    )
    _same_finite_number(
        promotion.get("minimum_bootstrap_lower_exclusive"),
        PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE,
        "selection promotion minimum_bootstrap_lower_exclusive",
    )
    if promotion.get("incumbent_variant_id") != incumbent_id:
        raise TackerProfileError(
            "selection promotion incumbent disagrees with selection"
        )

    incumbent = by_id[incumbent_id]
    selected = by_id[selected_variant_id]
    two_stream = by_id["two_stream"]
    selected_fps = float(selected["performance"]["median_throughput_fps"])
    two_stream_fps = float(
        two_stream["performance"]["median_throughput_fps"]
    )
    # This floor applies before every early-return case, including a retained
    # incumbent and an invalid-incumbent replacement.
    if selected_fps < two_stream_fps:
        raise TackerProfileError("deployment winner is slower than two_stream")

    if not incumbent["correctness"]["valid"]:
        replacements = [
            variant_id
            for variant_id in preferred_ids
            if float(by_id[variant_id]["performance"]["median_throughput_fps"])
            >= two_stream_fps
        ]
        if not replacements or selected_variant_id != replacements[0]:
            raise TackerProfileError(
                "invalid incumbent replacement disagrees with the two_stream floor"
            )
        if promotion.get("candidate_evaluations") != []:
            raise TackerProfileError(
                "invalid incumbent replacement must not claim bootstrap evaluations"
            )
        if (
            promotion.get("challenger_variant_id") != selected_variant_id
            or promotion.get("decision")
            != "selected_best_valid_candidate_incumbent_invalid"
            or promotion["passed"] is not True
            or promotion.get("required") is not True
        ):
            raise TackerProfileError(
                "invalid incumbent replacement decision is not sealed"
            )
        return

    incumbent_rounds, _ = _performance_by_round(incumbent)
    if incumbent_rounds != shared_rounds:
        raise TackerProfileError("incumbent does not share the paired FPS rounds")
    evaluation_ids = [
        variant_id for variant_id in preferred_ids if variant_id != incumbent_id
    ]
    evaluations = promotion.get("candidate_evaluations")
    if not isinstance(evaluations, list) or len(evaluations) != len(evaluation_ids):
        raise TackerProfileError(
            "promotion candidate evaluations must cover every equivalent challenger"
        )
    recomputed = {}
    passing_ids = []
    for variant_id, evaluation in zip(evaluation_ids, evaluations):
        challenger = by_id[variant_id]
        passed, ratio, ci_lower = _validate_promotion_evaluation(
            evaluation, challenger, incumbent, two_stream
        )
        recomputed[variant_id] = {
            "evaluation": evaluation,
            "ratio": ratio,
            "ci_lower": ci_lower,
        }
        if passed:
            passing_ids.append(variant_id)

    summary_id = None
    if passing_ids:
        expected_selected_id = passing_ids[0]
        expected_decision = "promoted_equivalent_challenger"
        expected_passed = True
        expected_required = True
        summary_id = expected_selected_id
    elif experimental_id == incumbent_id:
        expected_selected_id = incumbent_id
        expected_decision = "incumbent_is_global_winner"
        expected_passed = True
        expected_required = False
    else:
        expected_selected_id = incumbent_id
        expected_decision = "retained_incumbent"
        expected_passed = False
        expected_required = preferred_id != incumbent_id
        if evaluation_ids:
            summary_id = (
                preferred_id if preferred_id in recomputed else evaluation_ids[0]
            )

    if selected_variant_id != expected_selected_id:
        raise TackerProfileError(
            "deployment winner disagrees with recomputed incumbent promotion"
        )
    if (
        promotion["passed"] is not expected_passed
        or promotion.get("decision") != expected_decision
        or promotion.get("required") is not expected_required
    ):
        raise TackerProfileError(
            "selection promotion decision disagrees with recomputed gates"
        )
    expected_challenger_id = (
        summary_id
        if summary_id is not None
        else incumbent_id
    )
    if promotion.get("challenger_variant_id") != expected_challenger_id:
        raise TackerProfileError(
            "selection promotion challenger disagrees with recomputed gates"
        )

    if summary_id is None:
        for key in (
            "paired_comparison",
            "median_fps_ratio",
            "paired_bootstrap_95_ci_lower",
            "criteria",
        ):
            if key in promotion:
                raise TackerProfileError(
                    "incumbent-winner promotion contains unexpected {}".format(key)
                )
        return

    summary = recomputed[summary_id]
    evaluation = summary["evaluation"]
    if promotion.get("paired_comparison") != evaluation["paired_comparison"]:
        raise TackerProfileError(
            "selection promotion comparison disagrees with candidate evaluation"
        )
    if promotion.get("criteria") != evaluation["criteria"]:
        raise TackerProfileError(
            "selection promotion criteria disagree with candidate evaluation"
        )
    _same_finite_number(
        promotion.get("median_fps_ratio"),
        summary["ratio"],
        "selection promotion median_fps_ratio",
    )
    _same_finite_number(
        promotion.get("paired_bootstrap_95_ci_lower"),
        summary["ci_lower"],
        "selection promotion paired_bootstrap_95_ci_lower",
    )


def _validate_v2_tacker_profile(profile):
    _require_exact(profile, "schema_version", PROFILE_SCHEMA_VERSION, "profile")
    _workload_contract(profile.get("workload_key"))
    _require_exact(
        profile, "selection_objective", SELECTION_OBJECTIVE, "profile"
    )
    manifest = profile.get("manifest")
    _validate_v2_manifest(manifest, profile["workload_key"])
    digest = profile.get("manifest_sha256")
    _require_sha256(digest, "profile.manifest_sha256")
    if digest != manifest_sha256(manifest):
        raise TackerProfileError("profile manifest SHA-256 mismatch")

    correctness_limits = profile.get("correctness_thresholds")
    if not isinstance(correctness_limits, dict):
        raise TackerProfileError("profile.correctness_thresholds must be an object")
    for key, locked_limit in _CORRECTNESS_LIMITS.items():
        value = correctness_limits.get(key)
        if not _is_finite_number(value):
            raise TackerProfileError(
                "correctness_thresholds.{} must be finite".format(key)
            )
        if float(value) > locked_limit:
            raise TackerProfileError(
                "correctness_thresholds.{} weakens the locked limit {}".format(
                    key, locked_limit
                )
            )

    candidates = profile.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise TackerProfileError("profile.candidates must be a non-empty array")
    by_id = {}
    for candidate in candidates:
        _validate_v2_candidate(candidate, correctness_limits)
        variant_id = candidate["variant_id"]
        if variant_id in by_id:
            raise TackerProfileError(
                "profile.candidates has duplicate variant_id {!r}".format(variant_id)
            )
        by_id[variant_id] = candidate
    for baseline_id in ("serial", "two_stream"):
        if baseline_id not in by_id:
            raise TackerProfileError(
                "profile.candidates must include the {} baseline".format(baseline_id)
            )
        if by_id[baseline_id]["execution_mode"] != baseline_id:
            raise TackerProfileError(
                "candidate {} must execute the {} baseline".format(
                    baseline_id, baseline_id
                )
            )

    selected_variant_id = profile.get("selected_variant_id")
    if not isinstance(selected_variant_id, str) or selected_variant_id not in by_id:
        raise TackerProfileError(
            "profile.selected_variant_id must identify exactly one candidate"
        )
    selected = by_id[selected_variant_id]
    if selected["execution_mode"] == "tacker":
        if selected["persistent_blocks"] != manifest["persistent_blocks"]:
            raise TackerProfileError(
                "selected candidate persistent_blocks disagrees with manifest"
            )

    deployment = profile.get("deployment")
    if not isinstance(deployment, dict):
        raise TackerProfileError("profile.deployment must be an object")
    for key in ("enabled", "valid"):
        if type(deployment.get(key)) is not bool:
            raise TackerProfileError("deployment.{} must be boolean".format(key))
    if deployment["enabled"] != deployment["valid"]:
        raise TackerProfileError("deployment.enabled and valid must agree")
    selection = profile.get("selection")
    if selection is not None and not isinstance(selection, dict):
        raise TackerProfileError("profile.selection must be null or an object")
    if deployment["enabled"]:
        if selected["execution_mode"] != "tacker":
            raise TackerProfileError(
                "deployable Tacker profiles cannot select a baseline mode"
            )
        for baseline_id in ("serial", "two_stream"):
            baseline = by_id[baseline_id]
            if (
                not baseline["correctness"]["valid"]
                or baseline.get("performance") is None
            ):
                raise TackerProfileError(
                    "deployed profile requires valid measured {} baseline".format(
                        baseline_id
                    )
                )
        if not selected["correctness"]["valid"]:
            raise TackerProfileError(
                "deployed selected candidate is not correctness-valid"
            )
        if selected.get("performance") is None:
            raise TackerProfileError(
                "deployed selected candidate has no whole-run performance"
            )
        if not isinstance(selection, dict):
            raise TackerProfileError("deployed profile requires selection evidence")
        _validate_v2_selection(selection, candidates, selected_variant_id)

    provenance = profile.get("provenance")
    if not isinstance(provenance, dict):
        raise TackerProfileError("profile.provenance must be an object")
    sealed_digest = profile.get("profile_sha256")
    _require_sha256(sealed_digest, "profile.profile_sha256")
    if sealed_digest != profile_sha256(profile):
        raise TackerProfileError("profile selection SHA-256 mismatch")
    return profile


def validate_tacker_profile(profile):
    """Validate a schema-v2 profile or a read-only schema-v1 legacy profile."""

    if not isinstance(profile, dict):
        raise TackerProfileError("profile must be a JSON object")
    version = profile.get("schema_version")
    try:
        # Python's decoder accepts non-standard NaN/Infinity tokens.  Validate
        # the complete document, including unsealed human-readable fields, so
        # every accepted profile is finite JSON rather than only hashable in
        # the dispatch-relevant subset.
        _canonical_json(profile)
        if version == LEGACY_PROFILE_SCHEMA_VERSION:
            return _validate_legacy_tacker_profile(profile)
        if version == PROFILE_SCHEMA_VERSION:
            return _validate_v2_tacker_profile(profile)
    except (TypeError, ValueError) as error:
        if isinstance(error, TackerProfileError):
            raise
        raise TackerProfileError("profile contains non-canonical data: {}".format(error))
    raise TackerProfileError(
        "profile.schema_version must be {} or read-only legacy {}".format(
            PROFILE_SCHEMA_VERSION, LEGACY_PROFILE_SCHEMA_VERSION
        )
    )


def selected_tacker_candidate(profile):
    """Return the selected physical candidate in either supported schema."""

    if profile.get("schema_version") == LEGACY_PROFILE_SCHEMA_VERSION:
        candidate = dict(profile["manifest"])
        candidate.update(
            {
                "variant_id": LEGACY_VARIANT_ID,
                "execution_mode": "tacker",
            }
        )
        return candidate
    selected_variant_id = profile["selected_variant_id"]
    for candidate in profile["candidates"]:
        if candidate["variant_id"] == selected_variant_id:
            return candidate
    raise TackerProfileError("selected candidate disappeared after validation")


def _file_stat_identity(value):
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        getattr(value, "st_mtime_ns", int(value.st_mtime * 1000000000)),
        getattr(value, "st_ctime_ns", int(value.st_ctime * 1000000000)),
    )


def _stable_profile_bytes(path):
    """Read one regular profile through a single fd and reject path races."""

    unresolved = Path(path).expanduser()
    target = Path(os.path.abspath(str(unresolved)))
    descriptor = None
    try:
        resolved = target.resolve(strict=True)
        before_path = os.lstat(str(target))
        if resolved != target or stat.S_ISLNK(before_path.st_mode):
            raise OSError("profile path contains a symbolic link")
        if not stat.S_ISREG(before_path.st_mode):
            raise OSError("profile is not a regular file")
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(str(target), flags)
        before_fd = os.fstat(descriptor)
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after_fd = os.fstat(descriptor)
        after_path = os.lstat(str(target))
    except OSError as error:
        raise TackerProfileError(
            "cannot load Tacker profile {}: {}".format(target, error)
        )
    finally:
        if descriptor is not None:
            os.close(descriptor)
    identities = {
        _file_stat_identity(before_path),
        _file_stat_identity(before_fd),
        _file_stat_identity(after_fd),
        _file_stat_identity(after_path),
    }
    if len(identities) != 1:
        raise TackerProfileError(
            "cannot load Tacker profile {}: bytes changed during snapshot".format(
                target
            )
        )
    return b"".join(chunks), target


def load_tacker_profile_snapshot(profile_path=None, profile_override=None):
    """Load an explicit profile; never infer a device or use a local template."""

    if profile_path is None and profile_override is None:
        raise TackerProfileError(
            "an explicit Tacker profile is required; pass profile_path or "
            "profile_override for the intended device and workload"
        )
    if profile_path is not None and profile_override is not None:
        raise TackerProfileError(
            "profile_path and profile_override are mutually exclusive"
        )
    file_sha256 = None
    resolved_path = None
    if profile_override is not None:
        profile = deepcopy(profile_override)
    else:
        raw, resolved_path = _stable_profile_bytes(Path(profile_path))
        try:
            profile = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError) as error:
            raise TackerProfileError(
                "cannot load Tacker profile {}: {}".format(resolved_path, error)
            )
        file_sha256 = hashlib.sha256(raw).hexdigest()
    return validate_tacker_profile(profile), file_sha256, resolved_path


def load_tacker_profile(profile_path=None, profile_override=None):
    """Load and structurally validate an explicitly supplied profile.

    Omitting both arguments raises ``TackerProfileError`` without reading files.
    ``profile_override`` is an explicit injection point for tests and for a
    caller that has just produced a measured profile.  It does not bypass the
    manifest/profile hashes or correctness qualification.
    """

    profile, _file_sha256, _resolved_path = load_tacker_profile_snapshot(
        profile_path=profile_path, profile_override=profile_override
    )
    return profile


def tacker_profile_admission_reason(profile):
    """Return ``None`` only for a qualified, selected Tacker deployment.

    Performance selection is already sealed into schema v2.  Runtime does not
    reinterpret Raster slowdown, mixed-leaf savings, or per-frame latency.
    Schema-v1 profiles keep only their correctness and enabled-state checks.
    """

    try:
        validate_tacker_profile(profile)
    except TackerProfileError as error:
        return "invalid Tacker profile: {}".format(error)

    if profile["schema_version"] == LEGACY_PROFILE_SCHEMA_VERSION:
        admission = profile["admission"]
        if not admission["enabled"]:
            return "Tacker profile is disabled"
        if not admission["valid"]:
            return "Tacker profile is not marked valid"
        thresholds = profile["thresholds"]
        measured = profile["measurements"]
        if measured["psnr_drop_db"] > thresholds["psnr_drop_db_max"]:
            return "PSNR drop exceeds the profile threshold"
        if measured["ssim_drop"] > thresholds["ssim_drop_max"]:
            return "SSIM drop exceeds the profile threshold"
        if measured["lpips_increase"] > thresholds["lpips_increase_max"]:
            return "LPIPS increase exceeds the profile threshold"
        return None

    deployment = profile["deployment"]
    if not deployment["enabled"]:
        return "Tacker profile deployment is disabled"
    if not deployment["valid"]:
        return "Tacker profile deployment is not marked valid"
    selected = selected_tacker_candidate(profile)
    if selected["execution_mode"] != "tacker":
        return "selected deployment winner is the {} baseline".format(
            selected["execution_mode"]
        )
    if not selected["correctness"]["valid"]:
        return "selected Tacker candidate is not correctness-valid"
    return None


def _capability_value(capabilities, name, default=None):
    if isinstance(capabilities, dict):
        return capabilities.get(name, default)
    return getattr(capabilities, name, default)


def _capability_matches(actual, expected):
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    return actual == expected


def _query_rasterizer_capabilities():
    provider = getattr(_rasterizer_module, "tacker_capabilities", None)
    if provider is None:
        backend = getattr(_rasterizer_module, "_C", None)
        provider = getattr(backend, "tacker_capabilities", None)
    if provider is None:
        raise RuntimeError("rasterizer has no Tacker capability query")
    return provider() if callable(provider) else provider


def _runtime_resource_mapping(value):
    if isinstance(value, dict):
        resources = dict(value)
    else:
        try:
            resources = dict(value)
        except Exception:
            raise RuntimeError("rasterizer resource query returned a non-object")

    aliases = {
        "block_threads": ("block_threads", "physical_threads"),
        "static_shared_memory_bytes": (
            "static_shared_memory_bytes",
            "static_shared_bytes",
        ),
        "max_threads_per_block": (
            "max_threads_per_block",
            "kernel_max_threads_per_block",
        ),
        "active_blocks_per_sm": (
            "active_blocks_per_sm",
            "active_blocks_per_multiprocessor",
        ),
    }
    for target, sources in aliases.items():
        for source in sources:
            if source in resources:
                resources[target] = resources[source]
                break
    return resources


def _query_rasterizer_variant_resources(worker_groups, abi_version=2, family=None):
    """Return one normalized active-device resource report.

    The compiled extension's raw query supports both the legacy ABI and the
    multi-head ABI.  Prefer it so C0 is subject to the same launch/occupancy
    checks as C1/C2.  The normalized v2 wrapper remains a compatibility path
    for Python packages that expose the public helper but not ``_C``.
    """

    provider = getattr(_rasterizer_module, "tacker_resource_requirements", None)
    if provider is None:
        backend = getattr(_rasterizer_module, "_C", None)
        provider = getattr(backend, "tacker_resource_requirements", None)
    if callable(provider):
        if family in (
            PACKED_FIRST_LINEAR_ABI_FAMILY,
            WHOLE_HEAD_ABI_FAMILY,
            FULL_MLP_ABI_FAMILY,
        ):
            return _runtime_resource_mapping(
                provider(abi_version, worker_groups, family)
            )
        return _runtime_resource_mapping(provider(abi_version, worker_groups))

    if abi_version == MIXED_MULTI_ABI_VERSION:
        provider = getattr(_rasterizer_module, "tacker_variant_resources", None)
        if provider is None:
            backend = getattr(_rasterizer_module, "_C", None)
            provider = getattr(backend, "tacker_variant_resources", None)
        if callable(provider):
            return _runtime_resource_mapping(provider(worker_groups))
    raise RuntimeError(
        "rasterizer has no ABI-v{} per-variant resource query".format(
            abi_version
        )
    )


def _module_name(module):
    return type(module).__name__


def _linear_shape_reason(module, in_features, out_features, label):
    if _module_name(module) != "Linear":
        return "{} must be Linear".format(label)
    if getattr(module, "in_features", None) != in_features:
        return "{} has the wrong input width".format(label)
    if getattr(module, "out_features", None) != out_features:
        return "{} has the wrong output width".format(label)
    weight = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if weight is None or tuple(getattr(weight, "shape", ())) != (
        out_features,
        in_features,
    ):
        return "{} weight shape is not [{}, {}]".format(
            label, out_features, in_features
        )
    if bias is None or tuple(getattr(bias, "shape", ())) != (out_features,):
        return "{} bias shape is not [{}]".format(label, out_features)
    return None


def _head_structure_reason(network):
    heads = (
        ("pos_deform", 3),
        ("scales_deform", 3),
        ("rotations_deform", 4),
        ("opacity_deform", 1),
        ("shs_deform", 48),
    )
    for name, output_width in heads:
        head = getattr(network, name, None)
        if head is None or _module_name(head) != "Sequential":
            return "{} must be an exact Sequential head".format(name)
        try:
            modules = list(head)
        except TypeError:
            return "{} is not iterable".format(name)
        if len(modules) != 4:
            return "{} must contain exactly four modules".format(name)
        if _module_name(modules[0]) != "ReLU" or _module_name(modules[2]) != "ReLU":
            return "{} must be ReLU/Linear/ReLU/Linear".format(name)
        if bool(getattr(modules[0], "inplace", False)):
            return "{}[0] must be a non-inplace ReLU".format(name)
        reason = _linear_shape_reason(modules[1], 128, 128, "{}[1]".format(name))
        if reason is not None:
            return reason
        reason = _linear_shape_reason(
            modules[3], 128, output_width, "{}[3]".format(name)
        )
        if reason is not None:
            return reason
    return None


def _full_mlp_structure_reason(network):
    """Validate the exact feature/backbone shape consumed by mixed ABI v5."""

    if bool(getattr(network, "no_grid", False)):
        return "full MLP partition requires HexPlane features"
    if getattr(network, "grid_pe", 0) != 0:
        return "full MLP partition requires grid_pe == 0"
    if bool(getattr(network.args, "static_mlp", False)):
        return "full MLP partition does not support static_mlp masks"
    feature_out = getattr(network, "feature_out", None)
    if feature_out is None or _module_name(feature_out) != "Sequential":
        return "feature_out must be an exact Sequential backbone"
    try:
        modules = list(feature_out)
    except TypeError:
        return "feature_out is not iterable"
    if len(modules) != 1:
        return "full MLP partition requires one 32x128 backbone Linear"
    return _linear_shape_reason(modules[0], 32, 128, "feature_out[0]")


def _rasterizer_capability_contract_reason(
    capabilities, selected_candidate, variant, manifest
):
    """Compare the sealed candidate with facts exported by the binary."""

    if _capability_value(capabilities, "stream_aware", None) is not True:
        return "rasterizer extension is not stream-aware"
    expected_arch = manifest["cuda_arch"]
    if _capability_value(capabilities, "sm_target", None) != expected_arch:
        return "rasterizer mixed ABI was not built for {}".format(expected_arch)
    if (
        _capability_value(capabilities, "rasterizer_commit", None)
        != manifest["rasterizer_commit"]
    ):
        return "rasterizer compiled commit does not match the sealed profile"

    sealed_raster_range = selected_candidate["raster_thread_range_inclusive"]
    raster_threads = selected_candidate.get(
        "raster_threads", sealed_raster_range[1] - sealed_raster_range[0] + 1
    )
    if _capability_value(capabilities, "raster_threads", None) != raster_threads:
        return "rasterizer capability raster_threads does not match {}".format(
            raster_threads
        )
    expected_raster_range = [0, raster_threads - 1]
    if sealed_raster_range != expected_raster_range:
        return "sealed raster thread range disagrees with compiled thread count"
    if (
        _capability_value(capabilities, "raster_named_barrier_id", None)
        != selected_candidate["raster_named_barrier_id"]
    ):
        return "rasterizer named barrier contract changed"

    expected_mixed_hash = selected_candidate.get(
        "abi_manifest_sha256", MIXED_ABI_SHA256
    )
    if variant.legacy_pos_l1:
        expected = {
            "mixed_render_head_abi": 1,
            "mixed_render_head": True,
            "mixed_symbol": variant.cuda_symbol,
            "mixed_threads": variant.physical_cta_threads,
            "head_threads": 128,
            "head_thread_base": 256,
            "head_features": 128,
            "mixed_manifest_sha256": expected_mixed_hash,
            "head_manifest_sha256": HEAD_ABI_SHA256,
        }
        for key, value in expected.items():
            if not _capability_matches(
                _capability_value(capabilities, key, None), value
            ):
                return "rasterizer capability {} does not match {}".format(
                    key, value
                )
        expected_head_range = [
            expected["head_thread_base"],
            expected["head_thread_base"] + expected["head_threads"] - 1,
        ]
        sealed_head_range = selected_candidate.get("head_thread_range_inclusive")
        if sealed_head_range is None:
            subgroups = selected_candidate.get("backend_subgroups", ())
            if len(subgroups) == 1:
                sealed_head_range = subgroups[0].get("thread_range_inclusive")
        if sealed_head_range != expected_head_range:
            return "sealed head thread range disagrees with compiled capabilities"
        if not callable(getattr(GaussianRasterizer, "forward_with_head", None)):
            return "GaussianRasterizer.forward_with_head is unavailable"
        return None

    if variant.backend == FULL_MLP_BACKEND:
        capability = selected_candidate["capability_requirements"]
        partition_kind = selected_candidate["partition"]["kind"]
        overlap_schedule = partition_kind in (
            FULL_MLP_OVERLAP_PARTITION_KIND,
            FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
        )
        graph_schedule = partition_kind == FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
        expected = {
            "resource_query": "tacker_resource_requirements",
            "resource_query_family_aware": True,
            "mixed_render_deform_mlp_abi": FULL_MLP_MIXED_ABI_VERSION,
            "mixed_render_deform_mlp": True,
            "mixed_deform_mlp_family": FULL_MLP_ABI_FAMILY,
            "mixed_deform_mlp_symbol": variant.cuda_symbol,
            "mixed_deform_mlp_manifest": selected_candidate["abi_manifest"],
            "mixed_deform_mlp_manifest_sha256": expected_mixed_hash,
            "deform_mlp_manifest_sha256": selected_candidate[
                "deform_mlp_abi_manifest_sha256"
            ],
            "deform_mlp_threads": capability["deform_mlp_threads"],
            "deform_mlp_named_barrier_id": capability[
                "deform_mlp_named_barrier_id"
            ],
            "deform_mlp_direct_grid_default": capability[
                "direct_grid_default"
            ],
            "supported_backend_families": [
                FIRST_LINEAR_ABI_FAMILY,
                PACKED_FIRST_LINEAR_ABI_FAMILY,
                WHOLE_HEAD_ABI_FAMILY,
                FULL_MLP_ABI_FAMILY,
            ],
            "supported_mixed_abis": [1, 2, 3, 4, 5],
        }
        if overlap_schedule:
            expected["prepared_raster_deform_mlp_overlap"] = True
        for key, value in expected.items():
            if not _capability_matches(
                _capability_value(capabilities, key, None), value
            ):
                return "rasterizer capability {} does not match {}".format(
                    key, value
                )
        subgroup = selected_candidate["backend_subgroups"][0]
        if subgroup["thread_range_inclusive"] != [256, 383]:
            return "sealed full MLP worker range disagrees with compiled capabilities"
        if subgroup["named_barrier_ids"] != [
            capability["deform_mlp_named_barrier_id"]
        ]:
            return "sealed full MLP worker barrier contract changed"
        if overlap_schedule:
            required_methods = (
                "prepare_for_deform_mlp_overlap",
                "render_prepared_with_deform_mlp_overlap",
                "render_prepared_overlap",
            )
            for method_name in required_methods:
                if not callable(getattr(GaussianRasterizer, method_name, None)):
                    return "GaussianRasterizer.{} is unavailable".format(
                        method_name
                    )
            if graph_schedule:
                if not callable(getattr(torch.cuda, "CUDAGraph", None)):
                    return "torch.cuda.CUDAGraph is unavailable"
                if not callable(getattr(torch.cuda, "graph", None)):
                    return "torch.cuda.graph is unavailable"
        elif not callable(
            getattr(GaussianRasterizer, "forward_with_deform_mlp", None)
        ):
            return "GaussianRasterizer.forward_with_deform_mlp is unavailable"
        return None

    tensor_contract = selected_candidate["tensor_contract"]
    max_heads = tensor_contract["max_heads"]
    worker_threads = selected_candidate["backend_subgroups"][0]["threads"]
    expected = {
        "head_features": tensor_contract["features"],
        "max_head_tasks": max_heads,
        "max_mixed_heads": max_heads,
        "min_worker_groups": 1,
        "max_worker_groups": max_heads,
        "worker_group_threads": worker_threads,
        "resource_query": "tacker_resource_requirements",
    }
    if variant.backend == FIRST_LINEAR_BACKEND:
        barriers = selected_candidate["backend_named_barriers"]
        barrier = barriers[0]
        expected.update(
            {
                "mixed_render_heads_abi": MIXED_MULTI_ABI_VERSION,
                "mixed_render_heads": True,
                "mixed_multi_symbol": variant.cuda_symbol,
                "mixed_multi_manifest_sha256": expected_mixed_hash,
                "head_multi_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "head_descriptor_named_barrier_id": barrier["id"],
            }
        )
        required_method = "forward_with_heads"
    elif variant.backend == PACKED_FIRST_LINEAR_BACKEND:
        expected.update(
            {
                "mixed_render_packed_heads_abi": PACKED_MIXED_ABI_VERSION,
                "mixed_render_packed_heads": True,
                "mixed_packed_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
                "mixed_packed_symbol": variant.cuda_symbol,
                "mixed_packed_manifest": selected_candidate["abi_manifest"],
                "mixed_packed_manifest_sha256": expected_mixed_hash,
                "mixed_packed_head_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "supported_backend_families": [
                    FIRST_LINEAR_ABI_FAMILY,
                    PACKED_FIRST_LINEAR_ABI_FAMILY,
                    WHOLE_HEAD_ABI_FAMILY,
                    FULL_MLP_ABI_FAMILY,
                ],
                "supported_mixed_abis": [1, 2, 3, 4, 5],
                "resource_query_family_aware": True,
            }
        )
        required_method = "forward_with_packed_heads"
    elif variant.backend == WHOLE_HEAD_BACKEND:
        capability = selected_candidate["capability_requirements"]
        expected.update(
            {
                "mixed_render_whole_heads_abi": WHOLE_HEAD_MIXED_ABI_VERSION,
                "mixed_render_whole_heads": True,
                "mixed_whole_family": WHOLE_HEAD_ABI_FAMILY,
                "mixed_whole_symbol": variant.cuda_symbol,
                "mixed_whole_manifest": selected_candidate["abi_manifest"],
                "mixed_whole_manifest_sha256": expected_mixed_hash,
                "mixed_whole_head_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "whole_head_tail_features_min": 1,
                "whole_head_tail_features_max": 128,
                "whole_head_scratch_bytes_per_worker_group": capability[
                    "shared_scratch_bytes_per_worker_group"
                ],
                "whole_head_named_barriers_per_worker_group": capability[
                    "named_barriers_per_worker_group"
                ],
                "whole_head_barrier_base_id": 2,
                "whole_head_descriptor_named_barrier_id": capability[
                    "descriptor_named_barrier_id"
                ],
                "supported_backend_families": [
                    FIRST_LINEAR_ABI_FAMILY,
                    PACKED_FIRST_LINEAR_ABI_FAMILY,
                    WHOLE_HEAD_ABI_FAMILY,
                    FULL_MLP_ABI_FAMILY,
                ],
                "supported_mixed_abis": [1, 2, 3, 4, 5],
                "resource_query_family_aware": True,
            }
        )
        required_method = "forward_with_whole_heads"
    else:
        return "selected Tacker partition backend is unsupported"
    for key, value in expected.items():
        if not _capability_matches(
            _capability_value(capabilities, key, None), value
        ):
            return "rasterizer capability {} does not match {}".format(key, value)

    supported = _capability_value(capabilities, "supported_worker_groups", None)
    try:
        supported = tuple(supported)
    except TypeError:
        return "rasterizer supported worker-group contract is invalid"
    expected_supported = tuple(range(1, max_heads + 1))
    if supported != expected_supported:
        return "rasterizer supported worker-group contract changed"
    if variant.worker_groups not in supported:
        return "rasterizer does not support the selected worker-group count"

    threads_by_groups = _capability_value(
        capabilities, "mixed_threads_by_worker_groups", None
    )
    if not isinstance(threads_by_groups, dict):
        try:
            threads_by_groups = dict(threads_by_groups)
        except Exception:
            return "rasterizer mixed thread-count contract is invalid"
    for worker_groups in expected_supported:
        expected_threads = raster_threads + worker_groups * worker_threads
        if not _capability_matches(
            threads_by_groups.get(worker_groups), expected_threads
        ):
            return "rasterizer mixed thread-count contract changed"
    if threads_by_groups[variant.worker_groups] != variant.physical_cta_threads:
        return "selected mixed CTA thread count changed"

    if variant.backend == FIRST_LINEAR_BACKEND:
        expected_participants = worker_threads * variant.worker_groups
        if barrier["participants"] != expected_participants:
            return "selected descriptor barrier participant count changed"
    expected_head_begin = raster_threads
    for worker_index, subgroup in enumerate(
        selected_candidate["backend_subgroups"]
    ):
        begin = expected_head_begin + worker_index * worker_threads
        if subgroup["thread_range_inclusive"] != [begin, begin + worker_threads - 1]:
            return "sealed head worker range disagrees with compiled capabilities"
        if variant.backend == FIRST_LINEAR_BACKEND:
            expected_barrier_ids = [barrier["id"]]
        elif variant.backend == PACKED_FIRST_LINEAR_BACKEND:
            expected_barrier_ids = []
        else:
            expected_barrier_ids = [2 + worker_index, 7]
        if subgroup["named_barrier_ids"] != expected_barrier_ids:
            return "sealed head worker barrier contract changed"
    if not callable(getattr(GaussianRasterizer, required_method, None)):
        return "GaussianRasterizer.{} is unavailable".format(required_method)
    return None


def _rasterizer_resource_contract_reason(
    runtime_resources,
    selected_candidate,
    variant,
    manifest,
    require_measured,
):
    """Validate launch feasibility and compare sealed measured resources."""

    try:
        runtime_resources = _runtime_resource_mapping(runtime_resources)
    except RuntimeError as error:
        return str(error)
    expected_threads = variant.physical_cta_threads
    expected_worker_groups = variant.worker_groups
    expected_capability = manifest["compute_capability"]
    exact_runtime = {
        "abi_version": variant.abi_version,
        "worker_groups": expected_worker_groups,
        "block_threads": expected_threads,
        "compute_capability_major": expected_capability[0],
        "compute_capability_minor": expected_capability[1],
    }
    if variant.family in (
        PACKED_FIRST_LINEAR_ABI_FAMILY,
        WHOLE_HEAD_ABI_FAMILY,
        FULL_MLP_ABI_FAMILY,
    ):
        exact_runtime["backend_family"] = variant.family
        exact_runtime["backend_abi_version"] = variant.abi_version
    for key, value in exact_runtime.items():
        actual = runtime_resources.get(key)
        if type(value) is int:
            matches = type(actual) is int and actual == value
        else:
            matches = actual == value
        if not matches:
            return "rasterizer runtime resource {} does not match {}".format(
                key, value
            )
    if runtime_resources.get("launch_supported") is not True:
        return "selected mixed CTA is not launch-supported"

    max_threads = runtime_resources.get("max_threads_per_block")
    if type(max_threads) is not int or expected_threads > max_threads:
        return "selected mixed CTA exceeds the compiled maximum thread count"
    device_max_threads = runtime_resources.get("device_max_threads_per_block")
    if type(device_max_threads) is not int or expected_threads > device_max_threads:
        return "selected mixed CTA exceeds the device maximum thread count"
    active_blocks = runtime_resources.get("active_blocks_per_sm")
    if type(active_blocks) is not int or active_blocks < 1:
        return "selected mixed CTA has zero runtime occupancy"
    occupancy = runtime_resources.get("occupancy")
    if not _is_finite_number(occupancy) or float(occupancy) <= 0.0:
        return "selected mixed CTA has zero runtime occupancy"

    measured_resources = selected_candidate.get("resources")
    if require_measured and not isinstance(measured_resources, dict):
        return "selected Tacker candidate has no sealed measured resources"
    if isinstance(measured_resources, dict):
        for key, expected in measured_resources.items():
            if expected is None:
                continue
            if key not in runtime_resources:
                return "rasterizer resource {} is unavailable at runtime".format(
                    key
                )
            if runtime_resources[key] != expected:
                return "rasterizer resource {} changed from profile".format(key)
    return None


def tacker_support_reason(
    pc,
    pipe,
    profile,
    stage="fine",
    cam_type=None,
    override_color=None,
    workload_name=None,
    iteration=None,
    qualification_mode=False,
):
    """Return the first reason the physical two-task path cannot be admitted."""

    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if torch.is_grad_enabled():
        return "autograd is enabled"
    if stage != "fine":
        return "only the exact fine inference stage is supported"
    if cam_type == "PanopticSports":
        return "PanopticSports is not supported"
    if cam_type != "dynerf":
        return "the first Tacker profile is restricted to dynerf"
    if bool(getattr(pipe, "debug", False)):
        return "rasterizer debug mode is unsupported"
    if bool(getattr(pipe, "compute_cov3D_python", False)):
        return "compute_cov3D_python requires fallback"
    if bool(getattr(pipe, "convert_SHs_python", False)):
        return "convert_SHs_python requires fallback"
    if override_color is not None:
        return "override_color requires fallback"

    if qualification_mode:
        try:
            validate_tacker_profile(profile)
        except TackerProfileError as error:
            return "invalid Tacker qualification profile: {}".format(error)
    else:
        profile_reason = tacker_profile_admission_reason(profile)
        if profile_reason is not None:
            return profile_reason
    selected_candidate = selected_tacker_candidate(profile)
    if selected_candidate.get("execution_mode") != "tacker":
        return "selected profile candidate is not a physical Tacker variant"
    manifest = profile["manifest"]
    if workload_name != manifest["workload"]:
        return "workload name does not match the admitted profile"
    if iteration != manifest["iteration"]:
        return "checkpoint iteration does not match the admitted profile"

    deformation = getattr(pc, "_deformation", None)
    if deformation is None:
        return "model has no deformation network"
    if bool(getattr(deformation, "training", True)):
        return "deformation network is not in eval mode"
    network = getattr(deformation, "deformation_net", None)
    if network is None:
        return "model has no inner deformation network"
    if getattr(network, "W", None) != 128:
        return "deformation width W must be 128"
    if getattr(network, "D", None) != 0:
        return "defor_depth must be 0"
    args = getattr(network, "args", None)
    if args is None:
        return "deformation arguments are unavailable"
    try:
        variant = fusion_variant_from_candidate(selected_candidate)
    except TackerProfileError as error:
        return "selected fusion partition is invalid: {}".format(error)
    for head_name in variant.selected_heads:
        disable_flag = HEAD_DISABLE_FLAGS[head_name]
        if bool(getattr(args, disable_flag, False)):
            return "{} must be false for selected {} head".format(
                disable_flag, head_name
            )
    structure_reason = _head_structure_reason(network)
    if structure_reason is not None:
        return structure_reason
    if variant.backend == FULL_MLP_BACKEND:
        structure_reason = _full_mlp_structure_reason(network)
        if structure_reason is not None:
            return structure_reason
        partition_kind = selected_candidate["partition"]["kind"]
        if (
            partition_kind == FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
            and not callable(
                getattr(getattr(network, "grid", None), "forward_cuda_graph", None)
            )
        ):
            return "HexPlane grid has no capture-safe CUDA Graph entry point"

    xyz_shape = tuple(getattr(getattr(pc, "get_xyz", None), "shape", ()))
    expected_count = manifest["gaussian_count"]
    if not xyz_shape or xyz_shape[0] != expected_count:
        return "Gaussian count does not match the admitted profile"

    try:
        capabilities = _query_rasterizer_capabilities()
    except Exception as error:
        return "rasterizer capability query failed: {}".format(error)
    capability_reason = _rasterizer_capability_contract_reason(
        capabilities, selected_candidate, variant, manifest
    )
    if capability_reason is not None:
        return capability_reason
    try:
        runtime_resources = _query_rasterizer_variant_resources(
            variant.worker_groups, variant.abi_version, variant.family
        )
    except Exception as error:
        return "rasterizer variant resource query failed: {}".format(error)
    resource_reason = _rasterizer_resource_contract_reason(
        runtime_resources,
        selected_candidate,
        variant,
        manifest,
        require_measured=profile["schema_version"] == PROFILE_SCHEMA_VERSION,
    )
    if resource_reason is not None:
        return resource_reason

    device = getattr(getattr(pc, "get_xyz", None), "device", None)
    try:
        compute_capability = tuple(torch.cuda.get_device_capability(device))
    except Exception as error:
        return "cannot query GPU compute capability: {}".format(error)
    expected_compute_capability = tuple(manifest["compute_capability"])
    if compute_capability != expected_compute_capability:
        return "the Tacker path requires GPU capability {}.{}".format(
            *expected_compute_capability
        )
    try:
        gpu_name = " ".join(str(torch.cuda.get_device_name(device)).split())
    except Exception as error:
        return "cannot query GPU name: {}".format(error)
    if gpu_name != manifest["gpu_name"]:
        return "GPU name does not match the admitted {} profile".format(
            manifest["gpu_name"]
        )

    return None


def _poc_fre(input_data, poc_buf):
    """Exact local copy of ``scene.deformation.poc_fre``."""

    input_data_emb = (input_data.unsqueeze(-1) * poc_buf).flatten(-2)
    input_data_sin = input_data_emb.sin()
    input_data_cos = input_data_emb.cos()
    return torch.cat([input_data, input_data_sin, input_data_cos], -1)


def _record_tensor_stream(value, stream):
    if bool(getattr(value, "is_cuda", False)) and callable(
        getattr(value, "record_stream", None)
    ):
        value.record_stream(stream)


def _view_profile_reason(view, profile):
    """Validate the first camera against the profile-bound raster workload."""

    manifest = profile["manifest"]
    expected_width, expected_height = manifest["resolution"]
    width = getattr(view, "image_width", None)
    height = getattr(view, "image_height", None)
    if width != expected_width or height != expected_height:
        return "camera resolution does not match the admitted profile"
    return None


@dataclass(frozen=True)
class FusionVariant:
    """Validated physical partition selected by an offline profile."""

    variant_id: str
    selected_heads: tuple
    worker_groups: int
    persistent_blocks: int
    abi_version: int
    cuda_symbol: str
    physical_cta_threads: int
    legacy_pos_l1: bool = False
    backend: str = FIRST_LINEAR_BACKEND
    family: str = FIRST_LINEAR_ABI_FAMILY


def fusion_variant_from_candidate(candidate):
    """Resolve one validated candidate into a runtime-only descriptor."""

    if not isinstance(candidate, dict) or candidate.get("execution_mode") != "tacker":
        raise TackerProfileError("selected candidate is not a physical Tacker variant")
    partition = candidate.get("partition")
    if partition is None:
        return FusionVariant(
            variant_id=candidate.get("variant_id", LEGACY_VARIANT_ID),
            selected_heads=("pos",),
            worker_groups=1,
            persistent_blocks=candidate.get("persistent_blocks", 0),
            abi_version=1,
            cuda_symbol="tacker_mix_render_head_v1",
            physical_cta_threads=384,
            legacy_pos_l1=True,
            backend="legacy_pos_l1",
            family=LEGACY_ABI_FAMILY,
        )
    if not isinstance(partition, dict):
        raise TackerProfileError("candidate.partition must be an object")
    kind = partition.get("kind")
    registration = PARTITION_KIND_REGISTRY.get(kind)
    if registration is None:
        raise TackerProfileError(
            "selected candidate has unsupported partition kind {!r}".format(kind)
        )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "candidate.partition"
    )
    if kind != FIRST_LINEAR_PARTITION_KIND:
        if candidate.get("abi_family") != registration["abi_family"]:
            raise TackerProfileError(
                "selected candidate ABI family disagrees with partition kind"
            )
        if partition.get("backend") != registration["backend"]:
            raise TackerProfileError(
                "selected candidate backend disagrees with partition kind"
            )
    return FusionVariant(
        variant_id=candidate["variant_id"],
        selected_heads=selected_heads,
        worker_groups=partition["worker_groups"],
        persistent_blocks=candidate["persistent_blocks"],
        abi_version=registration["abi_version"],
        cuda_symbol=candidate["cuda_symbol"],
        physical_cta_threads=candidate["physical_cta_threads"],
        legacy_pos_l1=False,
        backend=registration["backend"],
        family=registration["abi_family"],
    )


def _record_stream_tree(value, stream):
    if isinstance(value, dict):
        for item in value.values():
            _record_stream_tree(item, stream)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _record_stream_tree(item, stream)
        return
    _record_tensor_stream(value, stream)


@dataclass
class FusionTask:
    """Candidate-owned prefix, parallel values, and physical output storage."""

    context: object
    variant: object
    point_emb: object
    scales_emb: object
    rotations_emb: object
    opacity_emb: object
    shs_emb: object
    hidden: object
    mask: object
    head_inputs: object
    head_weights: object
    head_biases: object
    parallel_outputs: object
    prefix_ready: object
    skipped_python_nodes: object
    executed_python_nodes: object
    mixed_outputs: object = None
    # Compatibility fields for the read-only v1 profile and its tests.
    head_input: object = None
    head_weight: object = None
    head_bias: object = None
    head_output: object = None
    scale_delta: object = None
    rotation_delta: object = None
    opacity_delta: object = None
    shs_delta: object = None
    shared_head_input: object = None
    packed_head_weights: object = None
    packed_head_biases: object = None
    packed_head_outputs: object = None
    whole_head_inputs: object = None
    whole_first_weights: object = None
    whole_first_biases: object = None
    whole_tail_weights: object = None
    whole_tail_biases: object = None
    whole_head_outputs: object = None
    output_widths: object = None
    deform_features: object = None
    backbone_weight: object = None
    backbone_bias: object = None
    full_first_weights: object = None
    full_first_biases: object = None
    full_tail_weights: object = None
    full_tail_biases: object = None
    full_mlp_outputs: object = None

    def record_stream(self, stream):
        for field in fields(self):
            _record_stream_tree(getattr(self, field.name), stream)

    def assert_selected_nodes_not_executed_by_python(self):
        duplicate = sorted(
            set(self.skipped_python_nodes).intersection(self.executed_python_nodes)
        )
        if duplicate:
            raise RuntimeError(
                "selected fusion nodes were executed twice: {}".format(
                    ", ".join(duplicate)
                )
            )


class _HexPlaneCudaGraphSlot:
    """One slot-owned, fixed-shape CUDA Graph for the HexPlane prefix."""

    _WARMUP_STEPS = 3

    def __init__(self, network, xyz, timestamp, stream):
        self._network = network
        self._stream = stream
        graph_query = getattr(network.grid, "forward_cuda_graph", None)
        self._graph_query = graph_query if callable(graph_query) else network.grid
        self._device = getattr(xyz, "device", None)
        self._xyz_shape = tuple(xyz.shape)
        self._timestamp_shape = tuple(timestamp.shape)
        if len(self._xyz_shape) != 2 or self._xyz_shape[1] != 3:
            raise ValueError("HexPlane CUDA Graph xyz must have shape [N, 3]")
        if self._timestamp_shape != (self._xyz_shape[0], 1):
            raise ValueError(
                "HexPlane CUDA Graph timestamp must have shape [N, 1]"
            )
        if self._xyz_shape[0] <= 0:
            raise ValueError("HexPlane CUDA Graph requires at least one row")
        if getattr(xyz, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph xyz must be FP32")
        if getattr(timestamp, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph timestamp must be FP32")

        self.xyz = torch.empty_like(xyz)
        self.timestamp = torch.empty_like(timestamp)
        with torch.cuda.stream(stream):
            self.xyz.copy_(xyz, non_blocking=True)
            self.timestamp.copy_(timestamp, non_blocking=True)
        # Capture is one-time setup.  The renderer creates both slot graphs
        # during untimed warmup, and a device-wide boundary prevents unrelated
        # work from invalidating CUDA's global capture preconditions.
        torch.cuda.synchronize(self._device)
        with torch.cuda.stream(stream):
            for _ in range(self._WARMUP_STEPS):
                self._graph_query(self.xyz, self.timestamp)
        stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        # Data-loader/background threads may query CUDA while the main render
        # thread captures.  Only this thread submits prefix work, so the
        # thread-local mode is the strictest usable policy for this pipeline.
        with torch.cuda.graph(
            self.graph,
            stream=stream,
            capture_error_mode="thread_local",
        ):
            self.output = (
                self._graph_query(self.xyz, self.timestamp)
                .to(dtype=torch.float32)
                .contiguous()
            )
        stream.synchronize()
        output_shape = tuple(self.output.shape)
        if output_shape != (self._xyz_shape[0], 32):
            raise ValueError(
                "HexPlane CUDA Graph output must have shape [N, 32]"
            )
        if getattr(self.output, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph output must be FP32")

    def enqueue(self, xyz, timestamp, stream):
        if tuple(xyz.shape) != self._xyz_shape:
            raise ValueError("HexPlane CUDA Graph xyz shape changed")
        if tuple(timestamp.shape) != self._timestamp_shape:
            raise ValueError("HexPlane CUDA Graph timestamp shape changed")
        if getattr(xyz, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph xyz dtype changed")
        if getattr(timestamp, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph timestamp dtype changed")
        if getattr(xyz, "device", None) != self._device:
            raise ValueError("HexPlane CUDA Graph xyz device changed")
        if getattr(timestamp, "device", None) != self._device:
            raise ValueError("HexPlane CUDA Graph timestamp device changed")
        current = torch.cuda.current_stream(self._device)
        current_identity = (
            getattr(current, "device", None),
            getattr(current, "cuda_stream", id(current)),
        )
        capture_identity = (
            getattr(stream, "device", None),
            getattr(stream, "cuda_stream", id(stream)),
        )
        if current_identity != capture_identity:
            raise RuntimeError(
                "HexPlane CUDA Graph replay must run on its deform stream"
            )
        self.xyz.copy_(xyz, non_blocking=True)
        self.timestamp.copy_(timestamp, non_blocking=True)
        self.graph.replay()
        return self.output


# Source compatibility for callers that imported the Phase-1 task name.
PosHeadTask = FusionTask


def _cache_head_parameters(pc, head_names):
    network = pc._deformation.deformation_net
    weights = []
    biases = []
    for head_name in head_names:
        selected = getattr(network, HEAD_MODULES[head_name])[1]
        weights.append(
            selected.weight.detach().to(dtype=torch.float16).contiguous()
        )
        biases.append(
            selected.bias.detach().to(dtype=torch.float32).contiguous()
        )
    return tuple(weights), tuple(biases)


def _cache_pos_head_parameters(pc):
    weights, biases = _cache_head_parameters(pc, ("pos",))
    return weights[0], biases[0]


def _cache_packed_head_parameters(pc, head_names):
    weights, biases = _cache_head_parameters(pc, head_names)
    return (
        torch.stack(weights, dim=0).contiguous(),
        torch.stack(biases, dim=0).contiguous(),
    )


def _cache_whole_head_parameters(pc, head_names):
    first_weights, first_biases = _cache_head_parameters(pc, head_names)
    network = pc._deformation.deformation_net
    tail_weights = []
    tail_biases = []
    for head_name in head_names:
        tail = getattr(network, HEAD_MODULES[head_name])[3]
        tail_weights.append(
            tail.weight.detach().to(dtype=torch.float32).contiguous()
        )
        tail_biases.append(
            tail.bias.detach().to(dtype=torch.float32).contiguous()
        )
    return (
        tuple(first_weights),
        tuple(first_biases),
        tuple(tail_weights),
        tuple(tail_biases),
    )


def _cache_full_mlp_parameters(pc):
    """Pack ABI-v5 parameters once, in its exact device tensor layouts."""

    network = pc._deformation.deformation_net
    backbone = network.feature_out[0]
    backbone_weight = (
        backbone.weight.detach().to(dtype=torch.float32).t().contiguous()
    )
    backbone_bias = backbone.bias.detach().to(dtype=torch.float32).contiguous()

    first_weights, first_biases = _cache_head_parameters(pc, HEAD_ORDER)
    first_weights = torch.stack(first_weights, dim=0).contiguous()
    first_biases = torch.stack(first_biases, dim=0).contiguous()

    tail_weights = []
    tail_biases = []
    for head_name in HEAD_ORDER:
        tail = getattr(network, HEAD_MODULES[head_name])[3]
        tail_weights.append(
            tail.weight.detach().to(dtype=torch.float32).contiguous()
        )
        tail_biases.append(
            tail.bias.detach().to(dtype=torch.float32).contiguous()
        )
    tail_weights = torch.cat(tail_weights, dim=0).contiguous()
    tail_biases = torch.cat(tail_biases, dim=0).contiguous()
    return (
        backbone_weight,
        backbone_bias,
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    )


def _prepare_deformation_prefix(context, pc):
    deformation = pc._deformation
    network = deformation.deformation_net
    point_emb = _poc_fre(context.means3D, deformation.pos_poc)
    scales_emb = _poc_fre(context.scales, deformation.rotation_scaling_poc)
    rotations_emb = _poc_fre(
        context.rotations, deformation.rotation_scaling_poc
    )
    hidden = network.query_time(
        point_emb,
        scales_emb,
        rotations_emb,
        None,
        context.timestamp,
    )

    args = network.args
    if bool(getattr(args, "static_mlp", False)):
        mask = network.static_mlp(hidden)
    elif bool(getattr(args, "empty_voxel", False)):
        mask = network.empty_voxel(point_emb[:, :3])
    else:
        mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)
    return (
        deformation,
        network,
        point_emb,
        scales_emb,
        rotations_emb,
        hidden,
        mask,
    )


def _run_parallel_deformation_heads(network, hidden, selected_heads):
    parallel_outputs = {}
    executed_python_nodes = []
    args = network.args
    for head_name in HEAD_ORDER:
        if head_name in selected_heads:
            continue
        if bool(getattr(args, HEAD_DISABLE_FLAGS[head_name], False)):
            parallel_outputs[head_name] = None
            continue
        parallel_outputs[head_name] = getattr(
            network, HEAD_MODULES[head_name]
        )(hidden)
        executed_python_nodes.append(_full_head_node(head_name))
    return parallel_outputs, executed_python_nodes


def prepare_fusion_task(
    context,
    pc,
    deform_stream,
    variant,
    head_weights=None,
    head_biases=None,
    prefix_ready=None,
):
    """Enqueue a candidate's real prefix and all independent Python heads.

    The event is recorded after every selected input has been materialized and
    before any non-selected head is submitted.  This is the exact dependency
    edge consumed by the physical Raster stream.
    """

    if not isinstance(variant, FusionVariant):
        variant = fusion_variant_from_candidate(variant)
    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    if head_weights is None or head_biases is None:
        head_weights, head_biases = _cache_head_parameters(
            pc, variant.selected_heads
        )
    if len(head_weights) != len(variant.selected_heads) or len(head_biases) != len(
        variant.selected_heads
    ):
        raise ValueError("cached head parameter count does not match selected heads")

    with torch.cuda.stream(deform_stream):
        (
            deformation,
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)

        head_inputs = []
        for head_name in variant.selected_heads:
            head = getattr(network, HEAD_MODULES[head_name])
            # head[1] is intentionally skipped here and in finish_fusion_task.
            head_inputs.append(
                head[0](hidden).to(dtype=torch.float16).contiguous()
            )
        head_inputs = tuple(head_inputs)
        prefix_ready.record(deform_stream)

        parallel_outputs, executed_python_nodes = _run_parallel_deformation_heads(
            network, hidden, variant.selected_heads
        )

    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=scales_emb,
        rotations_emb=rotations_emb,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=hidden,
        mask=mask,
        head_inputs=head_inputs,
        head_weights=tuple(head_weights),
        head_biases=tuple(head_biases),
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _first_linear_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
    )
    if len(head_inputs) == 1:
        task.head_input = head_inputs[0]
        task.head_weight = head_weights[0]
        task.head_bias = head_biases[0]
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def prepare_packed_first_linear_task(
    context,
    pc,
    deform_stream,
    variant,
    packed_head_weights,
    packed_head_biases,
    prefix_ready=None,
):
    """Prepare one C3 task with exactly one shared ``ReLU(hidden)`` input."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    with torch.cuda.stream(deform_stream):
        (
            _deformation,
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)
        shared_head_input = getattr(
            network, HEAD_MODULES[variant.selected_heads[0]]
        )[0](hidden).to(dtype=torch.float16).contiguous()
        prefix_ready.record(deform_stream)
        parallel_outputs, executed_python_nodes = _run_parallel_deformation_heads(
            network, hidden, variant.selected_heads
        )

    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=scales_emb,
        rotations_emb=rotations_emb,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=hidden,
        mask=mask,
        head_inputs=(shared_head_input,),
        head_weights=(packed_head_weights,),
        head_biases=(packed_head_biases,),
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _first_linear_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
        head_input=shared_head_input,
        shared_head_input=shared_head_input,
        packed_head_weights=packed_head_weights,
        packed_head_biases=packed_head_biases,
        output_widths=tuple(128 for _name in variant.selected_heads),
    )
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def prepare_whole_head_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_ready=None,
):
    """Prepare C4 operands while leaving every selected tail to the backend."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    (
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    ) = cached_parameters
    expected_count = len(variant.selected_heads)
    if any(
        len(values) != expected_count
        for values in (
            first_weights,
            first_biases,
            tail_weights,
            tail_biases,
        )
    ):
        raise ValueError("cached whole-head parameter count does not match selected heads")

    with torch.cuda.stream(deform_stream):
        (
            _deformation,
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)
        shared_head_input = getattr(
            network, HEAD_MODULES[variant.selected_heads[0]]
        )[0](hidden).to(dtype=torch.float16).contiguous()
        whole_head_inputs = tuple(
            shared_head_input for _name in variant.selected_heads
        )
        prefix_ready.record(deform_stream)
        parallel_outputs, executed_python_nodes = _run_parallel_deformation_heads(
            network, hidden, variant.selected_heads
        )

    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=scales_emb,
        rotations_emb=rotations_emb,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=hidden,
        mask=mask,
        head_inputs=whole_head_inputs,
        head_weights=first_weights,
        head_biases=first_biases,
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _full_head_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
        head_input=shared_head_input,
        shared_head_input=shared_head_input,
        whole_head_inputs=whole_head_inputs,
        whole_first_weights=tuple(first_weights),
        whole_first_biases=tuple(first_biases),
        whole_tail_weights=tuple(tail_weights),
        whole_tail_biases=tuple(tail_biases),
        output_widths=tuple(
            HEAD_OUTPUT_WIDTHS[name] for name in variant.selected_heads
        ),
    )
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def _full_mlp_task_from_prefix(
    context,
    variant,
    cached_parameters,
    prefix_ready,
    deform_features,
    mask,
):
    """Bind one eager or captured HexPlane result to the unchanged ABI-v5 leaf."""

    (
        backbone_weight,
        backbone_bias,
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    ) = cached_parameters

    point_emb = context.means3D
    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=context.scales,
        rotations_emb=context.rotations,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=None,
        mask=mask,
        head_inputs=(),
        head_weights=(),
        head_biases=(),
        parallel_outputs={},
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            [_backbone_node()]
            + [_full_head_node(name) for name in HEAD_ORDER]
        ),
        executed_python_nodes=[],
        deform_features=deform_features,
        backbone_weight=backbone_weight,
        backbone_bias=backbone_bias,
        full_first_weights=first_weights,
        full_first_biases=first_biases,
        full_tail_weights=tail_weights,
        full_tail_biases=tail_biases,
        output_widths=tuple(HEAD_OUTPUT_WIDTHS[name] for name in HEAD_ORDER),
    )
    task.assert_selected_nodes_not_executed_by_python()
    return task


def _validate_full_mlp_prefix_inputs(variant, cached_parameters, network):
    if variant.selected_heads != HEAD_ORDER or variant.worker_groups != 1:
        raise ValueError("full MLP task requires all five heads and one worker group")
    if len(cached_parameters) != 6:
        raise ValueError("cached full MLP parameter tuple must contain six tensors")
    if bool(getattr(network.args, "static_mlp", False)):
        raise RuntimeError("full MLP partition does not support static_mlp masks")


def prepare_full_mlp_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_ready=None,
):
    """Produce only HexPlane features; ABI v5 owns backbone and all heads."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)

    network = pc._deformation.deformation_net
    _validate_full_mlp_prefix_inputs(variant, cached_parameters, network)
    with torch.cuda.stream(deform_stream):
        point_emb = context.means3D
        deform_features = network.grid(
            point_emb[:, :3], context.timestamp[:, :1]
        ).to(dtype=torch.float32).contiguous()
        # Raster only consumes the feature tensor.  Record its dependency edge
        # before mask work so an optional empty-voxel branch can overlap the
        # physical mixed launch on the other stream.
        prefix_ready.record(deform_stream)

        if bool(getattr(network.args, "empty_voxel", False)):
            mask = network.empty_voxel(point_emb[:, :3])
        else:
            mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)

    return _full_mlp_task_from_prefix(
        context,
        variant,
        cached_parameters,
        prefix_ready,
        deform_features,
        mask,
    )


def prepare_full_mlp_graph_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_graph,
    prefix_ready=None,
):
    """Replay one slot-owned HexPlane CUDA Graph and bind its static output."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    network = pc._deformation.deformation_net
    _validate_full_mlp_prefix_inputs(variant, cached_parameters, network)
    with torch.cuda.stream(deform_stream):
        point_emb = context.means3D
        deform_features = prefix_graph.enqueue(
            point_emb[:, :3], context.timestamp[:, :1], deform_stream
        )
        if not bool(getattr(prefix_graph, "deferred_sampling", False)):
            prefix_ready.record(deform_stream)
        if bool(getattr(network.args, "empty_voxel", False)):
            mask = network.empty_voxel(point_emb[:, :3])
        else:
            mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)
    return _full_mlp_task_from_prefix(
        context,
        variant,
        cached_parameters,
        prefix_ready,
        deform_features,
        mask,
    )


def prepare_pos_head_task(
    context,
    pc,
    deform_stream,
    head_weight=None,
    head_bias=None,
    prefix_ready=None,
):
    """Compatibility wrapper for the Phase-1 positional-head partition."""

    if head_weight is None or head_bias is None:
        head_weight, head_bias = _cache_pos_head_parameters(pc)
    variant = FusionVariant(
        variant_id=LEGACY_VARIANT_ID,
        selected_heads=("pos",),
        worker_groups=1,
        persistent_blocks=0,
        abi_version=1,
        cuda_symbol="tacker_mix_render_head_v1",
        physical_cta_threads=384,
        legacy_pos_l1=True,
    )
    return prepare_fusion_task(
        context,
        pc,
        deform_stream,
        variant,
        head_weights=(head_weight,),
        head_biases=(head_bias,),
        prefix_ready=prefix_ready,
    )


def _batch_quaternion_multiply(left, right):
    from utils.graphics_utils import batch_quaternion_multiply

    return batch_quaternion_multiply(left, right)


def _normalise_head_outputs(task, head_outputs):
    if isinstance(head_outputs, dict):
        if set(head_outputs) != set(task.variant.selected_heads):
            raise ValueError("mixed head output names do not match selected heads")
        return {name: head_outputs[name] for name in task.variant.selected_heads}
    if len(task.variant.selected_heads) == 1 and not isinstance(
        head_outputs, (list, tuple)
    ):
        values = (head_outputs,)
    else:
        if not isinstance(head_outputs, (list, tuple)):
            raise TypeError("mixed head outputs must be a sequence")
        values = tuple(head_outputs)
    if len(values) != len(task.variant.selected_heads):
        raise ValueError("mixed head output count does not match selected heads")
    return dict(zip(task.variant.selected_heads, values))


def _validate_head_output(task, head_name, value, output_width=128):
    dtype = getattr(value, "dtype", None)
    if dtype is not None and str(dtype) not in (
        "float32",
        "float",
        "torch.float32",
    ):
        raise TypeError("mixed {} head output must be FP32".format(head_name))
    shape = tuple(getattr(value, "shape", ()))
    if shape and (len(shape) != 2 or shape[1] != output_width):
        raise ValueError(
            "mixed {} head output must have shape [N, {}]".format(
                head_name, output_width
            )
        )
    row_reference = task.hidden
    if row_reference is None:
        row_reference = getattr(task, "deform_features", None)
    hidden_shape = tuple(getattr(row_reference, "shape", ()))
    if shape and hidden_shape and shape[0] != hidden_shape[0]:
        raise ValueError("mixed head output row count changed")


def _normalise_packed_head_outputs(task, packed_outputs):
    dtype = getattr(packed_outputs, "dtype", None)
    if dtype is not None and str(dtype) not in (
        "float32",
        "float",
        "torch.float32",
    ):
        raise TypeError("mixed packed head outputs must be FP32")
    shape = tuple(getattr(packed_outputs, "shape", ()))
    expected_count = len(task.variant.selected_heads)
    hidden_shape = tuple(getattr(task.hidden, "shape", ()))
    if shape:
        if (
            len(shape) != 3
            or shape[0] != expected_count
            or shape[2] != 128
        ):
            raise ValueError(
                "mixed packed head output must have shape [H, N, 128]"
            )
        if hidden_shape and shape[1] != hidden_shape[0]:
            raise ValueError("mixed packed head output row count changed")
    values = {}
    for index, head_name in enumerate(task.variant.selected_heads):
        value = packed_outputs[index]
        _validate_head_output(task, head_name, value)
        values[head_name] = value
    return values


def _normalise_whole_head_outputs(task, head_outputs):
    outputs = _normalise_head_outputs(task, head_outputs)
    for head_name in task.variant.selected_heads:
        _validate_head_output(
            task, head_name, outputs[head_name], HEAD_OUTPUT_WIDTHS[head_name]
        )
    return outputs


def finish_fusion_task(task, pc, head_outputs):
    """Consume all physical outputs and construct one unique render state."""

    outputs = _normalise_head_outputs(task, head_outputs)
    network = pc._deformation.deformation_net
    deltas = dict(task.parallel_outputs)
    for head_name in task.variant.selected_heads:
        value = outputs[head_name]
        _validate_head_output(task, head_name, value)
        head = getattr(network, HEAD_MODULES[head_name])
        deltas[head_name] = head[2:](value)
        task.executed_python_nodes.extend(_suffix_head_nodes(head_name))

    task.mixed_outputs = outputs
    if len(outputs) == 1:
        task.head_output = outputs[task.variant.selected_heads[0]]
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()

    return _render_state_from_deltas(task, pc, deltas)


def finish_packed_first_linear_task(task, pc, packed_outputs):
    """Run only the selected Python tails after one packed C3 output."""

    outputs = _normalise_packed_head_outputs(task, packed_outputs)
    network = pc._deformation.deformation_net
    deltas = dict(task.parallel_outputs)
    for head_name in task.variant.selected_heads:
        deltas[head_name] = getattr(network, HEAD_MODULES[head_name])[2:](
            outputs[head_name]
        )
        task.executed_python_nodes.extend(_suffix_head_nodes(head_name))
    task.mixed_outputs = outputs
    task.packed_head_outputs = packed_outputs
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return _render_state_from_deltas(task, pc, deltas)


def finish_whole_head_task(task, pc, head_outputs):
    """Consume C4 deltas directly; selected tails never run in Python."""

    outputs = _normalise_whole_head_outputs(task, head_outputs)
    deltas = dict(task.parallel_outputs)
    deltas.update(outputs)
    task.mixed_outputs = outputs
    task.whole_head_outputs = outputs
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return _render_state_from_deltas(task, pc, deltas)


def finish_full_mlp_task(task, pc, head_outputs):
    """Apply residuals to ABI-v5 deltas without re-running any MLP node."""

    outputs = _normalise_whole_head_outputs(task, head_outputs)
    if tuple(outputs) != HEAD_ORDER:
        raise ValueError("full MLP outputs changed canonical head order")
    task.mixed_outputs = outputs
    task.full_mlp_outputs = outputs
    task.scale_delta = outputs["scales"]
    task.rotation_delta = outputs["rotations"]
    task.opacity_delta = outputs["opacity"]
    task.shs_delta = outputs["shs"]
    task.assert_selected_nodes_not_executed_by_python()
    return _render_state_from_deltas(task, pc, outputs)


def _render_state_from_deltas(task, pc, deltas):
    """Apply the original deformation residual rules to unique head deltas."""

    network = pc._deformation.deformation_net
    args = network.args

    if bool(getattr(args, "no_dx", False)):
        pts = task.point_emb[:, :3]
    else:
        pts = torch.zeros_like(task.point_emb[:, :3])
        pts = task.point_emb[:, :3] * task.mask + deltas["pos"]

    if bool(getattr(args, "no_ds", False)):
        scales = task.scales_emb[:, :3]
    else:
        scales = torch.zeros_like(task.scales_emb[:, :3])
        scales = task.scales_emb[:, :3] * task.mask + deltas["scales"]

    if bool(getattr(args, "no_dr", False)):
        rotations = task.rotations_emb[:, :4]
    else:
        rotations = torch.zeros_like(task.rotations_emb[:, :4])
        if bool(getattr(args, "apply_rotation", False)):
            rotations = _batch_quaternion_multiply(
                task.rotations_emb, deltas["rotations"]
            )
        else:
            rotations = task.rotations_emb[:, :4] + deltas["rotations"]

    if bool(getattr(args, "no_do", False)):
        opacity = task.opacity_emb[:, :1]
    else:
        opacity = torch.zeros_like(task.opacity_emb[:, :1])
        opacity = task.opacity_emb[:, :1] * task.mask + deltas["opacity"]

    if bool(getattr(args, "no_dshs", False)):
        shs = task.shs_emb
    else:
        dshs = deltas["shs"].reshape([task.shs_emb.shape[0], 16, 3])
        shs = torch.zeros_like(task.shs_emb)
        shs = task.shs_emb * task.mask.unsqueeze(-1) + dshs

    return GaussianRenderState(
        means3D=pts,
        scales=pc.scaling_activation(scales),
        rotations=pc.rotation_activation(rotations),
        opacities=pc.opacity_activation(opacity),
        shs=shs,
    )


def finish_pos_head_task(task, pc, head_output):
    """Compatibility wrapper for the Phase-1 positional-head suffix."""

    return finish_fusion_task(task, pc, head_output)


def _forward_with_head(context, state, task, persistent_blocks):
    """Small adapter around the fixed physical binding API."""

    return context.rasterizer.forward_with_head(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_input=task.head_input,
        head_weight=task.head_weight,
        head_bias=task.head_bias,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_heads(context, state, task, persistent_blocks):
    """Adapter around the schema-v2 sequence-based mixed binding."""

    method = getattr(context.rasterizer, "forward_with_heads", None)
    if not callable(method):
        raise RuntimeError("GaussianRasterizer.forward_with_heads is unavailable")
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_inputs=task.head_inputs,
        head_weights=task.head_weights,
        head_biases=task.head_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_packed_heads(context, state, task, persistent_blocks):
    """Adapter around the C3 shared-input packed mixed binding."""

    method = getattr(context.rasterizer, "forward_with_packed_heads", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_packed_heads is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_input=task.shared_head_input,
        packed_head_weights=task.packed_head_weights,
        packed_head_biases=task.packed_head_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_whole_heads(context, state, task, persistent_blocks):
    """Adapter around the C4 variable-width whole-head mixed binding."""

    method = getattr(context.rasterizer, "forward_with_whole_heads", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_whole_heads is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_inputs=task.whole_head_inputs,
        first_weights=task.whole_first_weights,
        first_biases=task.whole_first_biases,
        tail_weights=task.whole_tail_weights,
        tail_biases=task.whole_tail_biases,
        output_widths=task.output_widths,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_deform_mlp(context, state, task, persistent_blocks):
    """Adapter around the ABI-v5 Raster + complete deformation MLP binding."""

    method = getattr(context.rasterizer, "forward_with_deform_mlp", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_deform_mlp is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        deform_features=task.deform_features,
        backbone_weight=task.backbone_weight,
        backbone_bias=task.backbone_bias,
        first_weights=task.full_first_weights,
        first_biases=task.full_first_biases,
        tail_weights=task.full_tail_weights,
        tail_biases=task.full_tail_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        persistent_blocks=persistent_blocks,
    )


def _prepare_raster_for_deform_mlp_overlap(context, state, handoff=None):
    """Queue every Raster stage except the final render leaf."""

    method = getattr(
        context.rasterizer, "prepare_for_deform_mlp_overlap", None
    )
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.prepare_for_deform_mlp_overlap is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        **({"handoff": handoff} if handoff is not None else {}),
    )


_V8_SUBGROUP_DIAGNOSTIC_SEQUENCE = 0
_BALANCED_SUBGROUP_DIAGNOSTIC_SEQUENCE = 0
_V12_SPLIT_DIAGNOSTIC_SEQUENCE = 0
_MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE = 0


def _mixed_pipeline_profile_path():
    """Return the opt-in v11/v12 stage-timeline destination."""

    return os.environ.get(
        "TACKER_PROFILE_MIXED_PIPELINE_JSONL"
    ) or os.environ.get("TACKER_PROFILE_MIXED_V12_SPLIT_JSONL")


def _mixed_pipeline_profile_schedule():
    """Return the opt-in Graph timeline schedule used for diagnostics."""

    schedule = os.environ.get(
        "TACKER_PROFILE_MIXED_PIPELINE_SCHEDULE", "both"
    )
    if schedule not in ("both", "deform_then_raster"):
        raise RuntimeError(
            "TACKER_PROFILE_MIXED_PIPELINE_SCHEDULE must be both or "
            "deform_then_raster"
        )
    if schedule != "both" and not _mixed_pipeline_profile_path():
        raise RuntimeError(
            "TACKER_PROFILE_MIXED_PIPELINE_SCHEDULE requires a mixed "
            "pipeline JSONL profiler"
        )
    return schedule


def _v8_subgroup_duration_stats(values):
    """Return deterministic integer-cycle statistics for one diagnostic role."""

    ordered = sorted(int(value) for value in values if int(value) >= 0)
    if not ordered:
        return {"count": 0}

    def percentile(numerator, denominator=100):
        index = (len(ordered) - 1) * numerator // denominator
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": percentile(25),
        "median": percentile(50),
        "p75": percentile(75),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _record_v8_subgroup_diagnostic(
    path,
    mode,
    timing_cycles,
    prepared_raster,
    deform_rows,
    raster_settings,
    kernel_elapsed_ms,
):
    """Append one real-scene ABI-v8 subgroup and CUDA-event timing record."""

    global _V8_SUBGROUP_DIAGNOSTIC_SEQUENCE
    timing = timing_cycles.detach().cpu()
    if timing.ndim != 2 or timing.shape[1] != 4:
        raise RuntimeError("ABI-v8 diagnostic timing must have shape [N,4]")
    physical_blocks = int(timing.shape[0])
    has_raster = int(prepared_raster.radii.numel()) != 0
    raster_blocks = 0
    if has_raster:
        raster_blocks = (
            (int(raster_settings.image_width) + 15) // 16
        ) * ((int(raster_settings.image_height) + 15) // 16)
    deform_blocks = (int(deform_rows) + 15) // 16
    raster_active = min(raster_blocks, physical_blocks)
    deform_active = min(deform_blocks, physical_blocks)
    both_active = min(raster_active, deform_active)

    raster_duration = [
        int(timing[index, 1]) - int(timing[index, 0])
        for index in range(raster_active)
        if int(timing[index, 0]) != 0
    ]
    deform_duration = [
        int(timing[index, 3]) - int(timing[index, 2])
        for index in range(deform_active)
        if int(timing[index, 2]) != 0
    ]
    overlap_duration = []
    overlap_fraction_of_shorter = []
    for index in range(both_active):
        raster_start = int(timing[index, 0])
        raster_end = int(timing[index, 1])
        deform_start = int(timing[index, 2])
        deform_end = int(timing[index, 3])
        if not raster_start or not deform_start:
            continue
        overlap = max(
            0,
            min(raster_end, deform_end) - max(raster_start, deform_start),
        )
        shorter = min(
            raster_end - raster_start,
            deform_end - deform_start,
        )
        overlap_duration.append(overlap)
        if shorter > 0:
            overlap_fraction_of_shorter.append(overlap / shorter)

    record = {
        "kind": "mixed_v8_subgroup_clock64",
        "sequence": _V8_SUBGROUP_DIAGNOSTIC_SEQUENCE,
        "mode": mode,
        "kernel_elapsed_ms": float(kernel_elapsed_ms),
        "physical_blocks": physical_blocks,
        "raster_logical_blocks": raster_blocks,
        "deform_logical_blocks": deform_blocks,
        "raster_duration_cycles": _v8_subgroup_duration_stats(
            raster_duration
        ),
        "deform_duration_cycles": _v8_subgroup_duration_stats(
            deform_duration
        ),
        "overlap_window_cycles": _v8_subgroup_duration_stats(
            overlap_duration
        ),
        "overlap_fraction_of_shorter": {
            "count": len(overlap_fraction_of_shorter),
            "mean": (
                sum(overlap_fraction_of_shorter)
                / len(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
            "min": (
                min(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
            "max": (
                max(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
        },
    }
    _V8_SUBGROUP_DIAGNOSTIC_SEQUENCE += 1
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _record_balanced_subgroup_diagnostic(
    path,
    abi_name,
    mode,
    timing_cycles,
    prepared_raster,
    deform_rows,
    raster_settings,
    kernel_elapsed_ms,
):
    """Append one ABI-v10/v11 same-envelope balanced subgroup record."""

    global _BALANCED_SUBGROUP_DIAGNOSTIC_SEQUENCE
    timing = timing_cycles.detach().cpu()
    if timing.ndim != 2 or timing.shape[1] != 4:
        raise RuntimeError(
            f"{abi_name} diagnostic timing must have shape [N,4]"
        )
    physical_blocks = int(timing.shape[0])
    has_raster = int(prepared_raster.radii.numel()) != 0
    raster_blocks = 0
    if has_raster:
        raster_blocks = (
            (int(raster_settings.image_width) + 15) // 16
        ) * ((int(raster_settings.image_height) + 15) // 16)
    deform_blocks = (int(deform_rows) + 15) // 16
    raster_active = physical_blocks if raster_blocks else 0
    deform_active = physical_blocks if deform_blocks else 0
    both_active = min(raster_active, deform_active)

    raster_duration = [
        int(timing[index, 1]) - int(timing[index, 0])
        for index in range(raster_active)
        if int(timing[index, 0]) != 0
    ]
    deform_duration = [
        int(timing[index, 3]) - int(timing[index, 2])
        for index in range(deform_active)
        if int(timing[index, 2]) != 0
    ]
    deform_one_tile_duration = []
    deform_two_tile_duration = []
    extra_tiles = max(0, deform_blocks - raster_blocks)
    for index in range(deform_active):
        deform_start = int(timing[index, 2])
        if deform_start == 0:
            continue
        duration = int(timing[index, 3]) - deform_start
        has_second_tile = (
            raster_blocks > 0
            and extra_tiles > 0
            and ((index + 1) * extra_tiles // raster_blocks)
            != (index * extra_tiles // raster_blocks)
        )
        if has_second_tile:
            deform_two_tile_duration.append(duration)
        else:
            deform_one_tile_duration.append(duration)
    overlap_duration = []
    overlap_fraction_of_shorter = []
    for index in range(both_active):
        raster_start = int(timing[index, 0])
        raster_end = int(timing[index, 1])
        deform_start = int(timing[index, 2])
        deform_end = int(timing[index, 3])
        if not raster_start or not deform_start:
            continue
        overlap = max(
            0,
            min(raster_end, deform_end) - max(raster_start, deform_start),
        )
        shorter = min(
            raster_end - raster_start,
            deform_end - deform_start,
        )
        overlap_duration.append(overlap)
        if shorter > 0:
            overlap_fraction_of_shorter.append(overlap / shorter)

    record = {
        "kind": "mixed_balanced_subgroup_clock64",
        "abi": abi_name,
        "sequence": _BALANCED_SUBGROUP_DIAGNOSTIC_SEQUENCE,
        "mode": mode,
        "kernel_elapsed_ms": float(kernel_elapsed_ms),
        "physical_blocks": physical_blocks,
        "raster_logical_blocks": raster_blocks,
        "deform_logical_blocks": deform_blocks,
        "deform_second_tile_ctas": max(0, deform_blocks - raster_blocks),
        "raster_duration_cycles": _v8_subgroup_duration_stats(
            raster_duration
        ),
        "deform_duration_cycles": _v8_subgroup_duration_stats(
            deform_duration
        ),
        "deform_one_tile_duration_cycles": _v8_subgroup_duration_stats(
            deform_one_tile_duration
        ),
        "deform_two_tile_duration_cycles": _v8_subgroup_duration_stats(
            deform_two_tile_duration
        ),
        "overlap_window_cycles": _v8_subgroup_duration_stats(
            overlap_duration
        ),
        "overlap_fraction_of_shorter": {
            "count": len(overlap_fraction_of_shorter),
            "mean": (
                sum(overlap_fraction_of_shorter)
                / len(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
            "min": (
                min(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
            "max": (
                max(overlap_fraction_of_shorter)
                if overlap_fraction_of_shorter
                else None
            ),
        },
    }
    _BALANCED_SUBGROUP_DIAGNOSTIC_SEQUENCE += 1
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _split_raster_v12_enabled():
    return (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V12") == "1"
    )


def _split_raster_v12_tile(context, prepared_raster, deform_rows):
    """Resolve the ABI-v12 cut without embedding one resolution in CUDA."""
    if int(prepared_raster.radii.numel()) == 0:
        return 0
    settings = context.rasterizer.raster_settings
    raster_blocks = (
        (int(settings.image_width) + 15) // 16
    ) * ((int(settings.image_height) + 15) // 16)
    # With no tuning override, leave one mixed Raster CTA for each pair of
    # logical Deform tiles.  Any Raster CTAs outside that 1:2 tail execute in
    # the prepass.  Keep the explicit knobs for controlled experiments.
    explicit_tile = os.environ.get("TACKER_MIXED_V12_SPLIT_TILE")
    explicit_fraction = os.environ.get("TACKER_MIXED_V12_SPLIT_FRACTION")
    if explicit_tile is not None:
        try:
            split_tile = int(explicit_tile)
        except ValueError as error:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_TILE must be an integer"
            ) from error
    elif explicit_fraction is not None:
        try:
            fraction = float(explicit_fraction)
        except ValueError as error:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_FRACTION must be a float"
            ) from error
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_FRACTION must be finite and in (0, 1)"
            )
        split_tile = int(round(raster_blocks * fraction))
    else:
        deform_rows = int(deform_rows)
        if deform_rows <= 0:
            raise RuntimeError(
                "ABI-v12 1:2 split requires a positive Deform row count"
            )
        deform_tiles = (deform_rows + 15) // 16
        mixed_raster_blocks = (deform_tiles + 1) // 2
        split_tile = raster_blocks - mixed_raster_blocks
    if not 0 < split_tile < raster_blocks:
        raise RuntimeError(
            "ABI-v12 split tile must be strictly inside the Raster grid; "
            "got {} for {} tiles".format(split_tile, raster_blocks)
        )
    return split_tile


def _forward_prepared_raster_fast_prefix(
    context, prepared_raster, split_tile
):
    method = getattr(
        context.rasterizer, "render_prepared_raster_fast_range", None
    )
    if not callable(method):
        raise RuntimeError(
            "experimental split Raster ABI-v12 prefix method is unavailable"
        )
    method(prepared_raster, 0, split_tile)


def _forward_prepared_with_deform_mlp(
    context, prepared_raster, task, persistent_blocks, raster_start=None
):
    """Launch the existing ABI-v5 leaf after both prefixes are ready."""

    tensor_tail_v12 = _split_raster_v12_enabled()
    tensor_tail_v11 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V11") == "1"
    )
    tensor_tail_v10 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V10") == "1"
    )
    tensor_tail_v9 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V9") == "1"
    )
    tensor_tail_v8 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V8") == "1"
    )
    tensor_tail_v7 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V7") == "1"
    )
    tensor_tail_v6 = (
        os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V6") == "1"
    )
    if (
        tensor_tail_v12
        or tensor_tail_v11
        or tensor_tail_v10
        or tensor_tail_v9
        or tensor_tail_v8
        or tensor_tail_v7
        or tensor_tail_v6
    ):
        if tensor_tail_v12:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "split_raster_overlap"
            )
            abi_name = "ABI-v12"
        elif tensor_tail_v11:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "raster_fast_overlap"
            )
            abi_name = "ABI-v11"
        elif tensor_tail_v10:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "raster_optimized_overlap"
            )
            abi_name = "ABI-v10"
        elif tensor_tail_v9:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "balanced_overlap"
            )
            abi_name = "ABI-v9"
        elif tensor_tail_v8:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "four_cta_overlap"
            )
            abi_name = "ABI-v8"
        elif tensor_tail_v7:
            method_name = (
                "render_prepared_with_deform_mlp_tensor_tail_"
                "low_register_overlap"
            )
            abi_name = "ABI-v7"
        else:
            method_name = "render_prepared_with_deform_mlp_tensor_tail_overlap"
            abi_name = "ABI-v6"
        method = getattr(
            context.rasterizer,
            method_name,
            None,
        )
        if not callable(method):
            raise RuntimeError(
                f"experimental mixed Tensor-tail {abi_name} method is unavailable"
            )
        from tacker_4dgs_head import pack_deform_tail_weights_v3

        packed_tail_weights = pack_deform_tail_weights_v3(
            task.full_tail_weights
        )
        arguments = dict(
            prepared=prepared_raster,
            deform_features=task.deform_features,
            backbone_weight=task.backbone_weight,
            backbone_bias=task.backbone_bias,
            first_weights=task.full_first_weights,
            first_biases=task.full_first_biases,
            packed_tail_weights=packed_tail_weights,
            tail_biases=task.full_tail_biases,
            persistent_blocks=persistent_blocks,
        )
        if tensor_tail_v12:
            if raster_start is None:
                raise RuntimeError(
                    "ABI-v12 mixed remainder requires a Raster split tile"
                )
            arguments["raster_start"] = raster_start
        diagnostic_mode = os.environ.get(
            "TACKER_PROFILE_MIXED_V8_SUBGROUP_MODE"
        )
        diagnostic_path = os.environ.get(
            "TACKER_PROFILE_MIXED_V8_SUBGROUP_JSONL"
        )
        if diagnostic_mode is not None or diagnostic_path is not None:
            if (
                not tensor_tail_v8
                or tensor_tail_v9
                or tensor_tail_v10
                or tensor_tail_v11
            ):
                raise RuntimeError(
                    "ABI-v8 subgroup diagnostics require "
                    "TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V8=1"
                )
            if diagnostic_mode not in (
                "both",
                "raster_only",
                "deform_only",
            ):
                raise RuntimeError(
                    "TACKER_PROFILE_MIXED_V8_SUBGROUP_MODE must be both, "
                    "raster_only, or deform_only"
                )
            if not diagnostic_path:
                raise RuntimeError(
                    "TACKER_PROFILE_MIXED_V8_SUBGROUP_JSONL is required "
                    "when subgroup diagnostics are enabled"
                )
            diagnostic_method = getattr(
                context.rasterizer,
                "profile_prepared_deform_mlp_tensor_tail_four_cta_overlap",
                None,
            )
            if not callable(diagnostic_method):
                raise RuntimeError(
                    "ABI-v8 subgroup diagnostic method is unavailable"
                )
            diagnostic_start = torch.cuda.Event(enable_timing=True)
            diagnostic_end = torch.cuda.Event(enable_timing=True)
            diagnostic_start.record()
            diagnostic_result = diagnostic_method(
                **arguments,
                mode=diagnostic_mode,
            )
            diagnostic_end.record()
            diagnostic_end.synchronize()
            diagnostic_elapsed_ms = diagnostic_start.elapsed_time(
                diagnostic_end
            )
            _record_v8_subgroup_diagnostic(
                diagnostic_path,
                diagnostic_mode,
                diagnostic_result[-1],
                prepared_raster,
                task.deform_features.shape[0],
                context.rasterizer.raster_settings,
                diagnostic_elapsed_ms,
            )
        balanced_diagnostic_mode = os.environ.get(
            "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_MODE"
        )
        balanced_diagnostic_path = os.environ.get(
            "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_JSONL"
        )
        if (
            balanced_diagnostic_mode is not None
            or balanced_diagnostic_path is not None
        ):
            if not (tensor_tail_v10 or tensor_tail_v11):
                raise RuntimeError(
                    "balanced subgroup diagnostics require ABI-v10 or ABI-v11"
                )
            if balanced_diagnostic_mode not in (
                "both",
                "raster_only",
                "deform_only",
            ):
                raise RuntimeError(
                    "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_MODE must be "
                    "both, raster_only, or deform_only"
                )
            if not balanced_diagnostic_path:
                raise RuntimeError(
                    "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_JSONL is required "
                    "when balanced subgroup diagnostics are enabled"
                )
            balanced_diagnostic_method = getattr(
                context.rasterizer,
                "profile_prepared_deform_mlp_tensor_tail_raster_overlap",
                None,
            )
            if not callable(balanced_diagnostic_method):
                raise RuntimeError(
                    "ABI-v10/v11 subgroup diagnostic method is unavailable"
                )
            balanced_abi_version = 11 if tensor_tail_v11 else 10
            balanced_abi_name = f"ABI-v{balanced_abi_version}"
            diagnostic_start = torch.cuda.Event(enable_timing=True)
            diagnostic_end = torch.cuda.Event(enable_timing=True)
            diagnostic_start.record()
            diagnostic_result = balanced_diagnostic_method(
                **arguments,
                abi_version=balanced_abi_version,
                mode=balanced_diagnostic_mode,
            )
            diagnostic_end.record()
            diagnostic_end.synchronize()
            diagnostic_elapsed_ms = diagnostic_start.elapsed_time(
                diagnostic_end
            )
            _record_balanced_subgroup_diagnostic(
                balanced_diagnostic_path,
                balanced_abi_name,
                balanced_diagnostic_mode,
                diagnostic_result[-1],
                prepared_raster,
                task.deform_features.shape[0],
                context.rasterizer.raster_settings,
                diagnostic_elapsed_ms,
            )
        # Always execute the qualified production path after a diagnostic solo
        # launch, so disabled subgroup outputs can never escape into rendering.
        leaf_timing_path = os.environ.get("TACKER_PROFILE_MIXED_LEAF_JSONL")
        if leaf_timing_path:
            leaf_start = torch.cuda.Event(enable_timing=True)
            leaf_end = torch.cuda.Event(enable_timing=True)
            leaf_start.record()
            result = method(**arguments)
            leaf_end.record()
            leaf_end.synchronize()
            target = Path(leaf_timing_path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "kind": "mixed_production_leaf_cuda_event",
                "abi": abi_name,
                "kernel_elapsed_ms": leaf_start.elapsed_time(leaf_end),
                "raster_logical_blocks": (
                    (int(context.rasterizer.raster_settings.image_width) + 15)
                    // 16
                )
                * (
                    (int(context.rasterizer.raster_settings.image_height) + 15)
                    // 16
                ),
                "deform_logical_blocks": (
                    int(task.deform_features.shape[0]) + 15
                )
                // 16,
            }
            with target.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            return result
        return method(**arguments)

    method = getattr(
        context.rasterizer, "render_prepared_with_deform_mlp_overlap", None
    )
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.render_prepared_with_deform_mlp_overlap "
            "is unavailable"
        )
    return method(
        prepared=prepared_raster,
        deform_features=task.deform_features,
        backbone_weight=task.backbone_weight,
        backbone_bias=task.backbone_bias,
        first_weights=task.full_first_weights,
        first_biases=task.full_first_biases,
        tail_weights=task.full_tail_weights,
        tail_biases=task.full_tail_biases,
        persistent_blocks=persistent_blocks,
    )


def _forward_prepared_raster(context, prepared_raster):
    """Drain one prepared Raster state without a deformation task."""

    method = getattr(context.rasterizer, "render_prepared_overlap", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.render_prepared_overlap is unavailable"
        )
    return method(prepared_raster)


def _result_from_prepared_raster(context, raster_outputs):
    image, radii, depth = raster_outputs
    return RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )


def _result_from_mixed(context, mixed_outputs):
    image, radii, depth, head_output = mixed_outputs
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, head_output


def _result_from_mixed_heads(context, mixed_outputs, expected_head_count):
    if not isinstance(mixed_outputs, (list, tuple)) or len(mixed_outputs) < 4:
        raise RuntimeError("mixed v2 binding returned an invalid result")
    image, radii, depth = mixed_outputs[:3]
    if len(mixed_outputs) == 4 and isinstance(mixed_outputs[3], (list, tuple)):
        head_outputs = tuple(mixed_outputs[3])
    else:
        head_outputs = tuple(mixed_outputs[3:])
    if len(head_outputs) != expected_head_count:
        raise RuntimeError("mixed v2 binding returned the wrong head count")
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, head_outputs


def _result_from_mixed_packed_heads(context, mixed_outputs):
    if not isinstance(mixed_outputs, (list, tuple)) or len(mixed_outputs) != 4:
        raise RuntimeError("mixed packed binding returned an invalid result")
    image, radii, depth, packed_outputs = mixed_outputs
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, packed_outputs


class FusionPartition:
    """Candidate interface used by the two-slot scheduler."""

    def __init__(self, variant):
        self.variant = variant

    def cache_parameters(self, pc):
        return _cache_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        weights, biases = cached
        return tuple(weights) + tuple(biases)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        weights, biases = cached
        return prepare_fusion_task(
            context,
            pc,
            deform_stream,
            self.variant,
            head_weights=weights,
            head_biases=biases,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(
            context, mixed_outputs, len(self.variant.selected_heads)
        )

    def finish(self, task, pc, head_outputs):
        return finish_fusion_task(task, pc, head_outputs)


class LegacyPosFusionPartition(FusionPartition):
    """Adapter preserving the sealed v1 ABI without leaking it into slots."""

    def cache_parameters(self, pc):
        weight, bias = _cache_pos_head_parameters(pc)
        return (weight,), (bias,)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        weights, biases = cached
        return prepare_pos_head_task(
            context,
            pc,
            deform_stream,
            head_weight=weights[0],
            head_bias=biases[0],
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_head(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed(context, mixed_outputs)

    def finish(self, task, pc, head_output):
        return finish_pos_head_task(task, pc, head_output)


class PackedFirstLinearPartition(FusionPartition):
    """C3 partition using one shared input and stacked parameter storage."""

    def cache_parameters(self, pc):
        return _cache_packed_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        return tuple(cached)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        packed_weights, packed_biases = cached
        return prepare_packed_first_linear_task(
            context,
            pc,
            deform_stream,
            self.variant,
            packed_weights,
            packed_biases,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_packed_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_packed_heads(context, mixed_outputs)

    def finish(self, task, pc, packed_outputs):
        return finish_packed_first_linear_task(task, pc, packed_outputs)


class WholeHeadPartition(FusionPartition):
    """C4 partition whose selected first-linear and tail execute physically."""

    def cache_parameters(self, pc):
        return _cache_whole_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        values = []
        for group in cached:
            values.extend(group)
        return tuple(values)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        return prepare_whole_head_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_whole_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(
            context, mixed_outputs, len(self.variant.selected_heads)
        )

    def finish(self, task, pc, head_outputs):
        return finish_whole_head_task(task, pc, head_outputs)


class FullMlpPartition(FusionPartition):
    """ABI-v5 partition: HexPlane prefix, physical full MLP, residual suffix."""

    def cache_parameters(self, pc):
        return _cache_full_mlp_parameters(pc)

    def cached_tensors(self, cached):
        return tuple(cached)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        return prepare_full_mlp_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_deform_mlp(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(context, mixed_outputs, len(HEAD_ORDER))

    def finish(self, task, pc, head_outputs):
        return finish_full_mlp_task(task, pc, head_outputs)


class FullMlpOverlapPartition(FullMlpPartition):
    """ABI-v5 with Raster prepare overlapped against the HexPlane prefix."""

    overlaps_raster_prepare = True

    def prepare_raster(self, context, state, handoff=None):
        return _prepare_raster_for_deform_mlp_overlap(context, state, handoff)

    def split_raster_tile(self, context, prepared_raster, task):
        if not _split_raster_v12_enabled():
            return None
        return _split_raster_v12_tile(
            context,
            prepared_raster,
            task.deform_features.shape[0],
        )

    def launch_prepared_raster_prefix(
        self, context, prepared_raster, split_tile
    ):
        return _forward_prepared_raster_fast_prefix(
            context, prepared_raster, split_tile
        )

    def launch_prepared_mixed(
        self, context, prepared_raster, task, raster_start=None
    ):
        return _forward_prepared_with_deform_mlp(
            context,
            prepared_raster,
            task,
            self.variant.persistent_blocks,
            raster_start=raster_start,
        )

    def launch_prepared_solo(self, context, prepared_raster):
        return _forward_prepared_raster(context, prepared_raster)

    def result_from_prepared_solo(self, context, raster_outputs):
        return _result_from_prepared_raster(context, raster_outputs)


class FullMlpOverlapGraphPartition(FullMlpOverlapPartition):
    """Split Raster prefix plus slot-owned CUDA-Graph HexPlane submission."""

    uses_hexplane_cuda_graph = True

    def create_prefix_graph(self, context, pc, deform_stream):
        network = pc._deformation.deformation_net
        mode, tasks_per_cta = _raster_hexplane_experiment()
        if mode is not None:
            from .raster_hexplane_graph import RasterHexPlaneGraphSlot
            return RasterHexPlaneGraphSlot(
                network, context.means3D[:, :3], context.timestamp[:, :1],
                deform_stream, mode=mode, tasks_per_cta=tasks_per_cta,
                mixed_planes=_raster_hexplane_mixed_planes(),
            )
        return _HexPlaneCudaGraphSlot(
            network,
            context.means3D[:, :3],
            context.timestamp[:, :1],
            deform_stream,
        )

    def prepare_graph(
        self,
        context,
        pc,
        deform_stream,
        cached,
        prefix_graph,
        prefix_ready,
    ):
        return prepare_full_mlp_graph_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_graph,
            prefix_ready=prefix_ready,
        )


PARTITION_KIND_REGISTRY[FIRST_LINEAR_PARTITION_KIND][
    "partition_class"
] = FusionPartition
PARTITION_KIND_REGISTRY[PACKED_FIRST_LINEAR_PARTITION_KIND][
    "partition_class"
] = PackedFirstLinearPartition
PARTITION_KIND_REGISTRY[WHOLE_HEAD_PARTITION_KIND][
    "partition_class"
] = WholeHeadPartition
PARTITION_KIND_REGISTRY[FULL_MLP_PARTITION_KIND][
    "partition_class"
] = FullMlpPartition
PARTITION_KIND_REGISTRY[FULL_MLP_OVERLAP_PARTITION_KIND][
    "partition_class"
] = FullMlpOverlapPartition
PARTITION_KIND_REGISTRY[FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND][
    "partition_class"
] = FullMlpOverlapGraphPartition


def resolve_fusion_partition(candidate):
    variant = fusion_variant_from_candidate(candidate)
    if variant.legacy_pos_l1:
        return LegacyPosFusionPartition(variant)
    kind = candidate["partition"]["kind"]
    registration = PARTITION_KIND_REGISTRY.get(kind)
    partition_class = None if registration is None else registration.get(
        "partition_class"
    )
    if partition_class is None:
        raise TackerProfileError(
            "selected candidate has no registered partition implementation"
        )
    return partition_class(variant)


@dataclass
class _TackerSlot:
    ready: object
    prefix_ready: object
    mixed_done: object
    raster_done: object
    context: object = None
    state: object = None
    task: object = None
    mixed_outputs: object = None
    prepared_raster: object = None
    hexplane_graph: object = None
    split_profile_prefix_start: object = None
    split_profile_prefix_end: object = None
    split_profile_raster_prepare_start: object = None
    split_profile_raster_prepare_end: object = None
    has_raster_done: bool = False
    green_prefix_done: object = None
    green_prepare_done: object = None
    green_duplicate_done: object = None


def _raster_hexplane_experiment():
    mode = os.environ.get("TACKER_EXPERIMENTAL_RASTER_HEXPLANE", "0")
    if mode in ("", "0"):
        return None, 17
    if mode not in ("fused", "separate", "batched", "block_fused"):
        raise ValueError("TACKER_EXPERIMENTAL_RASTER_HEXPLANE must be 0, fused, separate, batched, or block_fused")
    block_mode = mode in ("batched", "block_fused")
    raw = os.environ.get("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA", "1" if block_mode else "17")
    try:
        tasks_per_cta = int(raw)
    except ValueError as error:
        raise ValueError("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA must be an integer") from error
    if not 1 <= tasks_per_cta <= 2**31 - 1:
        raise ValueError("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA must be in [1, INT_MAX]")
    if block_mode and (tasks_per_cta != 1 or _raster_hexplane_mixed_planes() != 12):
        raise ValueError("B/C require TASKS_PER_CTA=1 and MIXED_PLANES=12")
    return mode, tasks_per_cta


def _raster_hexplane_mixed_planes():
    raw = os.environ.get("TACKER_RASTER_HEXPLANE_MIXED_PLANES", "12")
    try:
        count = int(raw)
    except ValueError as error:
        raise ValueError("TACKER_RASTER_HEXPLANE_MIXED_PLANES must be an integer") from error
    if not 1 <= count <= 12:
        raise ValueError("TACKER_RASTER_HEXPLANE_MIXED_PLANES must be in [1,12]")
    return count


class TackerRenderer:
    """Two-slot physical pipeline for ``R(t) + deformation partition(t+1)``.

    Unsupported or unmeasured configurations run through a real
    ``TwoStreamRenderer`` instance.  ``last_fallback_reason`` distinguishes
    that case from an admitted physical Tacker execution.
    """

    def __init__(
        self,
        pc,
        pipe,
        bg_color,
        scaling_modifier=1.0,
        stage="fine",
        cam_type=None,
        profile_path=None,
        profile_override=None,
        profile_snapshot_error=None,
        workload_name=None,
        iteration=None,
        qualification_mode=False,
    ):
        if getattr(pipe, "raster_backend", "diff_gaussian") != "diff_gaussian":
            raise ValueError("Tacker mixed kernels require raster_backend=diff_gaussian")
        self.pc = pc
        self.pipe = pipe
        self.bg_color = bg_color
        self.scaling_modifier = scaling_modifier
        self.stage = stage
        self.cam_type = cam_type
        self.workload_name = workload_name
        self.iteration = iteration
        self.qualification_mode = qualification_mode
        self.device = getattr(pc.get_xyz, "device", None)

        self._green_config = None
        self._green_contexts = None
        self._green_metadata = {"enabled": False}
        self._green_prepare_handoff = False
        if os.environ.get("TACKER_EXPERIMENTAL_GREEN_PREPARE_HANDOFF", "0") != "0":
            from gaussian_renderer.green_contexts import handoff_enabled
            self._green_prepare_handoff = handoff_enabled()
        self._closed = False
        if os.environ.get("TACKER_EXPERIMENTAL_GREEN_CONTEXTS", "0") != "0":
            from gaussian_renderer.green_contexts import experiment_config
            self._green_config = experiment_config()

        self._profile_error = None
        self.profile = None
        self.profile_file_sha256 = None
        self.profile_source_path = None
        if profile_snapshot_error is not None and (
            type(profile_snapshot_error) is not str
            or not profile_snapshot_error.strip()
        ):
            self._profile_error = (
                "profile_snapshot_error must be a non-empty string or None"
            )
        elif profile_snapshot_error is not None and (
            profile_path is not None or profile_override is not None
        ):
            self._profile_error = (
                "profile_snapshot_error forbids profile_path/profile_override"
            )
        elif profile_snapshot_error is not None and qualification_mode:
            self._profile_error = (
                "qualification_mode forbids profile_snapshot_error"
            )
        elif type(qualification_mode) is not bool:
            self._profile_error = "qualification_mode must be boolean"
        elif qualification_mode and (
            profile_override is None or profile_path is not None
        ):
            self._profile_error = (
                "qualification_mode requires an explicit profile_override and "
                "forbids profile_path/default-profile admission"
            )
        elif profile_snapshot_error is not None:
            # The caller already observed and sealed a missing/unreadable
            # profile.  Consuming that observation directly is important: a
            # second pathname read here would re-open the TOCTOU window that
            # the pre-import seal is meant to close.
            self._profile_error = profile_snapshot_error
        try:
            if self._profile_error is None:
                (
                    self.profile,
                    self.profile_file_sha256,
                    self.profile_source_path,
                ) = load_tacker_profile_snapshot(
                    profile_path=profile_path,
                    profile_override=profile_override,
                )
        except TackerProfileError as error:
            self.profile = None
            self._profile_error = str(error)

        # Resolve the selected partition and convert its immutable parameters
        # once, outside the render loop and all timing ranges.
        self.partition = None
        self.cached_head_parameters = None
        self.head_weight = None
        self.head_bias = None
        self._cache_ready = None
        self._cache_error = None
        try:
            if self.profile is None:
                # Preserve the Phase-1 prepare/synchronize contract even when
                # profile parsing fails; this work is constructor-time and is
                # never admitted into a measured render sequence.
                self.head_weight, self.head_bias = _cache_pos_head_parameters(pc)
                self.cached_head_parameters = (
                    (self.head_weight,),
                    (self.head_bias,),
                )
                cache_values = (self.head_weight,)
            else:
                candidate = selected_tacker_candidate(self.profile)
                if candidate.get("execution_mode") == "tacker":
                    self.partition = resolve_fusion_partition(candidate)
                    self.cached_head_parameters = self.partition.cache_parameters(pc)
                    cache_values = self.partition.cached_tensors(
                        self.cached_head_parameters
                    )
                    if self.partition.variant.backend in (
                        FIRST_LINEAR_BACKEND,
                        "legacy_pos_l1",
                    ):
                        weights, biases = self.cached_head_parameters
                        if len(weights) == 1:
                            self.head_weight = weights[0]
                            self.head_bias = biases[0]
                else:
                    cache_values = ()
            if any(bool(getattr(value, "is_cuda", False)) for value in cache_values):
                self._cache_ready = torch.cuda.Event(blocking=False)
                self._cache_ready.record(torch.cuda.current_stream(self.device))
        except Exception as error:
            self._cache_error = str(error)

        self.persistent_blocks = 0
        if self.partition is not None:
            self.persistent_blocks = self.partition.variant.persistent_blocks

        self.raster_stream = None
        self.deform_stream = None
        self.raster_prefix_stream = None
        self.deform_prefix_stream = None
        self.slots = None
        self._active = False
        self._last_fallback_reason = None
        self._last_used_tacker = False
        self._last_qualification_mode = False
        self._last_caller_stream = None
        self._last_execution_counts = None
        self._split_profile_anchor = None
        self._fallback_renderer = TwoStreamRenderer(
            pc,
            pipe,
            bg_color,
            scaling_modifier=scaling_modifier,
            stage=stage,
            cam_type=cam_type,
        )

    @property
    def fallback_reason(self):
        if self._profile_error is not None:
            return "invalid Tacker profile: {}".format(self._profile_error)
        reason = tacker_support_reason(
            self.pc,
            self.pipe,
            self.profile,
            stage=self.stage,
            cam_type=self.cam_type,
            override_color=None,
            workload_name=self.workload_name,
            iteration=self.iteration,
            qualification_mode=self.qualification_mode,
        )
        if reason is None and self._cache_error is not None:
            return "cannot cache selected-head parameters: {}".format(
                self._cache_error
            )
        return reason

    @property
    def last_fallback_reason(self):
        return self._last_fallback_reason

    @property
    def last_used_tacker(self):
        return self._last_used_tacker

    @property
    def last_qualification_mode(self):
        """Whether the last physical run bypassed measured admission explicitly."""

        return self._last_qualification_mode

    @property
    def last_execution_counts(self):
        """Return auditable scheduler counts for the latest sequence."""

        return deepcopy(self._last_execution_counts)

    @property
    def green_contexts_metadata(self):
        return deepcopy(self._green_metadata)

    def _private_streams(self):
        seen = set()
        for stream in (self.raster_stream, self.deform_stream,
                       self.raster_prefix_stream, self.deform_prefix_stream):
            if stream is not None and id(stream) not in seen:
                seen.add(id(stream))
                yield stream

    def _assert_execution_counts(self):
        counts = self._last_execution_counts
        if counts is None or not self._last_used_tacker:
            return
        frame_count = counts["input_frames"]
        mixed_count = max(frame_count - 1, 0)
        expected = {
            "full_deformation": 1,
            "prefix": mixed_count,
            "mixed_launches": mixed_count,
            "raster_prepasses": (
                mixed_count if _split_raster_v12_enabled() else 0
            ),
            "suffix": mixed_count,
            "solo_raster": 1,
            "outputs": frame_count,
            "selected_head_evaluations_per_head": frame_count,
        }
        for name, value in expected.items():
            if counts.get(name) != value:
                raise RuntimeError(
                    "Tacker sequence execution count {} changed: {} != {}"
                    .format(name, counts.get(name), value)
                )
        if "raster_hexplane_fused_launches" in counts:
            mode, _ = _raster_hexplane_experiment()
            expected_fused = mixed_count if mode in ("fused", "block_fused") else 0
            if counts["raster_hexplane_fused_launches"] != expected_fused:
                raise RuntimeError("Raster/HexPlane mixed prefix execution count changed")
            if counts["raster_hexplane_sampling_graph_replays"] != mixed_count - expected_fused:
                raise RuntimeError("Raster/HexPlane standalone sampling execution count changed")
            expected_early = mixed_count if _raster_hexplane_mixed_planes() < 12 else 0
            if counts.get("raster_hexplane_early_sampling_graph_replays", 0) != expected_early:
                raise RuntimeError("Raster/HexPlane early sampling execution count changed")
        if getattr(self, "_green_prepare_handoff", False) and counts.get("raster_prepare_handoffs", 0) != mixed_count:
            raise RuntimeError("Raster prepare handoff execution count changed")

    @property
    def fallback_backend_reason(self):
        """Why the delegated two-stream renderer itself selected serial."""

        if self._last_used_tacker:
            return None
        return getattr(self._fallback_renderer, "last_fallback_reason", None)

    @property
    def actual_execution_mode(self):
        """Return ``not_run``, ``tacker``, ``two_stream``, or ``serial``."""

        if self._last_fallback_reason is None and not self._last_used_tacker:
            return "not_run"
        if self._last_used_tacker:
            return "tacker"
        if self.fallback_backend_reason is not None:
            return "serial"
        return "two_stream"

    def _ensure_cuda_resources(self):
        if self._closed:
            raise RuntimeError("TackerRenderer has been closed")
        if self.raster_stream is not None:
            return
        mode, _ = _raster_hexplane_experiment()
        if self._green_config is not None:
            if (not self.qualification_mode
                    or not isinstance(self.partition, FullMlpOverlapGraphPartition)
                    or not _split_raster_v12_enabled()):
                raise RuntimeError("Green Contexts experiment requires qualification mode, full_mlp_overlap_graph, and ABI-v12")
            if mode is not None or _mixed_pipeline_profile_schedule() != "both":
                raise RuntimeError("Green Contexts experiment requires original sampling and the both schedule")
        if mode is not None:
            if (not self.qualification_mode
                    or not isinstance(self.partition, FullMlpOverlapGraphPartition)
                    or not _split_raster_v12_enabled()):
                raise RuntimeError(
                    "Raster/HexPlane experiment requires qualification mode, "
                    "full_mlp_overlap_graph, and ABI-v12"
                )
            if _mixed_pipeline_profile_schedule() != "both":
                raise RuntimeError("Raster/HexPlane experiment does not support isolated-side profiling")
        split_profile_enabled = bool(_mixed_pipeline_profile_path())
        self.raster_stream = torch.cuda.Stream(device=self.device)
        self.deform_stream = torch.cuda.Stream(device=self.device)
        self.raster_prefix_stream = self.raster_stream
        self.deform_prefix_stream = self.deform_stream
        if self._green_config is not None:
            from gaussian_renderer.green_contexts import get_green_context_pair
            try:
                self._green_contexts = get_green_context_pair(self.device, **self._green_config)
            except Exception:
                self.raster_stream = self.deform_stream = None
                self.raster_prefix_stream = self.deform_prefix_stream = None
                raise
            self.raster_prefix_stream = self._green_contexts.raster_stream
            self.deform_prefix_stream = self._green_contexts.deform_stream
            self._green_metadata = deepcopy(self._green_contexts.metadata)
            self._green_metadata.update(prepare_handoff_enabled=self._green_prepare_handoff,
                raster_prepare_suffix_sms=16 if self._green_prepare_handoff else 16 - self._green_config["deform_sms"],
                prepare_handoff_boundary="after_duplicateWithKeys" if self._green_prepare_handoff else None)
        self.slots = [
            _TackerSlot(
                ready=torch.cuda.Event(
                    blocking=False,
                    **({"enable_timing": True} if split_profile_enabled else {})
                ),
                prefix_ready=torch.cuda.Event(
                    blocking=False,
                    **({"enable_timing": True} if split_profile_enabled else {})
                ),
                mixed_done=torch.cuda.Event(blocking=False),
                raster_done=torch.cuda.Event(blocking=False),
            )
            for _ in range(2)
        ]
        if self._green_contexts is not None:
            for slot in self.slots:
                slot.green_prefix_done = torch.cuda.Event(blocking=False)
                slot.green_prepare_done = torch.cuda.Event(blocking=False)
                if self._green_prepare_handoff:
                    slot.green_duplicate_done = torch.cuda.Event(blocking=False)
                    # Materialize the lazy CUDA event once, outside timed work.
                    slot.green_duplicate_done.record(self.raster_prefix_stream)
        if self._cache_ready is not None:
            for stream in self._private_streams():
                stream.wait_event(self._cache_ready)

    def prepare(self):
        """Finish one-time parameter/resource setup before timed rendering."""

        reason = self.fallback_reason
        if reason is None:
            self._ensure_cuda_resources()
        else:
            prepare_fallback = getattr(self._fallback_renderer, "prepare", None)
            if callable(prepare_fallback):
                prepare_fallback()
        if self._cache_ready is not None:
            self._cache_ready.synchronize()
        return reason

    @staticmethod
    def _stream_identity(stream):
        return (
            getattr(stream, "device", None),
            getattr(stream, "cuda_stream", id(stream)),
        )

    def _require_caller_stream(self, caller_stream):
        current = torch.cuda.current_stream(self.device)
        if self._stream_identity(current) != self._stream_identity(caller_stream):
            raise RuntimeError(
                "TackerRenderer.render_sequence() must be consumed from the "
                "same CUDA stream that started it"
            )

    def _require_profile_view(self, view):
        reason = _view_profile_reason(view, self.profile)
        if reason is not None:
            # Work already queued for earlier fixed-workload frames must finish
            # before reporting the heterogeneous-view contract violation.
            self.synchronize()
            raise RuntimeError("Tacker workload changed mid-sequence: {}".format(reason))

    def _prepare_context(self, view):
        return prepare_render_context(
            view,
            self.pc,
            self.pipe,
            self.bg_color,
            scaling_modifier=self.scaling_modifier,
            override_color=None,
            cam_type=self.cam_type,
        )

    def _wait_slot_reuse(self, slot, stream=None):
        if slot.has_raster_done:
            (stream or self.deform_stream).wait_event(slot.raster_done)

    def _isolate_profile_deform_side(self, slot):
        if _mixed_pipeline_profile_schedule() != "deform_then_raster":
            return
        event = slot.split_profile_prefix_end
        if event is None:
            raise RuntimeError(
                "deform_then_raster profiling requires a timed Deform event"
            )
        # This is an opt-in measurement boundary only.  It preserves the
        # Graph replay and its output, but prevents Raster prepare/prepass from
        # contending with the measured Deform prepare interval.
        event.synchronize()

    def _enqueue_full_deformation(self, view, slot):
        with torch.cuda.stream(self.deform_stream):
            self._wait_slot_reuse(slot)
            slot.context = self._prepare_context(view)
            slot.state = deform_for_render(slot.context, self.pc, stage=self.stage)
            slot.task = None
            slot.mixed_outputs = None
            slot.prepared_raster = None
            _record_context_stream(slot.context, self.deform_stream)
            slot.state.record_stream(self.deform_stream)
            slot.ready.record(self.deform_stream)

    def _enqueue_prefix(self, view, slot):
        stream = self.deform_prefix_stream
        with torch.cuda.stream(stream):
            self._wait_slot_reuse(slot, stream)
            if _mixed_pipeline_profile_path():
                slot.split_profile_prefix_start = torch.cuda.Event(
                    enable_timing=True
                )
                slot.split_profile_prefix_end = torch.cuda.Event(
                    enable_timing=True
                )
                slot.split_profile_prefix_start.record(stream)
            else:
                slot.split_profile_prefix_start = None
                slot.split_profile_prefix_end = None
            slot.context = self._prepare_context(view)
            slot.state = None
            slot.mixed_outputs = None
            slot.prepared_raster = None
            if bool(
                getattr(
                    self.partition,
                    "uses_hexplane_cuda_graph",
                    False,
                )
            ):
                if slot.hexplane_graph is None:
                    slot.hexplane_graph = self.partition.create_prefix_graph(
                        slot.context,
                        self.pc,
                        stream,
                    )
                slot.task = self.partition.prepare_graph(
                    slot.context,
                    self.pc,
                    stream,
                    self.cached_head_parameters,
                    slot.hexplane_graph,
                    slot.prefix_ready,
                )
            else:
                slot.task = self.partition.prepare(
                    slot.context,
                    self.pc,
                    stream,
                    self.cached_head_parameters,
                    slot.prefix_ready,
                )
            _record_context_stream(slot.context, stream)
            slot.task.record_stream(stream)
            if (slot.split_profile_prefix_end is not None
                    and not bool(getattr(slot.hexplane_graph, "deferred_sampling", False))):
                slot.split_profile_prefix_end.record(stream)
            if slot.green_prefix_done is not None:
                # prefix_ready precedes mask work. The suffix changes stream,
                # so it also needs this all-prefix-work completion edge.
                slot.green_prefix_done.record(stream)

    def _enqueue_suffix(self, slot):
        global _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE
        with torch.cuda.stream(self.deform_stream):
            self.deform_stream.wait_event(slot.mixed_done)
            if slot.green_prefix_done is not None:
                self.deform_stream.wait_event(slot.green_prefix_done)
                slot.task.record_stream(self.deform_stream)
            profile_path = _mixed_pipeline_profile_path()
            if profile_path:
                suffix_start = torch.cuda.Event(enable_timing=True)
                suffix_end = torch.cuda.Event(enable_timing=True)
                suffix_start.record(self.deform_stream)
            _record_stream_tree(slot.mixed_outputs, self.deform_stream)
            slot.state = self.partition.finish(
                slot.task,
                self.pc,
                slot.mixed_outputs,
            )
            slot.state.record_stream(self.deform_stream)
            if profile_path:
                suffix_end.record(self.deform_stream)
            slot.ready.record(self.deform_stream)
            if profile_path:
                suffix_end.synchronize()
                target = Path(profile_path).expanduser().resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                record = {
                    "kind": "mixed_pipeline_suffix_cuda_event",
                    "sequence": _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE,
                    "deform_suffix_elapsed_ms": suffix_start.elapsed_time(
                        suffix_end
                    ),
                }
                _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE += 1
                with target.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _enqueue_mixed(self, current_slot, next_slot):
        with torch.cuda.stream(self.raster_stream):
            self.raster_stream.wait_event(current_slot.ready)
            self.raster_stream.wait_event(next_slot.prefix_ready)
            current_slot.state.record_stream(self.raster_stream)
            _record_context_stream(current_slot.context, self.raster_stream)
            next_slot.task.record_stream(self.raster_stream)

            mixed = self.partition.launch_mixed(
                current_slot.context,
                current_slot.state,
                next_slot.task,
            )
            result, head_outputs = self.partition.result_from_mixed(
                current_slot.context, mixed
            )
            next_slot.mixed_outputs = head_outputs
            next_slot.task.mixed_outputs = head_outputs
            if (
                len(self.partition.variant.selected_heads) == 1
                and self.partition.variant.backend
                in (FIRST_LINEAR_BACKEND, "legacy_pos_l1")
            ):
                next_slot.task.head_output = head_outputs
            _record_stream_tree(head_outputs, self.raster_stream)
            result.record_stream(self.raster_stream)

            next_slot.mixed_done.record(self.raster_stream)
            current_slot.raster_done.record(self.raster_stream)
            current_slot.has_raster_done = True
        return result

    def _enqueue_raster_prepare(self, slot, next_slot=None):
        stream = self.raster_prefix_stream
        handoff = getattr(self, "_green_prepare_handoff", False) and next_slot is not None
        completion_stream = self.raster_stream if handoff else stream
        with torch.cuda.stream(stream):
            stream.wait_event(slot.ready)
            if _mixed_pipeline_profile_path():
                slot.split_profile_raster_prepare_start = torch.cuda.Event(
                    enable_timing=True
                )
                slot.split_profile_raster_prepare_end = torch.cuda.Event(
                    enable_timing=True
                )
                slot.split_profile_raster_prepare_start.record(
                    stream
                )
            else:
                slot.split_profile_raster_prepare_start = None
                slot.split_profile_raster_prepare_end = None
            slot.state.record_stream(stream)
            _record_context_stream(slot.context, stream)
            kwargs = {}
            if handoff:
                # The native call records duplicate_done after duplicateWithKeys,
                # joins both producers, then submits sort/ranges on the ordinary stream.
                kwargs["handoff"] = (int(self.raster_stream.cuda_stream),
                    int(next_slot.green_prefix_done.cuda_event),
                    int(slot.green_duplicate_done.cuda_event))
                slot.state.record_stream(completion_stream)
                _record_context_stream(slot.context, completion_stream)
            slot.prepared_raster = self.partition.prepare_raster(slot.context, slot.state, **kwargs)
            _record_stream_tree(slot.prepared_raster, stream)
            if handoff:
                _record_stream_tree(slot.prepared_raster, completion_stream)
                self._last_execution_counts["raster_prepare_handoffs"] = self._last_execution_counts.get("raster_prepare_handoffs", 0) + 1
            if slot.split_profile_raster_prepare_end is not None:
                slot.split_profile_raster_prepare_end.record(completion_stream)
            if slot.green_prepare_done is not None:
                slot.green_prepare_done.record(completion_stream)

    def _enqueue_prepared_mixed(self, current_slot, next_slot):
        global _V12_SPLIT_DIAGNOSTIC_SEQUENCE
        with torch.cuda.stream(self.raster_stream):
            if self._green_contexts is not None:
                # Prepare uses the 12-SM Green stream; prepass and mixed tail
                # use the ordinary, full-device stream. Join only prepare,
                # not Deform: its prefix may continue alongside prepass.
                self.raster_stream.wait_event(current_slot.green_prepare_done)
                current_slot.state.record_stream(self.raster_stream)
                _record_context_stream(current_slot.context, self.raster_stream)
            split_tile = self.partition.split_raster_tile(
                current_slot.context,
                current_slot.prepared_raster,
                next_slot.task,
            )
            v12_split_profile_path = os.environ.get(
                "TACKER_PROFILE_MIXED_V12_SPLIT_JSONL"
            )
            split_profile_path = _mixed_pipeline_profile_path()
            if v12_split_profile_path and split_tile is None:
                raise RuntimeError(
                    "TACKER_PROFILE_MIXED_V12_SPLIT_JSONL requires ABI-v12"
                )
            if split_profile_path:
                prepass_start = torch.cuda.Event(enable_timing=True)
                prepass_end = torch.cuda.Event(enable_timing=True)
                mixed_start = torch.cuda.Event(enable_timing=True)
                mixed_end = torch.cuda.Event(enable_timing=True)
                prepass_start.record(self.raster_stream)
            if split_tile is not None:
                _record_stream_tree(
                    current_slot.prepared_raster, self.raster_stream
                )
                prefix_graph = next_slot.hexplane_graph
                if bool(getattr(prefix_graph, "deferred_sampling", False)):
                    paired_tiles = prefix_graph.complete_sampling(
                        current_slot.context, current_slot.prepared_raster,
                        split_tile, self.raster_stream, self.deform_stream,
                        next_slot.prefix_ready, next_slot.split_profile_prefix_end,
                    )
                    if paired_tiles < split_tile:
                        current_slot.context.rasterizer.render_prepared_raster_fast_range(
                            current_slot.prepared_raster, paired_tiles, split_tile,
                        )
                    counts = self._last_execution_counts
                    counts.setdefault("raster_hexplane_fused_launches", 0)
                    counts.setdefault("raster_hexplane_sampling_graph_replays", 0)
                    counts["raster_hexplane_fused_launches"] += int(prefix_graph.mode in ("fused", "block_fused"))
                    counts["raster_hexplane_sampling_graph_replays"] += int(prefix_graph.mode in ("separate", "batched"))
                    if getattr(prefix_graph, "early_plane_ids", ()):
                        counts.setdefault("raster_hexplane_early_sampling_graph_replays", 0)
                        counts["raster_hexplane_early_sampling_graph_replays"] += 1
                else:
                    self.partition.launch_prepared_raster_prefix(
                        current_slot.context,
                        current_slot.prepared_raster,
                        split_tile,
                    )
                self._last_execution_counts["raster_prepasses"] += 1
            if split_profile_path:
                prepass_end.record(self.raster_stream)
            self.raster_stream.wait_event(next_slot.prefix_ready)
            if split_profile_path:
                mixed_start.record(self.raster_stream)
            _record_stream_tree(
                current_slot.prepared_raster, self.raster_stream
            )
            next_slot.task.record_stream(self.raster_stream)

            mixed = self.partition.launch_prepared_mixed(
                current_slot.context,
                current_slot.prepared_raster,
                next_slot.task,
                raster_start=split_tile,
            )
            if split_profile_path:
                mixed_end.record(self.raster_stream)
            result, head_outputs = self.partition.result_from_mixed(
                current_slot.context, mixed
            )
            next_slot.mixed_outputs = head_outputs
            next_slot.task.mixed_outputs = head_outputs
            _record_stream_tree(head_outputs, self.raster_stream)
            result.record_stream(self.raster_stream)

            next_slot.mixed_done.record(self.raster_stream)
            current_slot.raster_done.record(self.raster_stream)
            current_slot.has_raster_done = True
            if split_profile_path:
                mixed_end.synchronize()
                settings = current_slot.context.rasterizer.raster_settings
                raster_blocks = (
                    (int(settings.image_width) + 15) // 16
                ) * ((int(settings.image_height) + 15) // 16)
                anchor = self._split_profile_anchor
                prefix_start = next_slot.split_profile_prefix_start
                prefix_end = next_slot.split_profile_prefix_end
                raster_prepare_start = (
                    current_slot.split_profile_raster_prepare_start
                )
                raster_prepare_end = current_slot.split_profile_raster_prepare_end
                if (
                    anchor is None
                    or prefix_start is None
                    or prefix_end is None
                    or raster_prepare_start is None
                    or raster_prepare_end is None
                ):
                    raise RuntimeError(
                        "ABI-v12 split profiler is missing cross-stream events"
                    )
                prefix_end.synchronize()
                current_ready_ms = anchor.elapsed_time(current_slot.ready)
                prefix_start_ms = anchor.elapsed_time(prefix_start)
                prefix_ready_ms = anchor.elapsed_time(next_slot.prefix_ready)
                prefix_end_ms = anchor.elapsed_time(prefix_end)
                raster_prepare_start_ms = anchor.elapsed_time(
                    raster_prepare_start
                )
                raster_prepare_end_ms = anchor.elapsed_time(raster_prepare_end)
                prepass_start_ms = anchor.elapsed_time(prepass_start)
                prepass_end_ms = anchor.elapsed_time(prepass_end)
                overlap_start_ms = max(prefix_start_ms, prepass_start_ms)
                overlap_end_ms = min(prefix_ready_ms, prepass_end_ms)
                prefix_prepass_overlap_ms = max(
                    0.0, overlap_end_ms - overlap_start_ms
                )
                prefix_dependency_ms = prefix_ready_ms - prefix_start_ms
                deform_prepare_elapsed_ms = prefix_end_ms - prefix_start_ms
                deform_post_ready_elapsed_ms = prefix_end_ms - prefix_ready_ms
                raster_prepare_elapsed_ms = (
                    raster_prepare_end_ms - raster_prepare_start_ms
                )
                prepare_overlap_start_ms = max(
                    prefix_start_ms, raster_prepare_start_ms
                )
                prepare_overlap_end_ms = min(
                    prefix_ready_ms, raster_prepare_end_ms
                )
                prefix_prepare_overlap_ms = max(
                    0.0, prepare_overlap_end_ms - prepare_overlap_start_ms
                )
                full_prepare_overlap_start_ms = max(
                    prefix_start_ms, raster_prepare_start_ms
                )
                full_prepare_overlap_end_ms = min(
                    prefix_end_ms, raster_prepare_end_ms
                )
                raster_full_prepare_overlap_ms = max(
                    0.0,
                    full_prepare_overlap_end_ms
                    - full_prepare_overlap_start_ms,
                )
                prepass_full_prepare_overlap_start_ms = max(
                    prefix_start_ms, prepass_start_ms
                )
                prepass_full_prepare_overlap_end_ms = min(
                    prefix_end_ms, prepass_end_ms
                )
                prepass_full_prepare_overlap_ms = max(
                    0.0,
                    prepass_full_prepare_overlap_end_ms
                    - prepass_full_prepare_overlap_start_ms,
                )
                prepass_elapsed_ms = prepass_end_ms - prepass_start_ms
                record = {
                    "kind": "mixed_pipeline_leaf_cuda_event",
                    "sequence": _V12_SPLIT_DIAGNOSTIC_SEQUENCE,
                    "profile_schedule": _mixed_pipeline_profile_schedule(),
                    "raster_logical_blocks": raster_blocks,
                    "raster_split_tile": split_tile,
                    "raster_prepass_executed": split_tile is not None,
                    "raster_prefix_blocks": split_tile or 0,
                    "raster_mixed_blocks": raster_blocks - (split_tile or 0),
                    "deform_logical_blocks": (
                        int(next_slot.task.deform_features.shape[0]) + 15
                    )
                    // 16,
                    "deform_prefix_start_after_anchor_ms": prefix_start_ms,
                    "deform_prefix_ready_after_anchor_ms": prefix_ready_ms,
                    "deform_prefix_dependency_elapsed_ms": prefix_dependency_ms,
                    "deform_prepare_end_after_anchor_ms": prefix_end_ms,
                    "deform_prepare_elapsed_ms": deform_prepare_elapsed_ms,
                    "deform_post_ready_elapsed_ms": deform_post_ready_elapsed_ms,
                    "current_state_ready_after_anchor_ms": current_ready_ms,
                    "raster_prepare_start_after_anchor_ms": (
                        raster_prepare_start_ms
                    ),
                    "raster_prepare_end_after_anchor_ms": raster_prepare_end_ms,
                    "raster_prepare_elapsed_ms": raster_prepare_elapsed_ms,
                    "raster_prepare_start_after_current_ready_ms": (
                        raster_prepare_start_ms - current_ready_ms
                    ),
                    "prepass_start_after_raster_prepare_end_ms": (
                        prepass_start_ms - raster_prepare_end_ms
                    ),
                    "raster_prepare_deform_prefix_overlap_ms": (
                        prefix_prepare_overlap_ms
                    ),
                    "raster_prepare_deform_prepare_overlap_ms": (
                        raster_full_prepare_overlap_ms
                    ),
                    "raster_prepare_fraction_overlapped_by_deform_prefix": (
                        prefix_prepare_overlap_ms / raster_prepare_elapsed_ms
                        if raster_prepare_elapsed_ms > 0.0
                        else 0.0
                    ),
                    "deform_prefix_fraction_overlapped_by_raster_prepare": (
                        prefix_prepare_overlap_ms / prefix_dependency_ms
                        if prefix_dependency_ms > 0.0
                        else 0.0
                    ),
                    "prepass_start_after_anchor_ms": prepass_start_ms,
                    "prepass_end_after_anchor_ms": prepass_end_ms,
                    "prepass_deform_prefix_overlap_ms": (
                        prefix_prepass_overlap_ms
                    ),
                    "prepass_deform_prepare_overlap_ms": (
                        prepass_full_prepare_overlap_ms
                    ),
                    "prepass_fraction_overlapped_by_deform_prefix": (
                        prefix_prepass_overlap_ms / prepass_elapsed_ms
                        if prepass_elapsed_ms > 0.0
                        else 0.0
                    ),
                    "deform_prefix_fraction_overlapped_by_prepass": (
                        prefix_prepass_overlap_ms / prefix_dependency_ms
                        if prefix_dependency_ms > 0.0
                        else 0.0
                    ),
                    "deform_prefix_ready_before_prepass_start": (
                        prefix_ready_ms <= prepass_start_ms
                    ),
                    "deform_prefix_ready_before_prepass_end": (
                        prefix_ready_ms <= prepass_end_ms
                    ),
                    "prepass_elapsed_ms": prepass_elapsed_ms,
                    "prefix_wait_after_prepass_ms": prepass_end.elapsed_time(
                        mixed_start
                    ),
                    "mixed_remainder_elapsed_ms": mixed_start.elapsed_time(
                        mixed_end
                    ),
                }
                _V12_SPLIT_DIAGNOSTIC_SEQUENCE += 1
                target = Path(split_profile_path).expanduser().resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
        return result

    def _enqueue_prepared_solo_raster(self, slot):
        with torch.cuda.stream(self.raster_stream):
            if slot.green_prepare_done is not None:
                self.raster_stream.wait_event(slot.green_prepare_done)
                slot.state.record_stream(self.raster_stream)
                _record_context_stream(slot.context, self.raster_stream)
            _record_stream_tree(slot.prepared_raster, self.raster_stream)
            raster_outputs = self.partition.launch_prepared_solo(
                slot.context, slot.prepared_raster
            )
            result = self.partition.result_from_prepared_solo(
                slot.context, raster_outputs
            )
            result.record_stream(self.raster_stream)
            slot.raster_done.record(self.raster_stream)
            slot.has_raster_done = True
        return result

    def _enqueue_solo_raster(self, slot):
        with torch.cuda.stream(self.raster_stream):
            self.raster_stream.wait_event(slot.ready)
            slot.state.record_stream(self.raster_stream)
            _record_context_stream(slot.context, self.raster_stream)
            result = rasterize_state(slot.context, slot.state)
            result.record_stream(self.raster_stream)
            slot.raster_done.record(self.raster_stream)
            slot.has_raster_done = True
        return result

    def render_sequence(self, views):
        """Yield input-ordered frames using prefill, mixed steady state, drain."""

        if self._active:
            raise RuntimeError(
                "TackerRenderer does not support interleaved or reentrant sequences"
            )
        self._active = True
        try:
            iterator = iter(views)
            try:
                current_view = next(iterator)
            except StopIteration:
                self._last_execution_counts = {
                    "input_frames": 0,
                    "full_deformation": 0,
                    "prefix": 0,
                    "mixed_launches": 0,
                    "raster_prepasses": 0,
                    "suffix": 0,
                    "solo_raster": 0,
                    "outputs": 0,
                    "selected_head_evaluations_per_head": 0,
                }
                return

            self._last_execution_counts = {
                "input_frames": 1,
                "full_deformation": 0,
                "prefix": 0,
                "mixed_launches": 0,
                "raster_prepasses": 0,
                "suffix": 0,
                "solo_raster": 0,
                "outputs": 0,
                "selected_head_evaluations_per_head": 0,
            }

            fallback_reason = self.fallback_reason
            if fallback_reason is None:
                fallback_reason = _view_profile_reason(current_view, self.profile)
            self._last_fallback_reason = fallback_reason
            self._last_used_tacker = fallback_reason is None
            self._last_qualification_mode = bool(
                fallback_reason is None and self.qualification_mode
            )
            if fallback_reason is not None:
                for output in self._fallback_renderer.render_sequence(
                    _prepend(current_view, iterator)
                ):
                    yield output
                return

            self._ensure_cuda_resources()
            caller_stream = torch.cuda.current_stream(self.device)
            self._last_caller_stream = caller_stream
            for stream in self._private_streams():
                stream.wait_stream(caller_stream)
            if _mixed_pipeline_profile_path():
                self._split_profile_anchor = torch.cuda.Event(
                    enable_timing=True
                )
                self._split_profile_anchor.record(caller_stream)
                for stream in self._private_streams():
                    stream.wait_event(self._split_profile_anchor)
            else:
                self._split_profile_anchor = None

            # D(0) is the only full deformation prefill.  Every steady-state
            # D(t+1) below is split around the physical selected head.
            self._enqueue_full_deformation(current_view, self.slots[0])
            self._last_execution_counts["full_deformation"] += 1
            self._last_execution_counts[
                "selected_head_evaluations_per_head"
            ] += 1
            try:
                next_view = next(iterator)
                self._last_execution_counts["input_frames"] += 1
                self._require_profile_view(next_view)
                has_next = True
            except StopIteration:
                next_view = None
                has_next = False

            frame_index = 0
            while True:
                self._require_caller_stream(caller_stream)
                current_slot = self.slots[frame_index % 2]

                if has_next:
                    next_slot = self.slots[(frame_index + 1) % 2]
                    self._enqueue_prefix(next_view, next_slot)
                    self._last_execution_counts["prefix"] += 1
                    self._isolate_profile_deform_side(next_slot)
                    try:
                        if bool(
                            getattr(
                                self.partition,
                                "overlaps_raster_prepare",
                                False,
                            )
                        ):
                            self._enqueue_raster_prepare(current_slot, next_slot)
                            result = self._enqueue_prepared_mixed(
                                current_slot, next_slot
                            )
                        else:
                            result = self._enqueue_mixed(
                                current_slot, next_slot
                            )
                        self._last_execution_counts["mixed_launches"] += 1
                        self._last_execution_counts[
                            "selected_head_evaluations_per_head"
                        ] += 1
                    except Exception as error:
                        # A synchronous launch/configuration failure on the
                        # first mixed leaf is replayable because no frame has
                        # reached the caller yet.  Isolate queued private-stream
                        # work before delegating the complete sequence.
                        if self.raster_stream is not None:
                            for stream in self._private_streams():
                                stream.synchronize()
                        if frame_index != 0:
                            raise RuntimeError(
                                "Tacker mixed launch failed after output was "
                                "published; sequence cannot be replayed safely: {}"
                                .format(error)
                            )
                        self._last_fallback_reason = (
                            "Tacker mixed launch failed before first output: {}"
                            .format(error)
                        )
                        self._last_used_tacker = False
                        self._last_qualification_mode = False
                        replay = _prepend(
                            current_view, _prepend(next_view, iterator)
                        )
                        for output in self._fallback_renderer.render_sequence(replay):
                            yield output
                        return
                    self._enqueue_suffix(next_slot)
                    self._last_execution_counts["suffix"] += 1
                else:
                    if bool(
                        getattr(
                            self.partition,
                            "overlaps_raster_prepare",
                            False,
                        )
                    ):
                        self._enqueue_raster_prepare(current_slot)
                        result = self._enqueue_prepared_solo_raster(
                            current_slot
                        )
                    else:
                        result = self._enqueue_solo_raster(current_slot)
                    self._last_execution_counts["solo_raster"] += 1

                self._require_caller_stream(caller_stream)
                caller_stream.wait_event(current_slot.raster_done)
                result.record_stream(caller_stream)
                self._last_execution_counts["outputs"] += 1
                if not has_next:
                    self._assert_execution_counts()
                yield result.as_dict()

                self._require_caller_stream(caller_stream)
                if not has_next:
                    return
                current_view = next_view
                frame_index += 1
                try:
                    next_view = next(iterator)
                    self._last_execution_counts["input_frames"] += 1
                    self._require_profile_view(next_view)
                    has_next = True
                except StopIteration:
                    next_view = None
                    has_next = False
        finally:
            self._active = False

    def synchronize(self):
        """Wait for the backend used by the most recent sequence."""

        if self.actual_execution_mode == "not_run":
            # Parameter conversion is intentionally constructor-time work. An
            # explicit pre-warmup synchronize keeps it outside timed regions.
            if self._cache_ready is not None:
                self._cache_ready.synchronize()
            return
        if self._last_used_tacker:
            if self.raster_stream is not None:
                for stream in self._private_streams():
                    stream.synchronize()
            if self._last_caller_stream is not None:
                self._last_caller_stream.synchronize()
            return
        synchronize_fallback = getattr(self._fallback_renderer, "synchronize", None)
        if callable(synchronize_fallback):
            synchronize_fallback()

    def close(self):
        """Release Graphs/work; keep external streams alive for the allocator."""
        if self._green_contexts is None:
            return
        if self._active:
            raise RuntimeError("Cannot close an active TackerRenderer sequence")
        for stream in self._private_streams():
            stream.synchronize()
        # Graph executables are released here, but process-pooled native
        # streams must outlive record_stream references on model tensors.
        for slot in self.slots or ():
            prefix = slot.hexplane_graph
            if prefix is not None:
                prefix.graph.reset()
                slot.hexplane_graph = None
        self.slots = None
        self.raster_prefix_stream = self.deform_prefix_stream = None
        self._green_contexts = None
        self._closed = True

    def __del__(self):
        if getattr(self, "_green_contexts", None) is not None:
            try:
                self.close()
            except Exception:
                # Interpreter shutdown may already have dismantled CUDA.
                pass


def _prepend(first, iterator):
    """Python-3.7-compatible one-element chain without materialising views."""

    yield first
    for item in iterator:
        yield item


__all__ = [
    "LEGACY_PROFILE_SCHEMA_VERSION",
    "LEGACY_VARIANT_ID",
    "LEGACY_ABI_FAMILY",
    "FIRST_LINEAR_PARTITION_KIND",
    "FIRST_LINEAR_ABI_FAMILY",
    "FIRST_LINEAR_BACKEND",
    "PACKED_FIRST_LINEAR_PARTITION_KIND",
    "PACKED_FIRST_LINEAR_ABI_FAMILY",
    "PACKED_FIRST_LINEAR_BACKEND",
    "PACKED_MIXED_ABI_MANIFEST",
    "PACKED_MIXED_ABI_SHA256",
    "PACKED_MIXED_ABI_VERSION",
    "WHOLE_HEAD_PARTITION_KIND",
    "WHOLE_HEAD_ABI_FAMILY",
    "WHOLE_HEAD_BACKEND",
    "WHOLE_HEAD_MIXED_ABI_MANIFEST",
    "WHOLE_HEAD_MIXED_ABI_SHA256",
    "WHOLE_HEAD_MIXED_ABI_VERSION",
    "FULL_MLP_PARTITION_KIND",
    "FULL_MLP_OVERLAP_PARTITION_KIND",
    "FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND",
    "FULL_MLP_ABI_FAMILY",
    "FULL_MLP_BACKEND",
    "FULL_MLP_MIXED_ABI_MANIFEST",
    "FULL_MLP_MIXED_ABI_SHA256",
    "FULL_MLP_MIXED_ABI_VERSION",
    "PARTITION_KIND_REGISTRY",
    "FusionPartition",
    "PackedFirstLinearPartition",
    "WholeHeadPartition",
    "FullMlpPartition",
    "FullMlpOverlapPartition",
    "FullMlpOverlapGraphPartition",
    "FusionTask",
    "FusionVariant",
    "HEAD_MULTI_ABI_SHA256",
    "HEAD_ORDER",
    "HEAD_OUTPUT_WIDTHS",
    "MIXED_MULTI_ABI_VERSION",
    "PAIR_KEY",
    "PROFILE_SCHEMA_VERSION",
    "SELECTION_OBJECTIVE",
    "WORKLOAD_KEY",
    "PosHeadTask",
    "TackerProfileError",
    "TackerRenderer",
    "finish_fusion_task",
    "finish_packed_first_linear_task",
    "finish_pos_head_task",
    "finish_whole_head_task",
    "finish_full_mlp_task",
    "first_linear_candidate_contract",
    "packed_first_linear_candidate_contract",
    "whole_head_candidate_contract",
    "full_mlp_candidate_contract",
    "full_mlp_overlap_candidate_contract",
    "full_mlp_overlap_graph_candidate_contract",
    "fusion_variant_from_candidate",
    "load_tacker_profile",
    "manifest_sha256",
    "profile_sha256",
    "prepare_fusion_task",
    "prepare_packed_first_linear_task",
    "prepare_pos_head_task",
    "prepare_whole_head_task",
    "prepare_full_mlp_task",
    "prepare_full_mlp_graph_task",
    "resolve_fusion_partition",
    "tacker_profile_admission_reason",
    "tacker_support_reason",
    "selected_tacker_candidate",
    "validate_tacker_profile",
]
