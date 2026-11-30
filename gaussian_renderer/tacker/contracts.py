"""Shared ABI constants, workload identities and candidate contract primitives."""

import hashlib
import json
import math
import os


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
        len(cuda_arch) != 5
        or not cuda_arch.startswith("sm_")
        or not cuda_arch[3:].isdigit()
    ):
        raise RuntimeError("TACKER_CUDA_ARCH must use the form sm_XX")
    compute_capability = [int(cuda_arch[3]), int(cuda_arch[4])]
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


_CANDIDATE_MEASUREMENT_KEYS = ("correctness", "performance", "diagnostics")


def _validate_deterministic_candidate_contract(candidate, expected, section):
    for key, value in expected.items():
        if key in _CANDIDATE_MEASUREMENT_KEYS:
            continue
        _require_exact(candidate, key, value, section)
