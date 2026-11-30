"""Validation of archived schema-v1 profiles."""

from ..contracts import (
    LEGACY_PROFILE_SCHEMA_VERSION,
    PAIR_KEY,
    RASTERIZER_COMMIT,
    TackerProfileError,
    _LEGACY_LOCKED_LIMITS,
    _MEASUREMENT_KEYS,
    _is_finite_number,
    _require_exact,
    manifest_sha256,
)


def _validate_legacy_tacker_profile(profile):
    """Validate the read-only schema-v1 profile contract."""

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
