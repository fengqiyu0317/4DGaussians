"""Load and verify legacy and schema-v2 qualification and deployment profiles."""

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import os
import stat
import statistics

from .contracts import (
    LEGACY_PROFILE_SCHEMA_VERSION,
    LEGACY_VARIANT_ID,
    PROFILE_SCHEMA_VERSION,
    SELECTION_OBJECTIVE,
    TackerProfileError,
    _CORRECTNESS_LIMITS,
    _canonical_json,
    _is_finite_number,
    _require_exact,
    _require_sha256,
    _validate_v2_manifest,
    _workload_contract,
    manifest_sha256,
    profile_sha256,
)
from .legacy import heads_v1_v2
from .legacy.profiles_v1 import _validate_legacy_tacker_profile
from .registry import PARTITION_KIND_REGISTRY
from .selection import _validate_v2_selection


def validate_profile_workload(profile, *, workload_name, iteration, gaussian_count):
    """Bind a measurement to the scene and checkpoint described by the profile."""
    manifest = profile["manifest"]
    for field, actual in (
        ("workload", workload_name),
        ("iteration", iteration),
        ("gaussian_count", gaussian_count),
    ):
        if actual != manifest[field]:
            raise ValueError(
                "{} is {!r}; the profile specifies {!r}".format(field, actual, manifest[field])
            )


def validate_profile_view_resolutions(views, profile):
    """Check the actual camera sizes before measuring a profile's workload."""
    width, height = profile["manifest"]["resolution"]
    for index, view in enumerate(views):
        if (view.image_width, view.image_height) != (width, height):
            raise ValueError(
                "view {} is {}x{}; the profile specifies {}x{}".format(
                    index, view.image_width, view.image_height, width, height
                )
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
            heads_v1_v2._validate_pos_l1_v2_candidate(candidate)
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


def load_renderer_profile(*, profile_path, profile_override, profile_snapshot_error, qualification_mode):
    """Return the renderer's profile, file digest, source path and fallback reason."""
    try:
        if profile_snapshot_error is not None:
            if type(profile_snapshot_error) is not str or not profile_snapshot_error.strip():
                raise TackerProfileError("profile_snapshot_error must be a non-empty string or None")
            if profile_path is not None or profile_override is not None:
                raise TackerProfileError("profile_snapshot_error forbids profile_path/profile_override")
            if qualification_mode:
                raise TackerProfileError("qualification_mode forbids profile_snapshot_error")

        if type(qualification_mode) is not bool:
            raise TackerProfileError("qualification_mode must be boolean")
        if profile_snapshot_error is not None:
            # Use the caller's snapshot failure without reopening the file.
            return None, None, None, profile_snapshot_error
        if qualification_mode and (profile_override is None or profile_path is not None):
            raise TackerProfileError(
                "qualification_mode requires an explicit profile_override and "
                "forbids profile_path/default-profile admission"
            )
        profile, file_sha256, source_path = load_tacker_profile_snapshot(
            profile_path=profile_path, profile_override=profile_override
        )
    except TackerProfileError as error:
        return None, None, None, str(error)
    return profile, file_sha256, source_path, None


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
