"""Historical ABI-v5 fallback, v6–v11 kernel selection and subgroup diagnostics."""

from pathlib import Path
import json
import os

import torch


_V8_SUBGROUP_DIAGNOSTIC_SEQUENCE = 0
_BALANCED_SUBGROUP_DIAGNOSTIC_SEQUENCE = 0
SUBGROUP_DIAGNOSTIC_OPTIONS = (
    "TACKER_PROFILE_MIXED_V8_SUBGROUP_MODE",
    "TACKER_PROFILE_MIXED_V8_SUBGROUP_JSONL",
    "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_MODE",
    "TACKER_PROFILE_MIXED_BALANCED_SUBGROUP_JSONL",
)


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


_TENSOR_TAIL_METHODS = (
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V11", "raster_fast_overlap", "ABI-v11"),
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V10", "raster_optimized_overlap", "ABI-v10"),
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V9", "balanced_overlap", "ABI-v9"),
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V8", "four_cta_overlap", "ABI-v8"),
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V7", "low_register_overlap", "ABI-v7"),
    ("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V6", "overlap", "ABI-v6"),
)


def selected_tensor_tail_method():
    for option, suffix, abi_name in _TENSOR_TAIL_METHODS:
        if os.environ.get(option) == "1":
            return "render_prepared_with_deform_mlp_tensor_tail_" + suffix, abi_name
    return None, None


def forward_prepared_v5(context, prepared_raster, task, persistent_blocks):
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



def profile_subgroups(context, prepared_raster, task, arguments):
    tensor_tail_v8 = os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V8") == "1"
    tensor_tail_v9 = os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V9") == "1"
    tensor_tail_v10 = os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V10") == "1"
    tensor_tail_v11 = os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V11") == "1"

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
