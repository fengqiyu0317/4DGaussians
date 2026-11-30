"""CUDA event timelines and execution accounting for Tacker frame sequences."""

import json
import os
from pathlib import Path

import torch

from .overlap_v13 import _raster_hexplane_experiment, _raster_hexplane_mixed_planes
from .tensor_tail import _split_raster_v12_enabled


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


def start_sequence_timing(caller_stream, streams):
    if not _mixed_pipeline_profile_path():
        return None
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record(caller_stream)
    for stream in streams:
        stream.wait_event(anchor)
    return anchor


def start_interval(path, stream):
    if not path:
        return None, None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    return start, end


def _append_record(path, record):
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_suffix_timing(path, start, end):
    global _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE
    end.synchronize()
    record = {
        "kind": "mixed_pipeline_suffix_cuda_event",
        "sequence": _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE,
        "deform_suffix_elapsed_ms": start.elapsed_time(end),
    }
    _MIXED_PIPELINE_SUFFIX_DIAGNOSTIC_SEQUENCE += 1
    _append_record(path, record)


def _overlap_ms(start_a, end_a, start_b, end_b):
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


class MixedLaunchTiming:
    """Time the raster prepass, prefix wait and mixed launch on the raster stream."""

    @classmethod
    def begin(cls, split_tile, stream):
        if os.environ.get("TACKER_PROFILE_MIXED_V12_SPLIT_JSONL") and split_tile is None:
            raise RuntimeError("TACKER_PROFILE_MIXED_V12_SPLIT_JSONL requires ABI-v12")
        path = _mixed_pipeline_profile_path()
        if path:
            return cls(path, stream)
        return None

    def __init__(self, path, stream):
        self.path = path
        self.prepass_start = torch.cuda.Event(enable_timing=True)
        self.prepass_end = torch.cuda.Event(enable_timing=True)
        self.mixed_start = torch.cuda.Event(enable_timing=True)
        self.mixed_end = torch.cuda.Event(enable_timing=True)
        self.prepass_start.record(stream)

    def write(self, anchor, current_slot, next_slot, split_tile):
        global _V12_SPLIT_DIAGNOSTIC_SEQUENCE
        self.mixed_end.synchronize()
        settings = current_slot.context.rasterizer.raster_settings
        raster_blocks = (
            (int(settings.image_width) + 15) // 16
        ) * ((int(settings.image_height) + 15) // 16)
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
        prepass_start_ms = anchor.elapsed_time(self.prepass_start)
        prepass_end_ms = anchor.elapsed_time(self.prepass_end)
        prefix_prepass_overlap_ms = _overlap_ms(
            prefix_start_ms, prefix_ready_ms, prepass_start_ms, prepass_end_ms
        )
        prefix_dependency_ms = prefix_ready_ms - prefix_start_ms
        deform_prepare_elapsed_ms = prefix_end_ms - prefix_start_ms
        deform_post_ready_elapsed_ms = prefix_end_ms - prefix_ready_ms
        raster_prepare_elapsed_ms = (
            raster_prepare_end_ms - raster_prepare_start_ms
        )
        prefix_prepare_overlap_ms = _overlap_ms(
            prefix_start_ms, prefix_ready_ms, raster_prepare_start_ms, raster_prepare_end_ms
        )
        raster_full_prepare_overlap_ms = _overlap_ms(
            prefix_start_ms, prefix_end_ms, raster_prepare_start_ms, raster_prepare_end_ms
        )
        prepass_full_prepare_overlap_ms = _overlap_ms(
            prefix_start_ms, prefix_end_ms, prepass_start_ms, prepass_end_ms
        )
        prepass_elapsed_ms = prepass_end_ms - prepass_start_ms
        record = {
            "kind": "mixed_pipeline_leaf_cuda_event",
            "sequence": _V12_SPLIT_DIAGNOSTIC_SEQUENCE,
            "profile_schedule": _mixed_pipeline_profile_schedule(),
            "raster_logical_blocks": raster_blocks,
            "raster_split_tile": split_tile,
            "raster_prepass_executed": bool(split_tile),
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
            "prefix_wait_after_prepass_ms": self.prepass_end.elapsed_time(
                self.mixed_start
            ),
            "mixed_remainder_elapsed_ms": self.mixed_start.elapsed_time(
                self.mixed_end
            ),
        }
        _V12_SPLIT_DIAGNOSTIC_SEQUENCE += 1
        _append_record(self.path, record)


def new_execution_counts(input_frames):
    return {
        "input_frames": input_frames,
        "full_deformation": 0,
        "prefix": 0,
        "mixed_launches": 0,
        "raster_prepasses": 0,
        "suffix": 0,
        "solo_raster": 0,
        "outputs": 0,
        "selected_head_evaluations_per_head": 0,
    }


def validate_execution_counts(counts, green_prepare_handoff):
    frame_count = counts["input_frames"]
    mixed_count = max(frame_count - 1, 0)
    split_frames = mixed_count if _split_raster_v12_enabled() else 0
    empty_prepasses = counts.get("empty_raster_prepasses", 0)
    if not 0 <= empty_prepasses <= split_frames:
        raise RuntimeError("invalid empty Raster prepass count")
    expected = {
        "full_deformation": 1,
        "prefix": mixed_count,
        "mixed_launches": mixed_count,
        "raster_prepasses": split_frames - empty_prepasses,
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
    if green_prepare_handoff and counts.get("raster_prepare_handoffs", 0) != mixed_count:
        raise RuntimeError("Raster prepare handoff execution count changed")
