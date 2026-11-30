"""Schedule Raster(t) with deformation(t+1) in two alternating frame slots.

The selected partition owns the deformation prefix, mixed launch and suffix.
The renderer owns their stream and event dependencies and delivers frames in
input order. Unsupported configurations delegate the sequence to TwoStreamRenderer.
"""

from copy import deepcopy
from itertools import chain

import torch

from .. import TwoStreamRenderer
from .cuda_resources import CudaScheduleResources
from .deformation_schedule import DeformationSchedule
from .profiles import load_renderer_profile, selected_tacker_candidate
from .raster_schedule import RasterSchedule
from .registry import resolve_fusion_partition
from .schedule_diagnostics import new_execution_counts, validate_execution_counts
from .support import tacker_support_reason


class TackerRenderer(DeformationSchedule, RasterSchedule, CudaScheduleResources):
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
        super().__init__()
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

        self._init_cuda_state()

        (
            self.profile,
            self.profile_file_sha256,
            self.profile_source_path,
            self._profile_error,
        ) = load_renderer_profile(
            profile_path=profile_path,
            profile_override=profile_override,
            profile_snapshot_error=profile_snapshot_error,
            qualification_mode=qualification_mode,
        )

        # Resolve the selected partition and convert its immutable parameters
        # once, outside the render loop and all timing ranges.
        self.partition = None
        self.cached_head_parameters = None
        self._cache_ready = None
        self._cache_error = None
        try:
            if self.profile is None:
                cache_values = self._cache_legacy_position_head()
            else:
                candidate = selected_tacker_candidate(self.profile)
                if candidate["execution_mode"] == "tacker":
                    self.partition = resolve_fusion_partition(candidate)
                    self.cached_head_parameters = self.partition.cache_parameters(pc)
                    cache_values = self.partition.cached_tensors(
                        self.cached_head_parameters
                    )
                    self._set_legacy_head_aliases()
                else:
                    cache_values = ()
            if any(getattr(value, "is_cuda", False) for value in cache_values):
                self._cache_ready = torch.cuda.Event(blocking=False)
                self._cache_ready.record(torch.cuda.current_stream(self.device))
        except Exception as error:
            self._cache_error = str(error)

        self.persistent_blocks = 0
        if self.partition is not None:
            self.persistent_blocks = self.partition.variant.persistent_blocks

        self._active = False
        self._last_fallback_reason = None
        self._last_used_tacker = False
        self._last_qualification_mode = False
        self._last_execution_counts = None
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

    def _replay_failed_pair(self, frame_index, error, current_view, next_view, iterator):
        """Replay through TwoStreamRenderer only while no output has been published."""
        if self.raster_stream is not None:
            for stream in self._private_streams():
                stream.synchronize()
        if frame_index != 0:
            raise RuntimeError(
                "Tacker mixed launch failed after output was published; "
                "sequence cannot be replayed safely: {}".format(error)
            ) from error
        self._last_fallback_reason = (
            "Tacker mixed launch failed before first output: {}".format(error)
        )
        self._last_used_tacker = False
        self._last_qualification_mode = False
        return self._fallback_renderer.render_sequence(chain((current_view, next_view), iterator))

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
                self._last_execution_counts = new_execution_counts(0)
                return

            self._last_execution_counts = new_execution_counts(1)

            fallback_reason = self.fallback_reason
            self._last_fallback_reason = fallback_reason
            self._last_used_tacker = fallback_reason is None
            self._last_qualification_mode = bool(
                fallback_reason is None and self.qualification_mode
            )
            if fallback_reason is not None:
                for output in self._fallback_renderer.render_sequence(
                    chain((current_view,), iterator)
                ):
                    yield output
                return

            caller_stream = self._begin_sequence_streams()

            # D(0) is the only full deformation prefill.  Every steady-state
            # D(t+1) below is split around the physical selected head.
            self._enqueue_full_deformation(current_view, self.slots[0])
            self._last_execution_counts["full_deformation"] += 1
            self._last_execution_counts[
                "selected_head_evaluations_per_head"
            ] += 1
            frame_index = 0
            while True:
                try:
                    next_view = next(iterator)
                    self._last_execution_counts["input_frames"] += 1
                    has_next = True
                except StopIteration:
                    next_view = None
                    has_next = False

                self._require_caller_stream(caller_stream)
                current_slot = self.slots[frame_index % 2]

                if has_next:
                    next_slot = self.slots[(frame_index + 1) % 2]
                    self._enqueue_prefix(next_view, next_slot)
                    self._last_execution_counts["prefix"] += 1
                    self._isolate_profile_deform_side(next_slot)
                    try:
                        result = self._raster_frame_pair(current_slot, next_slot)
                    except Exception as error:
                        replay = self._replay_failed_pair(
                            frame_index, error, current_view, next_view, iterator
                        )
                        for output in replay:
                            yield output
                        return
                    self._last_execution_counts["mixed_launches"] += 1
                    self._last_execution_counts["selected_head_evaluations_per_head"] += 1
                    self._enqueue_suffix(next_slot)
                    self._last_execution_counts["suffix"] += 1
                else:
                    result = self._raster_last_frame(current_slot)
                    self._last_execution_counts["solo_raster"] += 1

                self._require_caller_stream(caller_stream)
                caller_stream.wait_event(current_slot.raster_done)
                result.record_stream(caller_stream)
                self._last_execution_counts["outputs"] += 1
                if not has_next:
                    validate_execution_counts(
                        self._last_execution_counts, self._green_prepare_handoff
                    )
                yield result.as_dict()

                self._require_caller_stream(caller_stream)
                if not has_next:
                    return
                current_view = next_view
                frame_index += 1
        finally:
            self._active = False
