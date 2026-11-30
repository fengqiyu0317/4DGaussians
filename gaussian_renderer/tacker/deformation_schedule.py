"""Submit the full first deformation and the prefix/suffix of subsequent frames."""

import torch

from .. import _record_context_stream, deform_for_render, prepare_render_context
from .schedule_diagnostics import (
    _mixed_pipeline_profile_path,
    _mixed_pipeline_profile_schedule,
    start_interval,
    write_suffix_timing,
)
from .tasks import _record_stream_tree


class DeformationSchedule:
    """Submit deformation work on the selected streams and signal frame readiness."""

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
            slot.split_profile_prefix_start, slot.split_profile_prefix_end = start_interval(
                _mixed_pipeline_profile_path(), stream
            )
            slot.context = self._prepare_context(view)
            slot.state = None
            slot.mixed_outputs = None
            slot.prepared_raster = None
            if getattr(self.partition, "uses_hexplane_cuda_graph", False):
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
        with torch.cuda.stream(self.deform_stream):
            self.deform_stream.wait_event(slot.mixed_done)
            if slot.green_prefix_done is not None:
                self.deform_stream.wait_event(slot.green_prefix_done)
                slot.task.record_stream(self.deform_stream)
            profile_path = _mixed_pipeline_profile_path()
            suffix_start, suffix_end = start_interval(profile_path, self.deform_stream)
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
                write_suffix_timing(profile_path, suffix_start, suffix_end)
