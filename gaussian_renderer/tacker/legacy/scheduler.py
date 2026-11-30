"""Legacy head initialization and frame submission for historical Tacker partitions."""

import torch

from ... import _record_context_stream, rasterize_state
from ..contracts import FIRST_LINEAR_BACKEND
from ..tasks import _record_stream_tree
from .heads_v1_v2 import _cache_pos_head_parameters


class LegacyRasterSchedule:
    """Preserve the single-head interface and the schedule without a Raster prepass."""

    def __init__(self):
        self.head_weight = None
        self.head_bias = None

    def _cache_legacy_position_head(self):
        """Keep the Phase-1 weight cache available to prepare/synchronize without a profile."""
        self.head_weight, self.head_bias = _cache_pos_head_parameters(self.pc)
        self.cached_head_parameters = ((self.head_weight,), (self.head_bias,))
        return (self.head_weight,)

    def _set_legacy_head_aliases(self):
        if self.partition.variant.backend in (FIRST_LINEAR_BACKEND, "legacy_pos_l1"):
            weights, biases = self.cached_head_parameters
            if len(weights) == 1:
                self.head_weight = weights[0]
                self.head_bias = biases[0]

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
