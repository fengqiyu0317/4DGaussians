"""Submit legacy raster work or overlap prepared raster work with the next deformation."""

import torch

from .. import _record_context_stream
from .legacy.scheduler import LegacyRasterSchedule
from .schedule_diagnostics import MixedLaunchTiming, _mixed_pipeline_profile_path, start_interval
from .tasks import _record_stream_tree


class RasterSchedule(LegacyRasterSchedule):
    """Select the partition's raster path for frame pairs and the final frame."""

    def _raster_frame_pair(self, current_slot, next_slot):
        if getattr(self.partition, "overlaps_raster_prepare", False):
            self._enqueue_raster_prepare(current_slot, next_slot)
            return self._enqueue_prepared_mixed(current_slot, next_slot)
        return self._enqueue_mixed(current_slot, next_slot)

    def _raster_last_frame(self, slot):
        if getattr(self.partition, "overlaps_raster_prepare", False):
            self._enqueue_raster_prepare(slot)
            return self._enqueue_prepared_solo_raster(slot)
        return self._enqueue_solo_raster(slot)

    def _enqueue_raster_prepare(self, slot, next_slot=None):
        stream = self.raster_prefix_stream
        handoff = getattr(self, "_green_prepare_handoff", False) and next_slot is not None
        completion_stream = self.raster_stream if handoff else stream
        with torch.cuda.stream(stream):
            stream.wait_event(slot.ready)
            (
                slot.split_profile_raster_prepare_start,
                slot.split_profile_raster_prepare_end,
            ) = start_interval(_mixed_pipeline_profile_path(), stream)
            slot.state.record_stream(stream)
            _record_context_stream(slot.context, stream)
            kwargs = {}
            if handoff:
                # The native call records duplicate_done after duplicateWithKeys,
                # joins both producers, then submits sort/ranges on the ordinary stream.
                kwargs["handoff"] = (
                    int(self.raster_stream.cuda_stream),
                    int(next_slot.green_prefix_done.cuda_event),
                    int(slot.green_duplicate_done.cuda_event),
                )
                slot.state.record_stream(completion_stream)
                _record_context_stream(slot.context, completion_stream)
            slot.prepared_raster = self.partition.prepare_raster(slot.context, slot.state, **kwargs)
            _record_stream_tree(slot.prepared_raster, stream)
            if handoff:
                _record_stream_tree(slot.prepared_raster, completion_stream)
                counts = self._last_execution_counts
                counts["raster_prepare_handoffs"] = counts.get("raster_prepare_handoffs", 0) + 1
            if slot.split_profile_raster_prepare_end is not None:
                slot.split_profile_raster_prepare_end.record(completion_stream)
            if slot.green_prepare_done is not None:
                slot.green_prepare_done.record(completion_stream)

    def _enqueue_deferred_sampling(self, current_slot, next_slot, split_tile):
        """Pair HexPlane sampling with prepass tiles, then submit any remaining tiles."""
        prefix_graph = next_slot.hexplane_graph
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

    def _enqueue_prepared_mixed(self, current_slot, next_slot):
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
            timing = MixedLaunchTiming.begin(split_tile, self.raster_stream)
            if split_tile is not None:
                _record_stream_tree(
                    current_slot.prepared_raster, self.raster_stream
                )
                if getattr(next_slot.hexplane_graph, "deferred_sampling", False):
                    self._enqueue_deferred_sampling(current_slot, next_slot, split_tile)
                elif split_tile > 0:
                    self.partition.launch_prepared_raster_prefix(
                        current_slot.context,
                        current_slot.prepared_raster,
                        split_tile,
                    )
                if split_tile > 0:
                    self._last_execution_counts["raster_prepasses"] += 1
                else:
                    counts = self._last_execution_counts
                    counts["empty_raster_prepasses"] = counts.get("empty_raster_prepasses", 0) + 1
            if timing is not None:
                timing.prepass_end.record(self.raster_stream)
            self.raster_stream.wait_event(next_slot.prefix_ready)
            if timing is not None:
                timing.mixed_start.record(self.raster_stream)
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
            if timing is not None:
                timing.mixed_end.record(self.raster_stream)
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
            if timing is not None:
                timing.write(self._split_profile_anchor, current_slot, next_slot, split_tile)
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
