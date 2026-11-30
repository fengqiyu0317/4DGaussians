"""Lifetime and stream dependencies of the two alternating CUDA frame slots."""

from copy import deepcopy
from dataclasses import dataclass
import os

import torch

from .overlap_v13 import FullMlpOverlapGraphPartition, _raster_hexplane_experiment
from .schedule_diagnostics import (
    _mixed_pipeline_profile_path,
    _mixed_pipeline_profile_schedule,
    start_sequence_timing,
)
from .tensor_tail import _split_raster_v12_enabled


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


class CudaScheduleResources:
    """Own the CUDA streams, events and optional Green Contexts of a renderer."""

    def _init_cuda_state(self):
        self._green_config = None
        self._green_contexts = None
        self._green_metadata = {"enabled": False}
        self._green_prepare_handoff = False
        if os.environ.get("TACKER_EXPERIMENTAL_GREEN_PREPARE_HANDOFF", "0") != "0":
            from ..green_contexts import handoff_enabled
            self._green_prepare_handoff = handoff_enabled()
        self._closed = False
        if os.environ.get("TACKER_EXPERIMENTAL_GREEN_CONTEXTS", "0") != "0":
            from ..green_contexts import experiment_config
            self._green_config = experiment_config()
        self.raster_stream = None
        self.deform_stream = None
        self.raster_prefix_stream = None
        self.deform_prefix_stream = None
        self.slots = None
        self._last_caller_stream = None
        self._split_profile_anchor = None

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

    def _validate_experimental_streams(self):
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

    def _ensure_cuda_resources(self):
        if self._closed:
            raise RuntimeError("TackerRenderer has been closed")
        if self.raster_stream is not None:
            return
        self._validate_experimental_streams()
        split_profile_enabled = bool(_mixed_pipeline_profile_path())
        self.raster_stream = torch.cuda.Stream(device=self.device)
        self.deform_stream = torch.cuda.Stream(device=self.device)
        self.raster_prefix_stream = self.raster_stream
        self.deform_prefix_stream = self.deform_stream
        if self._green_config is not None:
            from ..green_contexts import get_green_context_pair
            try:
                self._green_contexts = get_green_context_pair(self.device, **self._green_config)
            except Exception:
                self.raster_stream = self.deform_stream = None
                self.raster_prefix_stream = self.deform_prefix_stream = None
                raise
            self.raster_prefix_stream = self._green_contexts.raster_stream
            self.deform_prefix_stream = self._green_contexts.deform_stream
            self._green_metadata = deepcopy(self._green_contexts.metadata)
            self._green_metadata.update(
                prepare_handoff_enabled=self._green_prepare_handoff,
                raster_prepare_suffix_sms=(
                    16 if self._green_prepare_handoff else 16 - self._green_config["deform_sms"]
                ),
                prepare_handoff_boundary="after_duplicateWithKeys" if self._green_prepare_handoff else None,
            )
        self.slots = [
            _TackerSlot(
                ready=torch.cuda.Event(blocking=False, enable_timing=split_profile_enabled),
                prefix_ready=torch.cuda.Event(blocking=False, enable_timing=split_profile_enabled),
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

    def _wait_slot_reuse(self, slot, stream=None):
        if slot.has_raster_done:
            (stream or self.deform_stream).wait_event(slot.raster_done)

    def _begin_sequence_streams(self):
        self._ensure_cuda_resources()
        caller_stream = torch.cuda.current_stream(self.device)
        self._last_caller_stream = caller_stream
        for stream in self._private_streams():
            stream.wait_stream(caller_stream)
        self._split_profile_anchor = start_sequence_timing(caller_stream, self._private_streams())
        return caller_stream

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
