"""Slot-owned HexPlane CUDA Graph shared by native v13 and gsplat."""

import torch


class _HexPlaneCudaGraphSlot:
    """One slot-owned, fixed-shape CUDA Graph for the HexPlane prefix."""

    _WARMUP_STEPS = 3

    def __init__(self, network, xyz, timestamp, stream):
        self._network = network
        self._stream = stream
        graph_query = getattr(network.grid, "forward_cuda_graph", None)
        self._graph_query = graph_query if callable(graph_query) else network.grid
        self._device = getattr(xyz, "device", None)
        self._xyz_shape = tuple(xyz.shape)
        self._timestamp_shape = tuple(timestamp.shape)
        if len(self._xyz_shape) != 2 or self._xyz_shape[1] != 3:
            raise ValueError("HexPlane CUDA Graph xyz must have shape [N, 3]")
        if self._timestamp_shape != (self._xyz_shape[0], 1):
            raise ValueError(
                "HexPlane CUDA Graph timestamp must have shape [N, 1]"
            )
        if self._xyz_shape[0] <= 0:
            raise ValueError("HexPlane CUDA Graph requires at least one row")
        if getattr(xyz, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph xyz must be FP32")
        if getattr(timestamp, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph timestamp must be FP32")

        self.xyz = torch.empty_like(xyz)
        self.timestamp = torch.empty_like(timestamp)
        with torch.cuda.stream(stream):
            self.xyz.copy_(xyz, non_blocking=True)
            self.timestamp.copy_(timestamp, non_blocking=True)
        # Capture is one-time setup.  The renderer creates both slot graphs
        # during untimed warmup, and a device-wide boundary prevents unrelated
        # work from invalidating CUDA's global capture preconditions.
        torch.cuda.synchronize(self._device)
        with torch.cuda.stream(stream):
            for _ in range(self._WARMUP_STEPS):
                self._graph_query(self.xyz, self.timestamp)
        stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        # Data-loader/background threads may query CUDA while the main render
        # thread captures.  Only this thread submits prefix work, so the
        # thread-local mode is the strictest usable policy for this pipeline.
        with torch.cuda.graph(
            self.graph,
            stream=stream,
            capture_error_mode="thread_local",
        ):
            self.output = (
                self._graph_query(self.xyz, self.timestamp)
                .to(dtype=torch.float32)
                .contiguous()
            )
        stream.synchronize()
        output_shape = tuple(self.output.shape)
        if output_shape != (self._xyz_shape[0], 32):
            raise ValueError(
                "HexPlane CUDA Graph output must have shape [N, 32]"
            )
        if getattr(self.output, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph output must be FP32")

    def enqueue(self, xyz, timestamp, stream):
        if tuple(xyz.shape) != self._xyz_shape:
            raise ValueError("HexPlane CUDA Graph xyz shape changed")
        if tuple(timestamp.shape) != self._timestamp_shape:
            raise ValueError("HexPlane CUDA Graph timestamp shape changed")
        if getattr(xyz, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph xyz dtype changed")
        if getattr(timestamp, "dtype", None) != torch.float32:
            raise TypeError("HexPlane CUDA Graph timestamp dtype changed")
        if getattr(xyz, "device", None) != self._device:
            raise ValueError("HexPlane CUDA Graph xyz device changed")
        if getattr(timestamp, "device", None) != self._device:
            raise ValueError("HexPlane CUDA Graph timestamp device changed")
        current = torch.cuda.current_stream(self._device)
        current_identity = (
            getattr(current, "device", None),
            getattr(current, "cuda_stream", id(current)),
        )
        capture_identity = (
            getattr(stream, "device", None),
            getattr(stream, "cuda_stream", id(stream)),
        )
        if current_identity != capture_identity:
            raise RuntimeError(
                "HexPlane CUDA Graph replay must run on its deform stream"
            )
        self.xyz.copy_(xyz, non_blocking=True)
        self.timestamp.copy_(timestamp, non_blocking=True)
        self.graph.replay()
        return self.output
