"""Fig. 3 pipeline. Only the current-frame projection consumes a camera."""
from dataclasses import dataclass

import torch

from fig3_protocol import NATIVE, RASTER, STATIC, groups, validate_trace
from loader import load_deform_model_extension, load_extension


@dataclass
class Output:
    frame: int
    rgb: torch.Tensor
    depth: torch.Tensor
    view: torch.Tensor
    residuals: tuple
    ready: object


def current():
    return torch.cuda.current_stream().cuda_stream


class Renderer:
    def __init__(self, adapter, arms):
        self.a = adapter
        self.worker = torch.cuda.Stream()
        self.arms = groups(adapter.model, arms)
        adapter.meta["pipeline"] = dict(
            implementation="fig3_renderer", prefix_slots=2 if adapter.model == "4dgs" else 0,
            raster=RASTER if any(k in "CDEF" for k in arms) else NATIVE,
            fusion=STATIC if "F" in arms else None, candidate_aware="F" in arms,
            deform_precision=("FP32 backbone, FP16 packed heads" if adapter.model == "4dgs"
                              else "v8 mixed FP16/FP32"),
            graph_scope="HexPlane only" if adapter.model == "4dgs" else "none",
            dynamic_scheduler=False, fallback_policy="abort")
        self.w, self.h = adapter.width, adapter.height
        if any(k != "A" for k in arms):
            load = load_extension if adapter.model == "4dgs" else load_deform_model_extension
            self.mlp = load(adapter.variant)
        if any(k in "CDEF" for k in arms):
            self.pixels = load_extension(RASTER)
        if "F" in arms:
            self.static = load_extension(STATIC)
        self.active = False

    def sequence(self, arm, indices, inject=None, *, check=True):
        if self.active or arm not in self.arms or len(arm) != 1 or torch.is_grad_enabled():
            raise RuntimeError("Expected a supported, non-reentrant inference sequence")
        indices = list(indices)
        if not indices or not all(0 <= i < len(self.a.times) for i in indices):
            raise ValueError("Missing or invalid time indices")
        main = torch.cuda.current_stream()
        worker = self.worker
        self.trace = dict(ops=[], pairs=[], output_indices=[], fallbacks=[],
                          streams=[current(), worker.cuda_stream])
        self.active = True
        try:
            yield from self._run(arm, indices, main, worker, inject)
            if check:
                self.trace["counts"] = validate_trace(self.a.model, arm, indices, self.trace)
        finally:
            main.wait_stream(worker)
            self.active = False

    def _run(self, arm, indices, main, worker, inject):
        a = self.a

        def hit(i, op):
            self.trace["ops"].append([i, indices[i], op, current()])

        def prepare(i):
            name, x = a.prefix(indices[i], i % 2, arm == "A")
            hit(i, name)
            return x

        def deform(i, x):
            if arm == "A":
                result = a.native(x)
                hit(i, "torch.fp32")
            else:
                result = (self.mlp.mlp_forward(x, 0) if a.model == "4dgs"
                          else self.mlp.forward(x))
                hit(i, a.variant)
            return tuple(result)

        def raster(i, r):
            if arm in "AB":
                image, _ = a.gs.rasterize_to_pixels(*r[:4], self.w, self.h, 16, *r[4:6],
                                                     backgrounds=r[6], packed=False)
                hit(i, NATIVE)
            else:
                image = self.pixels.raster_forward(r, self.w, self.h)[0]
                hit(i, RASTER)
            return image

        pending = None
        for i, t in enumerate(indices):
            if current() != main.cuda_stream:
                raise RuntimeError("Consumer changed the render stream")
            if pending is None:
                residuals = deform(i, prepare(i))
            else:
                if arm == "E":
                    main.wait_stream(worker)
                    for tensor in pending:
                        tensor.record_stream(main)
                residuals, pending = pending, None
            state = a.finish(residuals)
            hit(i, "state")
            pair = arm in "DEF" and i+1 < len(indices)
            if pair:
                # Before projection: enqueue next time-only work without waiting
                # on the current sort. The fork also protects reused graph slots.
                self.trace["pairs"].append([i, i+1])
                worker.wait_stream(main)
                with torch.cuda.stream(worker):
                    x = prepare(i+1)
                    if arm == "E":
                        pending = deform(i+1, x)
                if arm != "E":
                    for tensor in x:
                        tensor.record_stream(main)
            view = a.view if inject is None else inject(i)
            r, used = a.project(state, view)
            hit(i, "project.sort")
            if pair and arm == "F":
                main.wait_stream(worker)
                out = self.static.forward(r, x, self.w, self.h, 0, 2, False, True)
                hit(i, STATIC)
                image, pending = out[0], tuple(out[3:8])
            else:
                image = raster(i, r)
                if pair and arm == "D":
                    main.wait_stream(worker)
                    pending = deform(i+1, x)
            rgb = image[0, ..., :3].permute(2, 0, 1).contiguous()
            depth = image[0, ..., 3].unsqueeze(0).contiguous()
            ready = None
            if inject is not None:
                ready = torch.cuda.Event()
                ready.record(main)
            hit(i, "output")
            self.trace["output_indices"].append(t)
            yield Output(t, rgb, depth, used, residuals, ready)
