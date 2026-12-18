"""Fig. 3 pipeline. Only the current-frame projection consumes a camera."""
from dataclasses import dataclass

import torch

from fig3_protocol import NATIVE, RASTER, STATIC, dynamic_config, groups, validate_trace
from loader import load_coloc_extension, load_deform_model_extension, load_extension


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
    def __init__(self, adapter, arms, *, g_profile="auto", g_precision=None):
        self.a = adapter
        self.worker = torch.cuda.Stream()
        self.arms = groups(adapter.model, arms)
        self.g = None
        if "G" in arms:
            if g_profile == "auto":
                sm = torch.cuda.get_device_capability()
                g_profile = {(8, 7): "orin", (11, 0): "thor"}.get(sm)
                if g_profile is None:
                    raise ValueError(f"Unknown device {sm}. Select --g-profile explicitly.")
            self.g = dynamic_config(adapter.model, g_profile, g_precision, adapter.meta.get("dataset") == "dnerf")
        elif g_precision is not None or g_profile != "auto":
            raise ValueError("G settings require group G")
        uses_v8_pixels = any(k in "CDEFG" for k in arms)
        precision = ("FP32 backbone, FP16 packed heads" if adapter.model == "4dgs"
                     else "v8 mixed FP16/FP32")
        if self.g and self.g["backbone_4d"] == "fp16":
            precision = "G: FP16 backbone and packed heads. Other v8 arms: " + precision
        fusions = {}
        if "F" in arms:
            fusions["F"] = STATIC
        if self.g:
            fusions["G"] = self.g["variant"]
        adapter.meta["pipeline"] = dict(
            implementation="fig3_renderer", prefix_slots=2 if adapter.model == "4dgs" else 0,
            raster=RASTER if uses_v8_pixels else NATIVE,
            fusion=fusions.get("F", fusions.get("G")), fusion_by_arm=fusions,
            candidate_aware="F" in arms, deform_precision=precision,
            graph_scope="HexPlane only" if adapter.model == "4dgs" else "none",
            dynamic_scheduler=self.g is not None, dynamic=self.g, fallback_policy="abort")
        self.w, self.h = adapter.width, adapter.height
        load = load_extension if adapter.model == "4dgs" else load_deform_model_extension
        if any(k in "BCDEF" for k in arms):
            self.mlp = load(adapter.variant)
        if uses_v8_pixels:
            self.pixels = load_extension(RASTER)
        if "F" in arms:
            self.static = load_extension(STATIC)
        if self.g:
            self.g_mlp = load(self.g["solo"])
            fused = load_extension if adapter.model == "4dgs" else load_coloc_extension
            self.persistent = fused(self.g["variant"])
        self.active = False

    def solo(self, arm, x):
        ext = self.g_mlp if arm == "G" else self.mlp
        return ext.mlp_forward(x, 0) if self.a.model == "4dgs" else ext.forward(x)

    def pose_reference(self, arm, indices, inject, *, native_pixels=False):
        if arm != "G":
            yield from self.sequence("C", indices, inject)
            return
        # Independent serial render with G's standalone MLP. The optional
        # FP16 backbone must never change C or be compared bitwise to FP32 C.
        for i, t in enumerate(indices):
            _, x = self.a.prefix(t, i % 2, False)
            heads = tuple(self.solo("G", x))
            state = self.a.finish(heads)
            r, view = self.a.project(state, inject(i))
            if native_pixels:
                image, _ = self.a.gs.rasterize_to_pixels(
                    *r[:4], self.w, self.h, 16, *r[4:6], backgrounds=r[6], packed=False)
            else:
                image = self.pixels.raster_forward(r, self.w, self.h)[0]
            yield Output(t, image[0, ..., :3].permute(2, 0, 1),
                         image[0, ..., 3].unsqueeze(0), view, heads, None)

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
        if arm == "G":
            self.trace["dynamic"] = self.g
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
                result = self.solo(arm, x)
                hit(i, self.g["solo"] if arm == "G" else a.variant)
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
            pair = arm in "DEFG" and i+1 < len(indices)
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
            view = (a.views[t] if a.meta.get("dataset") == "dnerf" else a.view) if inject is None else inject(i)
            r, used = a.project(state, view)
            hit(i, "project.sort")
            if pair and arm in "FG":
                main.wait_stream(worker)
                if arm == "F":
                    out = self.static.forward(r, x, self.w, self.h, 0, 2, False, True)
                    hit(i, STATIC)
                else:
                    # The persistent extension owns per-device scratch. Only
                    # this stream touches it, including cursor reset and tails.
                    out = self.persistent.forward(r, x, self.w, self.h, **self.g["launch"])
                    hit(i, self.g["variant"])
                n_heads = 3 if a.model == "d3dgs" or a.meta.get("dataset") == "dnerf" else 5
                image, pending = out[0], tuple(out[3:3+n_heads])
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
