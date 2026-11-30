"""Native full-MLP Raster overlap, ABI-v12 prepass and Graph schedule."""

import math
import os

from .. import RenderResult
from .full_mlp import _cache_full_mlp_parameters, finish_full_mlp_task, prepare_full_mlp_graph_task
from .hexplane_graph import _HexPlaneCudaGraphSlot
from .tasks import _result_from_mixed_heads
from .tensor_tail import _forward_prepared_with_deform_mlp


def _prepare_raster_for_deform_mlp_overlap(context, state, handoff=None):
    """Queue every Raster stage except the final render leaf."""

    method = getattr(
        context.rasterizer, "prepare_for_deform_mlp_overlap", None
    )
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.prepare_for_deform_mlp_overlap is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        **({"handoff": handoff} if handoff is not None else {}),
    )


def _split_raster_v12_tile(context, prepared_raster, deform_rows):
    """Resolve the ABI-v12 cut without embedding one resolution in CUDA."""
    if int(prepared_raster.radii.numel()) == 0:
        return 0
    settings = context.rasterizer.raster_settings
    raster_blocks = (
        (int(settings.image_width) + 15) // 16
    ) * ((int(settings.image_height) + 15) // 16)
    # With no tuning override, leave one mixed Raster CTA for each pair of
    # logical Deform tiles.  Any Raster CTAs outside that 1:2 tail execute in
    # the prepass.  Keep the explicit knobs for controlled experiments.
    explicit_tile = os.environ.get("TACKER_MIXED_V12_SPLIT_TILE")
    explicit_fraction = os.environ.get("TACKER_MIXED_V12_SPLIT_FRACTION")
    if explicit_tile is not None:
        try:
            split_tile = int(explicit_tile)
        except ValueError as error:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_TILE must be an integer"
            ) from error
    elif explicit_fraction is not None:
        try:
            fraction = float(explicit_fraction)
        except ValueError as error:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_FRACTION must be a float"
            ) from error
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise RuntimeError(
                "TACKER_MIXED_V12_SPLIT_FRACTION must be finite and in (0, 1)"
            )
        split_tile = int(round(raster_blocks * fraction))
    else:
        deform_rows = int(deform_rows)
        if deform_rows <= 0:
            raise RuntimeError(
                "ABI-v12 1:2 split requires a positive Deform row count"
            )
        deform_tiles = (deform_rows + 15) // 16
        mixed_raster_blocks = (deform_tiles + 1) // 2
        # When the mixed tail covers the grid, its raster range starts at tile 0.
        return max(0, raster_blocks - mixed_raster_blocks)
    if not 0 < split_tile < raster_blocks:
        raise RuntimeError(
            "ABI-v12 split tile must be strictly inside the Raster grid; "
            "got {} for {} tiles".format(split_tile, raster_blocks)
        )
    return split_tile


def _forward_prepared_raster_fast_prefix(
    context, prepared_raster, split_tile
):
    method = getattr(
        context.rasterizer, "render_prepared_raster_fast_range", None
    )
    if not callable(method):
        raise RuntimeError(
            "experimental split Raster ABI-v12 prefix method is unavailable"
        )
    method(prepared_raster, 0, split_tile)


def _forward_prepared_raster(context, prepared_raster):
    """Drain one prepared Raster state without a deformation task."""

    method = getattr(context.rasterizer, "render_prepared_overlap", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.render_prepared_overlap is unavailable"
        )
    return method(prepared_raster)


def _result_from_prepared_raster(context, raster_outputs):
    image, radii, depth = raster_outputs
    return RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )


class FullMlpOverlapGraphPartition:
    """Slot-owned HexPlane Graph, v12 raster prepass and full-MLP mixed tail."""

    def __init__(self, variant):
        self.variant = variant

    def cache_parameters(self, pc):
        return _cache_full_mlp_parameters(pc)

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(context, mixed_outputs)

    def finish(self, task, pc, head_outputs):
        return finish_full_mlp_task(task, pc, head_outputs)

    def prepare_raster(self, context, state, handoff=None):
        return _prepare_raster_for_deform_mlp_overlap(context, state, handoff)

    def split_raster_tile(self, context, prepared_raster, task):
        return _split_raster_v12_tile(
            context,
            prepared_raster,
            task.deform_features.shape[0],
        )

    def launch_prepared_raster_prefix(
        self, context, prepared_raster, split_tile
    ):
        return _forward_prepared_raster_fast_prefix(
            context, prepared_raster, split_tile
        )

    def launch_prepared_mixed(
        self, context, prepared_raster, task, raster_start
    ):
        return _forward_prepared_with_deform_mlp(
            context,
            prepared_raster,
            task,
            self.variant.persistent_blocks,
            raster_start=raster_start,
        )

    def launch_prepared_solo(self, context, prepared_raster):
        return _forward_prepared_raster(context, prepared_raster)

    def result_from_prepared_solo(self, context, raster_outputs):
        return _result_from_prepared_raster(context, raster_outputs)

    def create_prefix_graph(self, context, pc, deform_stream):
        network = pc._deformation.deformation_net
        mode, tasks_per_cta = _raster_hexplane_experiment()
        if mode is not None:
            from ..raster_hexplane_graph import RasterHexPlaneGraphSlot
            return RasterHexPlaneGraphSlot(
                network, context.means3D[:, :3], context.timestamp[:, :1],
                deform_stream, mode=mode, tasks_per_cta=tasks_per_cta,
                mixed_planes=_raster_hexplane_mixed_planes(),
            )
        return _HexPlaneCudaGraphSlot(
            network,
            context.means3D[:, :3],
            context.timestamp[:, :1],
            deform_stream,
        )

    def prepare_graph(
        self,
        context,
        pc,
        deform_stream,
        cached,
        prefix_graph,
        prefix_ready,
    ):
        return prepare_full_mlp_graph_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_graph,
            prefix_ready=prefix_ready,
        )


def _raster_hexplane_experiment():
    mode = os.environ.get("TACKER_EXPERIMENTAL_RASTER_HEXPLANE", "0")
    if mode in ("", "0"):
        return None, 17
    if mode not in ("fused", "separate", "batched", "block_fused"):
        raise ValueError("TACKER_EXPERIMENTAL_RASTER_HEXPLANE must be 0, fused, separate, batched, or block_fused")
    block_mode = mode in ("batched", "block_fused")
    raw = os.environ.get("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA", "1" if block_mode else "17")
    try:
        tasks_per_cta = int(raw)
    except ValueError as error:
        raise ValueError("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA must be an integer") from error
    if not 1 <= tasks_per_cta <= 2**31 - 1:
        raise ValueError("TACKER_RASTER_HEXPLANE_TASKS_PER_CTA must be in [1, INT_MAX]")
    if block_mode and (tasks_per_cta != 1 or _raster_hexplane_mixed_planes() != 12):
        raise ValueError("B/C require TASKS_PER_CTA=1 and MIXED_PLANES=12")
    return mode, tasks_per_cta


def _raster_hexplane_mixed_planes():
    raw = os.environ.get("TACKER_RASTER_HEXPLANE_MIXED_PLANES", "12")
    try:
        count = int(raw)
    except ValueError as error:
        raise ValueError("TACKER_RASTER_HEXPLANE_MIXED_PLANES must be an integer") from error
    if not 1 <= count <= 12:
        raise ValueError("TACKER_RASTER_HEXPLANE_MIXED_PLANES must be in [1,12]")
    return count
