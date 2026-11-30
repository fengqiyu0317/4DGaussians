"""Submit the native v13 ABI-v12 Raster remainder and retained alternative kernels."""

from pathlib import Path
import json
import os

import diff_gaussian_rasterization as rasterizer_module
import torch

from .legacy import tensor_tail as legacy_tensor_tail


_BALANCED_LARGE_DEFORM_GRID = getattr(
    getattr(rasterizer_module, "_C", None), "tacker_balanced_large_deform_grid", False
)


def _split_raster_v12_enabled():
    return os.environ.get("TACKER_EXPERIMENTAL_MIXED_TENSOR_TAIL_V12") == "1"


def _forward_prepared_with_deform_mlp(
    context, prepared_raster, task, persistent_blocks, raster_start=None
):
    """Dispatch the prepared mixed launch to the selected tensor-tail ABI or ABI-v5."""

    split_raster = _split_raster_v12_enabled()
    if split_raster:
        method_name = "render_prepared_with_deform_mlp_tensor_tail_split_raster_overlap"
        abi_name = "ABI-v12"
    else:
        method_name, abi_name = legacy_tensor_tail.selected_tensor_tail_method()
        if method_name is None:
            return legacy_tensor_tail.forward_prepared_v5(
                context, prepared_raster, task, persistent_blocks
            )

    method = getattr(context.rasterizer, method_name, None)
    if not callable(method):
        raise RuntimeError(
            f"experimental mixed Tensor-tail {abi_name} method is unavailable"
        )
    # Older balanced kernels assign at most two Deform tiles per Raster CTA.
    # A positive v12 prepass already forces a smaller, grid-stride launch.
    if not _BALANCED_LARGE_DEFORM_GRID and (
        abi_name in ("ABI-v9", "ABI-v10", "ABI-v11") or (split_raster and raster_start == 0)
    ):
        settings = context.rasterizer.raster_settings
        tiles = ((settings.image_width + 15) // 16) * ((settings.image_height + 15) // 16)
        deform_tiles = (task.deform_features.shape[0] + 15) // 16
        needs_stride = deform_tiles > 2 * tiles or (abi_name == "ABI-v11" and deform_tiles == 2 * tiles)
        if (needs_stride and (persistent_blocks == 0 or persistent_blocks >= tiles)
                and prepared_raster.radii.numel()):
            raise RuntimeError("rebuild the rasterizer extension for this Raster/Deform tile ratio")

    from tacker_4dgs_head import pack_deform_tail_weights_v3

    packed_tail_weights = pack_deform_tail_weights_v3(
        task.full_tail_weights
    )
    arguments = dict(
        prepared=prepared_raster,
        deform_features=task.deform_features,
        backbone_weight=task.backbone_weight,
        backbone_bias=task.backbone_bias,
        first_weights=task.full_first_weights,
        first_biases=task.full_first_biases,
        packed_tail_weights=packed_tail_weights,
        tail_biases=task.full_tail_biases,
        persistent_blocks=persistent_blocks,
    )
    if split_raster:
        if raster_start is None:
            raise RuntimeError(
                "ABI-v12 mixed remainder requires a Raster split tile"
            )
        arguments["raster_start"] = raster_start
    if any(key in os.environ for key in legacy_tensor_tail.SUBGROUP_DIAGNOSTIC_OPTIONS):
        legacy_tensor_tail.profile_subgroups(context, prepared_raster, task, arguments)
    # Always execute the qualified production path after a diagnostic solo
    # launch, so disabled subgroup outputs can never escape into rendering.
    leaf_timing_path = os.environ.get("TACKER_PROFILE_MIXED_LEAF_JSONL")
    if leaf_timing_path:
        leaf_start = torch.cuda.Event(enable_timing=True)
        leaf_end = torch.cuda.Event(enable_timing=True)
        leaf_start.record()
        result = method(**arguments)
        leaf_end.record()
        leaf_end.synchronize()
        target = Path(leaf_timing_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "kind": "mixed_production_leaf_cuda_event",
            "abi": abi_name,
            "kernel_elapsed_ms": leaf_start.elapsed_time(leaf_end),
            "raster_logical_blocks": (
                (int(context.rasterizer.raster_settings.image_width) + 15)
                // 16
            )
            * (
                (int(context.rasterizer.raster_settings.image_height) + 15)
                // 16
            ),
            "deform_logical_blocks": (
                int(task.deform_features.shape[0]) + 15
            )
            // 16,
        }
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return result
    return method(**arguments)
