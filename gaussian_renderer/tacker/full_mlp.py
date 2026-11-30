"""Shared deformation MLP weights, Graph tasks and render-state updates."""

import torch

from .contracts import (
    HEAD_MODULES,
    HEAD_ORDER,
)
from .tasks import (
    FullMlpTask,
    _normalise_whole_head_outputs,
    _render_state_from_deltas,
)


def _cache_head_parameters(pc, head_names):
    network = pc._deformation.deformation_net
    weights = []
    biases = []
    for head_name in head_names:
        selected = getattr(network, HEAD_MODULES[head_name])[1]
        weights.append(
            selected.weight.detach().to(dtype=torch.float16).contiguous()
        )
        biases.append(
            selected.bias.detach().to(dtype=torch.float32).contiguous()
        )
    return tuple(weights), tuple(biases)


def _cache_full_mlp_parameters(pc):
    """Pack ABI-v5 parameters once, in its exact device tensor layouts."""

    network = pc._deformation.deformation_net
    backbone = network.feature_out[0]
    backbone_weight = (
        backbone.weight.detach().to(dtype=torch.float32).t().contiguous()
    )
    backbone_bias = backbone.bias.detach().to(dtype=torch.float32).contiguous()

    first_weights, first_biases = _cache_head_parameters(pc, HEAD_ORDER)
    first_weights = torch.stack(first_weights, dim=0).contiguous()
    first_biases = torch.stack(first_biases, dim=0).contiguous()

    tail_weights = []
    tail_biases = []
    for head_name in HEAD_ORDER:
        tail = getattr(network, HEAD_MODULES[head_name])[3]
        tail_weights.append(
            tail.weight.detach().to(dtype=torch.float32).contiguous()
        )
        tail_biases.append(
            tail.bias.detach().to(dtype=torch.float32).contiguous()
        )
    tail_weights = torch.cat(tail_weights, dim=0).contiguous()
    tail_biases = torch.cat(tail_biases, dim=0).contiguous()
    return (
        backbone_weight,
        backbone_bias,
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    )


def _full_mlp_task_from_prefix(
    context,
    cached_parameters,
    prefix_ready,
    deform_features,
    mask,
):
    """Bind captured HexPlane features and cached weights to a frame."""

    (
        backbone_weight,
        backbone_bias,
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    ) = cached_parameters

    point_emb = context.means3D
    return FullMlpTask(
        point_emb=point_emb,
        scales_emb=context.scales,
        rotations_emb=context.rotations,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        mask=mask,
        prefix_ready=prefix_ready,
        deform_features=deform_features,
        backbone_weight=backbone_weight,
        backbone_bias=backbone_bias,
        full_first_weights=first_weights,
        full_first_biases=first_biases,
        full_tail_weights=tail_weights,
        full_tail_biases=tail_biases,
    )


def _validate_full_mlp_prefix_inputs(variant, cached_parameters, network):
    if variant.selected_heads != HEAD_ORDER or variant.worker_groups != 1:
        raise ValueError("full MLP task requires all five heads and one worker group")
    if len(cached_parameters) != 6:
        raise ValueError("cached full MLP parameter tuple must contain six tensors")
    if bool(getattr(network.args, "static_mlp", False)):
        raise RuntimeError("full MLP partition does not support static_mlp masks")


def prepare_full_mlp_graph_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_graph,
    prefix_ready=None,
):
    """Replay one slot-owned HexPlane CUDA Graph and bind its static output."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    network = pc._deformation.deformation_net
    _validate_full_mlp_prefix_inputs(variant, cached_parameters, network)
    with torch.cuda.stream(deform_stream):
        point_emb = context.means3D
        deform_features = prefix_graph.enqueue(
            point_emb[:, :3], context.timestamp[:, :1], deform_stream
        )
        if not bool(getattr(prefix_graph, "deferred_sampling", False)):
            prefix_ready.record(deform_stream)
        if bool(getattr(network.args, "empty_voxel", False)):
            mask = network.empty_voxel(point_emb[:, :3])
        else:
            mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)
    return _full_mlp_task_from_prefix(
        context,
        cached_parameters,
        prefix_ready,
        deform_features,
        mask,
    )


def finish_full_mlp_task(task, pc, head_outputs):
    """Apply residuals to ABI-v5 deltas without re-running any MLP node."""

    outputs = _normalise_whole_head_outputs(task, head_outputs)
    return _render_state_from_deltas(task, pc, outputs)
