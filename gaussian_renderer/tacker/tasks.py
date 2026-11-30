"""Shared deformation task, output conversion and tensor stream lifetimes."""

from dataclasses import dataclass, fields

from .. import GaussianRenderState, RenderResult
from .contracts import HEAD_ORDER, HEAD_OUTPUT_WIDTHS


def _record_tensor_stream(value, stream):
    if bool(getattr(value, "is_cuda", False)) and callable(
        getattr(value, "record_stream", None)
    ):
        value.record_stream(stream)


@dataclass(frozen=True)
class FusionVariant:
    """Validated physical partition selected by an offline profile."""

    variant_id: str
    selected_heads: tuple
    worker_groups: int
    persistent_blocks: int
    abi_version: int
    cuda_symbol: str
    physical_cta_threads: int
    family: str


def _record_stream_tree(value, stream):
    if isinstance(value, dict):
        for item in value.values():
            _record_stream_tree(item, stream)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _record_stream_tree(item, stream)
        return
    _record_tensor_stream(value, stream)


@dataclass
class FullMlpTask:
    """Tensors consumed by the Graph prefix, mixed leaf and residual update."""

    point_emb: object
    scales_emb: object
    rotations_emb: object
    opacity_emb: object
    shs_emb: object
    mask: object
    prefix_ready: object
    deform_features: object
    backbone_weight: object
    backbone_bias: object
    full_first_weights: object
    full_first_biases: object
    full_tail_weights: object
    full_tail_biases: object

    def record_stream(self, stream):
        for field in fields(self):
            _record_stream_tree(getattr(self, field.name), stream)


def _batch_quaternion_multiply(left, right):
    from utils.graphics_utils import batch_quaternion_multiply

    return batch_quaternion_multiply(left, right)


def _normalise_head_outputs(head_outputs):
    if isinstance(head_outputs, dict):
        if set(head_outputs) != set(HEAD_ORDER):
            raise ValueError("mixed head output names do not match selected heads")
        return {name: head_outputs[name] for name in HEAD_ORDER}
    if not isinstance(head_outputs, (list, tuple)):
        raise TypeError("mixed head outputs must be a sequence")
    values = tuple(head_outputs)
    if len(values) != len(HEAD_ORDER):
        raise ValueError("mixed head output count does not match selected heads")
    return dict(zip(HEAD_ORDER, values))


def _validate_head_output(task, head_name, value, output_width):
    dtype = getattr(value, "dtype", None)
    if dtype is not None and str(dtype) not in (
        "float32",
        "float",
        "torch.float32",
    ):
        raise TypeError("mixed {} head output must be FP32".format(head_name))
    shape = tuple(getattr(value, "shape", ()))
    if shape and (len(shape) != 2 or shape[1] != output_width):
        raise ValueError(
            "mixed {} head output must have shape [N, {}]".format(
                head_name, output_width
            )
        )
    hidden_shape = tuple(getattr(task.deform_features, "shape", ()))
    if shape and hidden_shape and shape[0] != hidden_shape[0]:
        raise ValueError("mixed head output row count changed")


def _normalise_whole_head_outputs(task, head_outputs):
    outputs = _normalise_head_outputs(head_outputs)
    for head_name in HEAD_ORDER:
        _validate_head_output(
            task, head_name, outputs[head_name], HEAD_OUTPUT_WIDTHS[head_name]
        )
    return outputs


def _render_state_from_deltas(task, pc, deltas):
    """Apply the original deformation residual rules to unique head deltas."""

    network = pc._deformation.deformation_net
    args = network.args

    if bool(getattr(args, "no_dx", False)):
        pts = task.point_emb[:, :3]
    else:
        pts = task.point_emb[:, :3] * task.mask + deltas["pos"]

    if bool(getattr(args, "no_ds", False)):
        scales = task.scales_emb[:, :3]
    else:
        scales = task.scales_emb[:, :3] * task.mask + deltas["scales"]

    if bool(getattr(args, "no_dr", False)):
        rotations = task.rotations_emb[:, :4]
    else:
        if bool(getattr(args, "apply_rotation", False)):
            rotations = _batch_quaternion_multiply(
                task.rotations_emb, deltas["rotations"]
            )
        else:
            rotations = task.rotations_emb[:, :4] + deltas["rotations"]

    if bool(getattr(args, "no_do", False)):
        opacity = task.opacity_emb[:, :1]
    else:
        opacity = task.opacity_emb[:, :1] * task.mask + deltas["opacity"]

    if bool(getattr(args, "no_dshs", False)):
        shs = task.shs_emb
    else:
        dshs = deltas["shs"].reshape([task.shs_emb.shape[0], 16, 3])
        shs = task.shs_emb * task.mask.unsqueeze(-1) + dshs

    return GaussianRenderState(
        means3D=pts,
        scales=pc.scaling_activation(scales),
        rotations=pc.rotation_activation(rotations),
        opacities=pc.opacity_activation(opacity),
        shs=shs,
    )


def _result_from_mixed_heads(context, mixed_outputs):
    if not isinstance(mixed_outputs, (list, tuple)) or len(mixed_outputs) != 4:
        raise RuntimeError("mixed full MLP binding returned an invalid result")
    image, radii, depth, head_outputs = mixed_outputs
    if not isinstance(head_outputs, (tuple, list)) or len(head_outputs) != len(HEAD_ORDER):
        raise RuntimeError("mixed full MLP binding returned the wrong head count")
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, head_outputs
