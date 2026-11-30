"""Eager ABI-v5 full-MLP execution and validation of its historical candidates."""

import torch

from ..contracts import (
    FULL_MLP_OVERLAP_PARTITION_KIND,
    FULL_MLP_PARTITION_KIND,
    TackerProfileError,
    _canonical_head_names,
    _require_exact,
    _validate_candidate_resources,
    _validate_deterministic_candidate_contract,
)
from ..full_mlp import (
    FullMlpPartitionMixin,
    _full_mlp_task_from_prefix,
    _validate_full_mlp_prefix_inputs,
)
from ..mlp_contracts import (
    full_mlp_candidate_contract,
    full_mlp_overlap_candidate_contract,
)
from .heads_v1_v2 import FusionPartition


def _validate_full_mlp_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", FULL_MLP_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_candidate_contract(
            candidate["variant_id"],
            selected_heads,
            worker_groups=partition.get("worker_groups"),
            persistent_blocks=candidate.get("persistent_blocks"),
            resources=candidate.get("resources"),
            backend=partition.get("backend"),
        )
    except ValueError as error:
        raise TackerProfileError("{}: {}".format(section, error))
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_full_mlp_overlap_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        FULL_MLP_OVERLAP_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_overlap_candidate_contract(
            candidate["variant_id"],
            selected_heads,
            worker_groups=partition.get("worker_groups"),
            persistent_blocks=candidate.get("persistent_blocks"),
            resources=candidate.get("resources"),
            backend=partition.get("backend"),
        )
    except ValueError as error:
        raise TackerProfileError("{}: {}".format(section, error))
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def prepare_full_mlp_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_ready=None,
):
    """Produce only HexPlane features; ABI v5 owns backbone and all heads."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)

    network = pc._deformation.deformation_net
    _validate_full_mlp_prefix_inputs(variant, cached_parameters, network)
    with torch.cuda.stream(deform_stream):
        point_emb = context.means3D
        deform_features = network.grid(
            point_emb[:, :3], context.timestamp[:, :1]
        ).to(dtype=torch.float32).contiguous()
        # Raster only consumes the feature tensor.  Record its dependency edge
        # before mask work so an optional empty-voxel branch can overlap the
        # physical mixed launch on the other stream.
        prefix_ready.record(deform_stream)

        if bool(getattr(network.args, "empty_voxel", False)):
            mask = network.empty_voxel(point_emb[:, :3])
        else:
            mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)

    return _full_mlp_task_from_prefix(
        context,
        variant,
        cached_parameters,
        prefix_ready,
        deform_features,
        mask,
    )


def _forward_with_deform_mlp(context, state, task, persistent_blocks):
    """Adapter around the ABI-v5 Raster + complete deformation MLP binding."""

    method = getattr(context.rasterizer, "forward_with_deform_mlp", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_deform_mlp is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        deform_features=task.deform_features,
        backbone_weight=task.backbone_weight,
        backbone_bias=task.backbone_bias,
        first_weights=task.full_first_weights,
        first_biases=task.full_first_biases,
        tail_weights=task.full_tail_weights,
        tail_biases=task.full_tail_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        persistent_blocks=persistent_blocks,
    )


class FullMlpPartition(FullMlpPartitionMixin, FusionPartition):
    """ABI-v5 eager partition for the full deformation MLP."""

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        return prepare_full_mlp_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_deform_mlp(
            context, state, task, self.variant.persistent_blocks
        )
