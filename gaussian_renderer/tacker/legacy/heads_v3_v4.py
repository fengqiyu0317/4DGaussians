"""Packed first-linear ABI-v3 and whole-head ABI-v4."""

from copy import deepcopy

import torch

from ... import RenderResult
from ..contracts import (
    DEPLOYMENT_COMPUTE_CAPABILITY,
    DEPLOYMENT_CUDA_ARCH,
    HEAD_DELTA_OUTPUTS,
    HEAD_MODULES,
    HEAD_MULTI_ABI_SHA256,
    HEAD_ORDER,
    HEAD_OUTPUT_WIDTHS,
    PACKED_FIRST_LINEAR_ABI_FAMILY,
    PACKED_FIRST_LINEAR_BACKEND,
    PACKED_FIRST_LINEAR_PARTITION_KIND,
    PACKED_MIXED_ABI_MANIFEST,
    PACKED_MIXED_ABI_SHA256,
    PACKED_MIXED_ABI_VERSION,
    TackerProfileError,
    WHOLE_HEAD_ABI_FAMILY,
    WHOLE_HEAD_BACKEND,
    WHOLE_HEAD_MIXED_ABI_MANIFEST,
    WHOLE_HEAD_MIXED_ABI_SHA256,
    WHOLE_HEAD_MIXED_ABI_VERSION,
    WHOLE_HEAD_PARTITION_KIND,
    _canonical_head_names,
    _first_linear_node,
    _full_head_node,
    _require_exact,
    _suffix_head_nodes,
    _validate_candidate_resources,
    _validate_deterministic_candidate_contract,
    _validate_phase31_builder_arguments,
)
from ..full_mlp import _cache_head_parameters
from .heads_v1_v2 import (
    FusionPartition,
    _prepare_deformation_prefix,
    _run_parallel_deformation_heads,
)
from ..tasks import (
    FusionTask,
    _normalise_whole_head_outputs,
    _render_state_from_deltas,
    _result_from_mixed_heads,
    _validate_head_output,
)


def _phase31_worker_subgroups(worker_groups, whole_head=False):
    subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        barrier_ids = []
        if whole_head:
            barrier_ids = [2 + worker_index, 7]
        subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": barrier_ids,
            }
        )
    return subgroups


def packed_first_linear_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=PACKED_FIRST_LINEAR_BACKEND,
):
    """Build the deterministic C3 shared-input packed-head contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if backend != PACKED_FIRST_LINEAR_BACKEND:
        raise ValueError("packed first-linear backend must be {!r}".format(
            PACKED_FIRST_LINEAR_BACKEND
        ))
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
        "partition": {
            "kind": PACKED_FIRST_LINEAR_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf"]
        + [_first_linear_node(name) for name in names],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in names
        ],
        "suffix_nodes": sum((_suffix_head_nodes(name) for name in names), [])
        + ["deformation.apply_residuals"],
        "skipped_python_nodes": [_first_linear_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "shared_head_input:deform_prefix->mixed_done",
            "packed_head_parameters:cache_ready->mixed_done",
            "packed_head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [],
        "cuda_symbol": "tacker_mix_render_packed_heads_v3",
        "abi_manifest": PACKED_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": PACKED_MIXED_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "weight_dtype": "float16",
            "bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
            "shared_input": True,
            "weight_layout": "packed_head_out_in",
            "bias_layout": "packed_head",
            "output_layout": "packed_head_row_major",
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": _phase31_worker_subgroups(worker_groups),
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_packed_heads_abi": PACKED_MIXED_ABI_VERSION,
            "backend_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def whole_head_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=WHOLE_HEAD_BACKEND,
):
    """Build the deterministic C4 complete-head mixed contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if backend != WHOLE_HEAD_BACKEND:
        raise ValueError(
            "whole-head backend must be {!r}".format(WHOLE_HEAD_BACKEND)
        )
    backend_barriers = [
        {
            "id": 2 + worker_index,
            "participants": 128,
            "purpose": "whole_head_hidden_{}".format(worker_index),
        }
        for worker_index in range(worker_groups)
    ]
    backend_barriers.append(
        {
            "id": 7,
            "participants": 128 * worker_groups,
            "purpose": "whole_head_descriptor_broadcast",
        }
    )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": WHOLE_HEAD_ABI_FAMILY,
        "partition": {
            "kind": WHOLE_HEAD_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf"]
        + [_full_head_node(name) for name in names],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in names
        ],
        "suffix_nodes": ["deformation.apply_residuals"],
        "skipped_python_nodes": [_full_head_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "shared_head_input:deform_prefix->mixed_done",
            "whole_head_parameters:cache_ready->mixed_done",
            "whole_head_outputs:mixed_done->residual_ready",
            "render_state:residual_ready->raster_done",
        ],
        "backend_named_barriers": backend_barriers,
        "backend_shared_scratch_bytes": 512 * worker_groups,
        "cuda_symbol": "tacker_mix_render_whole_heads_v4",
        "abi_manifest": WHOLE_HEAD_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": WHOLE_HEAD_MIXED_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "first_weight_dtype": "float16",
            "first_bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "tail_weight_dtype": "float32",
            "tail_bias_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
            "shared_input": True,
            "output_widths": [HEAD_OUTPUT_WIDTHS[name] for name in names],
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": _phase31_worker_subgroups(
            worker_groups, whole_head=True
        ),
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_whole_heads_abi": WHOLE_HEAD_MIXED_ABI_VERSION,
            "backend_family": WHOLE_HEAD_ABI_FAMILY,
            "shared_scratch_bytes_per_worker_group": 512,
            "named_barriers_per_worker_group": 1,
            "descriptor_named_barrier_id": 7,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def _validate_packed_first_linear_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        PACKED_FIRST_LINEAR_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    expected = packed_first_linear_candidate_contract(
        candidate["variant_id"],
        selected_heads,
        worker_groups=partition.get("worker_groups"),
        persistent_blocks=candidate.get("persistent_blocks"),
        resources=candidate.get("resources"),
        backend=partition.get("backend"),
    )
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _validate_whole_head_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", WHOLE_HEAD_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    expected = whole_head_candidate_contract(
        candidate["variant_id"],
        selected_heads,
        worker_groups=partition.get("worker_groups"),
        persistent_blocks=candidate.get("persistent_blocks"),
        resources=candidate.get("resources"),
        backend=partition.get("backend"),
    )
    _validate_deterministic_candidate_contract(candidate, expected, section)
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def _cache_packed_head_parameters(pc, head_names):
    weights, biases = _cache_head_parameters(pc, head_names)
    return (
        torch.stack(weights, dim=0).contiguous(),
        torch.stack(biases, dim=0).contiguous(),
    )


def _cache_whole_head_parameters(pc, head_names):
    first_weights, first_biases = _cache_head_parameters(pc, head_names)
    network = pc._deformation.deformation_net
    tail_weights = []
    tail_biases = []
    for head_name in head_names:
        tail = getattr(network, HEAD_MODULES[head_name])[3]
        tail_weights.append(
            tail.weight.detach().to(dtype=torch.float32).contiguous()
        )
        tail_biases.append(
            tail.bias.detach().to(dtype=torch.float32).contiguous()
        )
    return (
        tuple(first_weights),
        tuple(first_biases),
        tuple(tail_weights),
        tuple(tail_biases),
    )


def prepare_packed_first_linear_task(
    context,
    pc,
    deform_stream,
    variant,
    packed_head_weights,
    packed_head_biases,
    prefix_ready=None,
):
    """Prepare one C3 task with exactly one shared ``ReLU(hidden)`` input."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    with torch.cuda.stream(deform_stream):
        (
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)
        shared_head_input = getattr(
            network, HEAD_MODULES[variant.selected_heads[0]]
        )[0](hidden).to(dtype=torch.float16).contiguous()
        prefix_ready.record(deform_stream)
        parallel_outputs, executed_python_nodes = _run_parallel_deformation_heads(
            network, hidden, variant.selected_heads
        )

    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=scales_emb,
        rotations_emb=rotations_emb,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=hidden,
        mask=mask,
        head_inputs=(shared_head_input,),
        head_weights=(packed_head_weights,),
        head_biases=(packed_head_biases,),
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _first_linear_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
        head_input=shared_head_input,
        shared_head_input=shared_head_input,
        packed_head_weights=packed_head_weights,
        packed_head_biases=packed_head_biases,
        output_widths=tuple(128 for _name in variant.selected_heads),
    )
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def prepare_whole_head_task(
    context,
    pc,
    deform_stream,
    variant,
    cached_parameters,
    prefix_ready=None,
):
    """Prepare C4 operands while leaving every selected tail to the backend."""

    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    (
        first_weights,
        first_biases,
        tail_weights,
        tail_biases,
    ) = cached_parameters
    expected_count = len(variant.selected_heads)
    if any(
        len(values) != expected_count
        for values in (
            first_weights,
            first_biases,
            tail_weights,
            tail_biases,
        )
    ):
        raise ValueError("cached whole-head parameter count does not match selected heads")

    with torch.cuda.stream(deform_stream):
        (
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)
        shared_head_input = getattr(
            network, HEAD_MODULES[variant.selected_heads[0]]
        )[0](hidden).to(dtype=torch.float16).contiguous()
        whole_head_inputs = tuple(
            shared_head_input for _name in variant.selected_heads
        )
        prefix_ready.record(deform_stream)
        parallel_outputs, executed_python_nodes = _run_parallel_deformation_heads(
            network, hidden, variant.selected_heads
        )

    task = FusionTask(
        context=context,
        variant=variant,
        point_emb=point_emb,
        scales_emb=scales_emb,
        rotations_emb=rotations_emb,
        opacity_emb=context.opacity,
        shs_emb=context.shs,
        hidden=hidden,
        mask=mask,
        head_inputs=whole_head_inputs,
        head_weights=first_weights,
        head_biases=first_biases,
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _full_head_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
        head_input=shared_head_input,
        shared_head_input=shared_head_input,
        whole_head_inputs=whole_head_inputs,
        whole_first_weights=tuple(first_weights),
        whole_first_biases=tuple(first_biases),
        whole_tail_weights=tuple(tail_weights),
        whole_tail_biases=tuple(tail_biases),
        output_widths=tuple(
            HEAD_OUTPUT_WIDTHS[name] for name in variant.selected_heads
        ),
    )
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def _normalise_packed_head_outputs(task, packed_outputs):
    dtype = getattr(packed_outputs, "dtype", None)
    if dtype is not None and str(dtype) not in (
        "float32",
        "float",
        "torch.float32",
    ):
        raise TypeError("mixed packed head outputs must be FP32")
    shape = tuple(getattr(packed_outputs, "shape", ()))
    expected_count = len(task.variant.selected_heads)
    hidden_shape = tuple(getattr(task.hidden, "shape", ()))
    if shape:
        if (
            len(shape) != 3
            or shape[0] != expected_count
            or shape[2] != 128
        ):
            raise ValueError(
                "mixed packed head output must have shape [H, N, 128]"
            )
        if hidden_shape and shape[1] != hidden_shape[0]:
            raise ValueError("mixed packed head output row count changed")
    values = {}
    for index, head_name in enumerate(task.variant.selected_heads):
        value = packed_outputs[index]
        _validate_head_output(task, head_name, value)
        values[head_name] = value
    return values


def finish_packed_first_linear_task(task, pc, packed_outputs):
    """Run only the selected Python tails after one packed C3 output."""

    outputs = _normalise_packed_head_outputs(task, packed_outputs)
    network = pc._deformation.deformation_net
    deltas = dict(task.parallel_outputs)
    for head_name in task.variant.selected_heads:
        deltas[head_name] = getattr(network, HEAD_MODULES[head_name])[2:](
            outputs[head_name]
        )
        task.executed_python_nodes.extend(_suffix_head_nodes(head_name))
    task.mixed_outputs = outputs
    task.packed_head_outputs = packed_outputs
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return _render_state_from_deltas(task, pc, deltas)


def finish_whole_head_task(task, pc, head_outputs):
    """Consume C4 deltas directly; selected tails never run in Python."""

    outputs = _normalise_whole_head_outputs(task, head_outputs)
    deltas = dict(task.parallel_outputs)
    deltas.update(outputs)
    task.mixed_outputs = outputs
    task.whole_head_outputs = outputs
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return _render_state_from_deltas(task, pc, deltas)


def _forward_with_packed_heads(context, state, task, persistent_blocks):
    """Adapter around the C3 shared-input packed mixed binding."""

    method = getattr(context.rasterizer, "forward_with_packed_heads", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_packed_heads is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_input=task.shared_head_input,
        packed_head_weights=task.packed_head_weights,
        packed_head_biases=task.packed_head_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_whole_heads(context, state, task, persistent_blocks):
    """Adapter around the C4 variable-width whole-head mixed binding."""

    method = getattr(context.rasterizer, "forward_with_whole_heads", None)
    if not callable(method):
        raise RuntimeError(
            "GaussianRasterizer.forward_with_whole_heads is unavailable"
        )
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_inputs=task.whole_head_inputs,
        first_weights=task.whole_first_weights,
        first_biases=task.whole_first_biases,
        tail_weights=task.whole_tail_weights,
        tail_biases=task.whole_tail_biases,
        output_widths=task.output_widths,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _result_from_mixed_packed_heads(context, mixed_outputs):
    if not isinstance(mixed_outputs, (list, tuple)) or len(mixed_outputs) != 4:
        raise RuntimeError("mixed packed binding returned an invalid result")
    image, radii, depth, packed_outputs = mixed_outputs
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, packed_outputs


class PackedFirstLinearPartition(FusionPartition):
    """C3 partition using one shared input and stacked parameter storage."""

    def cache_parameters(self, pc):
        return _cache_packed_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        return tuple(cached)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        packed_weights, packed_biases = cached
        return prepare_packed_first_linear_task(
            context,
            pc,
            deform_stream,
            self.variant,
            packed_weights,
            packed_biases,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_packed_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_packed_heads(context, mixed_outputs)

    def finish(self, task, pc, packed_outputs):
        return finish_packed_first_linear_task(task, pc, packed_outputs)


class WholeHeadPartition(FusionPartition):
    """C4 partition whose selected first-linear and tail execute physically."""

    def cache_parameters(self, pc):
        return _cache_whole_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        values = []
        for group in cached:
            values.extend(group)
        return tuple(values)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        return prepare_whole_head_task(
            context,
            pc,
            deform_stream,
            self.variant,
            cached,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_whole_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(
            context, mixed_outputs, len(self.variant.selected_heads)
        )

    def finish(self, task, pc, head_outputs):
        return finish_whole_head_task(task, pc, head_outputs)
