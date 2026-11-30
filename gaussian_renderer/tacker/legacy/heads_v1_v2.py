"""Position-head ABI-v1 and multi-head first-linear ABI-v2."""

from copy import deepcopy

import torch

from ... import RenderResult
from ..contracts import (
    DEPLOYMENT_COMPUTE_CAPABILITY,
    DEPLOYMENT_CUDA_ARCH,
    FIRST_LINEAR_PARTITION_KIND,
    HEAD_DELTA_OUTPUTS,
    HEAD_DISABLE_FLAGS,
    HEAD_MODULES,
    HEAD_MULTI_ABI_SHA256,
    HEAD_ORDER,
    LEGACY_VARIANT_ID,
    MIXED_ABI_SHA256,
    MIXED_MULTI_ABI_SHA256,
    MIXED_MULTI_ABI_VERSION,
    PAIR_KEY,
    TackerProfileError,
    _canonical_head_names,
    _first_linear_node,
    _full_head_node,
    _require_exact,
    _suffix_head_nodes,
    _validate_candidate_resources,
)
from ..full_mlp import _cache_head_parameters
from ..tasks import (
    FusionTask,
    FusionVariant,
    Partition,
    _normalise_head_outputs,
    _render_state_from_deltas,
    _result_from_mixed_heads,
    _validate_head_output,
)


def _poc_fre(input_data, poc_buf):
    """Exact local copy of ``scene.deformation.poc_fre``."""

    input_data_emb = (input_data.unsqueeze(-1) * poc_buf).flatten(-2)
    input_data_sin = input_data_emb.sin()
    input_data_cos = input_data_emb.cos()
    return torch.cat([input_data, input_data_sin, input_data_cos], -1)


def _validate_pos_l1_v2_candidate(candidate):
    """Validate the position-head candidate retained in schema-v2 profiles."""

    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    expected = {
        "execution_mode": "tacker",
        "pair_key": PAIR_KEY,
        "cuda_symbol": "tacker_mix_render_head_v1",
        "abi_manifest_sha256": MIXED_ABI_SHA256,
        "physical_cta_threads": 384,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "persistent_blocks": candidate.get("persistent_blocks"),
    }
    for key, value in expected.items():
        _require_exact(candidate, key, value, section)
    persistent_blocks = candidate.get("persistent_blocks")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise TackerProfileError(
            "{}.persistent_blocks must be an int >= 0".format(section)
        )
    fused_nodes = candidate.get("fused_nodes")
    if fused_nodes != [
        "raster.render_leaf",
        "deformation.pos_deform[1].linear_128x128",
    ]:
        raise TackerProfileError("{}.fused_nodes changed".format(section))
    task_graph = {
        "parallel_nodes": [
            "deformation.scales_deform",
            "deformation.rotations_deform",
            "deformation.opacity_deform",
            "deformation.shs_deform",
        ],
        "suffix_nodes": [
            "deformation.pos_deform[2]",
            "deformation.pos_deform[3]",
            "deformation.apply_residuals",
        ],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
            "deformation.pos_delta",
        ],
    }
    for key, value in task_graph.items():
        _require_exact(candidate, key, value, section)
    subgroups = candidate.get("backend_subgroups")
    if subgroups != [
        {
            "name": "pos_deform_l1",
            "thread_range_inclusive": [256, 383],
            "threads": 128,
            "named_barrier_ids": [],
        }
    ]:
        raise TackerProfileError("{}.backend_subgroups changed".format(section))
    tensor_contract = candidate.get("tensor_contract")
    if not isinstance(tensor_contract, dict):
        raise TackerProfileError("{}.tensor_contract must be an object".format(section))
    expected_dtypes = {
        "input_dtype": "float16",
        "weight_dtype": "float16",
        "bias_dtype": "float32",
        "accumulation_dtype": "float32",
        "output_dtype": "float32",
    }
    for key, value in expected_dtypes.items():
        _require_exact(tensor_contract, key, value, "{}.tensor_contract".format(section))
    capability = candidate.get("capability_requirements")
    if not isinstance(capability, dict):
        raise TackerProfileError(
            "{}.capability_requirements must be an object".format(section)
        )
    _require_exact(capability, "cuda_arch", DEPLOYMENT_CUDA_ARCH, "{}.capability_requirements".format(section))
    _require_exact(capability, "compute_capability", DEPLOYMENT_COMPUTE_CAPABILITY, "{}.capability_requirements".format(section))
    _require_exact(candidate, "tile_shape", [16, 16], section)
    _validate_candidate_resources(candidate, section)


def _validate_first_linear_v2_candidate(candidate):
    """Validate the generic C1/C2 first-linear mixed ABI contract."""

    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition, "kind", FIRST_LINEAR_PARTITION_KIND, "{}.partition".format(section)
    )
    selected_heads = _canonical_head_names(partition.get("selected_heads"), "{}.partition".format(section))
    worker_groups = partition.get("worker_groups")
    if (
        type(worker_groups) is not int
        or worker_groups < 1
        or worker_groups > len(selected_heads)
        or worker_groups > len(HEAD_ORDER)
    ):
        raise TackerProfileError(
            "{}.partition.worker_groups must be in [1, selected head count]"
            .format(section)
        )

    expected = {
        "execution_mode": "tacker",
        "cuda_symbol": "tacker_mix_render_heads_v2",
        "abi_manifest_sha256": MIXED_MULTI_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "persistent_blocks": candidate.get("persistent_blocks"),
        "fused_nodes": ["raster.render_leaf"]
        + [_first_linear_node(name) for name in selected_heads],
        "parallel_nodes": [
            _full_head_node(name) for name in HEAD_ORDER if name not in selected_heads
        ],
        "suffix_nodes": sum(
            (_suffix_head_nodes(name) for name in selected_heads), []
        )
        + ["deformation.apply_residuals"],
        "skipped_python_nodes": [
            _first_linear_node(name) for name in selected_heads
        ],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in HEAD_ORDER],
        "stream_lifetimes": [
            "head_inputs:deform_prefix->mixed_done",
            "head_parameters:cache_ready->mixed_done",
            "head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128 * worker_groups,
                "purpose": "head_descriptor_broadcast",
            }
        ],
        "tile_shape": [16, 16],
    }
    for key, value in expected.items():
        _require_exact(candidate, key, value, section)

    persistent_blocks = candidate.get("persistent_blocks")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise TackerProfileError(
            "{}.persistent_blocks must be an int >= 0".format(section)
        )
    expected_subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        expected_subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        )
    _require_exact(candidate, "backend_subgroups", expected_subgroups, section)

    tensor_contract = candidate.get("tensor_contract")
    if not isinstance(tensor_contract, dict):
        raise TackerProfileError("{}.tensor_contract must be an object".format(section))
    expected_dtypes = {
        "input_dtype": "float16",
        "weight_dtype": "float16",
        "bias_dtype": "float32",
        "accumulation_dtype": "float32",
        "output_dtype": "float32",
        "features": 128,
        "max_heads": 5,
    }
    for key, value in expected_dtypes.items():
        _require_exact(
            tensor_contract, key, value, "{}.tensor_contract".format(section)
        )

    capability = candidate.get("capability_requirements")
    if not isinstance(capability, dict):
        raise TackerProfileError(
            "{}.capability_requirements must be an object".format(section)
        )
    capability_section = "{}.capability_requirements".format(section)
    _require_exact(capability, "cuda_arch", DEPLOYMENT_CUDA_ARCH, capability_section)
    _require_exact(capability, "compute_capability", DEPLOYMENT_COMPUTE_CAPABILITY, capability_section)
    _require_exact(
        capability, "mixed_render_heads_abi", MIXED_MULTI_ABI_VERSION, capability_section
    )
    _validate_candidate_resources(
        candidate,
        section,
        require_measured=bool(candidate.get("correctness", {}).get("valid")),
    )


def first_linear_candidate_contract(
    variant_id,
    selected_heads,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
):
    """Build the deterministic structural half of a C1/C2 candidate.

    Offline qualification fills correctness, performance, diagnostics, and
    measured resources before deployment.  Keeping contract generation here
    prevents the tuner and runtime validator from drifting apart.
    """

    if not isinstance(variant_id, str) or not variant_id:
        raise ValueError("variant_id must be a non-empty string")
    names = _canonical_head_names(list(selected_heads), "candidate.partition")
    if (
        type(worker_groups) is not int
        or worker_groups < 1
        or worker_groups > len(names)
    ):
        raise ValueError("worker_groups must be in [1, selected head count]")
    if type(persistent_blocks) is not int or persistent_blocks < 0:
        raise ValueError("persistent_blocks must be an int >= 0")
    subgroups = []
    for worker_index in range(worker_groups):
        begin = 256 + 128 * worker_index
        subgroups.append(
            {
                "name": "head_worker_{}".format(worker_index),
                "thread_range_inclusive": [begin, begin + 127],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "partition": {
            "kind": FIRST_LINEAR_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": worker_groups,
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
            "head_inputs:deform_prefix->mixed_done",
            "head_parameters:cache_ready->mixed_done",
            "head_outputs:mixed_done->suffix_ready",
            "render_state:suffix_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128 * worker_groups,
                "purpose": "head_descriptor_broadcast",
            }
        ],
        "cuda_symbol": "tacker_mix_render_heads_v2",
        "abi_manifest_sha256": MIXED_MULTI_ABI_SHA256,
        "head_abi_manifest_sha256": HEAD_MULTI_ABI_SHA256,
        "tensor_contract": {
            "input_dtype": "float16",
            "weight_dtype": "float16",
            "bias_dtype": "float32",
            "accumulation_dtype": "float32",
            "output_dtype": "float32",
            "features": 128,
            "max_heads": 5,
        },
        "physical_cta_threads": 256 + 128 * worker_groups,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": subgroups,
        "persistent_blocks": persistent_blocks,
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_heads_abi": MIXED_MULTI_ABI_VERSION,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def _cache_pos_head_parameters(pc):
    weights, biases = _cache_head_parameters(pc, ("pos",))
    return weights[0], biases[0]


def _prepare_deformation_prefix(context, pc):
    deformation = pc._deformation
    network = deformation.deformation_net
    point_emb = _poc_fre(context.means3D, deformation.pos_poc)
    scales_emb = _poc_fre(context.scales, deformation.rotation_scaling_poc)
    rotations_emb = _poc_fre(
        context.rotations, deformation.rotation_scaling_poc
    )
    hidden = network.query_time(
        point_emb,
        scales_emb,
        rotations_emb,
        None,
        context.timestamp,
    )

    args = network.args
    if bool(getattr(args, "static_mlp", False)):
        mask = network.static_mlp(hidden)
    elif bool(getattr(args, "empty_voxel", False)):
        mask = network.empty_voxel(point_emb[:, :3])
    else:
        mask = torch.ones_like(context.opacity[:, 0]).unsqueeze(-1)
    return (
        network,
        point_emb,
        scales_emb,
        rotations_emb,
        hidden,
        mask,
    )


def _run_parallel_deformation_heads(network, hidden, selected_heads):
    parallel_outputs = {}
    executed_python_nodes = []
    args = network.args
    for head_name in HEAD_ORDER:
        if head_name in selected_heads:
            continue
        if bool(getattr(args, HEAD_DISABLE_FLAGS[head_name], False)):
            parallel_outputs[head_name] = None
            continue
        parallel_outputs[head_name] = getattr(
            network, HEAD_MODULES[head_name]
        )(hidden)
        executed_python_nodes.append(_full_head_node(head_name))
    return parallel_outputs, executed_python_nodes


def prepare_fusion_task(
    context,
    pc,
    deform_stream,
    variant,
    head_weights=None,
    head_biases=None,
    prefix_ready=None,
):
    """Enqueue a candidate's real prefix and all independent Python heads.

    The event is recorded after every selected input has been materialized and
    before any non-selected head is submitted.  This is the exact dependency
    edge consumed by the physical Raster stream.
    """

    if not isinstance(variant, FusionVariant):
        from ..registry import fusion_variant_from_candidate

        variant = fusion_variant_from_candidate(variant)
    if prefix_ready is None:
        prefix_ready = torch.cuda.Event(blocking=False)
    if head_weights is None or head_biases is None:
        head_weights, head_biases = _cache_head_parameters(
            pc, variant.selected_heads
        )
    if len(head_weights) != len(variant.selected_heads) or len(head_biases) != len(
        variant.selected_heads
    ):
        raise ValueError("cached head parameter count does not match selected heads")

    with torch.cuda.stream(deform_stream):
        (
            network,
            point_emb,
            scales_emb,
            rotations_emb,
            hidden,
            mask,
        ) = _prepare_deformation_prefix(context, pc)

        head_inputs = []
        for head_name in variant.selected_heads:
            head = getattr(network, HEAD_MODULES[head_name])
            # head[1] is intentionally skipped here and in finish_fusion_task.
            head_inputs.append(
                head[0](hidden).to(dtype=torch.float16).contiguous()
            )
        head_inputs = tuple(head_inputs)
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
        head_inputs=head_inputs,
        head_weights=tuple(head_weights),
        head_biases=tuple(head_biases),
        parallel_outputs=parallel_outputs,
        prefix_ready=prefix_ready,
        skipped_python_nodes=tuple(
            _first_linear_node(name) for name in variant.selected_heads
        ),
        executed_python_nodes=executed_python_nodes,
    )
    if len(head_inputs) == 1:
        task.head_input = head_inputs[0]
        task.head_weight = head_weights[0]
        task.head_bias = head_biases[0]
    task.scale_delta = parallel_outputs.get("scales")
    task.rotation_delta = parallel_outputs.get("rotations")
    task.opacity_delta = parallel_outputs.get("opacity")
    task.shs_delta = parallel_outputs.get("shs")
    task.assert_selected_nodes_not_executed_by_python()
    return task


def prepare_pos_head_task(
    context,
    pc,
    deform_stream,
    head_weight=None,
    head_bias=None,
    prefix_ready=None,
):
    """Compatibility wrapper for the Phase-1 positional-head partition."""

    if head_weight is None or head_bias is None:
        head_weight, head_bias = _cache_pos_head_parameters(pc)
    variant = FusionVariant(
        variant_id=LEGACY_VARIANT_ID,
        selected_heads=("pos",),
        worker_groups=1,
        persistent_blocks=0,
        abi_version=1,
        cuda_symbol="tacker_mix_render_head_v1",
        physical_cta_threads=384,
        legacy_pos_l1=True,
    )
    return prepare_fusion_task(
        context,
        pc,
        deform_stream,
        variant,
        head_weights=(head_weight,),
        head_biases=(head_bias,),
        prefix_ready=prefix_ready,
    )


def finish_fusion_task(task, pc, head_outputs):
    """Consume all physical outputs and construct one unique render state."""

    outputs = _normalise_head_outputs(task, head_outputs)
    network = pc._deformation.deformation_net
    deltas = dict(task.parallel_outputs)
    for head_name in task.variant.selected_heads:
        value = outputs[head_name]
        _validate_head_output(task, head_name, value)
        head = getattr(network, HEAD_MODULES[head_name])
        deltas[head_name] = head[2:](value)
        task.executed_python_nodes.extend(_suffix_head_nodes(head_name))

    task.mixed_outputs = outputs
    if len(outputs) == 1:
        task.head_output = outputs[task.variant.selected_heads[0]]
    task.scale_delta = deltas.get("scales")
    task.rotation_delta = deltas.get("rotations")
    task.opacity_delta = deltas.get("opacity")
    task.shs_delta = deltas.get("shs")
    task.assert_selected_nodes_not_executed_by_python()

    return _render_state_from_deltas(task, pc, deltas)


def finish_pos_head_task(task, pc, head_output):
    """Compatibility wrapper for the Phase-1 positional-head suffix."""

    return finish_fusion_task(task, pc, head_output)


def _forward_with_head(context, state, task, persistent_blocks):
    """Small adapter around the fixed physical binding API."""

    return context.rasterizer.forward_with_head(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_input=task.head_input,
        head_weight=task.head_weight,
        head_bias=task.head_bias,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        persistent_blocks=persistent_blocks,
    )


def _forward_with_heads(context, state, task, persistent_blocks):
    """Adapter around the schema-v2 sequence-based mixed binding."""

    method = getattr(context.rasterizer, "forward_with_heads", None)
    if not callable(method):
        raise RuntimeError("GaussianRasterizer.forward_with_heads is unavailable")
    return method(
        means3D=state.means3D,
        means2D=context.means2D,
        opacities=state.opacities,
        head_inputs=task.head_inputs,
        head_weights=task.head_weights,
        head_biases=task.head_biases,
        shs=state.shs,
        colors_precomp=context.colors_precomp,
        scales=state.scales,
        rotations=state.rotations,
        cov3D_precomp=context.cov3D_precomp,
        worker_groups=task.variant.worker_groups,
        persistent_blocks=persistent_blocks,
    )


def _result_from_mixed(context, mixed_outputs):
    image, radii, depth, head_output = mixed_outputs
    result = RenderResult(
        render=image,
        viewspace_points=context.screenspace_points,
        visibility_filter=radii > 0,
        radii=radii,
        depth=depth,
    )
    return result, head_output


class FusionPartition(Partition):
    """Candidate interface used by the two-slot scheduler."""

    def cache_parameters(self, pc):
        return _cache_head_parameters(pc, self.variant.selected_heads)

    def cached_tensors(self, cached):
        weights, biases = cached
        return tuple(weights) + tuple(biases)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        weights, biases = cached
        return prepare_fusion_task(
            context,
            pc,
            deform_stream,
            self.variant,
            head_weights=weights,
            head_biases=biases,
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_heads(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed_heads(
            context, mixed_outputs, len(self.variant.selected_heads)
        )

    def finish(self, task, pc, head_outputs):
        return finish_fusion_task(task, pc, head_outputs)


class LegacyPosFusionPartition(FusionPartition):
    """Adapter preserving the sealed v1 ABI without leaking it into slots."""

    def cache_parameters(self, pc):
        weight, bias = _cache_pos_head_parameters(pc)
        return (weight,), (bias,)

    def prepare(self, context, pc, deform_stream, cached, prefix_ready):
        weights, biases = cached
        return prepare_pos_head_task(
            context,
            pc,
            deform_stream,
            head_weight=weights[0],
            head_bias=biases[0],
            prefix_ready=prefix_ready,
        )

    def launch_mixed(self, context, state, task):
        return _forward_with_head(
            context, state, task, self.variant.persistent_blocks
        )

    def result_from_mixed(self, context, mixed_outputs):
        return _result_from_mixed(context, mixed_outputs)

    def finish(self, task, pc, head_output):
        return finish_pos_head_task(task, pc, head_output)
