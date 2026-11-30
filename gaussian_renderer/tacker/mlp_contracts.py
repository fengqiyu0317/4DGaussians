"""Candidate contracts for the complete deformation MLP and its overlap schedules."""

from copy import deepcopy

from .contracts import (
    DEFORM_MLP_ABI_SHA256,
    DEPLOYMENT_COMPUTE_CAPABILITY,
    DEPLOYMENT_CUDA_ARCH,
    FULL_MLP_ABI_FAMILY,
    FULL_MLP_BACKEND,
    FULL_MLP_MIXED_ABI_MANIFEST,
    FULL_MLP_MIXED_ABI_SHA256,
    FULL_MLP_MIXED_ABI_VERSION,
    FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
    FULL_MLP_OVERLAP_PARTITION_KIND,
    FULL_MLP_PARTITION_KIND,
    HEAD_DELTA_OUTPUTS,
    HEAD_ORDER,
    HEAD_OUTPUT_WIDTHS,
    TackerProfileError,
    _backbone_node,
    _canonical_head_names,
    _full_head_node,
    _require_exact,
    _validate_candidate_resources,
    _validate_deterministic_candidate_contract,
    _validate_phase31_builder_arguments,
)


def full_mlp_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the deterministic Raster + complete deformation-MLP contract."""

    names = _validate_phase31_builder_arguments(
        variant_id, selected_heads, worker_groups, persistent_blocks
    )
    if names != HEAD_ORDER:
        raise ValueError("full MLP partition requires all heads in canonical order")
    if worker_groups != 1:
        raise ValueError("full MLP partition requires worker_groups == 1")
    if backend != FULL_MLP_BACKEND:
        raise ValueError(
            "full MLP backend must be {!r}".format(FULL_MLP_BACKEND)
        )
    return {
        "variant_id": variant_id,
        "execution_mode": "tacker",
        "abi_family": FULL_MLP_ABI_FAMILY,
        "partition": {
            "kind": FULL_MLP_PARTITION_KIND,
            "selected_heads": list(names),
            "worker_groups": 1,
            "backend": backend,
        },
        "fused_nodes": ["raster.render_leaf", _backbone_node()]
        + [_full_head_node(name) for name in names],
        "parallel_nodes": [],
        "suffix_nodes": ["deformation.apply_residuals"],
        "skipped_python_nodes": [_backbone_node()]
        + [_full_head_node(name) for name in names],
        "required_outputs": [
            "raster.color",
            "raster.depth",
            "raster.radii",
        ]
        + [HEAD_DELTA_OUTPUTS[name] for name in names],
        "stream_lifetimes": [
            "deform_features:deform_prefix->mixed_done",
            "full_mlp_parameters:cache_ready->mixed_done",
            "deform_deltas:mixed_done->residual_ready",
            "render_state:residual_ready->raster_done",
        ],
        "backend_named_barriers": [
            {
                "id": 2,
                "participants": 128,
                "purpose": "full_deform_mlp",
            }
        ],
        "backend_shared_scratch_bytes": 14592,
        "cuda_symbol": "tacker_mix_render_deform_mlp_v5",
        "abi_manifest": FULL_MLP_MIXED_ABI_MANIFEST,
        "abi_manifest_sha256": FULL_MLP_MIXED_ABI_SHA256,
        "deform_mlp_abi_manifest_sha256": DEFORM_MLP_ABI_SHA256,
        "tensor_contract": {
            "feature_dtype": "float32",
            "feature_width": 32,
            "backbone_weight_dtype": "float32",
            "backbone_weight_layout": "input_output",
            "first_weight_dtype": "float16",
            "first_bias_dtype": "float32",
            "tail_weight_dtype": "float32",
            "tail_bias_dtype": "float32",
            "output_dtype": "float32",
            "output_widths": [HEAD_OUTPUT_WIDTHS[name] for name in names],
            "head_order": list(names),
        },
        "physical_cta_threads": 384,
        "raster_threads": 256,
        "raster_thread_range_inclusive": [0, 255],
        "raster_named_barrier_id": 1,
        "backend_subgroups": [
            {
                "name": "full_deform_mlp",
                "thread_range_inclusive": [256, 383],
                "threads": 128,
                "named_barrier_ids": [2],
            }
        ],
        "persistent_blocks": persistent_blocks,
        "persistent_blocks_zero_policy": "direct_logical_grid",
        "tile_shape": [16, 16],
        "resources": deepcopy(resources),
        "capability_requirements": {
            "cuda_arch": DEPLOYMENT_CUDA_ARCH,
            "compute_capability": DEPLOYMENT_COMPUTE_CAPABILITY,
            "mixed_render_deform_mlp_abi": FULL_MLP_MIXED_ABI_VERSION,
            "backend_family": FULL_MLP_ABI_FAMILY,
            "deform_mlp_threads": 128,
            "deform_mlp_named_barrier_id": 2,
            "direct_grid_default": True,
        },
        "correctness": {"valid": False},
        "performance": None,
        "diagnostics": None,
    }


def full_mlp_overlap_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the opt-in split-prefix schedule for the unchanged ABI-v5 leaf."""

    candidate = full_mlp_candidate_contract(
        variant_id,
        selected_heads=selected_heads,
        worker_groups=worker_groups,
        persistent_blocks=persistent_blocks,
        resources=resources,
        backend=backend,
    )
    candidate["partition"]["kind"] = FULL_MLP_OVERLAP_PARTITION_KIND
    candidate["parallel_nodes"] = [
        "raster.prepare",
        "deformation.hexplane_prefix",
    ]
    candidate["stream_lifetimes"].append(
        "prepared_raster_state:raster_prepare->raster_done"
    )
    candidate["capability_requirements"][
        "prepared_raster_deform_mlp_overlap"
    ] = True
    return candidate


def full_mlp_overlap_graph_candidate_contract(
    variant_id,
    selected_heads=HEAD_ORDER,
    worker_groups=1,
    persistent_blocks=0,
    resources=None,
    backend=FULL_MLP_BACKEND,
):
    """Build the opt-in two-slot CUDA-Graph HexPlane prefix schedule."""

    candidate = full_mlp_overlap_candidate_contract(
        variant_id,
        selected_heads=selected_heads,
        worker_groups=worker_groups,
        persistent_blocks=persistent_blocks,
        resources=resources,
        backend=backend,
    )
    candidate["partition"]["kind"] = FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
    candidate["prefix_submission"] = {
        "backend": "torch.cuda.CUDAGraph",
        "capture_version": 1,
        "slot_count": 2,
        "static_input_copies": ["xyz", "timestamp"],
        "output_dtype": "float32",
        "output_width": 32,
    }
    candidate["stream_lifetimes"].append(
        "hexplane_graph_state:slot_capture->raster_done"
    )
    return candidate


def _validate_full_mlp_overlap_graph_v2_candidate(candidate):
    section = "candidate {}".format(candidate.get("variant_id", "<unknown>"))
    partition = candidate.get("partition")
    if not isinstance(partition, dict):
        raise TackerProfileError("{}.partition must be an object".format(section))
    _require_exact(
        partition,
        "kind",
        FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
        "{}.partition".format(section),
    )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "{}.partition".format(section)
    )
    try:
        expected = full_mlp_overlap_graph_candidate_contract(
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
