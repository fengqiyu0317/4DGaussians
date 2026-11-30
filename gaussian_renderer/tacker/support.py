"""Check model, rasterizer and GPU capabilities before running a fusion variant."""

import torch
import diff_gaussian_rasterization as _rasterizer_module

from .. import GaussianRasterizer
from .contracts import (
    FIRST_LINEAR_ABI_FAMILY,
    FIRST_LINEAR_BACKEND,
    FULL_MLP_ABI_FAMILY,
    FULL_MLP_BACKEND,
    FULL_MLP_MIXED_ABI_VERSION,
    FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
    FULL_MLP_OVERLAP_PARTITION_KIND,
    HEAD_ABI_SHA256,
    HEAD_DISABLE_FLAGS,
    MIXED_ABI_SHA256,
    MIXED_MULTI_ABI_VERSION,
    PACKED_FIRST_LINEAR_ABI_FAMILY,
    PACKED_FIRST_LINEAR_BACKEND,
    PACKED_MIXED_ABI_VERSION,
    PROFILE_SCHEMA_VERSION,
    TackerProfileError,
    WHOLE_HEAD_ABI_FAMILY,
    WHOLE_HEAD_BACKEND,
    WHOLE_HEAD_MIXED_ABI_VERSION,
    _is_finite_number,
)
from .profiles import (
    selected_tacker_candidate,
    tacker_profile_admission_reason,
    validate_tacker_profile,
)
from .registry import fusion_variant_from_candidate


def _capability_value(capabilities, name, default=None):
    if isinstance(capabilities, dict):
        return capabilities.get(name, default)
    return getattr(capabilities, name, default)


def _capability_matches(actual, expected):
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    return actual == expected


def _query_rasterizer_capabilities():
    provider = getattr(_rasterizer_module, "tacker_capabilities", None)
    if provider is None:
        backend = getattr(_rasterizer_module, "_C", None)
        provider = getattr(backend, "tacker_capabilities", None)
    if provider is None:
        raise RuntimeError("rasterizer has no Tacker capability query")
    return provider() if callable(provider) else provider


def _runtime_resource_mapping(value):
    if isinstance(value, dict):
        resources = dict(value)
    else:
        try:
            resources = dict(value)
        except Exception:
            raise RuntimeError("rasterizer resource query returned a non-object")

    aliases = {
        "block_threads": ("block_threads", "physical_threads"),
        "static_shared_memory_bytes": (
            "static_shared_memory_bytes",
            "static_shared_bytes",
        ),
        "max_threads_per_block": (
            "max_threads_per_block",
            "kernel_max_threads_per_block",
        ),
        "active_blocks_per_sm": (
            "active_blocks_per_sm",
            "active_blocks_per_multiprocessor",
        ),
    }
    for target, sources in aliases.items():
        for source in sources:
            if source in resources:
                resources[target] = resources[source]
                break
    return resources


def _query_rasterizer_variant_resources(worker_groups, abi_version=2, family=None):
    """Return one normalized active-device resource report.

    The compiled extension's raw query supports both the legacy ABI and the
    multi-head ABI.  Prefer it so C0 is subject to the same launch/occupancy
    checks as C1/C2.  The normalized v2 wrapper remains a compatibility path
    for Python packages that expose the public helper but not ``_C``.
    """

    provider = getattr(_rasterizer_module, "tacker_resource_requirements", None)
    if provider is None:
        backend = getattr(_rasterizer_module, "_C", None)
        provider = getattr(backend, "tacker_resource_requirements", None)
    if callable(provider):
        if family in (
            PACKED_FIRST_LINEAR_ABI_FAMILY,
            WHOLE_HEAD_ABI_FAMILY,
            FULL_MLP_ABI_FAMILY,
        ):
            return _runtime_resource_mapping(
                provider(abi_version, worker_groups, family)
            )
        return _runtime_resource_mapping(provider(abi_version, worker_groups))

    if abi_version == MIXED_MULTI_ABI_VERSION:
        provider = getattr(_rasterizer_module, "tacker_variant_resources", None)
        if provider is None:
            backend = getattr(_rasterizer_module, "_C", None)
            provider = getattr(backend, "tacker_variant_resources", None)
        if callable(provider):
            return _runtime_resource_mapping(provider(worker_groups))
    raise RuntimeError(
        "rasterizer has no ABI-v{} per-variant resource query".format(
            abi_version
        )
    )


def _module_name(module):
    return type(module).__name__


def _linear_shape_reason(module, in_features, out_features, label):
    if _module_name(module) != "Linear":
        return "{} must be Linear".format(label)
    if getattr(module, "in_features", None) != in_features:
        return "{} has the wrong input width".format(label)
    if getattr(module, "out_features", None) != out_features:
        return "{} has the wrong output width".format(label)
    weight = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if weight is None or tuple(getattr(weight, "shape", ())) != (
        out_features,
        in_features,
    ):
        return "{} weight shape is not [{}, {}]".format(
            label, out_features, in_features
        )
    if bias is None or tuple(getattr(bias, "shape", ())) != (out_features,):
        return "{} bias shape is not [{}]".format(label, out_features)
    return None


def _head_structure_reason(network):
    heads = (
        ("pos_deform", 3),
        ("scales_deform", 3),
        ("rotations_deform", 4),
        ("opacity_deform", 1),
        ("shs_deform", 48),
    )
    for name, output_width in heads:
        head = getattr(network, name, None)
        if head is None or _module_name(head) != "Sequential":
            return "{} must be an exact Sequential head".format(name)
        try:
            modules = list(head)
        except TypeError:
            return "{} is not iterable".format(name)
        if len(modules) != 4:
            return "{} must contain exactly four modules".format(name)
        if _module_name(modules[0]) != "ReLU" or _module_name(modules[2]) != "ReLU":
            return "{} must be ReLU/Linear/ReLU/Linear".format(name)
        if bool(getattr(modules[0], "inplace", False)):
            return "{}[0] must be a non-inplace ReLU".format(name)
        reason = _linear_shape_reason(modules[1], 128, 128, "{}[1]".format(name))
        if reason is not None:
            return reason
        reason = _linear_shape_reason(
            modules[3], 128, output_width, "{}[3]".format(name)
        )
        if reason is not None:
            return reason
    return None


def _full_mlp_structure_reason(network):
    """Validate the exact feature/backbone shape consumed by mixed ABI v5."""

    if bool(getattr(network, "no_grid", False)):
        return "full MLP partition requires HexPlane features"
    if getattr(network, "grid_pe", 0) != 0:
        return "full MLP partition requires grid_pe == 0"
    if bool(getattr(network.args, "static_mlp", False)):
        return "full MLP partition does not support static_mlp masks"
    feature_out = getattr(network, "feature_out", None)
    if feature_out is None or _module_name(feature_out) != "Sequential":
        return "feature_out must be an exact Sequential backbone"
    try:
        modules = list(feature_out)
    except TypeError:
        return "feature_out is not iterable"
    if len(modules) != 1:
        return "full MLP partition requires one 32x128 backbone Linear"
    return _linear_shape_reason(modules[0], 32, 128, "feature_out[0]")


def _rasterizer_capability_contract_reason(
    capabilities, selected_candidate, variant, manifest
):
    """Compare the sealed candidate with facts exported by the binary."""

    if _capability_value(capabilities, "stream_aware", None) is not True:
        return "rasterizer extension is not stream-aware"
    expected_arch = manifest["cuda_arch"]
    if _capability_value(capabilities, "sm_target", None) != expected_arch:
        return "rasterizer mixed ABI was not built for {}".format(expected_arch)
    if (
        _capability_value(capabilities, "rasterizer_commit", None)
        != manifest["rasterizer_commit"]
    ):
        return "rasterizer compiled commit does not match the sealed profile"

    sealed_raster_range = selected_candidate["raster_thread_range_inclusive"]
    raster_threads = selected_candidate.get(
        "raster_threads", sealed_raster_range[1] - sealed_raster_range[0] + 1
    )
    if _capability_value(capabilities, "raster_threads", None) != raster_threads:
        return "rasterizer capability raster_threads does not match {}".format(
            raster_threads
        )
    expected_raster_range = [0, raster_threads - 1]
    if sealed_raster_range != expected_raster_range:
        return "sealed raster thread range disagrees with compiled thread count"
    if (
        _capability_value(capabilities, "raster_named_barrier_id", None)
        != selected_candidate["raster_named_barrier_id"]
    ):
        return "rasterizer named barrier contract changed"

    expected_mixed_hash = selected_candidate.get(
        "abi_manifest_sha256", MIXED_ABI_SHA256
    )
    if variant.legacy_pos_l1:
        expected = {
            "mixed_render_head_abi": 1,
            "mixed_render_head": True,
            "mixed_symbol": variant.cuda_symbol,
            "mixed_threads": variant.physical_cta_threads,
            "head_threads": 128,
            "head_thread_base": 256,
            "head_features": 128,
            "mixed_manifest_sha256": expected_mixed_hash,
            "head_manifest_sha256": HEAD_ABI_SHA256,
        }
        for key, value in expected.items():
            if not _capability_matches(
                _capability_value(capabilities, key, None), value
            ):
                return "rasterizer capability {} does not match {}".format(
                    key, value
                )
        expected_head_range = [
            expected["head_thread_base"],
            expected["head_thread_base"] + expected["head_threads"] - 1,
        ]
        sealed_head_range = selected_candidate.get("head_thread_range_inclusive")
        if sealed_head_range is None:
            subgroups = selected_candidate.get("backend_subgroups", ())
            if len(subgroups) == 1:
                sealed_head_range = subgroups[0].get("thread_range_inclusive")
        if sealed_head_range != expected_head_range:
            return "sealed head thread range disagrees with compiled capabilities"
        if not callable(getattr(GaussianRasterizer, "forward_with_head", None)):
            return "GaussianRasterizer.forward_with_head is unavailable"
        return None

    if variant.backend == FULL_MLP_BACKEND:
        capability = selected_candidate["capability_requirements"]
        partition_kind = selected_candidate["partition"]["kind"]
        overlap_schedule = partition_kind in (
            FULL_MLP_OVERLAP_PARTITION_KIND,
            FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
        )
        graph_schedule = partition_kind == FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
        expected = {
            "resource_query": "tacker_resource_requirements",
            "resource_query_family_aware": True,
            "mixed_render_deform_mlp_abi": FULL_MLP_MIXED_ABI_VERSION,
            "mixed_render_deform_mlp": True,
            "mixed_deform_mlp_family": FULL_MLP_ABI_FAMILY,
            "mixed_deform_mlp_symbol": variant.cuda_symbol,
            "mixed_deform_mlp_manifest": selected_candidate["abi_manifest"],
            "mixed_deform_mlp_manifest_sha256": expected_mixed_hash,
            "deform_mlp_manifest_sha256": selected_candidate[
                "deform_mlp_abi_manifest_sha256"
            ],
            "deform_mlp_threads": capability["deform_mlp_threads"],
            "deform_mlp_named_barrier_id": capability[
                "deform_mlp_named_barrier_id"
            ],
            "deform_mlp_direct_grid_default": capability[
                "direct_grid_default"
            ],
            "supported_backend_families": [
                FIRST_LINEAR_ABI_FAMILY,
                PACKED_FIRST_LINEAR_ABI_FAMILY,
                WHOLE_HEAD_ABI_FAMILY,
                FULL_MLP_ABI_FAMILY,
            ],
            "supported_mixed_abis": [1, 2, 3, 4, 5],
        }
        if overlap_schedule:
            expected["prepared_raster_deform_mlp_overlap"] = True
        for key, value in expected.items():
            if not _capability_matches(
                _capability_value(capabilities, key, None), value
            ):
                return "rasterizer capability {} does not match {}".format(
                    key, value
                )
        subgroup = selected_candidate["backend_subgroups"][0]
        if subgroup["thread_range_inclusive"] != [256, 383]:
            return "sealed full MLP worker range disagrees with compiled capabilities"
        if subgroup["named_barrier_ids"] != [
            capability["deform_mlp_named_barrier_id"]
        ]:
            return "sealed full MLP worker barrier contract changed"
        if overlap_schedule:
            required_methods = (
                "prepare_for_deform_mlp_overlap",
                "render_prepared_with_deform_mlp_overlap",
                "render_prepared_overlap",
            )
            for method_name in required_methods:
                if not callable(getattr(GaussianRasterizer, method_name, None)):
                    return "GaussianRasterizer.{} is unavailable".format(
                        method_name
                    )
            if graph_schedule:
                if not callable(getattr(torch.cuda, "CUDAGraph", None)):
                    return "torch.cuda.CUDAGraph is unavailable"
                if not callable(getattr(torch.cuda, "graph", None)):
                    return "torch.cuda.graph is unavailable"
        elif not callable(
            getattr(GaussianRasterizer, "forward_with_deform_mlp", None)
        ):
            return "GaussianRasterizer.forward_with_deform_mlp is unavailable"
        return None

    tensor_contract = selected_candidate["tensor_contract"]
    max_heads = tensor_contract["max_heads"]
    worker_threads = selected_candidate["backend_subgroups"][0]["threads"]
    expected = {
        "head_features": tensor_contract["features"],
        "max_head_tasks": max_heads,
        "max_mixed_heads": max_heads,
        "min_worker_groups": 1,
        "max_worker_groups": max_heads,
        "worker_group_threads": worker_threads,
        "resource_query": "tacker_resource_requirements",
    }
    if variant.backend == FIRST_LINEAR_BACKEND:
        barriers = selected_candidate["backend_named_barriers"]
        barrier = barriers[0]
        expected.update(
            {
                "mixed_render_heads_abi": MIXED_MULTI_ABI_VERSION,
                "mixed_render_heads": True,
                "mixed_multi_symbol": variant.cuda_symbol,
                "mixed_multi_manifest_sha256": expected_mixed_hash,
                "head_multi_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "head_descriptor_named_barrier_id": barrier["id"],
            }
        )
        required_method = "forward_with_heads"
    elif variant.backend == PACKED_FIRST_LINEAR_BACKEND:
        expected.update(
            {
                "mixed_render_packed_heads_abi": PACKED_MIXED_ABI_VERSION,
                "mixed_render_packed_heads": True,
                "mixed_packed_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
                "mixed_packed_symbol": variant.cuda_symbol,
                "mixed_packed_manifest": selected_candidate["abi_manifest"],
                "mixed_packed_manifest_sha256": expected_mixed_hash,
                "mixed_packed_head_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "supported_backend_families": [
                    FIRST_LINEAR_ABI_FAMILY,
                    PACKED_FIRST_LINEAR_ABI_FAMILY,
                    WHOLE_HEAD_ABI_FAMILY,
                    FULL_MLP_ABI_FAMILY,
                ],
                "supported_mixed_abis": [1, 2, 3, 4, 5],
                "resource_query_family_aware": True,
            }
        )
        required_method = "forward_with_packed_heads"
    elif variant.backend == WHOLE_HEAD_BACKEND:
        capability = selected_candidate["capability_requirements"]
        expected.update(
            {
                "mixed_render_whole_heads_abi": WHOLE_HEAD_MIXED_ABI_VERSION,
                "mixed_render_whole_heads": True,
                "mixed_whole_family": WHOLE_HEAD_ABI_FAMILY,
                "mixed_whole_symbol": variant.cuda_symbol,
                "mixed_whole_manifest": selected_candidate["abi_manifest"],
                "mixed_whole_manifest_sha256": expected_mixed_hash,
                "mixed_whole_head_manifest_sha256": selected_candidate[
                    "head_abi_manifest_sha256"
                ],
                "whole_head_tail_features_min": 1,
                "whole_head_tail_features_max": 128,
                "whole_head_scratch_bytes_per_worker_group": capability[
                    "shared_scratch_bytes_per_worker_group"
                ],
                "whole_head_named_barriers_per_worker_group": capability[
                    "named_barriers_per_worker_group"
                ],
                "whole_head_barrier_base_id": 2,
                "whole_head_descriptor_named_barrier_id": capability[
                    "descriptor_named_barrier_id"
                ],
                "supported_backend_families": [
                    FIRST_LINEAR_ABI_FAMILY,
                    PACKED_FIRST_LINEAR_ABI_FAMILY,
                    WHOLE_HEAD_ABI_FAMILY,
                    FULL_MLP_ABI_FAMILY,
                ],
                "supported_mixed_abis": [1, 2, 3, 4, 5],
                "resource_query_family_aware": True,
            }
        )
        required_method = "forward_with_whole_heads"
    else:
        return "selected Tacker partition backend is unsupported"
    for key, value in expected.items():
        if not _capability_matches(
            _capability_value(capabilities, key, None), value
        ):
            return "rasterizer capability {} does not match {}".format(key, value)

    supported = _capability_value(capabilities, "supported_worker_groups", None)
    try:
        supported = tuple(supported)
    except TypeError:
        return "rasterizer supported worker-group contract is invalid"
    expected_supported = tuple(range(1, max_heads + 1))
    if supported != expected_supported:
        return "rasterizer supported worker-group contract changed"
    if variant.worker_groups not in supported:
        return "rasterizer does not support the selected worker-group count"

    threads_by_groups = _capability_value(
        capabilities, "mixed_threads_by_worker_groups", None
    )
    if not isinstance(threads_by_groups, dict):
        try:
            threads_by_groups = dict(threads_by_groups)
        except Exception:
            return "rasterizer mixed thread-count contract is invalid"
    for worker_groups in expected_supported:
        expected_threads = raster_threads + worker_groups * worker_threads
        if not _capability_matches(
            threads_by_groups.get(worker_groups), expected_threads
        ):
            return "rasterizer mixed thread-count contract changed"
    if threads_by_groups[variant.worker_groups] != variant.physical_cta_threads:
        return "selected mixed CTA thread count changed"

    if variant.backend == FIRST_LINEAR_BACKEND:
        expected_participants = worker_threads * variant.worker_groups
        if barrier["participants"] != expected_participants:
            return "selected descriptor barrier participant count changed"
    expected_head_begin = raster_threads
    for worker_index, subgroup in enumerate(
        selected_candidate["backend_subgroups"]
    ):
        begin = expected_head_begin + worker_index * worker_threads
        if subgroup["thread_range_inclusive"] != [begin, begin + worker_threads - 1]:
            return "sealed head worker range disagrees with compiled capabilities"
        if variant.backend == FIRST_LINEAR_BACKEND:
            expected_barrier_ids = [barrier["id"]]
        elif variant.backend == PACKED_FIRST_LINEAR_BACKEND:
            expected_barrier_ids = []
        else:
            expected_barrier_ids = [2 + worker_index, 7]
        if subgroup["named_barrier_ids"] != expected_barrier_ids:
            return "sealed head worker barrier contract changed"
    if not callable(getattr(GaussianRasterizer, required_method, None)):
        return "GaussianRasterizer.{} is unavailable".format(required_method)
    return None


def _rasterizer_resource_contract_reason(
    runtime_resources,
    selected_candidate,
    variant,
    manifest,
    require_measured,
):
    """Validate launch feasibility and compare sealed measured resources."""

    try:
        runtime_resources = _runtime_resource_mapping(runtime_resources)
    except RuntimeError as error:
        return str(error)
    expected_threads = variant.physical_cta_threads
    expected_worker_groups = variant.worker_groups
    expected_capability = manifest["compute_capability"]
    exact_runtime = {
        "abi_version": variant.abi_version,
        "worker_groups": expected_worker_groups,
        "block_threads": expected_threads,
        "compute_capability_major": expected_capability[0],
        "compute_capability_minor": expected_capability[1],
    }
    if variant.family in (
        PACKED_FIRST_LINEAR_ABI_FAMILY,
        WHOLE_HEAD_ABI_FAMILY,
        FULL_MLP_ABI_FAMILY,
    ):
        exact_runtime["backend_family"] = variant.family
        exact_runtime["backend_abi_version"] = variant.abi_version
    for key, value in exact_runtime.items():
        actual = runtime_resources.get(key)
        if type(value) is int:
            matches = type(actual) is int and actual == value
        else:
            matches = actual == value
        if not matches:
            return "rasterizer runtime resource {} does not match {}".format(
                key, value
            )
    if runtime_resources.get("launch_supported") is not True:
        return "selected mixed CTA is not launch-supported"

    max_threads = runtime_resources.get("max_threads_per_block")
    if type(max_threads) is not int or expected_threads > max_threads:
        return "selected mixed CTA exceeds the compiled maximum thread count"
    device_max_threads = runtime_resources.get("device_max_threads_per_block")
    if type(device_max_threads) is not int or expected_threads > device_max_threads:
        return "selected mixed CTA exceeds the device maximum thread count"
    active_blocks = runtime_resources.get("active_blocks_per_sm")
    if type(active_blocks) is not int or active_blocks < 1:
        return "selected mixed CTA has zero runtime occupancy"
    occupancy = runtime_resources.get("occupancy")
    if not _is_finite_number(occupancy) or float(occupancy) <= 0.0:
        return "selected mixed CTA has zero runtime occupancy"

    measured_resources = selected_candidate.get("resources")
    if require_measured and not isinstance(measured_resources, dict):
        return "selected Tacker candidate has no sealed measured resources"
    if isinstance(measured_resources, dict):
        for key, expected in measured_resources.items():
            if expected is None:
                continue
            if key not in runtime_resources:
                return "rasterizer resource {} is unavailable at runtime".format(
                    key
                )
            if runtime_resources[key] != expected:
                return "rasterizer resource {} changed from profile".format(key)
    return None


def tacker_support_reason(
    pc,
    pipe,
    profile,
    stage="fine",
    cam_type=None,
    override_color=None,
    workload_name=None,
    iteration=None,
    qualification_mode=False,
):
    """Check runtime support. Workload labels are accepted for API compatibility."""

    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if torch.is_grad_enabled():
        return "autograd is enabled"
    if stage != "fine":
        return "only the exact fine inference stage is supported"
    if cam_type == "PanopticSports":
        return "PanopticSports is not supported"
    if cam_type != "dynerf":
        return "the first Tacker profile is restricted to dynerf"
    if bool(getattr(pipe, "debug", False)):
        return "rasterizer debug mode is unsupported"
    if bool(getattr(pipe, "compute_cov3D_python", False)):
        return "compute_cov3D_python requires fallback"
    if bool(getattr(pipe, "convert_SHs_python", False)):
        return "convert_SHs_python requires fallback"
    if override_color is not None:
        return "override_color requires fallback"

    if qualification_mode:
        try:
            validate_tacker_profile(profile)
        except TackerProfileError as error:
            return "invalid Tacker qualification profile: {}".format(error)
    else:
        profile_reason = tacker_profile_admission_reason(profile)
        if profile_reason is not None:
            return profile_reason
    selected_candidate = selected_tacker_candidate(profile)
    if selected_candidate.get("execution_mode") != "tacker":
        return "selected profile candidate is not a physical Tacker variant"
    manifest = profile["manifest"]

    deformation = getattr(pc, "_deformation", None)
    if deformation is None:
        return "model has no deformation network"
    if bool(getattr(deformation, "training", True)):
        return "deformation network is not in eval mode"
    network = getattr(deformation, "deformation_net", None)
    if network is None:
        return "model has no inner deformation network"
    if getattr(network, "W", None) != 128:
        return "deformation width W must be 128"
    if getattr(network, "D", None) != 0:
        return "defor_depth must be 0"
    args = getattr(network, "args", None)
    if args is None:
        return "deformation arguments are unavailable"
    try:
        variant = fusion_variant_from_candidate(selected_candidate)
    except TackerProfileError as error:
        return "selected fusion partition is invalid: {}".format(error)
    for head_name in variant.selected_heads:
        disable_flag = HEAD_DISABLE_FLAGS[head_name]
        if bool(getattr(args, disable_flag, False)):
            return "{} must be false for selected {} head".format(
                disable_flag, head_name
            )
    structure_reason = _head_structure_reason(network)
    if structure_reason is not None:
        return structure_reason
    if variant.backend == FULL_MLP_BACKEND:
        structure_reason = _full_mlp_structure_reason(network)
        if structure_reason is not None:
            return structure_reason
        partition_kind = selected_candidate["partition"]["kind"]
        if (
            partition_kind == FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND
            and not callable(
                getattr(getattr(network, "grid", None), "forward_cuda_graph", None)
            )
        ):
            return "HexPlane grid has no capture-safe CUDA Graph entry point"

    xyz_shape = tuple(getattr(getattr(pc, "get_xyz", None), "shape", ()))
    if not xyz_shape or xyz_shape[0] <= 0:
        return "Tacker requires a nonempty Gaussian model"

    try:
        capabilities = _query_rasterizer_capabilities()
    except Exception as error:
        return "rasterizer capability query failed: {}".format(error)
    capability_reason = _rasterizer_capability_contract_reason(
        capabilities, selected_candidate, variant, manifest
    )
    if capability_reason is not None:
        return capability_reason
    try:
        runtime_resources = _query_rasterizer_variant_resources(
            variant.worker_groups, variant.abi_version, variant.family
        )
    except Exception as error:
        return "rasterizer variant resource query failed: {}".format(error)
    resource_reason = _rasterizer_resource_contract_reason(
        runtime_resources,
        selected_candidate,
        variant,
        manifest,
        require_measured=profile["schema_version"] == PROFILE_SCHEMA_VERSION,
    )
    if resource_reason is not None:
        return resource_reason

    device = getattr(getattr(pc, "get_xyz", None), "device", None)
    try:
        compute_capability = tuple(torch.cuda.get_device_capability(device))
    except Exception as error:
        return "cannot query GPU compute capability: {}".format(error)
    expected_compute_capability = tuple(manifest["compute_capability"])
    if compute_capability != expected_compute_capability:
        return "the Tacker path requires GPU capability {}.{}".format(
            *expected_compute_capability
        )
    try:
        gpu_name = " ".join(str(torch.cuda.get_device_name(device)).split())
    except Exception as error:
        return "cannot query GPU name: {}".format(error)
    if gpu_name != manifest["gpu_name"]:
        return "GPU name does not match the admitted {} profile".format(
            manifest["gpu_name"]
        )

    return None
