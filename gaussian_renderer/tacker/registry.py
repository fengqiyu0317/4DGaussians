"""Resolve a profile candidate to its version-specific partition and validator."""

from .contracts import (
    FIRST_LINEAR_ABI_FAMILY,
    FIRST_LINEAR_BACKEND,
    FIRST_LINEAR_PARTITION_KIND,
    FULL_MLP_ABI_FAMILY,
    FULL_MLP_BACKEND,
    FULL_MLP_MIXED_ABI_VERSION,
    FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND,
    FULL_MLP_OVERLAP_PARTITION_KIND,
    FULL_MLP_PARTITION_KIND,
    LEGACY_ABI_FAMILY,
    LEGACY_VARIANT_ID,
    MIXED_MULTI_ABI_VERSION,
    PACKED_FIRST_LINEAR_ABI_FAMILY,
    PACKED_FIRST_LINEAR_BACKEND,
    PACKED_FIRST_LINEAR_PARTITION_KIND,
    PACKED_MIXED_ABI_VERSION,
    TackerProfileError,
    WHOLE_HEAD_ABI_FAMILY,
    WHOLE_HEAD_BACKEND,
    WHOLE_HEAD_MIXED_ABI_VERSION,
    WHOLE_HEAD_PARTITION_KIND,
    _canonical_head_names,
)
from .legacy.full_mlp_v5 import (
    FullMlpPartition,
    _validate_full_mlp_overlap_v2_candidate,
    _validate_full_mlp_v2_candidate,
)
from .legacy.heads_v1_v2 import (
    FusionPartition,
    LegacyPosFusionPartition,
    _validate_first_linear_v2_candidate,
)
from .legacy.heads_v3_v4 import (
    PackedFirstLinearPartition,
    WholeHeadPartition,
    _validate_packed_first_linear_v2_candidate,
    _validate_whole_head_v2_candidate,
)
from .mlp_contracts import _validate_full_mlp_overlap_graph_v2_candidate
from .overlap_v13 import (
    FullMlpOverlapGraphPartition,
    FullMlpOverlapPartition,
)
from .tasks import FusionVariant


PARTITION_KIND_REGISTRY = {
    FIRST_LINEAR_PARTITION_KIND: {
        "abi_family": FIRST_LINEAR_ABI_FAMILY,
        "backend": FIRST_LINEAR_BACKEND,
        "abi_version": MIXED_MULTI_ABI_VERSION,
        "validator": _validate_first_linear_v2_candidate,
        "partition_class": FusionPartition,
    },
    PACKED_FIRST_LINEAR_PARTITION_KIND: {
        "abi_family": PACKED_FIRST_LINEAR_ABI_FAMILY,
        "backend": PACKED_FIRST_LINEAR_BACKEND,
        "abi_version": PACKED_MIXED_ABI_VERSION,
        "validator": _validate_packed_first_linear_v2_candidate,
        "partition_class": PackedFirstLinearPartition,
    },
    WHOLE_HEAD_PARTITION_KIND: {
        "abi_family": WHOLE_HEAD_ABI_FAMILY,
        "backend": WHOLE_HEAD_BACKEND,
        "abi_version": WHOLE_HEAD_MIXED_ABI_VERSION,
        "validator": _validate_whole_head_v2_candidate,
        "partition_class": WholeHeadPartition,
    },
    FULL_MLP_PARTITION_KIND: {
        "abi_family": FULL_MLP_ABI_FAMILY,
        "backend": FULL_MLP_BACKEND,
        "abi_version": FULL_MLP_MIXED_ABI_VERSION,
        "validator": _validate_full_mlp_v2_candidate,
        "partition_class": FullMlpPartition,
    },
    FULL_MLP_OVERLAP_PARTITION_KIND: {
        "abi_family": FULL_MLP_ABI_FAMILY,
        "backend": FULL_MLP_BACKEND,
        "abi_version": FULL_MLP_MIXED_ABI_VERSION,
        "validator": _validate_full_mlp_overlap_v2_candidate,
        "partition_class": FullMlpOverlapPartition,
    },
    FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND: {
        "abi_family": FULL_MLP_ABI_FAMILY,
        "backend": FULL_MLP_BACKEND,
        "abi_version": FULL_MLP_MIXED_ABI_VERSION,
        "validator": _validate_full_mlp_overlap_graph_v2_candidate,
        "partition_class": FullMlpOverlapGraphPartition,
    },
}


def fusion_variant_from_candidate(candidate):
    """Resolve one validated candidate into a runtime-only descriptor."""

    if not isinstance(candidate, dict) or candidate.get("execution_mode") != "tacker":
        raise TackerProfileError("selected candidate is not a physical Tacker variant")
    partition = candidate.get("partition")
    if partition is None:
        return FusionVariant(
            variant_id=candidate.get("variant_id", LEGACY_VARIANT_ID),
            selected_heads=("pos",),
            worker_groups=1,
            persistent_blocks=candidate.get("persistent_blocks", 0),
            abi_version=1,
            cuda_symbol="tacker_mix_render_head_v1",
            physical_cta_threads=384,
            legacy_pos_l1=True,
            backend="legacy_pos_l1",
            family=LEGACY_ABI_FAMILY,
        )
    if not isinstance(partition, dict):
        raise TackerProfileError("candidate.partition must be an object")
    kind = partition.get("kind")
    registration = PARTITION_KIND_REGISTRY.get(kind)
    if registration is None:
        raise TackerProfileError(
            "selected candidate has unsupported partition kind {!r}".format(kind)
        )
    selected_heads = _canonical_head_names(
        partition.get("selected_heads"), "candidate.partition"
    )
    if kind != FIRST_LINEAR_PARTITION_KIND:
        if candidate.get("abi_family") != registration["abi_family"]:
            raise TackerProfileError(
                "selected candidate ABI family disagrees with partition kind"
            )
        if partition.get("backend") != registration["backend"]:
            raise TackerProfileError(
                "selected candidate backend disagrees with partition kind"
            )
    return FusionVariant(
        variant_id=candidate["variant_id"],
        selected_heads=selected_heads,
        worker_groups=partition["worker_groups"],
        persistent_blocks=candidate["persistent_blocks"],
        abi_version=registration["abi_version"],
        cuda_symbol=candidate["cuda_symbol"],
        physical_cta_threads=candidate["physical_cta_threads"],
        legacy_pos_l1=False,
        backend=registration["backend"],
        family=registration["abi_family"],
    )


def resolve_fusion_partition(candidate):
    variant = fusion_variant_from_candidate(candidate)
    if variant.legacy_pos_l1:
        return LegacyPosFusionPartition(variant)
    kind = candidate["partition"]["kind"]
    registration = PARTITION_KIND_REGISTRY.get(kind)
    partition_class = None if registration is None else registration.get(
        "partition_class"
    )
    if partition_class is None:
        raise TackerProfileError(
            "selected candidate has no registered partition implementation"
        )
    return partition_class(variant)
