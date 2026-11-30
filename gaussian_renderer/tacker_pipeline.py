"""Public entry points for native v13 inference and qualification profiles."""

from .tacker.contracts import (
    FULL_MLP_ABI_FAMILY, FULL_MLP_BACKEND, FULL_MLP_MIXED_ABI_MANIFEST,
    FULL_MLP_MIXED_ABI_SHA256, FULL_MLP_MIXED_ABI_VERSION,
    FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND, HEAD_ORDER, HEAD_OUTPUT_WIDTHS,
    PROFILE_SCHEMA_VERSION, SELECTION_OBJECTIVE, TackerProfileError,
    manifest_sha256, profile_sha256,
)
from .tacker.full_mlp import finish_full_mlp_task, prepare_full_mlp_graph_task
from .tacker.mlp_contracts import full_mlp_overlap_graph_candidate_contract, fusion_variant_from_candidate
from .tacker.overlap_v13 import FullMlpOverlapGraphPartition
from .tacker.profiles import (
    load_tacker_profile, load_tacker_profile_snapshot, selected_tacker_candidate,
    tacker_profile_admission_reason, validate_tacker_profile,
)
from .tacker.scheduler import TackerRenderer
from .tacker.support import tacker_support_reason
from .tacker.tasks import FusionVariant

__all__ = [
    "FULL_MLP_ABI_FAMILY",
    "FULL_MLP_BACKEND",
    "FULL_MLP_MIXED_ABI_MANIFEST",
    "FULL_MLP_MIXED_ABI_SHA256",
    "FULL_MLP_MIXED_ABI_VERSION",
    "FULL_MLP_OVERLAP_GRAPH_PARTITION_KIND",
    "FullMlpOverlapGraphPartition",
    "FusionVariant",
    "HEAD_ORDER",
    "HEAD_OUTPUT_WIDTHS",
    "PROFILE_SCHEMA_VERSION",
    "SELECTION_OBJECTIVE",
    "TackerProfileError",
    "TackerRenderer",
    "finish_full_mlp_task",
    "full_mlp_overlap_graph_candidate_contract",
    "fusion_variant_from_candidate",
    "load_tacker_profile",
    "load_tacker_profile_snapshot",
    "manifest_sha256",
    "prepare_full_mlp_graph_task",
    "profile_sha256",
    "selected_tacker_candidate",
    "tacker_profile_admission_reason",
    "tacker_support_reason",
    "validate_tacker_profile",
]
