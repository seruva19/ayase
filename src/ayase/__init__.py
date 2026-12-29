"""
Ayase - Modular media quality metrics toolkit

"""

__version__ = "0.2.6"
__author__ = "Ayase Contributors"
__description__ = "Modular media quality metrics toolkit"

# Apply third-party compatibility patches BEFORE any module that may transitively
# import a stale dep (e.g. pyiqa → openai-clip). See ayase/_compat.py.
from . import _compat  # noqa: F401

from .flow import load_raft_flow_model, raft_flow_field
from .in_memory import InMemoryMedia, RgbVideoInput, is_in_memory_path
from .runtime import ModelWeightPool, PhaseTimings
from .groups import CandidateGroup, CandidateRankingEntry, GroupEvaluationResult, GroupRankingPolicy
from .pipeline import AyasePipeline
from .profile import PipelineProfile, instantiate_profile_modules, load_profile
from .sidecar import (
    SidecarReader,
    SidecarReadResult,
    SidecarRecord,
    SidecarRef,
    SidecarWriter,
    verify_sidecars,
)

__all__ = [
    "__version__",
    "__author__",
    "__description__",
    "AyasePipeline",
    "SidecarRef",
    "SidecarRecord",
    "SidecarReadResult",
    "SidecarWriter",
    "SidecarReader",
    "verify_sidecars",
    "ModelWeightPool",
    "CandidateGroup",
    "CandidateRankingEntry",
    "GroupEvaluationResult",
    "GroupRankingPolicy",
    "PhaseTimings",
    "InMemoryMedia",
    "RgbVideoInput",
    "is_in_memory_path",
    "PipelineProfile",
    "load_profile",
    "instantiate_profile_modules",
    "raft_flow_field",
    "load_raft_flow_model",
]
