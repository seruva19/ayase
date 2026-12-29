import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import pkgutil
import sys
import tempfile
import threading
import textwrap
from time import perf_counter
import urllib.request
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from fractions import Fraction
from functools import lru_cache
from itertools import groupby, islice
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Generator,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Type,
    Union,
    cast,
)

if TYPE_CHECKING:
    from .image import FrameRequest, FrameSubscriber, _FrameCache

from .config import OutputRequirements
from .sidecar import SIDECAR_SCHEMA_VERSION, SidecarRef, SidecarWriter
from .groups import CandidateGroup, GroupEvaluationResult, GroupRankingPolicy, _evaluate_groups
from .in_memory import InMemoryMedia, _memory_path, is_in_memory_path
from .models import (
    Sample,
    DatasetStats,
    QualityMetrics,
    ValidationIssue,
    ValidationSeverity,
    move_lip_sync_legacy_aliases,
    observe_metric_writes,
)
from .runtime import (
    ModelWeightPool,
    PhaseTimings,
    opt_in_all_provenance,
    pipeline_context,
    runtime_module_config,
)
from ._introspection import (
    _METADATA_FUNCTION_CACHE,
    _METADATA_MODULE_CACHE,
    _metadata_class_tree,
    _metadata_function_source,
    _metadata_module_source,
    _metadata_tree,
    _metric_source_fields,
    _metric_source_fields_cached,
)
from ._profiling import RunProfile, timed
from ._module_index import load_module_index
from ._registry import MODULE_ALIASES, ModuleRegistry

logger = logging.getLogger(__name__)

# Stateless CPU stages can share decoded frames with basic_quality and motion.
_CPU_STAGES = {
    ("ayase.modules.metadata", "MetadataModule"),
    ("ayase.modules.exposure", "ExposureModule"),
    ("ayase.modules.flicker_detection", "FlickerDetectionModule"),
    ("ayase.modules.color_consistency", "ColorConsistencyModule"),
    ("ayase.modules.uiqm", "UIQMModule"),
    ("ayase.modules.uciqe", "UCIQEModule"),
    ("ayase.modules.tonal_dynamic_range", "TonalDynamicRangeModule"),
}

# Exact built-in classes whose synchronous processing only writes these
# canonical metric fields. A provenance declaration alone is not a write contract.
_AUDITED_METRIC_WRITES = {
    ("ayase.modules.action_recognition", "ActionRecognitionModule"): frozenset(
        {"action_confidence", "action_score"}
    ),
    ("ayase.modules.active_speaker", "ActiveSpeakerModule"): frozenset(
        {"active_speaker_best_conf", "active_speaker_margin", "active_speaker_silent_faces"}
    ),
    ("ayase.modules.aed_apd", "AedApdModule"): frozenset({"aed", "apd"}),
    ("ayase.modules.aesthetic", "AestheticModule"): frozenset(
        {"aesthetic_v25_dup", "aesthetic_v25_score"}
    ),
    ("ayase.modules.aigvqa", "AIGVQAModule"): frozenset({"aigvqa_score"}),
    ("ayase.modules.aucon_prmse", "AuconPrmseModule"): frozenset({"aucon", "prmse"}),
    ("ayase.modules.audio_distill_mos", "AudioDistillMOSModule"): frozenset({"distill_mos_score"}),
    ("ayase.modules.audio_log_f0_dtw", "AudioLogF0DTWModule"): frozenset(
        {"audio_f0_voiced_mismatch", "audio_log_f0_rmse_cents"}
    ),
    ("ayase.modules.audio_squim_objective", "AudioSQUIMObjectiveModule"): frozenset(
        {"squim_pesq_score", "squim_si_sdr_score", "squim_stoi_score"}
    ),
    ("ayase.modules.audio_utmos", "AudioUTMOSModule"): frozenset({"utmos_score"}),
    ("ayase.modules.audio_utmos_v2", "AudioUTMOSv2Module"): frozenset({"utmos_v2_score"}),
    ("ayase.modules.audiobox_aesthetics", "AudioboxAestheticsModule"): frozenset(
        {"audiobox_cu", "audiobox_enjoyment", "audiobox_pc", "audiobox_production"}
    ),
    ("ayase.modules.av_align", "AVAlignModule"): frozenset({"av_align_score"}),
    ("ayase.modules.av_desync", "AVDesyncModule"): frozenset({"desync_score"}),
    ("ayase.modules.basic", "BasicQualityModule"): frozenset(
        {"blur_score", "brightness", "contrast", "saturation", "vqa_t_score"}
    ),
    ("ayase.modules.brisque", "BRISQUEModule"): frozenset({"brisque"}),
    ("ayase.modules.cambi", "CAMBIModule"): frozenset({"cambi"}),
    ("ayase.modules.camera_jitter", "CameraJitterModule"): frozenset({"camera_jitter_score"}),
    ("ayase.modules.cdc", "CDCModule"): frozenset({"cdc_score"}),
    ("ayase.modules.chipqa", "ChipQAModule"): frozenset({"chipqa_score"}),
    ("ayase.modules.clip_temporal", "CLIPTemporalModule"): frozenset(
        {"clip_temp", "face_consistency"}
    ),
    ("ayase.modules.color_consistency", "ColorConsistencyModule"): frozenset({"color_score"}),
    ("ayase.modules.compression_artifacts", "CompressionArtifactsModule"): frozenset(
        {"compression_artifacts"}
    ),
    ("ayase.modules.content_variation", "ContentVariationModule"): frozenset({"content_variation"}),
    ("ayase.modules.contrique", "CONTRIQUEModule"): frozenset({"contrique_score"}),
    ("ayase.modules.cpbd", "CPBDModule"): frozenset({"cpbd_score"}),
    ("ayase.modules.deepfake_detection", "DeepfakeDetectionModule"): frozenset(
        {"deepfake_probability"}
    ),
    ("ayase.modules.depth_anything", "DepthAnythingModule"): frozenset(
        {"depth_anything_consistency", "depth_anything_score"}
    ),
    ("ayase.modules.depth_map_quality", "DepthMapQualityModule"): frozenset({"depth_quality"}),
    ("ayase.modules.dnsmos", "DNSMOSModule"): frozenset(
        {"dnsmos_bak", "dnsmos_overall", "dnsmos_p808", "dnsmos_sig"}
    ),
    ("ayase.modules.dover", "DOVERModule"): frozenset(
        {"dover_aesthetic", "dover_score", "dover_technical"}
    ),
    ("ayase.modules.exposure", "ExposureModule"): frozenset(
        {"overexposed_pixel_ratio", "underexposed_pixel_ratio"}
    ),
    ("ayase.modules.eyebrow_dynamics", "EyebrowDynamicsModule"): frozenset(
        {"eyebrow_dynamics_score"}
    ),
    ("ayase.modules.fast_vqa", "FastVQAModule"): frozenset({"fast_vqa_score"}),
    ("ayase.modules.flicker_detection", "FlickerDetectionModule"): frozenset({"flicker_score"}),
    ("ayase.modules.flow_coherence", "FlowCoherenceModule"): frozenset({"flow_coherence"}),
    ("ayase.modules.harmful_content", "HarmfulContentModule"): frozenset({"harmful_content_score"}),
    ("ayase.modules.hdr_chipqa", "HDRChipQAModule"): frozenset({"hdr_chipqa_score"}),
    ("ayase.modules.hdr_metadata", "HDRMetadataModule"): frozenset({"max_cll", "max_fall"}),
    ("ayase.modules.hdr_sdr_vqa", "FourKVQAModule"): frozenset({"hdr_technical_score"}),
    ("ayase.modules.head_motion_dynamics", "HeadMotionDynamicsModule"): frozenset(
        {"head_motion_dynamics_score", "head_motion_dynamics_mediapipe_score"}
    ),
    ("ayase.modules.kandinsky_motion", "KandinskyMotionModule"): frozenset(
        {
            "kandinsky_camera_motion_score",
            "kandinsky_dynamics_score",
            "kandinsky_object_motion_score",
        }
    ),
    ("ayase.modules.lip_dynamics", "LipDynamicsModule"): frozenset({"lip_dynamics_score"}),
    ("ayase.modules.long_form_transition_stability", "LongFormTransitionStabilityModule"): frozenset(
        {"long_form_transition_stability"}
    ),
    ("ayase.modules.morpheus", "MorpheusModule"): frozenset(
        {"morpheus_dynamical_score", "morpheus_physical_score"}
    ),
    ("ayase.modules.motion", "MotionModule"): frozenset({"motion_score"}),
    ("ayase.modules.motion_smoothness", "MotionSmoothnessModule"): frozenset({"motion_smoothness"}),
    ("ayase.modules.mouth_quality", "MouthQualityModule"): frozenset({"mouth_quality_score"}),
    ("ayase.modules.muq_eval", "MuQEvalModule"): frozenset({"muq_eval_mi_score"}),
    ("ayase.modules.musiq", "MUSIQModule"): frozenset({"musiq_score"}),
    ("ayase.modules.nearid", "NearIDModule"): frozenset({"nearid_identity_similarity"}),
    ("ayase.modules.nemo_curator", "NemoCuratorModule"): frozenset(
        {"nemo_quality_label", "nemo_quality_score"}
    ),
    ("ayase.modules.nima", "NIMAModule"): frozenset({"nima_score"}),
    ("ayase.modules.nsfw", "NSFWModule"): frozenset({"nsfw_score"}),
    ("ayase.modules.pam", "PAMModule"): frozenset({"pam_score"}),
    ("ayase.modules.psnr99", "PSNR99Module"): frozenset({"psnr99"}),
    ("ayase.modules.scoreq", "SCOREQModule"): frozenset({"scoreq_score"}),
    ("ayase.modules.semantic_alignment", "SemanticAlignmentModule"): frozenset({"clip_score"}),
    ("ayase.modules.silent_lip_stability", "SilentLipStabilityModule"): frozenset(
        {"silent_lip_stability"}
    ),
    ("ayase.modules.song_eval", "SongEvalModule"): frozenset(
        {
            "song_eval_clarity",
            "song_eval_coherence",
            "song_eval_memorability",
            "song_eval_musicality",
            "song_eval_naturalness",
        }
    ),
    ("ayase.modules.syncreward", "SyncRewardModule"): frozenset({"syncreward_score"}),
    ("ayase.modules.text", "TextDetectionModule"): frozenset({"ocr_area_ratio"}),
    ("ayase.modules.topiq", "TOPIQModule"): frozenset({"topiq_score"}),
    ("ayase.modules.uvq", "UVQModule"): frozenset({"uvq1p5_score"}),
    ("ayase.modules.video_edit_motion_fidelity", "VideoEditMotionFidelityModule"): frozenset(
        {"video_edit_motion_fidelity"}
    ),
    ("ayase.modules.video_reward", "VideoRewardModule"): frozenset({"video_reward_score"}),
    ("ayase.modules.videophy2", "VideoPhy2AutoEvalModule"): frozenset(
        {"videophy2_joint_pass", "videophy2_pc_rating", "videophy2_sa_rating"}
    ),
}


class _SelectiveMetricState(dict[str, Any]):
    """Declared values plus the original model for the missing-model rollback path."""

    def __init__(self, metrics: QualityMetrics, fields: FrozenSet[str]) -> None:
        super().__init__((key, deepcopy(getattr(metrics, key))) for key in fields)
        self["metric_provenance"] = {
            field: metrics.metric_provenance[field]
            for field in fields
            if field in metrics.metric_provenance
        }
        self.original = metrics
        self.backends = dict(metrics.metric_backends)


def _non_finite_count(value: Any) -> int:
    if isinstance(value, float):
        return int(not math.isfinite(value))
    if isinstance(value, dict):
        return sum(_non_finite_count(v) for v in value.values() if v is not None)
    if isinstance(value, (tuple, list, set, frozenset)):
        return sum(_non_finite_count(v) for v in value)
    if type(value).__module__.startswith("numpy") and hasattr(value, "tolist"):
        import numpy as np

        if np.issubdtype(value.dtype, np.number):
            return int(np.count_nonzero(~np.isfinite(value)))
        return _non_finite_count(value.tolist())
    return 0


class _Attempt:
    """Keep row identity for modules retaining references across lifecycle calls."""

    def __init__(self, sample: Sample, metrics: Dict[str, Any]):
        self.row = sample
        self.metrics = metrics
        self.previous = sample.quality_metrics
        self.state = deepcopy({k: v for k, v in vars(sample).items() if k != "quality_metrics"})

    def finish(
        self, module: "PipelineModule", result: Any, error: str = "", *, check_path: bool = True
    ) -> Sample:
        row = self.row
        if not isinstance(result, Sample):
            error = error or f"returned {type(result).__name__}, expected Sample"
            result = row
        if check_path and result.path != self.state["path"]:
            error = error or "changed sample path"
        qm = result.quality_metrics
        if qm is not None and not isinstance(qm, QualityMetrics):
            error = error or "invalid quality_metrics"
        count = _non_finite_count(vars(qm)) if isinstance(qm, QualityMetrics) else 0
        if count:
            error = f"{error + ', ' if error else ''}non-finite metric values ({count})"
        failed = module.name in self.state["failed_modules"] or any(
            module.name in item.failed_modules
            or set(item.failed_modules).difference(self.state["failed_modules"])
            for item in (row, result)
        )
        if not error and not failed:
            Pipeline._restore_failure_state(
                result,
                self.state["failed_modules"],
                [
                    issue
                    for issue in self.state["validation_issues"]
                    if issue.issue_type == "module_error"
                ],
            )
            return cast(Sample, result)

        diagnostics = [Pipeline._snapshot_failure_state(item) for item in (row, result)]
        added = [
            issue
            for item in (row, result)
            for issue in item.validation_issues
            if issue.issue_type != "module_error" and issue not in self.state["validation_issues"]
        ]
        row.__dict__.update(self.state)
        for issue in added:
            if issue not in row.validation_issues:
                row.validation_issues.append(issue)
        row.quality_metrics = self.previous
        if self.previous is not None:
            Pipeline._restore_metric_state(row, module, self.metrics)
        for names, issues in diagnostics:
            Pipeline._restore_failure_state(row, names, issues)
        if error or not any(
            i.issue_type == "module_error" and (i.details or {}).get("module") == module.name
            for i in row.validation_issues
        ):
            Pipeline._register_module_failure(
                row, module.name, error or "reported failure", non_finite=count
            )
        return row

    def run(self, module: "PipelineModule") -> Sample:
        from .base_modules import BatchMetricModule

        pipeline = module.pipeline
        stats = pipeline._stats_snapshot() if pipeline is not None else None
        if pipeline is not None:
            pipeline._decode_errors.clear()
        if isinstance(module, BatchMetricModule):
            positions = module._feature_position()
        try:
            result = module.process(self.row)
        except Exception as exc:
            committed = self.finish(module, self.row, f"{type(exc).__name__}: {exc}")
        else:
            error = next(iter(pipeline._decode_errors.values()), "") if pipeline else ""
            committed = self.finish(module, result, error)
        if pipeline is not None and stats is not None:
            pipeline._sanitize_stats(stats)
            if module.name in committed.failed_modules:
                pipeline.stats = stats
        if isinstance(module, BatchMetricModule) and module.name in committed.failed_modules:
            module._restore_features(positions)
        return committed


def _input_path(path: Union[str, Path]) -> Path:
    return _memory_path(path) or Path(os.path.abspath(path))


class PipelineModule(ABC):
    """Base class for all quality assessment modules.

    Supports a ``test_mode`` flag that skips ML model loading,
    allowing fast unit testing without GPU or large downloads.
    Activate via:

    - ``Module({"test_mode": True})`` — per-instance
    - ``AYASE_TEST_MODE=1`` environment variable — global
    - ``PipelineModule.set_test_mode(True)`` — class-level toggle

    In test mode, ``setup()`` returns early and modules leave
    ``_ml_available = False``.  ``process()`` then returns the
    sample unchanged (no metrics computed).
    """

    # "rows" finalizes from saved samples. "replay" needs every process call
    # in input order, including for previously completed samples.
    cohort_policy: Literal["independent", "rows", "replay"] = "independent"

    def reset_cohort(self) -> None:
        """Discard per-run contributions without unloading the backend."""

    supports_in_memory_rgb: ClassVar[bool] = False
    borrowed_config_keys: ClassVar[tuple[str, ...]] = ()
    required_input_capabilities: ClassVar[tuple[str, ...]] = ("file",)
    name: str = "unnamed_module"
    description: str = "No description provided"
    default_config: Dict[str, Any] = {}
    required_packages: List[str] = []
    required_files: Dict[str, str] = {}
    models: List[Dict[str, str]] = []
    metric_info: Dict[str, str] = {}
    metric_groups: Dict[str, str] = {}

    # Field-level provenance declarations (see AGENTS.md and METRICS.md):
    #
    #   provenance — output field name -> class:
    #       "published" — computed per the published definition (same model /
    #                   weights / aggregation / protocol as the source);
    #       "adapted"   — published metric whose implementation deviates so the
    #                   numbers will not match (then ``deviations`` is required);
    #       "own"       — no published definition exists for this quantity;
    #       "utility"   — not a quality score (metadata, detectors, helpers).
    #   sources    — field -> primary source (paper citation + URL/DOI);
    #               required for every "published" field.
    #   deviations — field -> how the implementation deviates from the source;
    #               required for every "adapted" field.
    #
    # All three accept a ``"*"`` key as the per-module default for fields not
    # listed explicitly; ``provenance`` also accepts a plain string as shorthand
    # applying one class to every output field of the module. Modules with no
    # ``provenance`` at all are treated as unmarked (allowed to run, but the
    # provenance test suite requires declarations on packaged modules).
    provenance: Union[Dict[str, str], str] = {}
    sources: Dict[str, str] = {}
    deviations: Dict[str, str] = {}

    # True = no turnkey real backend in a standard install (uninstallable dep,
    # unreleased weights, needs training, or architecturally impossible). The
    # module stays registered and revivable but is excluded from documented
    # metric/module counts (README, METRICS.md, MODELS.md) and is instead shown
    # in an "External backend required — pending real backend" section. Flip to False the
    # moment a reachable real backend lands.
    requires_external_backend: bool = False

    # Readiness is separate from metric provenance. ``None`` preserves the
    # legacy contract: ordinary modules are implemented, while modules that
    # require an external backend are unimplemented until one is wired.
    implementation_status: ClassVar[Optional[str]] = None
    # Explicit contract: execution and teardown have no cross-sample observations.
    stage_safe: ClassVar[bool] = False
    stage_group: ClassVar[Optional[str]] = None
    implementation_notes: ClassVar[str] = ""
    # Source inspection is evidence about wiring and method fidelity, not a
    # successful run with pretrained weights. Plugins may remain unreviewed.
    implementation_review: ClassVar[str] = "unreviewed"
    # Overrides distinguish usable and unavailable outputs of partial modules.
    metric_status: ClassVar[Dict[str, str]] = {}
    # A standard-install unavailable wrapper may still invoke a real backend
    # already supplied by an expert. Inert placeholders must leave this False.
    supports_expert_backend: ClassVar[bool] = False

    # True = Ayase-defined construct without a published definition, slated for
    # removal in a future release. Instantiating the module emits a
    # DeprecationWarning; the module keeps working until removal.
    deprecated: bool = False

    _global_test_mode: bool = False

    # Declare a media type when source inference cannot identify the contract.
    input_type: ClassVar[Optional[str]] = None
    _metadata_field_descriptions: ClassVar[tuple[Dict[str, str], Dict[str, str]]]
    _metadata_cache: ClassVar[Dict[str, Any]]
    _metadata_cache_key: ClassVar[tuple[Any, ...]]
    _metadata_source_cache: ClassVar[str]
    _metadata_source_cache_key: ClassVar[tuple[Any, ...]]
    _metadata_source_dependencies: ClassVar[List[Tuple[Dict[str, Any], str, Any]]]
    _metadata_input_cache: ClassVar[str]
    _metadata_input_cache_key: ClassVar[tuple[Any, ...]]
    _resolved_field_provenance: ClassVar[Dict[str, str]]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if getattr(type(self), "deprecated", False):
            warnings.warn(
                f"Module '{getattr(type(self), 'name', type(self).__name__)}' is "
                "an Ayase-defined construct without a published definition and "
                "is deprecated; it will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.config = self._merge_config(self.default_config, config)
        self.pipeline: Optional["Pipeline"] = None
        self._mounted = False

    @classmethod
    def _merge_config(
        cls,
        base: Optional[Dict[str, Any]],
        override: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Deep-merge *override* onto a deep copy of *base*.

        The class-level ``default_config`` must never be shared by reference:
        several modules keep nested dicts (e.g. ``"weights"``/``"dimensions"``)
        and an in-place mutation on one instance would otherwise poison every
        future instance and its config fingerprint. Nested dict overrides merge
        key-wise rather than replacing the whole sub-dict.
        """
        merged: Dict[str, Any] = deepcopy(base) if isinstance(base, dict) else {}
        if not override:
            return merged
        for key, value in override.items():
            existing = merged.get(key)
            if key in cls.borrowed_config_keys:
                merged[key] = value
            elif isinstance(existing, dict) and isinstance(value, dict):
                merged[key] = cls._merge_config(existing, value)
            else:
                merged[key] = deepcopy(value)
        return merged

    @property
    def test_mode(self) -> bool:
        """Whether this module should skip ML model loading.

        True if any of: config ``test_mode``, env ``AYASE_TEST_MODE=1``,
        or class-level ``set_test_mode(True)`` is active.
        """
        return (
            self.config.get("test_mode", False)
            or self._global_test_mode
            or os.environ.get("AYASE_TEST_MODE", "") == "1"
        )

    @classmethod
    def set_test_mode(cls, enabled: bool = True) -> None:
        """Enable/disable test mode globally for all modules."""
        cls._global_test_mode = enabled

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name != "unnamed_module":
            ModuleRegistry.register(cls)

    @abstractmethod
    def process(self, sample: Sample) -> Sample:
        """Process a single sample and update its metrics/issues.

        Args:
            sample: The sample to process

        Returns:
            The updated sample
        """
        raise NotImplementedError("PipelineModule subclasses must implement process().")

    def process_batch(self, samples: List[Sample]) -> List[Sample]:
        """Process multiple samples.

        Subclasses may override this for real batched inference. The default
        implementation preserves legacy single-sample behavior and catches
        per-sample failures so one bad item does not abort the whole batch.
        """
        return [_Attempt(sample, Pipeline._metric_state(sample)).run(self) for sample in samples]

    def frame_prefetch_limits(self) -> tuple[Optional[int], ...]:
        """Declare fixed shared-reader requests for the main video. None means middle frame."""
        return ()

    def frame_requests(self) -> tuple["FrameRequest", ...]:
        """Declare grids for shared prefetch, including legacy uniform and middle grids."""
        from .image import FrameRequest

        return tuple(
            FrameRequest("middle" if limit is None else "uniform", limit)
            for limit in self.frame_prefetch_limits() if limit is None or limit > 0
        )

    def frame_subscriber(self, sample: Sample) -> Optional["FrameSubscriber"]:
        """Opt into a sequential pass. Only process() should write to the sample."""
        return None

    def on_mount(self) -> None:
        """Called when the module is loaded/initialized. Use for loading models/weights.

        In test mode, ``setup()`` is skipped entirely — modules stay in
        their default state with ``_ml_available = False``, which makes
        ``process()`` use the heuristic fallback (or return the sample
        unchanged). This avoids all heavy model downloads and GPU usage.
        """
        if self.test_mode:
            self._mounted = True
            return
        if not self.config.get("_ayase_managed_worker", False):
            from .managed_module import attach_managed_backend

            if attach_managed_backend(self):
                self._mounted = True
                return
        missing = self._check_required_packages()
        if missing:
            logger.warning(f"Missing packages for {self.name}: {', '.join(missing)}")
            return
        self._ensure_required_files()
        self.setup()
        self._mounted = True

    def on_execute(self) -> None:
        """Called before the pipeline starts processing samples."""
        return None

    def on_dispose(self) -> None:
        """Called when the pipeline finishes processing all samples. Use for cleanup."""
        # Backward compatibility for existing teardown()
        try:
            self.teardown()
        finally:
            self._mounted = False
            self._release_torch_resources()

    def _release_torch_resources(self) -> None:
        """Best-effort release of torch model attrs and CUDA memory.

        Drops any instance attribute that is a torch.nn.Module so the GC
        can reclaim weights, then empties the CUDA cache if torch is
        already loaded. Skipped silently when torch isn't imported.
        """
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        try:
            nn_module_cls = torch_mod.nn.Module
        except AttributeError:
            return
        for attr_name, attr_val in list(self.__dict__.items()):
            if isinstance(attr_val, nn_module_cls):
                setattr(self, attr_name, None)
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass

    def setup(self) -> None:
        """Load ML models and weights. Override in subclasses.

        In test mode, this is automatically skipped by ``on_mount()``.
        If called directly (e.g. from tests), subclasses should handle
        gracefully when ML packages are unavailable.
        """
        return None

    def teardown(self) -> None:
        """Deprecated: Use on_dispose instead."""
        return None

    def post_process(self, all_samples: List[Sample]) -> None:
        """Called after all samples are processed. Use for cross-sample analysis."""
        return None

    @classmethod
    def _get_metadata_source(cls) -> str:
        """Inspect the class and its effective inherited methods, never sibling classes."""
        seen: Set[str] = set()
        effective_methods: Dict[str, Callable[..., Any]] = {}
        method_identity = []
        for base in cls.__mro__:
            if base is PipelineModule:
                break
            for name, member in vars(base).items():
                identity_member = (
                    member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
                )
                if inspect.isfunction(identity_member):
                    method_identity.append((base, name, identity_member))
                if name in seen:
                    continue
                seen.add(name)
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if inspect.isfunction(member):
                    effective_methods[name] = member
        cache_key = (cls.__mro__, cls.__module__, cls.__qualname__, tuple(method_identity))
        if cls.__dict__.get("_metadata_source_cache_key") == cache_key and all(
            scope.get(name) is value
            for scope, name, value in cls.__dict__.get("_metadata_source_dependencies", [])
        ):
            return str(cls.__dict__["_metadata_source_cache"])
        sources: List[str] = []
        dependencies: List[Tuple[Dict[str, Any], str, Any]] = []
        try:
            class_tree = _metadata_class_tree(cls)
            for declaration in class_tree.body:
                if isinstance(declaration, ast.ClassDef):
                    declaration.body = [
                        member
                        for member in declaration.body
                        if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ] or [ast.Pass()]
            # Methods are appended from their effective function objects below,
            # so replacing a method cannot leave its old class-body writes behind.
            sources.append(ast.unparse(class_tree))
        except (TypeError, OSError):
            pass
        lifecycle_methods = {
            "__init__",
            "process",
            "process_batch",
            "post_process",
            "setup",
            "teardown",
            "on_mount",
            "on_execute",
            "on_dispose",
        }
        functions = [
            function
            for name, function in effective_methods.items()
            if name in cls.__dict__ or name in lifecycle_methods
        ]
        module_sources: Dict[str, Tuple[str, ast.Module, Set[str]]] = {}
        cls_module = inspect.getmodule(cls)
        if cls_module is not None and sources:
            try:
                module_sources[cls_module.__name__] = (
                    *_metadata_module_source(cls_module),
                    {
                        node.id
                        for node in ast.walk(_metadata_tree(sources[0]))
                        if isinstance(node, ast.Name)
                    },
                )
            except (TypeError, OSError):
                pass
        # Include local free-function helpers called by the effective methods.
        # Imported libraries and unrelated module-level functions are not evidence.
        visited: Set[Callable[..., Any]] = set()
        while functions:
            function = functions.pop(0)
            if function in visited:
                continue
            visited.add(function)
            try:
                source = _metadata_function_source(function)
            except (TypeError, OSError):
                continue
            if source not in sources:
                sources.append(source)
            function_module = inspect.getmodule(function)
            if function_module is not None:
                try:
                    if function_module.__name__ not in module_sources:
                        module_sources[function_module.__name__] = (
                            *_metadata_module_source(function_module),
                            set(),
                        )
                    module_sources[function_module.__name__][2].update(
                        node.id
                        for node in ast.walk(_metadata_tree(source))
                        if isinstance(node, ast.Name)
                    )
                except (TypeError, OSError):
                    pass
            for node in ast.walk(_metadata_tree(source)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    helper = function.__globals__.get(node.func.id)
                    dependencies.append((function.__globals__, node.func.id, helper))
                    if inspect.isfunction(helper) and (
                        helper.__module__ == function.__module__
                        or helper.__module__.startswith("ayase.modules.")
                    ):
                        functions.append(helper)
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"self", "cls"}
                    and node.func.attr in effective_methods
                ):
                    functions.append(effective_methods[node.func.attr])
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "super"
                ):
                    after_owner = False
                    for base in cls.__mro__:
                        if base is PipelineModule:
                            break
                        owner_member = vars(base).get(function.__name__)
                        if isinstance(owner_member, (staticmethod, classmethod)):
                            owner_member = owner_member.__func__
                        if not after_owner:
                            after_owner = owner_member is function
                            continue
                        parent_method = vars(base).get(node.func.attr)
                        if isinstance(parent_method, (staticmethod, classmethod)):
                            parent_method = parent_method.__func__
                        if inspect.isfunction(parent_method):
                            functions.append(parent_method)
                            break
        # Referenced literal globals (MODEL_ID, config maps) retain loader defaults
        # without bringing sibling classes or unrelated module code into analysis.
        for module_source, module_tree, needed in module_sources.values():
            assignments = []
            for node in module_tree.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {target.id for target in targets if isinstance(target, ast.Name)}
                if names and not any(isinstance(child, ast.Call) for child in ast.walk(node.value)):
                    assignments.append((node, names))
            included: Set[int] = set()
            while True:
                added = False
                for node, names in assignments:
                    if id(node) in included or not names & needed:
                        continue
                    literal_source = ast.get_source_segment(module_source, node)
                    if literal_source:
                        sources.append(literal_source)
                    if node.value is not None:
                        needed.update(
                            child.id
                            for child in ast.walk(node.value)
                            if isinstance(child, ast.Name)
                        )
                    included.add(id(node))
                    added = True
                if not added:
                    break
        source = "\n".join(sources)
        cls._metadata_source_cache_key = cache_key
        cls._metadata_source_dependencies = dependencies
        cls._metadata_source_cache = source
        return source

    @classmethod
    def infer_input_type(cls, source: Optional[str] = None) -> str:
        """Return declared media types with source-observed reference/caption hints.

        Inferred suffixes indicate consumed inputs, which may be optional at runtime.
        Explicit media types override media inference; existing suffixes are preserved.
        """
        source = source if source is not None else cls._get_metadata_source()
        cache_key = (source, cls.input_type, cls.name, repr(cls.metric_groups))
        if cls.__dict__.get("_metadata_input_cache_key") == cache_key:
            return str(cls.__dict__["_metadata_input_cache"])
        tree = _metadata_tree(source)
        attributes: Set[str] = set()
        imports: Set[str] = set()
        video_only = False
        batch_module = False
        reference_inputs = {"reference_path", "reference_paths", "reference_dir"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                attributes.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                attributes.add(node.args[1].value)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value in reference_inputs
            ):
                attributes.add(node.args[0].value)
            elif isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                video_only |= (
                    isinstance(node.operand, ast.Attribute) and node.operand.attr == "is_video"
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                batch_module |= node.name == "post_process" and any(
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "add_dataset_metric"
                    for child in ast.walk(node)
                )
        batch_module |= any(base.__name__ == "BatchMetricModule" for base in cls.__mro__)
        if cls.input_type is not None:
            input_type = cls.input_type
        elif batch_module:
            input_type = "batch"
        elif video_only:
            input_type = "vid"
        elif (
            imports & {"soundfile", "librosa", "pesq", "pystoi"}
            or cls.name.startswith("audio_")
            or set(cls.metric_groups.values()) == {"audio"}
        ):
            input_type = "audio"
        else:
            input_type = "img/vid"
        if reference_inputs & attributes and "+ref" not in input_type:
            input_type += " +ref"
        if "caption" in attributes and "+cap" not in input_type:
            input_type += " +cap"
        cls._metadata_input_cache_key = cache_key
        cls._metadata_input_cache = input_type
        return input_type

    @classmethod
    def get_metadata(cls) -> Dict[str, Any]:
        """Introspect module source to extract metadata without instantiation.

        Returns dict with: name, description, input_type, output_fields,
        default_config. Media types may be declared explicitly; other metadata
        is inferred from source and field declarations.
        """
        import re as _re
        from .models import QualityMetrics, DatasetStats

        source = cls._get_metadata_source()
        cached_metadata = cls.__dict__.get("_metadata_cache")
        cache_key = (
            source,
            cls.name,
            cls.description,
            cls.supports_in_memory_rgb,
            cls.required_input_capabilities,
            repr(cls.default_config),
            repr(cls.models),
            repr(cls.provenance),
            repr(cls.sources),
            repr(cls.deviations),
            repr(cls.metric_info),
            repr(cls.metric_groups),
            repr(getattr(cls, "metric_field", None)),
            repr(getattr(cls, "metric_field_name", None)),
            cls.requires_external_backend,
            cls.implementation_status,
            cls.implementation_notes,
            cls.implementation_review,
            repr(cls.metric_status),
            cls.supports_expert_backend,
            cls.deprecated,
            cls.input_type,
        )
        if cached_metadata is not None and cls.__dict__.get("_metadata_cache_key") == cache_key:
            return deepcopy(cached_metadata)

        # Field descriptions from QualityMetrics / DatasetStats
        # (source comments + pydantic fields).
        cached_descriptions = PipelineModule.__dict__.get("_metadata_field_descriptions")
        if cached_descriptions is not None:
            field_descs, dataset_field_descs = deepcopy(cached_descriptions)
        else:
            field_descs = {}
            dataset_field_descs = {}
            # Use pydantic model_fields for reliable field enumeration
            for fname in QualityMetrics.model_fields:
                field_descs[fname] = ""
            for fname in DatasetStats.model_fields:
                dataset_field_descs[fname] = ""
            # Enrich with inline comments from source
            src_models = inspect.getsource(QualityMetrics)
            for m in _re.finditer(r"(\w+):\s*Optional\[.*?#\s*(.*)", src_models):
                if m.group(1) in field_descs:
                    field_descs[m.group(1)] = m.group(2).strip()
            src_stats = inspect.getsource(DatasetStats)
            for m in _re.finditer(r"(\w+):\s*Optional\[.*?#\s*(.*)", src_stats):
                if m.group(1) in dataset_field_descs:
                    dataset_field_descs[m.group(1)] = m.group(2).strip()
            PipelineModule._metadata_field_descriptions = deepcopy(
                (field_descs, dataset_field_descs)
            )

        input_type = cls.infer_input_type(source)
        _, written_fields, written_dataset_fields = _metric_source_fields(source)
        outputs: Dict[str, str] = {
            field: field_descs[field] for field in sorted(written_fields) if field in field_descs
        }
        # Resolved attributes preserve base-class dynamic setters. Merely mentioning
        # a field in a comment, comparison, or string is not an observed write.
        for attr in ("metric_field", "metric_field_name"):
            field = getattr(cls, attr, None)
            if isinstance(field, str) and field in field_descs and field not in outputs:
                outputs[field] = field_descs[field]
        # Explicit declarations cover dynamic/local aliases that the source
        # scanner cannot safely infer.  Only accept actual QualityMetrics
        # fields so dataset-level declarations remain separate below.
        for field, description in cls.metric_info.items():
            if field in field_descs:
                outputs[field] = description or outputs.get(field) or field_descs[field]

        dataset_outputs: Dict[str, str] = {
            field: dataset_field_descs[field]
            for field in sorted(written_dataset_fields)
            if field in dataset_field_descs
        }
        for field, description in cls.metric_info.items():
            if field in dataset_field_descs:
                dataset_outputs[field] = (
                    description or dataset_outputs.get(field) or dataset_field_descs[field]
                )

        # Provenance metadata is always resolved per field (field -> class /
        # source / deviation), even when the module used a shorthand form.
        all_fields = list(outputs) + [f for f in dataset_outputs if f not in outputs]
        provenance_map = cls._resolve_field_map("provenance", all_fields)
        sources_map = cls._resolve_field_map("sources", all_fields)
        deviations_map = cls._resolve_field_map("deviations", all_fields)

        metadata = {
            "name": cls.name,
            "description": cls.description,
            "input_type": input_type,
            "supports_in_memory_rgb": cls.supports_in_memory_rgb,
            "required_input_capabilities": list(cls.required_input_capabilities),
            "video_decoder": getattr(cls, "video_decoder", None) or (
                "custom" if "VideoCapture(" in source or "VideoReader(" in source
                else "shared" if "sample_frames(" in source or "load_representative_frame(" in source
                else None
            ),
            "output_fields": outputs,
            "dataset_output_fields": dataset_outputs,
            "default_config": dict(cls.default_config) if cls.default_config else {},
            "models": list(cls.models) if cls.models else [],
            "metric_info": dict(cls.metric_info) if cls.metric_info else {},
            "provenance": provenance_map,
            "sources": sources_map,
            "deviations": deviations_map,
            "requires_external_backend": bool(cls.requires_external_backend),
            "implementation_status": cls.resolved_implementation_status(),
            "implementation_notes": str(cls.implementation_notes or ""),
            "implementation_review": str(cls.implementation_review or "unreviewed"),
            "metric_status": {
                field: cls.resolved_metric_status(field)
                for field in set(outputs) | set(dataset_outputs) | set(cls.metric_groups)
            },
            "supports_expert_backend": bool(cls.supports_expert_backend),
            "deprecated": bool(cls.deprecated),
        }
        cls._metadata_cache = metadata
        cls._metadata_cache_key = cache_key
        return deepcopy(metadata)

    @classmethod
    def resolved_implementation_status(cls) -> str:
        """Return the effective readiness label for this module class."""
        status = cls.implementation_status
        if status is None:
            return "unimplemented" if cls.requires_external_backend else "implemented"
        normalized = str(status).strip().lower()
        valid = {"implemented", "approximate", "unimplemented"}
        if normalized not in valid:
            raise ValueError(
                f"Invalid implementation_status {status!r} on {cls.__name__}; "
                f"expected one of {sorted(valid)}"
            )
        return normalized

    @classmethod
    def resolved_metric_status(cls, field: str) -> str:
        """Resolve readiness for one output, including partial-module overrides."""
        status = cls.metric_status.get(field, cls.resolved_implementation_status())
        if status not in {"implemented", "approximate", "unimplemented"}:
            raise ValueError(f"Invalid metric_status {status!r} for {cls.name}.{field}")
        return status

    @classmethod
    def _resolve_field_map(cls, attr: str, fields: Iterable[str]) -> Dict[str, str]:
        """Resolve a per-field class attribute to an explicit field->value map.

        A plain string applies to every declared field; a dict may carry a
        ``"*"`` default for unlisted fields. Entries for undeclared fields are
        kept too so typos stay visible to the provenance tests.
        """
        raw = getattr(cls, attr, None)
        if isinstance(raw, str):
            return {f: raw for f in fields}
        if not isinstance(raw, dict) or not raw:
            return {}
        default = raw.get("*")
        resolved: Dict[str, str] = {}
        for f in fields:
            value = raw.get(f, default)
            if value:
                resolved[f] = value
        for key, value in raw.items():
            if key != "*" and key not in resolved and value:
                resolved[key] = value
        return resolved

    @classmethod
    def field_provenance(cls) -> Dict[str, str]:
        """Field name -> provenance class for all declared output fields."""
        cached = cls.__dict__.get("_resolved_field_provenance")
        if cached is None:
            try:
                cached = dict(cls._runtime_metadata().get("provenance") or {})
            except Exception:
                cached = {}
            cls._resolved_field_provenance = cached
        return dict(cached)

    @classmethod
    def _runtime_metadata(cls) -> Dict[str, Any]:
        entry = load_module_index().get(cls.name)
        if (
            entry is not None
            and entry["import_path"] == cls.__module__
            and entry["class_name"] == cls.__qualname__
        ):
            return cast(Dict[str, Any], entry)
        return cls.get_metadata()

    def _check_required_packages(self) -> List[str]:
        required = []
        if isinstance(self.required_packages, list):
            required.extend(self.required_packages)
        config_required = self.config.get("required_packages")
        if isinstance(config_required, list):
            required.extend(config_required)
        missing = []
        for pkg in required:
            if importlib.util.find_spec(pkg) is None:
                missing.append(pkg)
        return missing

    def _ensure_required_files(self) -> None:
        required = {}
        if isinstance(self.required_files, dict):
            required.update(self.required_files)
        config_required = self.config.get("required_files")
        if isinstance(config_required, dict):
            required.update(config_required)
        model_urls = self.config.get("model_urls")
        if isinstance(model_urls, dict):
            required.update(model_urls)
        model_url = self.config.get("model_url")
        model_name = self.config.get("model_name")
        if isinstance(model_url, str) and isinstance(model_name, str):
            required[model_name] = model_url
        weights_url = self.config.get("weights_url")
        weights_name = self.config.get("weights_name")
        if isinstance(weights_url, str) and isinstance(weights_name, str):
            required[weights_name] = weights_url
        if not required:
            return
        models_dir = self.config.get("models_dir") or Path("models")
        target_dir = (Path(models_dir) / self.name).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename, url in required.items():
            if not url:
                continue
            try:
                target_path = (target_dir / filename).resolve()
                target_path.relative_to(target_dir)
            except ValueError:
                logger.warning("Skipping unsafe required file path for %s: %s", self.name, filename)
                continue
            if target_path.exists():
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_path.with_suffix(target_path.suffix + ".part")
            try:
                with urllib.request.urlopen(url, timeout=300) as resp, open(tmp_path, "wb") as f:
                    import shutil

                    shutil.copyfileobj(resp, f)
                tmp_path.replace(target_path)
            except Exception as e:
                tmp_path.unlink(missing_ok=True)
                logger.warning(f"Failed to download {url}: {e}")


class _ProfileModules(list[PipelineModule]):
    """Keep the output contract when passing a profile's module list to Pipeline."""

    requirements: OutputRequirements


class Pipeline:
    """Manages the execution of quality assessment modules."""

    _REBUILT_STATS_FIELDS = {
        "total_samples",
        "valid_samples",
        "invalid_samples",
        "total_size",
        "avg_technical_score",
        "avg_aesthetic_score",
        "avg_motion_score",
        "issues_by_type",
        "severity_distribution",
    }
    _RUNTIME_CONFIG_KEYS = {
        "parallel_jobs",
        "frame_cache_enabled",
        "video_decoder",
        "prefetch_workers",
        "prefetch_min_samples",
        "timing_enabled",
        "profile_resources",
        "cache_enabled",
    }

    @staticmethod
    def _deduplicate_modules(modules: List[PipelineModule]) -> List[PipelineModule]:
        """Collapse only duplicate canonical lip-sync compatibility requests."""
        result: List[PipelineModule] = []
        by_name: Dict[str, PipelineModule] = {}
        lip_sync_names = {"lip_sync_verse", "lip_sync_syncnet"}
        for module in modules:
            if module.name not in lip_sync_names:
                result.append(module)
                continue
            existing = by_name.get(module.name)
            if existing is None:
                by_name[module.name] = module
                result.append(module)
                continue
            if existing.config != module.config:
                differing = sorted(
                    key
                    for key in set(existing.config) | set(module.config)
                    if existing.config.get(key) != module.config.get(key)
                )
                raise ValueError(
                    f"Conflicting configurations for canonical module {module.name!r}; "
                    f"differing keys: {differing}"
                )
            for attr in (
                "_requested_module_name",
                "_legacy_output_aliases",
                "_legacy_lip_sync_protocol",
            ):
                incoming = getattr(module, attr, None)
                current = getattr(existing, attr, None)
                if incoming is not None and current is not None and incoming != current:
                    raise ValueError(
                        f"Conflicting compatibility modes for canonical module {module.name!r}"
                    )
                if incoming is not None and current is None:
                    setattr(existing, attr, deepcopy(incoming))
        return result

    def __init__(
        self,
        modules: List[PipelineModule],
        allow_provenance: Optional[Iterable[str]] = None,
        *,
        execution_mode: Literal["sample_first", "staged"] = "sample_first",
        required_fields: Optional[List[str]] = None,
        required_dataset_fields: Optional[List[str]] = None,
        required_backends: Optional[Dict[str, str]] = None,
        strict_input_capabilities: bool = False,
        sidecar_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        _weight_pool: Optional[Union[ModelWeightPool, Dict[tuple[Any, ...], Any]]] = None,
    ):
        if execution_mode not in ("sample_first", "staged"):
            raise ValueError(f"Unsupported pipeline execution mode: {execution_mode!r}")
        defaults = modules.requirements if isinstance(modules, _ProfileModules) else OutputRequirements()
        self.requirements = defaults.merged(
            required_fields, required_dataset_fields, required_backends
        )
        self._seen_inputs: Set[Path] = set()
        self._configured_sidecar_dir = sidecar_dir
        self._configured_run_id = run_id
        self._sidecars = SidecarWriter(sidecar_dir, run_id)
        self._dataset_sidecars: Dict[str, Dict[str, Any]] = {}
        self._seen_ids: Set[str] = set()
        self._output_writers: Dict[tuple[Path, str], str] = {}
        self._backend_versions: Dict[tuple[Path, str], str] = {}
        self._dataset_writers: Dict[str, str] = {}
        self._dataset_backends: Dict[str, tuple[Optional[str], Optional[str]]] = {}
        self._result_keys: Dict[Path, str] = {}
        self._decode_misses: Set[Path] = set()
        self._invalid_stats_fields: Set[str] = set()
        self._output_metadata: Dict[str, Dict[str, Any]] = {}
        self.execution_mode = execution_mode
        self._staged_active = False
        self.modules = self._deduplicate_modules(modules)
        self._legacy_module_aliases: Dict[str, str] = {}
        self._legacy_output_aliases: Dict[str, str] = {}
        self._legacy_lip_sync_protocol: Optional[str] = None
        for module in self.modules:
            requested_name = getattr(module, "_requested_module_name", None)
            if requested_name:
                existing = self._legacy_module_aliases.get(requested_name)
                if existing is not None and existing != module.name:
                    raise ValueError(
                        f"Legacy module {requested_name!r} resolves to both "
                        f"{existing!r} and {module.name!r}"
                    )
                self._legacy_module_aliases[requested_name] = module.name
            aliases = getattr(module, "_legacy_output_aliases", {})
            for canonical, legacy in aliases.items():
                if legacy in self._legacy_output_aliases.values():
                    raise ValueError(
                        f"Legacy output {legacy!r} is claimed by multiple lip-sync protocols"
                    )
                self._legacy_output_aliases[canonical] = legacy
            protocol = getattr(module, "_legacy_lip_sync_protocol", None)
            if protocol is not None:
                if (
                    self._legacy_lip_sync_protocol is not None
                    and self._legacy_lip_sync_protocol != protocol
                ):
                    raise ValueError("A pipeline cannot expose two legacy lip-sync protocols")
                self._legacy_lip_sync_protocol = protocol
        # Provenance gate: by default only "published" and "utility" fields let a
        # module run. Modules whose declared output fields are exclusively
        # "adapted"/"own" are excluded unless their classes were explicitly
        # allowed via the ``allow_provenance`` argument or the injected
        # ``[pipeline] allow_provenance`` config (a list like
        # ``["adapted", "own"]``). Modules declaring no provenance at all stay
        # allowed for backward compatibility (e.g. external plugins).
        valid_provenance = {"published", "adapted", "own", "utility"}
        self._allowed_provenance: Set[str] = {"published", "utility"}
        if isinstance(allow_provenance, str):
            allow_provenance = [allow_provenance]
        if allow_provenance:
            requested = {str(c).strip() for c in allow_provenance if str(c).strip()}
            unknown = requested - valid_provenance
            if unknown:
                raise ValueError(f"Unknown provenance classes: {sorted(unknown)}")
            self._allowed_provenance |= requested
        self._module_allowed_provenance: Dict[int, Set[str]] = {}
        for module in self.modules:
            module_allowed = set(self._allowed_provenance)
            extra = module.config.get("allow_provenance")
            if isinstance(extra, str):
                extra = [extra]
            if isinstance(extra, (list, tuple, set)):
                requested = {str(c).strip() for c in extra if str(c).strip()}
                unknown = requested - valid_provenance
                if unknown:
                    raise ValueError(
                        f"Unknown provenance classes for {module.name}: {sorted(unknown)}"
                    )
                module_allowed |= requested
            self._module_allowed_provenance[id(module)] = module_allowed
        self._provenance_excluded: Dict[str, str] = {}
        self._availability_excluded: Dict[str, str] = {}
        # field -> class map for stamping DatasetStats.metric_provenance from
        # add_dataset_metric() (the metric name is the only identifier there).
        self._dataset_field_provenance: Dict[str, str] = {}
        self._active_dataset_module: Optional[PipelineModule] = None
        dataset_owners: Dict[str, str] = {}
        for module in self.modules:
            try:
                meta = type(module)._runtime_metadata()
            except Exception:
                continue
            self._output_metadata[module.name] = meta
            prov_map = meta.get("provenance") or {}
            # Consider every marked output — including service side-channels
            # declared in ``provenance`` (e.g. ``detections`` on Sample) — so a
            # module with a utility role stays enabled even when its metrics
            # are own-class.
            classes = set(prov_map.values())
            if not classes and isinstance(getattr(type(module), "provenance", None), str):
                classes = {type(module).provenance}
            for f in meta.get("dataset_output_fields", {}):
                owner = dataset_owners.setdefault(f, module.name)
                if owner != module.name:
                    raise ValueError(
                        f"Conflicting dataset output {f!r} from {owner!r} and {module.name!r}"
                    )
                if f in prov_map and f not in self._dataset_field_provenance:
                    self._dataset_field_provenance[f] = prov_map[f]
            if classes and not (classes & self._module_allowed_provenance[id(module)]):
                self._provenance_excluded[module.name] = "+".join(sorted(classes))
        self.results: Dict[str, Sample] = {}
        self._checkpoint_changes: Optional[Dict[str, None]] = None
        self._cohort_complete = True
        self.staged_cohort_size = min(
            (max(1, int(m.config.get("staged_cohort_size", 256))) for m in self.modules),
            default=256,
        )
        self.effective_execution_mode = "sample_first"
        self._result_signatures: Dict[str, tuple[object, ...]] = {}
        self._result_manifests: Dict[str, Dict[str, Any]] = {}
        self.stats = DatasetStats(total_samples=0, valid_samples=0, invalid_samples=0, total_size=0)
        self._owned_modules: Set[int] = {id(m) for m in self.modules if m._mounted}
        self._batch_modules: List[PipelineModule] = []
        self._cohort_paths: Dict[str, None] = {}
        self._duplicate_inputs = 0
        self._invalid_dataset_values = 0
        self._incomplete_cohort = False
        self._accumulated_outputs: Dict[str, tuple[object, ...]] = {}
        self._restored_checkpoint = False
        self._hooks: Dict[str, Dict[str, Callable[[Sample], Sample]]] = {}
        self._profile = (
            RunProfile() if any(m.config.get("profile_resources") for m in self.modules) else None
        )
        self.module_timings: Dict[str, float] = {}
        self.last_phase_timings = PhaseTimings()
        self.module_call_counts: Dict[str, int] = {}
        self.module_failures: Dict[str, str] = {}
        # Per-sample/batch cache of exact frame indices and converted pixels.
        from .image import DEFAULT_FRAME_CACHE_BYTES, _FrameCache

        self._frame_cache = _FrameCache(DEFAULT_FRAME_CACHE_BYTES)
        self._prefetched_frame_caches: tuple[_FrameCache, ...] = ()
        self.prefetch_workers = max(
            (int(module.config.get("prefetch_workers", 0)) for module in self.modules), default=0
        )
        self.prefetch_min_samples = max(
            (max(1, int(m.config["prefetch_min_samples"])) for m in self.modules
             if "prefetch_min_samples" in m.config), default=2
        )
        deadlines = [
            float(m.config["video_decode_timeout"])
            for m in self.modules
            if m.config.get("video_decode_timeout") is not None
        ]
        if any(not math.isfinite(t) or t < 0 for t in deadlines):
            raise ValueError("video_decode_timeout must be finite and non-negative")
        self.video_decode_timeout = max(deadlines, default=120.0 if self.prefetch_workers else 0.0)
        self._decoder: Any = None
        self._decode_errors: Dict[Path, str] = {}
        self._runtime_resource_cache: Dict[tuple[Any, ...], Any] = {}
        self._weight_pool = _weight_pool
        self._pooled_resources: Dict[int, Any] = {}
        self._in_memory_inputs: Dict[Path, InMemoryMedia] = {}
        self.strict_input_capabilities = strict_input_capabilities
        self.unsupported_modules: Dict[str, str] = {}
        self._rgb_only = False
        self._shared_clip_rows: Mapping[tuple[Any, ...], Any] = {}
        self._runtime_value_cache: Dict[tuple[Any, ...], Any] = {}
        # Result/frame/runtime caching is a GLOBAL feature gated by config
        # (``[general] cache_enabled``), which runtime_module_config() injects
        # identically onto every module. Semantics: the global config gates the
        # feature; a single module opting out (``cache_enabled: false``) no
        # longer disables caching for the whole run. Both result- and
        # frame-cache flags therefore aggregate with any() and are only off when
        # caching is disabled for every module (e.g. global config false, or a
        # benchmark profile that turned it off everywhere).
        # ``content_hash_keys: true`` (off by default) makes media cache keys
        # depend on a content digest rather than size+mtime.
        self._cache_enabled = (
            any(bool(module.config.get("cache_enabled", True)) for module in self.modules)
            if self.modules
            else True
        )
        self._content_hash_keys = (
            any(bool(module.config.get("content_hash_keys", False)) for module in self.modules)
            if self.modules
            else False
        )
        self._frame_cache_enabled = (
            any(bool(module.config.get("frame_cache_enabled", True)) for module in self.modules)
            if self.modules
            else True
        ) and self._cache_enabled
        decoders = {
            module.config["video_decoder"] for module in self.modules
            if "video_decoder" in module.config
        }
        if not decoders <= {"opencv", "decord", "auto"} or len(decoders) > 1:
            raise ValueError("A pipeline must use one video_decoder: opencv, decord, or auto")
        # Auto selects the default OpenCV decoder unless decord is explicitly requested.
        self._video_decoder = "decord" if "decord" in decoders else "opencv"
        self._timing_enabled = (
            any(bool(module.config.get("timing_enabled", True)) for module in self.modules)
            if self.modules
            else True
        )
        # Maps stats field name -> canonical QualityMetrics field name
        self._AVG_METRIC_MAP: Dict[str, str] = {
            "avg_technical_score": "technical_score",
            "avg_aesthetic_score": "aesthetic_v25_score",
            "avg_motion_score": "motion_score",
        }
        self._metric_counts: Dict[str, int] = {k: 0 for k in self._AVG_METRIC_MAP}
        self._metric_sums: Dict[str, Fraction] = {}
        self._start_needs_reset = False

        # Give modules access to pipeline for batch metrics
        for module in self.modules:
            module.pipeline = self

    @property
    def frame_cache_stats(self) -> Dict[str, int]:
        """Cumulative decode counters, including prefetch and sequential streams."""
        return cast(Dict[str, int], self._frame_cache.stats_snapshot())

    def _stream_result(self, owner: PipelineModule, sample: Sample) -> Any:
        from .image import stream_video_frames

        key = ("stream", id(sample), sample.path)
        results = self._runtime_value_cache.setdefault(key, {})
        if owner not in results:
            subscribers = {}
            start = self.modules.index(owner)
            for module in self.modules[start:]:
                if not self._can_process(module):
                    continue
                hooks = self._hooks.get(module.name, {})
                if module is not owner and (
                    type(module).frame_subscriber is PipelineModule.frame_subscriber
                    or "before" in hooks
                ):
                    break
                if module in results:
                    continue
                try:
                    subscriber = module.frame_subscriber(sample)
                    if subscriber is not None:
                        subscribers[id(subscriber.consume)] = (module, subscriber)
                except Exception as exc:
                    logger.warning("Cannot initialize %s stream: %s", module.name, exc)

                if "after" in hooks:
                    break

            def failed(consume: Callable[..., None], error: Exception) -> None:
                module, _ = subscribers.pop(id(consume))
                results[module] = None
                logger.warning("%s stream failed: %s", module.name, error)

            try:
                stream_video_frames(
                    sample.path, [sub.consume for _, sub in subscribers.values()], on_error=failed,
                    timeout=self.video_decode_timeout, stats=self._frame_cache.stats,
                )
            except Exception as exc:
                logger.warning("Streaming %s failed: %s", sample.path, exc)
                for module, _ in subscribers.values():
                    results[module] = OSError(str(exc))
            else:
                for module, subscriber in subscribers.values():
                    try:
                        results[module] = subscriber.finish()
                    except Exception as exc:
                        results[module] = None
                        logger.warning("%s stream summary failed: %s", module.name, exc)
        if owner not in results:
            return None
        result = results[owner]
        if isinstance(result, OSError):
            self._decode_errors[sample.path] = str(result)
            return None
        return result

    @contextmanager
    def _frame_read_cache(self) -> Iterator["_FrameCache"]:
        from .image import _FrameCache

        if self._frame_cache_enabled:
            yield self._frame_cache
            return
        cache = _FrameCache(0)
        try:
            yield cache
        finally:
            self._frame_cache.stats.add(cache.stats_snapshot())

    @contextmanager
    def _scoped_in_memory_inputs(self, inputs: Sequence[InMemoryMedia]) -> Iterator[None]:
        previous = self._in_memory_inputs
        registry = previous.copy()
        self._in_memory_inputs = registry

        def register(media: InMemoryMedia) -> None:
            path = media.synthetic_path
            if registry.setdefault(path, media) is not media:
                raise ValueError(f"Conflicting RGB inputs for {path}. Supply distinct sample IDs.")

        try:
            for media in inputs:
                register(media)
                if isinstance(media.reference, InMemoryMedia):
                    register(media.reference)
            with pipeline_context(self):
                yield
        finally:
            registry.clear()
            self._in_memory_inputs = previous
            self._frame_cache.clear()
            self._runtime_value_cache.clear()

    def _memory_input(self, path: Path) -> Optional[InMemoryMedia]:
        key = _memory_path(path)
        return self._in_memory_inputs.get(key) if key is not None else None

    def read_frame_plan(
        self, path: Path, requests: Sequence["FrameRequest"]
    ) -> List[List[Any]]:
        """Return one ordered frame list per declaration, using this pipeline's decoder."""
        from ._decode import DecodeError, Decoder

        path = Path(path)
        if is_in_memory_path(path):
            from .image import _rgb_frame

            media = self._memory_input(path)
            if media is None:
                return [[] for _ in requests]
            return [
                [_rgb_frame(media, i, request.color, request.size)
                 for i in request.indices(media.num_frames)]
                for request in requests
            ]
        if self.video_decode_timeout and self._decoder is None:
            self._decoder = Decoder(self.video_decode_timeout)
        try:
            with self._frame_read_cache() as cache:
                return cast(List[List[Any]], cache.read_plan(
                    path, self._path_cache_state(path), requests,
                    decoder=self._video_decoder, isolated=self._decoder,
                ))
        except DecodeError as exc:
            self._decode_errors[path] = str(exc)
            self._decode_misses.add(path)
            raise

    def _frame_requests(self) -> tuple["FrameRequest", ...]:
        return tuple(
            request for module in self.modules if self._can_process(module)
            for request in module.frame_requests()
        )

    def _prepare_frame_cache(self, samples: List[Sample]) -> None:
        from .image import is_video_path

        self._frame_cache.clear()
        for cache in self._prefetched_frame_caches:
            self._frame_cache.absorb(cache)
        if self._prefetched_frame_caches or not self._frame_cache_enabled:
            return
        # Legacy hints alone remain opt-in via prefetch_workers.
        if not any(
            self._can_process(m) and type(m).frame_requests is not PipelineModule.frame_requests
            for m in self.modules
        ):
            return
        requests = self._frame_requests()
        if not requests:
            return
        for sample in samples:
            if not sample.is_video or is_in_memory_path(sample.path) or not is_video_path(sample.path):
                continue
            path = sample.path
            key = self._path_cache_state(path)
            if self.video_decode_timeout:
                from ._decode import DecodeError, Decoder

                if self._decoder is None:
                    self._decoder = Decoder(self.video_decode_timeout)
                try:
                    self._decoder.read(
                        self._frame_cache, path, key, None, "bgr", self._video_decoder,
                        limits=requests,
                    )
                except DecodeError as exc:
                    logger.warning("Frame prefetch failed: %s", exc)
            else:
                self._frame_cache.read(
                    path, key, None, "bgr", decoder=self._video_decoder, prefetch_limits=requests,
                )

    def _path_cache_state(self, path: Path) -> tuple[Any, ...]:
        """Key only decoded pixels by media state, independently of row inputs."""
        from .runtime import media_state_key

        media = self._memory_input(path)
        if media is not None:
            return cast(tuple[Any, ...], media.cache_state_key())
        return cast(tuple[Any, ...], media_state_key(path, strict=self._content_hash_keys))

    def _decode_video(
        self, path: Path, limit: Optional[int], color: str, known: bool = False, floor: bool = False,
        ordinals: Optional[Sequence[int]] = None,
    ) -> List[Any]:
        from ._decode import DecodeError, Decoder

        if self._decoder is None:
            self._decoder = Decoder(self.video_decode_timeout)
        try:
            with self._frame_read_cache() as cache:
                return cast(
                    List[Any],
                    self._decoder.read(
                        cache,
                        path,
                        self._path_cache_state(path),
                        limit,
                        color,
                        self._video_decoder,
                        known,
                        floor,
                        (),
                        ordinals,
                    ),
                )
        except DecodeError as exc:
            self._decode_errors[path] = str(exc)
            self._decode_misses.add(path)
            logger.warning("%s", exc)
            raise

    def _close_decoder(self) -> None:
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None

    @timed("decode.frames")
    def sample_frames(
        self, path: Path, max_frames: int = 8, color: str = "rgb", *, known_count_only: bool = False,
        floor_stride: bool = False, ordinals: Optional[Sequence[int]] = None,
    ) -> List[Any]:
        """Build the exact sampling grid and reuse frames shared with earlier grids."""
        from .image import is_video_path

        max_frames = max(0, int(max_frames))
        color = str(color)
        path = Path(path)
        if ordinals is not None:
            ordinals = tuple(ordinals)
        if max_frames == 0 or ordinals == ():
            return []
        if is_in_memory_path(path):
            from .image import FrameRequest, _rgb_frame, _video_indices

            media = self._memory_input(path)
            if media is None:
                return []
            indices = (
                FrameRequest(mode="ordinals", ordinals=ordinals).indices(media.num_frames)
                if ordinals is not None
                else _video_indices(media.num_frames, max_frames, floor_stride=floor_stride)
            )
            return [_rgb_frame(media, i, color) for i in indices]
        if self.video_decode_timeout and (ordinals is not None or floor_stride or is_video_path(path)):
            frames = self._decode_video(
                path, max_frames, color, known_count_only, floor_stride, ordinals
            )
        else:
            with self._frame_read_cache() as cache:
                frames = cache.read(
                    path, self._path_cache_state(path) if self._frame_cache_enabled else (),
                    max_frames, color, decoder=self._video_decoder, ordinals=ordinals,
                    known_count_only=known_count_only, floor_stride=floor_stride,
                )
        if not frames:
            self._decode_misses.add(path)
        return cast(List[Any], frames)

    @timed("decode.representative")
    def load_representative_frame(self, path: Path, color: str = "rgb") -> Optional[Any]:
        """Load the middle frame, including a cache hit from any earlier sampling grid."""
        from .image import is_video_path

        color = str(color)
        path = Path(path)
        if is_in_memory_path(path):
            from .image import _rgb_frame

            media = self._memory_input(path)
            return _rgb_frame(media, media.num_frames // 2, color) if media is not None else None
        if self.video_decode_timeout and is_video_path(path):
            frames = self._decode_video(path, None, color)
        else:
            with self._frame_read_cache() as cache:
                frames = cache.read(
                    path, self._path_cache_state(path) if self._frame_cache_enabled else (),
                    None, color, decoder=self._video_decoder,
                )
        if not frames:
            self._decode_misses.add(path)
        return frames[0] if frames else None

    def _record_module_timing(self, module_name: str, elapsed: float, calls: int = 1) -> None:
        if not self._timing_enabled:
            return
        self.module_timings[module_name] = self.module_timings.get(module_name, 0.0) + elapsed
        self.module_call_counts[module_name] = self.module_call_counts.get(module_name, 0) + calls

    def get_timing_report(self) -> Dict[str, Dict[str, float]]:
        """Return per-module runtime totals for the latest pipeline run."""
        report: Dict[str, Dict[str, float]] = {}
        for name, total_seconds in self.module_timings.items():
            calls = self.module_call_counts.get(name, 0)
            report[name] = {
                "seconds": total_seconds,
                "calls": float(calls),
                "avg_seconds": total_seconds / calls if calls else 0.0,
            }
        return report

    def get_runtime_resource(self, key: tuple[Any, ...], factory: Callable[[], Any]) -> Any:
        """Return a shared resource for this pipeline run."""
        if not self._cache_enabled:
            return factory()
        if key not in self._runtime_resource_cache:
            self._runtime_resource_cache[key] = factory()
        return self._runtime_resource_cache[key]

    def _clear_run_resources(self) -> None:
        self._runtime_resource_cache.clear()
        if self._pooled_resources:
            for module in self.modules:
                for name, value in vars(module).items():
                    if id(value) in self._pooled_resources:
                        setattr(module, name, None)
            self._pooled_resources.clear()

    def _clear_runtime_values(self) -> None:
        """Release per-sample payloads while retaining run-wide CLIP counters."""
        from .runtime import _ClipFeatureCache

        key = ("clip_frame_features",)
        cache = self._runtime_value_cache.get(key)
        self._runtime_value_cache.clear()
        if isinstance(cache, _ClipFeatureCache):
            cache.clear()
            self._runtime_value_cache[key] = cache

    def get_runtime_value(self, key: tuple[Any, ...], factory: Callable[[], Any]) -> Any:
        """Return a shared value for the sample currently being processed."""
        if not self._cache_enabled:
            return factory()
        if key not in self._runtime_value_cache:
            self._runtime_value_cache[key] = factory()
        return self._runtime_value_cache[key]

    def get_model_weights(
        self, key: tuple[Any, ...], factory: Callable[[], Any], *, identity_key: Any = None
    ) -> Any:
        """Get an explicitly reusable inference resource from the run owner."""
        if isinstance(self._weight_pool, ModelWeightPool):
            value = self._weight_pool.get_or_load(key, factory, identity_key=identity_key)
            # Modules may unpack a (model, processor, key) tuple into separate attributes.
            if self._owned_modules:
                resources = value if isinstance(value, tuple) else (value,)
                if isinstance(value, tuple) and value:
                    self._pooled_resources[id(value)] = value
                for resource in resources:
                    if not isinstance(resource, (str, bytes, int, float, type(None), tuple)):
                        self._pooled_resources[id(resource)] = resource
            return value
        if self._staged_active or not self._cache_enabled or self._weight_pool is None:
            return self.get_runtime_resource(key, factory)
        if key not in self._weight_pool:
            self._weight_pool[key] = factory()
        return self._weight_pool[key]

    def peek_runtime_value(self, key: tuple[Any, ...], default: Any = None) -> Any:
        """Return a cached runtime value without constructing it."""
        return self._runtime_value_cache.get(key, default)

    def set_runtime_value(self, key: tuple[Any, ...], value: Any) -> None:
        """Store a value in the current runtime cache."""
        self._runtime_value_cache[key] = value

    @classmethod
    def _identity_digest(cls, value: Any) -> str:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), default=cls._normalize_fingerprint_value
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def _sample_cache_signature(cls, sample: Sample) -> tuple[object, ...]:
        """Freeze caller inputs, including pre-existing metrics, before module writes."""
        context = sample.canonical_model_dump(exclude_none=True)
        return ("sample", cls._identity_digest(context))

    def _input_snapshot(self, sample: Sample) -> tuple[tuple[object, ...], Dict[str, Any]]:
        key = _input_path(sample.path)
        identifier = sample.metadata.get("sample_id", sample.metadata.get("id"))
        if key in self._seen_inputs or (
            identifier is not None and str(identifier) in self._seen_ids
        ):
            self._duplicate_inputs += 1
        self._seen_inputs.add(key)
        if identifier is not None:
            self._seen_ids.add(str(identifier))
        canonical = self._result_keys.get(key)
        source = sample
        if canonical is not None and canonical != str(sample.path):
            source = sample.model_copy(update={"path": Path(canonical)})
        snapshot = self._sample_cache_signature(source), self._sample_state_manifest(source)
        self._sanitize_input(sample)
        return snapshot

    def _prepare_rgb(self, samples: Sequence[Sample], *, rgb_only: bool = False) -> None:
        """Check the whole request before dispatching even the first module."""
        unsupported = {
            module.name: list(module.required_input_capabilities)
            for module in self.modules
            if not module.supports_in_memory_rgb
            and module.name not in self._provenance_excluded
            and module.name not in self._availability_excluded
        }
        if self.strict_input_capabilities and unsupported:
            raise ValueError("Unsupported RGB modules: " + ", ".join(unsupported))
        self._rgb_only = rgb_only
        for name, required in unsupported.items():
            reason = "UNSUPPORTED_INPUT: requires " + ", ".join(required)
            self.unsupported_modules[name] = reason
            for sample in samples:
                if not is_in_memory_path(sample.path):
                    continue
                statuses = sample.metadata.setdefault("unsupported_modules", {})
                if name in statuses:
                    continue
                details = {"status": "UNSUPPORTED_INPUT", "required_capabilities": list(required)}
                statuses[name] = details
                sample.validation_issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING, issue_type="unsupported_input",
                    message=reason, details={"module": name, **details},
                ))

    def _can_process(self, module: PipelineModule) -> bool:
        return (
            module._mounted
            and module.name not in self.module_failures
            and not self._module_is_excluded(module.name)
        )

    def _module_is_excluded(self, module_name: str) -> bool:
        return (
            module_name in self._provenance_excluded or module_name in self._availability_excluded
            or (self._rgb_only and module_name in self.unsupported_modules)
        )

    @classmethod
    def _normalize_fingerprint_value(cls, value: Any) -> Any:
        """Convert module config values into a stable, JSON-serializable structure."""
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {
                str(key): cls._normalize_fingerprint_value(sub_value)
                for key, sub_value in sorted(value.items(), key=lambda item: str(item[0]))
                if str(key) not in cls._RUNTIME_CONFIG_KEYS
            }
        if isinstance(value, (list, tuple)):
            return [cls._normalize_fingerprint_value(item) for item in value]
        if isinstance(value, set):
            return [
                cls._normalize_fingerprint_value(item)
                for item in sorted(value, key=lambda item: repr(item))
            ]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        try:
            import numpy as np

            if isinstance(value, np.generic):
                return cls._normalize_fingerprint_value(value.item())
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    return cls._normalize_fingerprint_value(value.tolist())
                contiguous = np.ascontiguousarray(value)
                return {
                    "__ndarray__": True,
                    "dtype": str(contiguous.dtype),
                    "shape": list(contiguous.shape),
                    "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
                }
        except ImportError:
            pass
        return str(value)

    @staticmethod
    def _module_source_digest(module: PipelineModule) -> str:
        """Return a stable digest of every implementation input used for scoring.

        Managed modules execute outside the host interpreter, so their dependency
        specification and bridge/worker implementation are part of the metric just
        as surely as the module class itself.  This method deliberately only reads
        source and registry data; cache fingerprinting must never provision a runtime.
        """
        digest = hashlib.sha256()

        def add_file(path: Path, label: str) -> None:
            try:
                content = path.read_bytes()
            except OSError:
                content = b"<missing>"
            digest.update(label.encode("utf-8", errors="replace"))
            digest.update(b"\0")
            digest.update(content)
            digest.update(b"\0")

        try:
            module_path = Path(inspect.getfile(module.__class__))
            add_file(module_path, "module")
        except (OSError, TypeError):
            module_path = None
            try:
                source = inspect.getsource(module.__class__)
            except (OSError, TypeError):
                source = f"{module.__class__.__module__}.{module.__class__.__qualname__}"
            digest.update(b"module\0" + source.encode("utf-8", errors="replace") + b"\0")

        if module_path is not None:
            for source_name in sorted(
                (str(item) for item in getattr(module.__class__, "implementation_sources", ()))
            ):
                source_path = (module_path.parent / source_name).resolve()
                if source_path.is_dir():
                    for child in sorted(
                        path
                        for path in source_path.rglob("*")
                        if path.is_file()
                        and path.suffix.lower() in {".py", ".json", ".toml", ".yaml", ".yml"}
                    ):
                        add_file(
                            child,
                            f"implementation:{source_name}/{child.relative_to(source_path).as_posix()}",
                        )
                else:
                    add_file(source_path, f"implementation:{source_name}")

        try:
            from dataclasses import asdict

            from .backend_dependencies import (
                get_backend_dependency,
                managed_pip_options,
                managed_requirements,
            )

            dependency = get_backend_dependency(module.name)
            if dependency is not None:
                spec = asdict(dependency)
                spec["managed_requirements"] = list(managed_requirements(dependency))
                spec["managed_pip_options"] = list(managed_pip_options(dependency))
                digest.update(
                    b"managed-spec\0"
                    + json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    + b"\0"
                )
                package_root = Path(__file__).parent
                for helper in (
                    "backend_dependencies.py",
                    "managed_runtime.py",
                    "managed_native.py",
                    "managed_module.py",
                    "_managed_module_worker.py",
                    "_managed_protocol.py",
                ):
                    add_file(package_root / helper, f"managed-helper:{helper}")
        except (ImportError, TypeError, ValueError):
            # Source digesting remains usable for plugin modules that run without
            # Ayase's managed-runtime catalog.
            pass

        return digest.hexdigest()

    def _runtime_environment_fingerprint(self) -> Dict[str, Any]:
        """Capture runtime versions that can materially change metric values."""
        import platform
        from importlib import metadata as importlib_metadata

        packages = {"numpy", "opencv-python", "pydantic", "torch", "transformers"}
        if self._video_decoder == "decord":
            packages.add("decord")
        for module in self.modules:
            packages.update(str(package) for package in module.required_packages)

        versions: Dict[str, str] = {}
        for package in sorted(packages):
            try:
                versions[package] = importlib_metadata.version(package)
            except importlib_metadata.PackageNotFoundError:
                continue

        try:
            ayase_version = importlib_metadata.version("ayase")
        except importlib_metadata.PackageNotFoundError:
            ayase_version = str(getattr(sys.modules.get("ayase"), "__version__", "unknown"))

        return {
            "ayase": ayase_version,
            "python": platform.python_version(),
            "packages": versions,
        }

    def _pipeline_fingerprint(self) -> Dict[str, Any]:
        """Describe the active module stack for cache/state compatibility checks."""
        return {
            "cache_protocol": 3,
            "content_hash_keys": self._content_hash_keys,
            "allow_provenance": sorted(self._allowed_provenance),
            "hooks": sorted(self._hooks),
            **({"video_decoder": self._video_decoder} if self._video_decoder != "opencv" else {}),
            **(
                {
                    "execution_mode": "staged",
                    "effective_execution_mode": (
                        "staged" if self._can_run_staged() else "sample_first"
                    ),
                    "stage_protocol": 6,
                    "video_decoder": self._video_decoder,
                }
                if self.execution_mode == "staged"
                else {}
            ),
            "runtime": self._runtime_environment_fingerprint(),
            "modules": [
                {
                    "name": module.name,
                    "class": f"{module.__class__.__module__}.{module.__class__.__qualname__}",
                    "source_sha256": self._module_source_digest(module),
                    "config": self._normalize_fingerprint_value(module.config),
                    "models": self._normalize_fingerprint_value(module.models),
                    "test_mode": module.test_mode,
                }
                for module in self.modules
            ],
        }

    def _module_cache_identity(self) -> str:
        modules = [
            (module.name, module.config, module.models, module.test_mode)
            for module in self.modules
        ]
        return self._identity_digest(self._normalize_fingerprint_value(modules))

    def _path_state_snapshot(self, path: Optional[Path]) -> Optional[Dict[str, Any]]:
        if path is None:
            return None
        if is_in_memory_path(path):
            media = self._memory_input(path)
            return {
                "path": str(path),
                "size": media.frames.nbytes if media is not None else None,
                "digest": self._identity_digest(media.cache_state_key()) if media else None,
            }
        resolved, size, mtime, *digest = self._path_cache_state(path)
        state = {"path": str(path), "resolved": resolved, "size": size, "mtime_ns": mtime}
        if digest:
            state["digest"] = digest[0] if isinstance(digest[0], str) else None
        return state

    _INPUT_FILES = ("media", "reference", "mask", "style", "caption_source", "source_video")

    def _sample_state_manifest(self, sample: Sample) -> Dict[str, Any]:
        """Record the original dependencies, never paths inferred from module output."""
        manifest: Dict[str, Any] = {
            "strict": self._content_hash_keys,
            "modules": self._module_cache_identity(),
            "media": self._path_state_snapshot(sample.path),
            "reference": self._path_state_snapshot(sample.reference_path),
            "mask": self._path_state_snapshot(sample.reference_mask_path),
            "style": self._path_state_snapshot(sample.style_reference_path),
            "caption_source": self._path_state_snapshot(
                sample.caption.source_file if sample.caption else None
            ),
            "source_video": self._path_state_snapshot(sample.source_video),
        }
        if sample.input_version is not None and not sample.input_version.strip():
            manifest["invalid"] = True
        for field in self._INPUT_FILES:
            state = manifest[field]
            if state is not None and (
                state["size"] is None or (self._content_hash_keys and not state["digest"])
            ):
                # Keep path occurrences for cohort deduplication even without a usable key.
                manifest["invalid"] = True
        return manifest

    def _sample_matches_manifest(self, manifest: Dict[str, Any]) -> bool:
        """Recheck the original dependency set at commit, checkpoint and restore."""
        if (
            manifest.get("invalid")
            or manifest.get("strict") != self._content_hash_keys
            or manifest.get("modules") != self._module_cache_identity()
            or not manifest.get("media")
        ):
            return False
        for field in self._INPUT_FILES:
            if field not in manifest:
                return False
            state = manifest[field]
            if state is None:
                continue
            if state["size"] is None or (self._content_hash_keys and not state.get("digest")):
                return False
            if state != self._path_state_snapshot(Path(state["path"])):
                return False
        return True

    @staticmethod
    def _sample_size(sample: Sample) -> int:
        """Return the best-known on-disk size for a sample."""
        if sample.video_metadata:
            return cast(int, sample.video_metadata.file_size)
        if sample.image_metadata:
            return cast(int, sample.image_metadata.file_size)
        if not is_in_memory_path(sample.path) and sample.path.exists():
            try:
                return cast(int, sample.path.stat().st_size)
            except OSError:
                logger.debug(f"Failed to stat size for {sample.path}")
        return 0

    def _reset_rebuilt_stats(self) -> None:
        """Reset sample-derived aggregate stats before rebuilding from results."""
        self.stats = DatasetStats(total_samples=0, valid_samples=0, invalid_samples=0, total_size=0)
        self._metric_counts = {k: 0 for k in self._AVG_METRIC_MAP}
        self._metric_sums = {}

    def _update_average_stat(self, stats_field: str, value: Optional[float], delta: int) -> None:
        """Apply or remove a sample value from a running average."""
        try:
            if value is None or not math.isfinite(value):
                return
        except OverflowError:
            # The exact integer is reportable but cannot enter a float average.
            return
        count = self._metric_counts[stats_field]
        if count == 0 and delta < 0:
            return
        # Exact totals make removing a contribution reversible even after cancellation.
        count += delta
        self._metric_counts[stats_field] = count
        if not count:
            self._metric_sums.pop(stats_field, None)
            setattr(self.stats, stats_field, None)
            return
        total = self._metric_sums.get(stats_field, Fraction()) + delta * Fraction(float(value))
        self._metric_sums[stats_field] = total
        setattr(self.stats, stats_field, float(total / count))

    @staticmethod
    def _update_issue_counter(counter: Dict[str, int], key: str, delta: int) -> None:
        """Increment or decrement a keyed counter, removing empty entries."""
        new_value = counter.get(key, 0) + delta
        if new_value > 0:
            counter[key] = new_value
        else:
            counter.pop(key, None)

    @staticmethod
    def _issue_type_key(issue: "ValidationIssue") -> str:
        """Return a stable category key for ``issues_by_type`` aggregation.

        Prefers the structured ``issue_type`` field. Only when it is absent does
        it fall back to a message prefix, while rejecting Windows drive-letter
        prefixes such as ``"C"`` from ``"C:\\clip.mp4: too dark"``.
        """
        issue_type = getattr(issue, "issue_type", None)
        if issue_type:
            return str(issue_type)
        message = issue.message or ""
        head, sep, rest = message.partition(":")
        if (
            sep
            and head
            and len(head) <= 40
            and "\\" not in head
            and "/" not in head
            # Reject Windows drive letters, e.g. "C:\\..." / "D:/...".
            and not (len(head) == 1 and head.isalpha() and rest[:1] in ("\\", "/"))
        ):
            return head
        return message[:40] or "issue"

    def _apply_sample_stats(self, sample: Sample, delta: int) -> None:
        """Apply or remove a sample's contribution from aggregate stats."""
        self.stats.total_samples += delta
        if sample.is_valid:
            self.stats.valid_samples += delta
        else:
            self.stats.invalid_samples += delta

        self.stats.total_size += self._sample_size(sample) * delta

        qm = sample.quality_metrics
        if qm:
            # Canonical fields live in the instance dict. Missing names must not
            # trigger deprecated aliases (including protocol-specific lip sync).
            fields = vars(qm)
            for stats_field, qm_field in self._AVG_METRIC_MAP.items():
                self._update_average_stat(stats_field, fields.get(qm_field), delta)

        for issue in sample.validation_issues:
            sev = issue.severity.value
            self._update_issue_counter(self.stats.severity_distribution, sev, delta)
            key = self._issue_type_key(issue)
            self._update_issue_counter(self.stats.issues_by_type, key, delta)

    def _store_result(
        self,
        key: str,
        sample: Sample,
        *,
        signature: tuple[object, ...],
        manifest: Dict[str, Any],
    ) -> None:
        """Store a processed sample while keeping aggregate stats consistent."""
        if sample.quality_metrics is not None and self._legacy_lip_sync_protocol is not None:
            sample.quality_metrics._set_lip_sync_legacy_protocol(self._legacy_lip_sync_protocol)
        key = self._result_keys.setdefault(_input_path(key), key)
        previous = self.results.get(key)
        if previous is not None:
            self._apply_sample_stats(previous, -1)
        self.results[key] = sample
        self._cohort_paths.setdefault(key, None)
        if self._has_accumulators():
            # A module can populate metadata or embeddings in place. Remember
            # that output only when it differs from the original input.
            output_signature = self._sample_cache_signature(sample)
            if output_signature != signature:
                self._accumulated_outputs[key] = output_signature
        if self._checkpoint_changes is not None:
            self._checkpoint_changes[key] = None
        if not manifest.get("invalid") and not self._sample_matches_manifest(manifest):
            logger.warning("Input changed or unavailable, skipping cache for %s", key)
            manifest["invalid"] = True
        self._result_signatures[key] = signature
        self._result_manifests[key] = manifest
        self._apply_sample_stats(sample, 1)

    def _restore_saved_stats(self, saved_stats: DatasetStats) -> None:
        """Restore persisted dataset-level metrics that are not rebuilt from samples."""
        for field in DatasetStats.model_fields:
            if field in self._REBUILT_STATS_FIELDS:
                continue
            setattr(self.stats, field, getattr(saved_stats, field))

    def _clear_loaded_state(self, *, keep_paths: bool = False) -> None:
        """Reset cached results and rebuilt stats before replacing state."""
        self._restored_checkpoint = False
        self._invalid_dataset_values = 0
        if not keep_paths:
            self._cohort_paths = {}
        self._incomplete_cohort = False
        self.results = {}
        self._result_signatures = {}
        self._result_manifests = {}
        self._result_keys = {_input_path(k): k for k in self._cohort_paths}
        self._output_writers = {}
        self._backend_versions = {}
        self._dataset_writers = {}
        self._dataset_backends = {}
        self._reset_rebuilt_stats()

    def register_batch_module(self, module: PipelineModule) -> None:
        """Register a module that needs batch processing.

        Batch modules are called after all samples are processed via on_dispose().
        They can compute dataset-level metrics (e.g., FVD, KVD).

        Args:
            module: The module to register as batch processor
        """
        if self._staged_active and self._stage_can_release(module):
            raise RuntimeError("Dataset accumulators cannot register during staged execution")
        if module not in self._batch_modules:
            self._batch_modules.append(module)
            logger.debug(f"Registered batch module: {module.name}")

    def add_hook(
        self,
        module_name: str,
        *,
        before: Optional[Callable[[Sample], Sample]] = None,
        after: Optional[Callable[[Sample], Sample]] = None,
    ) -> None:
        """Register before/after hooks for a module.

        Hooks are called around ``module.process(sample)`` inside
        ``process_sample()``.  A *before* hook can modify the sample
        (e.g. condense a caption) before the module sees it; an *after*
        hook can restore the original state so subsequent modules are
        unaffected.

        Calling ``add_hook`` again for the same *module_name* replaces
        previously registered callbacks.

        Args:
            module_name: ``PipelineModule.name`` of the target module.
            before: ``(Sample) -> Sample`` called before ``process()``.
            after:  ``(Sample) -> Sample`` called after ``process()``.
        """
        if self._staged_active and (before is not None or after is not None):
            raise RuntimeError("Register pipeline hooks before starting staged execution")
        entry: Dict[str, Callable[[Sample], Sample]] = {}
        if before is not None:
            entry["before"] = before
        if after is not None:
            entry["after"] = after
        if entry:
            canonical_name = self._legacy_module_aliases.get(module_name, module_name)
            if self._restored_checkpoint:
                self._clear_loaded_state(keep_paths=True)
            self._hooks[canonical_name] = entry

    def record_sidecar(
        self, sample: Sample, method: str, payload: Dict[str, Any], *,
        summary: Optional[Dict[str, Any]] = None, coverage: Optional[float] = None,
        schema_version: int = SIDECAR_SCHEMA_VERSION,
    ) -> SidecarRef:
        """Attach a versioned payload without embedding it in the sample."""
        candidate = sample.metadata.get("candidate_id")
        ref = self._sidecars.write(
            method, payload, sample_key=str(sample.path),
            candidate_id=str(candidate) if candidate is not None else None,
            summary=summary, coverage=coverage, schema_version=schema_version,
        )
        sample.metadata.setdefault("sidecar_refs", {})[method] = vars(ref).copy()
        if self._checkpoint_changes is not None:
            key = self._result_keys.get(_input_path(sample.path))
            if key is not None and self.results.get(key) is sample:
                self._checkpoint_changes[key] = None
        return ref

    def record_dataset_sidecar(
        self, method: str, payload: Dict[str, Any], *,
        summary: Optional[Dict[str, Any]] = None, coverage: Optional[float] = None,
        schema_version: int = SIDECAR_SCHEMA_VERSION,
    ) -> SidecarRef:
        """Attach a versioned payload to the run status."""
        ref = self._sidecars.write(
            method, payload, summary=summary, coverage=coverage, schema_version=schema_version,
        )
        self._dataset_sidecars[method] = vars(ref).copy()
        return ref

    def add_dataset_metric(self, metric_name: str, value: Any) -> None:
        """Add a dataset-level metric to stats.

        Used by batch metric modules (FVD, KVD, etc.) to store their results.

        Args:
            metric_name: Name of the metric (e.g., "fvd", "kvd")
            value: Metric value
        """
        if self._incomplete_cohort:
            return
        prov_class: Optional[str] = None
        active = self._active_dataset_module
        if active is not None and self._module_is_excluded(active.name):
            return
        if active is not None:
            prov_class = type(active).field_provenance().get(metric_name)
            allowed = self._module_allowed_provenance.get(id(active), self._allowed_provenance)
            if prov_class and prov_class not in allowed:
                logger.warning(
                    "Ignoring dataset metric %s from %s: provenance %s is not allowed",
                    metric_name,
                    active.name,
                    prov_class,
                )
                return
        if prov_class is None:
            prov_class = self._dataset_field_provenance.get(metric_name)

        invalid = _non_finite_count(value)
        if invalid:
            self._invalid_stats_fields.add(metric_name)
            self._invalid_dataset_values += invalid
            logger.warning("Rejected %d non-finite values in %s", invalid, metric_name)
            return
        # Store in DatasetStats
        if hasattr(self.stats, metric_name):
            setattr(self.stats, metric_name, value)
            if active is not None and metric_name in self.requirements.required_dataset_fields:
                self._dataset_writers[metric_name] = active.name
                backend = getattr(active, "_backend", None)
                version = getattr(active, "backend_version", None) or getattr(active, "_backend_version", None)
                self._dataset_backends[metric_name] = (
                    str(backend) if backend else None, str(version) if version is not None else None
                )
            if value is None:
                self.stats.metric_provenance.pop(metric_name, None)
            elif prov_class:
                self.stats.metric_provenance[metric_name] = prov_class
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                logger.info("Dataset metric %s = %.4f", metric_name, value)
            else:
                logger.info("Dataset metric %s updated", metric_name)
        else:
            logger.warning(f"Unknown dataset metric: {metric_name}")

    def start(self) -> None:
        """Prepare all modules for execution."""
        try:
            self._start_run()
        except BaseException:
            try:
                self._dispose_modules(self.modules, [])
            finally:
                self._frame_cache.clear()
                self._clear_runtime_values()
                self._close_decoder()
                self._clear_run_resources()
                self._start_needs_reset = True
            raise

    def _start_run(self) -> None:
        if self._start_needs_reset:
            self.unsupported_modules.clear()
            self._rgb_only = False
        self._reset_run()
        self._staged_active = self._can_run_staged()
        self.effective_execution_mode = "staged" if self._staged_active else "sample_first"
        if not self._staged_active and self.execution_mode == "staged":
            logger.warning(
                "Falling back to sample_first execution (hooks=%s, incompatible=%s)",
                sorted(self._hooks),
                [m.name for m in self.modules if not self._stage_supported(m)],
            )
        if not self._staged_active:
            self._mount_modules(self.modules)

        if self.results and self._has_accumulators():
            # Checkpoints contain sample results, not the accumulators of
            # distribution metrics. Replay the input cohort to rebuild them.
            logger.info("Replaying input cohort for dataset-level metrics")
            self._clear_loaded_state(keep_paths=True)

    def _can_run_staged(self) -> bool:
        if self.execution_mode != "staged" or self._hooks or not self.modules:
            return False

        return all(self._stage_supported(m) for m in self.modules)

    @classmethod
    def _stage_supported(cls, module: PipelineModule) -> bool:
        from .base_modules import BatchMetricModule

        return cls._stage_can_release(module) or (
            isinstance(module, BatchMetricModule)
            and bool(type(module).__dict__.get("stage_accumulator_safe", False))
        )

    @staticmethod
    def _stage_can_release(module: PipelineModule) -> bool:
        cls = type(module)
        # Exact stateless built-ins only. Plugins and subclasses must opt in.
        local = (cls.__module__, cls.__name__) in _CPU_STAGES
        return (
            (local or bool(cls.__dict__.get("stage_safe", False)))
            and cls.post_process is PipelineModule.post_process
            and module.cohort_policy == "independent"
        )

    def _run_lifecycle_modules(self) -> List[PipelineModule]:
        if not self._staged_active:
            return self.modules
        return [module for module in self.modules if not self._stage_can_release(module)]

    def _stage_key(self, module: PipelineModule) -> object:
        if self._stage_can_release(module):
            cls = type(module)
            if (cls.__module__, cls.__name__) in _CPU_STAGES:
                return "cpu"
            group = cls.__dict__.get("stage_group")
            if group is not None:
                return group
        return object()

    def _reset_run(self) -> None:
        """Reset run state before any module is mounted."""
        if self._start_needs_reset:
            self._sidecars = SidecarWriter(self._configured_sidecar_dir, self._configured_run_id)
            self._dataset_sidecars.clear()
            self._clear_loaded_state()
            self._start_needs_reset = False
        elif self._invalid_dataset_values:
            # Dataset writes cannot be attributed to individual cache rows.
            self._clear_loaded_state(keep_paths=True)
        if self._profile is not None:
            self._profile = RunProfile()
        self._cohort_complete = True
        self._duplicate_inputs = 0
        self._seen_inputs.clear()
        self._seen_ids.clear()
        if not self._restored_checkpoint:
            self._output_writers.clear()
            self._backend_versions.clear()
            self._dataset_writers.clear()
            self._dataset_backends.clear()
        self._decode_misses.clear()
        self._invalid_stats_fields.clear()
        self._invalid_dataset_values = 0
        self._accumulated_outputs.clear()
        for module in self.modules:
            if module.cohort_policy == "replay":
                self.register_batch_module(module)
                module.reset_cohort()
        self.module_timings = {}
        self.last_phase_timings = PhaseTimings()
        self.module_call_counts = {}
        self.module_failures = {}
        self._availability_excluded = {}
        self._frame_cache.clear()
        self._frame_cache.reset_stats()
        self._runtime_value_cache = {}
        # Inert/unusable implementations never mount. Existing expert wrappers
        # can still detect their real backend without changing standard-install
        # readiness or substituting another score.
        for module in self.modules:
            if (
                type(module).implementation_status == "unimplemented"
                and not type(module).supports_expert_backend
            ):
                self._availability_excluded[module.name] = "implementation_unavailable"
        if self._provenance_excluded:
            logger.info(
                "Provenance filter excluded %d module(s) (allowed: %s): %s. "
                "Set allow_provenance to run them.",
                len(self._provenance_excluded),
                ", ".join(sorted(self._allowed_provenance)),
                ", ".join(
                    f"{name} ({classes})"
                    for name, classes in sorted(self._provenance_excluded.items())
                ),
            )
        if self._availability_excluded:
            logger.warning(
                "Implementation unavailable for %d module(s): %s",
                len(self._availability_excluded),
                ", ".join(sorted(self._availability_excluded)),
            )

    @timed("mount")
    def _mount_modules(self, modules: Sequence[PipelineModule]) -> None:
        """Mount a module group and run its per-run setup in order."""
        for module in modules:
            if self._module_is_excluded(module.name):
                continue
            logger.debug("Mounting module %s", module.name)
            self._owned_modules.add(id(module))
            try:
                if not getattr(module, "_mounted", False):
                    module.on_mount()
                    # on_mount() sets _mounted = True only when setup() succeeds.
                    # Do NOT force-set it here — modules with missing packages
                    # must remain unmounted so process_sample() skips them.
            except Exception as e:
                logger.error(f"Error in on_mount for module {module.name}: {e}")
                self.module_failures[module.name] = f"mount failed: {type(e).__name__}: {e}"
            if not getattr(module, "_mounted", False):
                self.module_failures.setdefault(module.name, "module did not mount")
            elif (
                (
                    type(module).requires_external_backend
                    or type(module).implementation_status == "unimplemented"
                )
                and not getattr(module, "_backend", None)
                and not getattr(module, "_ml_available", False)
                and not getattr(module, "_available", False)
            ):
                self._availability_excluded[module.name] = "external_backend_unavailable"
            elif (
                getattr(module, "_backend", None) == "unavailable"
                and not getattr(module, "_ml_available", False)
                and not getattr(module, "_available", False)
            ):
                self.module_failures.setdefault(module.name, "backend unavailable")
        for module in modules:
            if module.name in self.module_failures or self._module_is_excluded(module.name):
                continue
            on_execute = getattr(module, "on_execute", None)
            if not callable(on_execute):
                continue
            try:
                on_execute()
            except Exception as e:
                logger.error(f"Error in on_execute for module {module.name}: {e}")
                self.module_failures[module.name] = f"on_execute failed: {type(e).__name__}: {e}"

    def _cohort_covered(self) -> bool:
        if self._has_accumulators():
            return list(self.results) == list(self._cohort_paths)
        if any(m.cohort_policy == "rows" for m in self.modules):
            return len(self.results) == len(self._cohort_paths)
        return True

    def get_run_status(self) -> Dict[str, Any]:
        """Return requested/mounted module coverage for the current run."""
        requested = [module.name for module in self.modules]
        failed = dict(self.module_failures)
        failed_samples = {
            path: list(sample.failed_modules)
            for path, sample in self.results.items()
            if sample.failed_modules
        }
        incomplete = self._incomplete_cohort or not self._cohort_covered()
        status: Dict[str, Any] = {
            "non_finite_count": self._invalid_dataset_values + sum(
                (issue.details or {}).get("non_finite_count", 0)
                for sample in self.results.values()
                for issue in sample.validation_issues if issue.issue_type == "module_error"
            ),
            "duplicate_inputs": self._duplicate_inputs,
            "incomplete_cohort": incomplete,
            "complete": (
                not incomplete
                and not self._invalid_dataset_values
                and not failed
                and not failed_samples
                and not self._availability_excluded
                and not self._provenance_excluded
            ),
            **(
                {"profile": {**self._profile.report(), "modules": self.get_timing_report()}}
                if self._profile is not None
                else {}
            ),
            "execution_mode": self.effective_execution_mode,
            "requested_modules": requested,
            "mounted_modules": [
                name
                for name in requested
                if name not in failed and not self._module_is_excluded(name)
            ],
            "module_failures": failed,
            "failed_samples": failed_samples,
            "provenance_excluded": dict(self._provenance_excluded),
            "availability_excluded": dict(self._availability_excluded),
        }

        if self._dataset_sidecars:
            status["sidecar_refs"] = deepcopy(self._dataset_sidecars)
        if self.unsupported_modules:
            status["unsupported_modules"] = dict(self.unsupported_modules)
        if self.requirements.enabled:
            from ._reporting import output_coverage

            status.update(output_coverage(self))
            status["complete"] = status["complete"] and status["required_outputs_satisfied"]
        return status

    def _stats_snapshot(self) -> DatasetStats:
        snapshot: DatasetStats = self.stats.model_copy()
        for key, value in vars(snapshot).items():
            if value is not None and type(value) not in (int, float, str, bool):
                snapshot.__dict__[key] = deepcopy(value)
        return snapshot

    def _sanitize_stats(self, previous: Optional[DatasetStats] = None) -> None:
        for field, value in vars(self.stats).items():
            if value is None:
                continue
            invalid = _non_finite_count(value)
            if invalid:
                self._invalid_stats_fields.add(field)
                self._invalid_dataset_values += invalid
                logger.warning("Rejected %d non-finite values in %s", invalid, field)
                setattr(self.stats, field, getattr(previous, field) if previous else None)
                prior = previous.metric_provenance.get(field) if previous else None
                if prior:
                    self.stats.metric_provenance[field] = prior
                else:
                    self.stats.metric_provenance.pop(field, None)

    @classmethod
    def _sanitize_input(cls, sample: Sample) -> None:
        qm = sample.quality_metrics
        if qm is None:
            return
        for field, value in vars(qm).items():
            if value is None or field in qm._NON_METRIC_FIELDS:
                continue
            count = _non_finite_count(value)
            if count:
                setattr(qm, field, None)
                qm.metric_provenance.pop(field, None)
                cls._register_module_failure(
                    sample, "input", f"non-finite metric {field}", non_finite=count
                )

    def _rebuild_sample_stats(self, samples: Optional[List[Sample]] = None) -> None:
        """Recompute sample-derived aggregate stats from the stored results.

        Sample-derived fields (counts, averages, issue distributions) are kept
        in sync incrementally at ``_store_result`` time, but modules'
        ``post_process()`` may append issues (e.g. diversity/semantic selection)
        or flip validity *after* results were stored. Rebuilding here folds
        those late mutations into the final stats — and makes a resumed run
        (which rebuilds from restored samples) report the same numbers.
        Dataset-level and distribution fields not derived from samples are
        preserved.
        """
        self._sanitize_stats()
        previous = self.stats
        self._reset_rebuilt_stats()
        self._restore_saved_stats(previous)
        for sample in self.results.values() if samples is None else samples:
            self._apply_sample_stats(sample, 1)

    def stop(self) -> None:
        """Finalize and cleanup all modules."""
        self._stop_with_samples(list(self.results.values()))

    def _stop_with_samples(self, all_samples: List[Sample]) -> None:
        """Finalize ordered candidates even when several share a cache path."""
        if self._start_needs_reset:
            return
        lifecycle_modules = self._run_lifecycle_modules()
        self._incomplete_cohort = self._incomplete_cohort or not self._cohort_covered()
        try:
            if self._incomplete_cohort:
                logger.warning("Incomplete or reordered cohort. Dataset metrics suppressed.")
                for module in self._batch_modules:
                    module.reset_cohort()
            else:
                self._finalize_results(lifecycle_modules, all_samples)
        finally:
            try:
                self._dispose_modules(lifecycle_modules, all_samples)
            finally:
                self._frame_cache.clear()
                self._clear_runtime_values()
                self._close_decoder()
                self._clear_run_resources()
                self._staged_active = False
                self._start_needs_reset = True
        self._rebuild_sample_stats(all_samples)
        if self._checkpoint_changes is not None:
            self._checkpoint_changes.update(dict.fromkeys(self.results))

    @timed("finalize")
    def _finalize_results(
        self, lifecycle_modules: List[PipelineModule], all_samples: List[Sample]
    ) -> None:
        # Call post_process on all modules first
        file_samples: Optional[List[Sample]] = None
        for module in lifecycle_modules:
            if module.name in self.module_failures or self._module_is_excluded(module.name):
                continue
            post_process = getattr(module, "post_process", None)
            if not callable(post_process):
                continue
            samples = all_samples
            if not module.supports_in_memory_rgb and all_samples:
                if file_samples is None:
                    file_samples = [s for s in all_samples if not is_in_memory_path(s.path)]
                if not file_samples:
                    continue
                samples = file_samples
            try:
                self._active_dataset_module = module
                self._call_metric_finalizer(module, samples, post_process, samples)
            except Exception as e:
                logger.error(f"Error in post_process for module {module.name}: {e}")
                detail = f"post_process failed: {type(e).__name__}: {e}"
                self.module_failures[module.name] = detail
                for sample in samples:
                    self._register_module_failure(sample, module.name, detail)
            finally:
                self._active_dataset_module = None

    @timed("dispose")
    def _dispose_modules(
        self, modules: Sequence[PipelineModule], all_samples: List[Sample]
    ) -> None:
        """Run teardown for a module group with the supplied result cohort."""
        interrupted: Optional[BaseException] = None
        for module in modules:
            if id(module) not in self._owned_modules:
                continue
            self._owned_modules.discard(id(module))
            on_dispose = getattr(module, "on_dispose", None)
            if not callable(on_dispose):
                continue
            try:
                self._active_dataset_module = module
                if self._module_is_excluded(module.name):
                    on_dispose()
                else:
                    self._call_metric_finalizer(module, all_samples, on_dispose)
            except Exception as e:
                logger.error(f"Error in on_dispose for module {module.name}: {e}")
                detail = f"on_dispose failed: {type(e).__name__}: {e}"
                self.module_failures[module.name] = detail
                for sample in all_samples:
                    self._register_module_failure(sample, module.name, detail)
            except BaseException as exc:
                interrupted = exc
            finally:
                module._mounted = False
                self._active_dataset_module = None
        if interrupted is not None:
            raise interrupted

    @staticmethod
    def _sample_is_complete(sample: Sample) -> bool:
        """A sample is complete only if no module failed while processing it.

        Incomplete samples are never served from cache and are reprocessed on
        the next run / resume, so a transient tooling failure does not get
        permanently baked in as a "successful" (but empty) result.
        """
        return not getattr(sample, "failed_modules", None)

    def _call_metric_finalizer(
        self,
        module: "PipelineModule",
        samples: List[Sample],
        callback: Callable[..., Any],
        *args: Any,
    ) -> None:
        """Apply normal metric lineage and policy to deferred sample writes."""
        base_post_process = getattr(callback, "__func__", None) is PipelineModule.post_process
        base_cleanup = (
            getattr(callback, "__func__", None) is PipelineModule.on_dispose
            and getattr(module.teardown, "__func__", None) is PipelineModule.teardown
            and getattr(module._release_torch_resources, "__func__", None)
            is PipelineModule._release_torch_resources
        )
        if base_post_process or base_cleanup:
            callback(*args)
            return
        # Finalizers see the entire cohort. Retain only populated fields per row.
        attempts = [
            _Attempt(row, {k: v for k, v in self._metric_state(row).items() if v is not None})
            for row in samples
        ]
        stats = self._stats_snapshot()
        writers = self._dataset_writers.copy()
        backends = self._dataset_backends.copy()
        written_by_model: Dict[int, Set[str]] = {}

        def record_write(metrics: QualityMetrics, field: str) -> None:
            written_by_model.setdefault(id(metrics), set()).add(field)

        try:
            with observe_metric_writes(record_write):
                callback(*args)
            if len(samples) != len(attempts) or any(
                row is not a.row or row.path != a.state["path"] for row, a in zip(samples, attempts)
            ):
                raise ValueError("finalizer lost sample correspondence")
        except BaseException as exc:
            self.stats = stats
            self._dataset_writers, self._dataset_backends = writers, backends
            samples[:] = [a.row for a in attempts]
            for attempt in attempts:
                attempt.finish(
                    module,
                    attempt.row,
                    f"{'post_process' if args else 'on_dispose'} failed: {type(exc).__name__}: {exc}",
                )
            raise
        self._sanitize_stats(stats)

        provenance = type(module).field_provenance()
        tracked_fields = set(provenance).union(self.requirements.required_fields)
        for attempt in attempts:
            sample = attempt.finish(module, attempt.row)
            baseline = attempt.metrics
            if module.name in sample.failed_modules:
                continue
            metrics = sample.quality_metrics
            written = written_by_model.get(id(metrics)) if metrics is not None else None
            if metrics is not None and metrics is not attempt.previous:
                written = set(written or ()) | {
                    field for field in metrics.model_fields_set if field in provenance
                }
            self._persist_provenance(sample, module, baseline, written)
            if metrics is not None and any(
                field in type(metrics).model_fields
                and getattr(metrics, field, None) is not None
                and (
                    (written is not None and field in written)
                    or not self._metric_values_equal(baseline.get(field), getattr(metrics, field))
                )
                for field in tracked_fields
            ):
                self._persist_backend(sample, module)
        if any(module.name in a.row.failed_modules for a in attempts):
            self.stats = stats
            self._dataset_writers, self._dataset_backends = writers, backends

    @staticmethod
    def _register_module_failure(
        sample: Sample, module_name: str, detail: str, *, non_finite: int = 0
    ) -> None:
        """Mark a module failure on *sample* (visible + marks it incomplete).

        Records the module in ``sample.failed_modules`` (so the sample is
        reprocessed rather than cached) and appends a clearly-visible but
        NON-fatal ``WARNING`` issue: a tooling failure is not the same as bad
        data, so it must not flip ``is_valid`` to False.
        """
        if module_name not in sample.failed_modules:
            sample.failed_modules.append(module_name)
        message = f"Module '{module_name}' failed: {detail}"
        if not any(
            issue.issue_type == "module_error" and issue.message == message
            for issue in sample.validation_issues
        ):
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    issue_type="module_error",
                    message=message,
                    details={"module": module_name, "detail": detail,
                             **({"non_finite_count": non_finite} if non_finite else {})},
                    recommendation=(
                        "Module raised or returned invalid output; this sample will "
                        "be reprocessed on the next run instead of served from cache."
                    ),
                )
            )

    @staticmethod
    def _restore_failure_state(
        sample: Sample,
        failed_modules: List[str],
        module_error_issues: List["ValidationIssue"],
    ) -> None:
        """Re-apply failure markers a fresh after-hook Sample would have dropped.

        An after-hook may return a brand-new ``Sample`` (e.g. ``model_copy``)
        that predates any ``failed_modules`` / ``module_error`` issue recorded
        while the module was processing (by the pipeline itself, or internally
        by a default ``process_batch``). Without this, a failed sample gets
        cached as complete and is never retried. Merges are idempotent (guarded
        by name / message) so re-running on an in-place-mutated sample is safe.
        """
        for name in failed_modules:
            if name not in sample.failed_modules:
                sample.failed_modules.append(name)
        if not module_error_issues:
            return
        existing = {
            issue.message
            for issue in sample.validation_issues
            if getattr(issue, "issue_type", None) == "module_error"
        }
        for issue in module_error_issues:
            if issue.message not in existing:
                sample.validation_issues.append(issue)

    @staticmethod
    def _snapshot_failure_state(
        sample: Sample,
    ) -> tuple[List[str], List["ValidationIssue"]]:
        """Capture failure markers so they can survive an after-hook revert."""
        failed = list(getattr(sample, "failed_modules", ()) or ())
        issues = [
            issue
            for issue in sample.validation_issues
            if getattr(issue, "issue_type", None) == "module_error"
        ]
        return failed, issues

    def _persist_backend(self, sample: Sample, module: "PipelineModule") -> None:
        """Persist a module's active backend/tier onto the sample's metrics.

        Zero per-module code required: any module that tracks ``self._backend``
        (a tier string such as "pyiqa"/"proxy"/"heuristic") has it recorded at
        ``quality_metrics.metric_backends[module.name]`` after a successful
        ``process()``. Modules with a falsy/absent ``_backend`` are skipped.
        """
        backend = getattr(module, "_backend", None)
        if not backend:
            return
        # A module that failed for this sample (e.g. default process_batch
        # caught its exception and returned the original sample) must not
        # advertise a backend as if it had produced metrics.
        if module.name in getattr(sample, "failed_modules", ()):
            return
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.metric_backends[module.name] = str(backend)
        if self.requirements.enabled:
            version = getattr(module, "backend_version", None) or getattr(module, "_backend_version", None)
            if version is not None:
                self._backend_versions[sample.path, module.name] = str(version)

    @staticmethod
    def _metric_state(sample: Sample) -> Dict[str, Any]:
        """Snapshot metric values before a module runs."""
        if sample.quality_metrics is None:
            return {}
        metrics = sample.quality_metrics
        if type(metrics) is not QualityMetrics:
            return deepcopy(metrics.canonical_model_dump())
        # Preserve explicit None keys for rollback while avoiding a recursive copy
        # of hundreds of absent scalar values. Include mutable defaults too.
        state: Dict[str, Any] = vars(metrics).copy()
        for key, value in state.items():
            if value is not None and type(value) not in (float, int, str, bool):
                state[key] = deepcopy(value)
        return state

    def _module_metric_state(
        self, sample: Sample, module: "PipelineModule", *, batch: bool = False
    ) -> Dict[str, Any]:
        metrics = sample.quality_metrics
        module_type = type(module)
        fields = _AUDITED_METRIC_WRITES.get((module_type.__module__, module_type.__name__))
        if (
            metrics is None
            or type(metrics) is not QualityMetrics
            or fields is None
            or getattr(sys.modules.get(module_type.__module__), module_type.__name__, None)
            is not module_type
            or "process" in vars(module)
            or (
                batch
                and getattr(module.process_batch, "__func__", None)
                is not PipelineModule.process_batch
            )
            or getattr(module, "metric_field", None) not in (None, *fields)
            or not type(module).field_provenance().keys() <= fields
        ):
            return self._metric_state(sample)
        return _SelectiveMetricState(metrics, fields)

    @staticmethod
    def _metric_values_equal(left: Any, right: Any) -> bool:
        """Compare scalar or array-like metric values without ambiguous truth errors."""
        try:
            result = left == right
            if isinstance(result, bool):
                return result
            if hasattr(result, "all"):
                return bool(result.all())
            return bool(result)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _restore_metric_state(
        sample: Sample, module: "PipelineModule", before: Dict[str, Any]
    ) -> None:
        """Restore mutable values and lineage, including undeclared plugin writes."""
        if isinstance(before, _SelectiveMetricState):
            qm = before.original
            for field, value in before.items():
                if field == "metric_provenance":
                    continue
                setattr(qm, field, value)
                qm.metric_provenance.pop(field, None)
            qm.metric_provenance.update(before["metric_provenance"])
            qm.metric_backends = before.backends
            sample.quality_metrics = qm
        elif not before:
            sample.quality_metrics = QualityMetrics()
        elif sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics(**before)
        else:
            qm = sample.quality_metrics
            for key, value in vars(qm).items():
                if value is not None and key not in before:
                    setattr(qm, key, None)
            qm.__dict__.update(before)

    @classmethod
    def _reconcile_after_hook_metrics(
        cls,
        sample: Sample,
        module: "PipelineModule",
        before: Dict[str, Any],
        process_end: Dict[str, Any],
    ) -> None:
        """Remove module lineage from declared fields changed by an after hook."""
        qm = sample.quality_metrics
        if qm is None:
            return
        provenance_before = before.get("metric_provenance", {})
        provenance_process_end = process_end.get("metric_provenance", {})
        owned = type(module).field_provenance().keys()
        if owned and any(
            process_end.get(field) is not None
            and cls._metric_values_equal(process_end[field], getattr(qm, field, None))
            for field in owned
        ):
            previous = process_end.get("metric_backends", {})
        else:
            previous = (
                before.backends
                if isinstance(before, _SelectiveMetricState)
                else before.get("metric_backends", {})
            )
        if owned:
            if module.name in previous:
                qm.metric_backends[module.name] = previous[module.name]
            else:
                qm.metric_backends.pop(module.name, None)
        for field in type(module).field_provenance():
            if field not in type(qm).model_fields or field in qm._NON_METRIC_FIELDS:
                continue
            final = getattr(qm, field, None)
            if cls._metric_values_equal(process_end.get(field), final):
                if isinstance(provenance_process_end, dict) and field in provenance_process_end:
                    qm.metric_provenance[field] = provenance_process_end[field]
                else:
                    qm.metric_provenance.pop(field, None)
                continue
            if field in before and cls._metric_values_equal(before[field], final):
                if isinstance(provenance_before, dict) and field in provenance_before:
                    qm.metric_provenance[field] = provenance_before[field]
                else:
                    qm.metric_provenance.pop(field, None)
            else:
                qm.metric_provenance.pop(field, None)

    def _persist_provenance(
        self,
        sample: Sample,
        module: "PipelineModule",
        before: Optional[Dict[str, Any]] = None,
        written_fields: Optional[Set[str]] = None,
    ) -> None:
        """Stamp ``quality_metrics.metric_provenance`` for fields the module wrote.

        Zero per-module code required: after a successful ``process()``, every
        non-None output field declared by the module gets its provenance class
        recorded so each number in the output can be traced to published /
        adapted / own / utility. Skipped entirely for unmarked modules and for
        modules that failed on this sample.
        """
        if module.name in getattr(sample, "failed_modules", ()):
            return
        qm = sample.quality_metrics
        if qm is None:
            return
        before = before or {}
        try:
            prov = type(module).field_provenance()
        except Exception:
            prov = {}
        allowed = self._module_allowed_provenance.get(id(module), self._allowed_provenance)
        for field, cls_value in prov.items():
            if field not in type(qm).model_fields or field in qm._NON_METRIC_FIELDS:
                continue
            current = getattr(qm, field, None)
            was_written = written_fields is not None and field in written_fields
            if not was_written and (
                field in before and self._metric_values_equal(before[field], current)
            ):
                continue
            if not was_written and field not in before and current is None:
                continue
            if cls_value not in allowed:
                setattr(qm, field, deepcopy(before.get(field)))
                previous_provenance = before.get("metric_provenance", {})
                if (
                    before.get(field) is not None
                    and isinstance(previous_provenance, dict)
                    and field in previous_provenance
                ):
                    qm.metric_provenance[field] = previous_provenance[field]
                else:
                    qm.metric_provenance.pop(field, None)
                continue
            if current is None:
                qm.metric_provenance.pop(field, None)
            else:
                qm.metric_provenance[field] = cls_value

        for field in self.requirements.required_fields:
            if isinstance(before, _SelectiveMetricState) and field not in before:
                continue
            if field in prov and prov[field] not in allowed:
                continue
            value = getattr(qm, field)
            if value is not None and (
                field in (written_fields or ()) or not self._metric_values_equal(before.get(field), value)
            ):
                self._output_writers[sample.path, field] = module.name

    def _has_accumulators(self) -> bool:
        return any(
            not self._module_is_excluded(m.name) and m.name not in self.module_failures
            for m in self._batch_modules
        )

    def _cached_input(
        self, sample: Sample, signature: tuple[object, ...], manifest: Dict[str, Any]
    ) -> Optional[Sample]:
        key = self._result_keys.get(_input_path(sample.path), str(sample.path))
        cached = self.results.get(key)
        if cached is None:
            return None
        previous = self._result_manifests.get(key, {})
        same_files = previous == manifest
        same_context = self._result_signatures.get(key) == signature
        if self._has_accumulators():
            # A repeated object may already contain the preceding module outputs.
            # Distribution features cannot be replaced by overwriting results[key].
            if cached is sample and not same_context:
                same_context = self._accumulated_outputs.get(key) == signature
            if not same_files or not same_context:
                raise ValueError(f"Conflicting inputs for accumulated path: {key}")
            return cached
        if (
            self._cache_enabled
            and not self._hooks
            and same_files
            and not previous.get("invalid")
            and same_context
            and self._sample_is_complete(cached)
        ):
            return cached
        if cached is sample:
            # Keep the old contribution intact until _store_result removes it.
            self.results[key] = cached.model_copy(deep=True)
        if sample.failed_modules:
            retry = {m.name for m in self.modules}.intersection(sample.failed_modules)
            sample.failed_modules = [name for name in sample.failed_modules if name not in retry]
            sample.validation_issues = [
                issue for issue in sample.validation_issues
                if issue.issue_type != "module_error" or (issue.details or {}).get("module") not in retry
            ]
        return None

    def process_sample(self, sample: Sample) -> Sample:
        """Run all active modules on a sample."""
        if not self._rgb_only and is_in_memory_path(sample.path):
            self._prepare_rgb([sample])

        if self._staged_active:
            return next(iter(self._iter_staged_batches([sample], 1)))[0]

        # Check if we already have a result for this file in memory (from load_state)
        str_path = str(sample.path)
        signature, manifest = self._input_snapshot(sample)
        cached = self._cached_input(sample, signature, manifest)
        if cached is not None:
            return cached

        for module_name, detail in self.module_failures.items():
            self._register_module_failure(sample, module_name, detail)

        self._prepare_frame_cache([sample])
        self._clear_runtime_values()
        try:
            with pipeline_context(self):
                for module in self.modules:
                    if not self._can_process(module):
                        continue
                    sample = self._process_module_batch(module, [sample], single=True)[0]
        finally:
            self._frame_cache.clear()
            self._clear_runtime_values()

        # Cache the result and keep aggregate stats in sync.
        self._store_result(str_path, sample, signature=signature, manifest=manifest)

        return sample

    @staticmethod
    def _coerce_batch_size(batch_size: Optional[int]) -> int:
        try:
            return max(1, int(batch_size or 1))
        except (TypeError, ValueError):
            return 1

    def _run_custom_batch(
        self, module: PipelineModule, attempts: Dict[int, _Attempt], working: List[Sample]
    ) -> None:
        from .base_modules import BatchMetricModule

        if isinstance(module, BatchMetricModule):
            position = module._feature_position()
        writers = self._dataset_writers.copy()
        backends = self._dataset_backends.copy()
        stats = self._stats_snapshot()
        try:
            batch = module.process_batch([a.row for a in attempts.values()])
            if (
                not isinstance(batch, list)
                or len(batch) != len(attempts)
                or any(
                    item is not a.row or item.path != a.state["path"]
                    for item, a in zip(batch, attempts.values())
                )
            ):
                raise ValueError("process_batch lost sample correspondence")
        except Exception as exc:
            for pos, attempt in attempts.items():
                working[pos] = attempt.finish(
                    module, attempt.row, f"{type(exc).__name__}: {exc}"
                )
        else:
            for pos, attempt in attempts.items():
                item = attempt.row
                paths = (
                    item.path,
                    item.reference_path,
                    item.source_video,
                    item.reference_mask_path,
                    item.style_reference_path,
                )
                error = next(
                    (
                        self._decode_errors[path]
                        for path in paths
                        if path is not None and path in self._decode_errors
                    ),
                    "",
                )
                working[pos] = attempt.finish(module, item, error)
        self._sanitize_stats(stats)
        if any(module.name in working[pos].failed_modules for pos in attempts):
            # A batch-level write cannot be assigned to one successful row.
            self.stats = stats
            self._dataset_writers, self._dataset_backends = writers, backends
            if isinstance(module, BatchMetricModule):
                # Custom batches need not append one feature per row.
                module._restore_features(position)
                for pos, attempt in attempts.items():
                    if module.name not in working[pos].failed_modules:
                        working[pos] = attempt.finish(module, attempt.row, "incomplete feature batch")

    def _process_module_batch(
        self, module: PipelineModule, samples: List[Sample], *, single: bool = False
    ) -> List[Sample]:
        """Validate correspondence before committing any custom batch output."""
        if module.name in self.unsupported_modules:
            indices = [i for i, sample in enumerate(samples) if not is_in_memory_path(sample.path)]
            if not indices:
                return samples
            if len(indices) < len(samples):
                selected = self._process_module_batch(module, [samples[i] for i in indices])
                for i, result in zip(indices, selected):
                    samples[i] = result
                return samples
        started = perf_counter()
        working = list(samples)
        hooks = self._hooks.get(module.name, {})
        originals: Dict[int, _Attempt] = {}
        attempts: Dict[int, _Attempt] = {}
        writes: Dict[int, Set[str]] = {}

        def record_write(metrics: QualityMetrics, field: str) -> None:
            writes.setdefault(id(metrics), set()).add(field)

        for pos, sample in enumerate(samples):
            if "before" in hooks:
                before = originals[pos] = _Attempt(sample, Pipeline._metric_state(sample))
                try:
                    candidate = hooks["before"](sample)
                except Exception as exc:
                    working[pos] = before.finish(module, sample, f"before hook raised {exc}")
                    continue
                sample = working[pos] = before.finish(module, candidate, check_path=False)
                if module.name in sample.failed_modules:
                    continue
            state = self._module_metric_state(sample, module, batch=not single)
            attempts[pos] = _Attempt(sample, state)

        self._decode_errors.clear()
        per_row = single or getattr(module.process_batch, "__func__", None) is PipelineModule.process_batch
        if attempts:
            with observe_metric_writes(record_write):
                if per_row:
                    for pos, attempt in attempts.items():
                        working[pos] = attempt.run(module)
                        # A fallback selected for this row may change on the next call.
                        self._persist_backend(working[pos], module)
                else:
                    self._run_custom_batch(module, attempts, working)

        for pos, attempt in attempts.items():
            item = working[pos]
            success = module.name not in item.failed_modules
            if success:
                if not per_row:
                    self._persist_backend(item, module)
                self._persist_provenance(
                    item, module, attempt.metrics, writes.get(id(item.quality_metrics))
                )
            if "after" in hooks:
                end = _Attempt(item, self._metric_state(item))
                try:
                    restored = hooks["after"](item)
                except Exception as exc:
                    working[pos] = end.finish(module, item, f"after hook raised {exc}")
                else:
                    working[pos] = end.finish(module, restored, check_path=False)
                    if success:
                        self._reconcile_after_hook_metrics(
                            working[pos], module, attempt.metrics, end.metrics
                        )
            if not success and pos in originals:
                working[pos] = originals[pos].finish(module, working[pos], check_path=False)
        self._record_module_timing(module.name, perf_counter() - started, calls=len(samples))
        return working

    def _process_sample_batch(self, samples: List[Sample]) -> List[Sample]:
        """Run all active modules over a batch and store results in input order."""

        if not samples:
            return []

        if not self._rgb_only and any(is_in_memory_path(s.path) for s in samples):
            self._prepare_rgb(samples)

        if self._cache_enabled or self._has_accumulators():
            # Commit earlier occurrences before consulting the cache for a repeat.
            if len({_input_path(s.path) for s in samples}) < len(samples):
                return [
                    result
                    for chunk in self._unique_chunks(samples)
                    for result in self._process_sample_batch(chunk)
                ]

        outputs: List[Optional[Sample]] = [None] * len(samples)
        pending_samples: List[Sample] = []
        pending_meta: List[tuple[int, str, tuple[object, ...], Dict[str, Any]]] = []

        for idx, sample in enumerate(samples):
            str_path = str(sample.path)
            signature, manifest = self._input_snapshot(sample)
            cached = self._cached_input(sample, signature, manifest)
            if cached is not None:
                outputs[idx] = cached
                continue

            pending_samples.append(sample)
            pending_meta.append((idx, str_path, signature, manifest))

        for sample in pending_samples:
            for module_name, detail in self.module_failures.items():
                self._register_module_failure(sample, module_name, detail)

        if pending_samples:
            active_samples = pending_samples
            self._prepare_frame_cache(pending_samples)
            self._clear_runtime_values()
            try:
                with pipeline_context(self):
                    for module in self.modules:
                        if not self._can_process(module):
                            continue
                        active_samples = self._process_module_batch(module, active_samples)
            finally:
                self._frame_cache.clear()
                self._clear_runtime_values()

            for (idx, str_path, signature, manifest), sample in zip(pending_meta, active_samples):
                self._store_result(str_path, sample, signature=signature, manifest=manifest)
                outputs[idx] = sample

        return [sample for sample in outputs if sample is not None]

    def process_samples(
        self,
        samples: Iterable[Sample],
        *,
        batch_size: Optional[int] = None,
    ) -> List[Sample]:
        """Run all active modules on multiple samples.

        ``batch_size=1`` preserves the legacy per-sample execution path. Larger
        values process samples module-by-module within each chunk, allowing
        modules to override ``process_batch()`` for true batched inference.
        """

        return [
            result
            for batch in self.iter_processed_batches(samples, batch_size=batch_size)
            for result in batch
        ]

    @staticmethod
    def _unique_chunks(samples: Iterable[Sample]) -> Iterable[List[Sample]]:
        chunk: List[Sample] = []
        paths: Set[Path] = set()
        for sample in samples:
            key = _input_path(sample.path)
            if key in paths:
                yield chunk
                paths.clear()
                chunk = []
            paths.add(key)
            chunk.append(sample)
        if chunk:
            yield chunk

    def _candidate_chunks(self, samples: List[Sample]) -> Iterable[List[Sample]]:
        """Keep distinct candidates sharing a path out of each other's result cache."""
        for chunk in self._unique_chunks(samples):
            for sample in chunk:
                key = self._result_keys.get(_input_path(sample.path))
                if key is not None:
                    # Both maps must keep the same insertion order for cohort coverage.
                    self.results.pop(key, None)
                    self._cohort_paths.pop(key, None)
            yield chunk

    def _iter_staged_batches(self, samples: Iterable[Sample], size: int) -> Iterable[List[Sample]]:
        source = iter(samples)
        while window := list(islice(source, self.staged_cohort_size)):
            if self._cache_enabled or self._has_accumulators():
                for cohort in self._unique_chunks(window):
                    yield from self._iter_staged_cohort(cohort, size)
            else:
                yield from self._iter_staged_cohort(window, size)

    def _iter_staged_cohort(self, inputs: List[Sample], size: int) -> Iterable[List[Sample]]:
        if not self._rgb_only and any(is_in_memory_path(s.path) for s in inputs):
            self._prepare_rgb(inputs)
        outputs = list(inputs)
        pending = []
        for index, sample in enumerate(inputs):
            path = str(sample.path)
            signature, manifest = self._input_snapshot(sample)
            cached = self._cached_input(sample, signature, manifest)
            if cached is not None:
                outputs[index] = cached
            else:
                pending.append((index, path, signature, manifest))
                outputs[index] = sample.model_copy(deep=True)

        indices = [index for index, *_ in pending]
        if indices:
            self._run_stages(outputs, indices, size)

        # All features for the cohort have been collected. Commit the whole
        # cohort before exposing its first batch to a checkpoint callback.
        for index, path, signature, manifest in pending:
            self._store_result(path, outputs[index], signature=signature, manifest=manifest)
        for offset in range(0, len(outputs), size):
            self._cohort_complete = offset + size >= len(outputs)
            yield outputs[offset : offset + size]

    def _run_stages(self, outputs: List[Sample], indices: List[int], size: int) -> None:
        from .base_modules import BatchMetricModule

        # Distribution accumulators remain mounted for stop(). If the current
        # cohort is interrupted, discard only the features added by its stages.
        positions = [
            (module, module._feature_position())
            for module in self._run_lifecycle_modules()
            if isinstance(module, BatchMetricModule)
        ]
        try:
            for _, members in groupby(self.modules, key=self._stage_key):
                stage = list(members)
                releasable = self._stage_can_release(stage[0])
                resources = self._runtime_resource_cache
                self._runtime_resource_cache = {}
                try:
                    self._mount_modules(stage)
                    for module in stage:
                        failure = self.module_failures.get(module.name)
                        if failure is not None:
                            for index in indices:
                                self._register_module_failure(outputs[index], module.name, failure)
                    with pipeline_context(self):
                        for offset in range(0, len(indices), size):
                            chunk = indices[offset : offset + size]
                            processed = [outputs[index] for index in chunk]
                            for module in stage:
                                if self._can_process(module):
                                    processed = self._process_module_batch(module, processed)
                            for index, sample in zip(chunk, processed):
                                outputs[index] = sample
                            self._frame_cache.clear()
                            self._clear_runtime_values()
                finally:
                    try:
                        if releasable:
                            self._dispose_modules(stage, [outputs[index] for index in indices])
                        else:
                            for module in stage:
                                module._release_torch_resources()
                                module._mounted = False
                    finally:
                        self._runtime_resource_cache = resources
                    self._frame_cache.clear()
                    self._clear_runtime_values()
        except BaseException:
            for module, position in positions:
                module._restore_features(position)
            raise

    def iter_processed_batches(
        self, samples: Iterable[Sample], *, batch_size: Optional[int] = None
    ) -> Iterable[List[Sample]]:
        """Process ordered batches with at most one upcoming batch decoding in the background."""
        media = self._in_memory_inputs.values()
        times = self.last_phase_timings = PhaseTimings(
            transfer_ms=sum((m.transfer_ms for m in media), 0.0),
            cuda_sync_ms=sum((m.cuda_sync_ms for m in media), 0.0),
        )
        times.total_ms = times.transfer_ms + times.cuda_sync_ms
        batches = self._iter_batches(samples, batch_size, times)
        try:
            while True:
                # Exclude time spent by the caller consuming a yielded batch.
                started = perf_counter()
                try:
                    batch = next(batches, None)
                finally:
                    elapsed = (perf_counter() - started) * 1000
                    times.total_ms += elapsed
                    if self._staged_active:
                        times.compute_ms += elapsed
                if batch is None:
                    break
                yield batch
        finally:
            batches.close()

    def _iter_batches(
        self, samples: Iterable[Sample], batch_size: Optional[int], times: PhaseTimings
    ) -> Generator[List[Sample], None, None]:
        from concurrent.futures import Future, ThreadPoolExecutor

        from .image import _FrameCache, _prefetch_frames, is_video_path

        size = self._coerce_batch_size(batch_size)
        if self.strict_input_capabilities and not self._rgb_only and isinstance(samples, Sequence):
            if any(is_in_memory_path(s.path) for s in samples):
                self._prepare_rgb(samples)
        # Keep streaming inputs lazy. For a known sequence record even the
        # positions beyond the next checkpoint before processing its prefix.
        if isinstance(samples, Sequence):
            for sample in samples:
                key = self._result_keys.setdefault(_input_path(sample.path), str(sample.path))
                self._cohort_paths.setdefault(key, None)
        if self._staged_active:
            yield from self._iter_staged_batches(samples, size)
            return
        source = iter(samples)
        if self.prefetch_workers > 0 and self._frame_cache_enabled and not (
            isinstance(samples, Sequence) and (
                len(samples) < self.prefetch_min_samples
                or all(is_in_memory_path(s.path) or s.path in self._in_memory_inputs for s in samples)
            )
        ):
            limits = self._frame_requests()
        else:
            limits = ()

        def execute(batch: List[Sample]) -> List[Sample]:
            started = perf_counter()
            try:
                if size == 1:
                    return [self.process_sample(batch[0])]
                return self._process_sample_batch(batch)
            finally:
                times.compute_ms += (perf_counter() - started) * 1000

        if not limits:
            while batch := list(islice(source, size)):
                yield execute(batch)
            return

        from threading import Lock, get_ident
        from ._decode import Decoder

        workers = min(size, self.prefetch_workers)
        executor: Optional[ThreadPoolExecutor] = None
        decoders: Dict[int, Decoder] = {}
        lock = Lock()
        closed = False

        def decode(path: Path, key: tuple[Any, ...], budget: int) -> _FrameCache:
            if not self.video_decode_timeout:
                return _prefetch_frames(path, key, limits, self._video_decoder, budget)
            with lock:
                if closed:
                    return _FrameCache(0)
                thread = get_ident()
                if thread not in decoders:
                    decoders[thread] = Decoder(self.video_decode_timeout)
                decoder = decoders[thread]
            cache = _FrameCache(budget)
            decoder.read(cache, path, key, None, "bgr", self._video_decoder, limits=limits)
            return cache

        profile = self._profile

        def prefetch(path: Path, key: tuple[Any, ...], budget: int) -> _FrameCache:
            started = perf_counter()
            try:
                with profile.measure("decode.prefetch") if profile is not None else nullcontext():
                    return decode(path, key, budget)
            finally:
                with lock:
                    if not closed:
                        times.prefetch_ms += (perf_counter() - started) * 1000

        try:
            def submit(batch: List[Sample]) -> List[Future[_FrameCache]]:
                nonlocal executor
                requests = {
                    Path(sample.path): self._path_cache_state(Path(sample.path))
                    for sample in batch
                    if sample.is_video and not is_in_memory_path(sample.path)
                    and sample.path not in self._in_memory_inputs and is_video_path(sample.path)
                }
                if not requests:
                    return []
                if executor is None:
                    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ayase-decode")
                budget = self._frame_cache.max_bytes // len(requests)
                return [
                    executor.submit(prefetch, path, key, budget) for path, key in requests.items()
                ]

            batch = list(islice(source, size))
            pending = submit(batch)
            try:
                while batch:
                    ready = []
                    deadline = perf_counter() + (self.video_decode_timeout or 120) * (
                        1 + (len(pending) - 1) // workers
                    )
                    for future in pending:
                        waiting = perf_counter()
                        try:
                            ready.append(future.result(timeout=max(0, deadline - perf_counter())))
                        except Exception as exc:
                            future.cancel()
                            logger.warning("Frame prefetch failed; reading on demand: %s", exc)
                        finally:
                            times.queue_ms += (perf_counter() - waiting) * 1000
                    following = list(islice(source, size))
                    pending = submit(following)
                    self._prefetched_frame_caches = tuple(ready)
                    try:
                        result = execute(batch)
                    finally:
                        self._prefetched_frame_caches = ()
                    del ready
                    yield result
                    batch = following
            finally:
                for future in pending:
                    future.cancel()
        finally:
            with lock:
                closed = True
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            for decoder in decoders.values():
                decoder.close()

    def export_report(self, path: Path, format: str = "json", *, compact: bool = False) -> None:
        """Export a detailed validation report.

        Args:
            path: Output file path
            format: 'json', 'csv', or 'html'
        """
        from ._reporting import export_report

        export_report(self, path, format=format, compact=compact)

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Recursively coerce *value* into JSON-native types.

        Handles the values a module may stash in ``Sample.metadata``
        (``Dict[str, Any]``): numpy scalars/arrays, ``Path``, sets, and any
        other object, none of which pydantic's JSON serializer accepts.
        """
        if isinstance(value, dict):
            return {str(k): Pipeline._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Pipeline._json_safe(v) for v in value]
        if isinstance(value, (set, frozenset)):
            return [Pipeline._json_safe(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, (str, bool, int, float)) or value is None:
            return value
        try:
            import numpy as _np

            if isinstance(value, _np.generic):
                return Pipeline._json_safe(value.item())
            if isinstance(value, _np.ndarray):
                return Pipeline._json_safe(value.tolist())
        except Exception:
            pass
        if isinstance(value, Path):
            return str(value)
        return str(value)

    def dump_sample(self, sample: Sample) -> Dict[str, Any]:
        """Serialize a public result, applying requested legacy output names once."""
        dumped = cast(Dict[str, Any], self._json_safe(self._dump_sample_state(str(sample.path), sample)))
        if not self._legacy_output_aliases:
            return dumped
        metrics = dumped.get("quality_metrics")
        if not isinstance(metrics, dict):
            return dumped
        dumped["quality_metrics"] = move_lip_sync_legacy_aliases(
            metrics, self._legacy_lip_sync_protocol
        )
        return dumped

    @classmethod
    def _dump_sample_state(cls, key: str, sample: Sample) -> Dict[str, Any]:
        """Serialize a sample to JSON-safe dict, tolerating bad ``metadata``.

        A module may store a non-JSON value (numpy scalar/array, ``Path``, ...)
        in ``Sample.metadata``, which makes ``model_dump(mode="json")`` raise.
        A single such sample must not abort the whole ``save_state`` (which
        would drop the entire run's resume cache). On failure, retry with
        ``metadata`` coerced to JSON-safe types; keep valid metadata intact.
        """
        try:
            return cast(Dict[str, Any], sample.canonical_model_dump(mode="json"))
        except Exception as exc:
            # Pydantic coerces integers in float fields during JSON serialization.
            if isinstance(exc, OverflowError) or isinstance(exc.__cause__, OverflowError):
                return cast(Dict[str, Any], cls._json_safe(sample.canonical_model_dump()))
            logger.warning(
                "Sample %s has non-serializable metadata; coercing to JSON-safe "
                "types for state save: %s",
                key,
                exc,
            )
        try:
            safe = sample.model_copy(update={"metadata": cls._json_safe(sample.metadata)})
            return cast(Dict[str, Any], safe.canonical_model_dump(mode="json"))
        except Exception as exc:
            logger.warning(
                "Sample %s metadata still non-serializable after coercion; "
                "dropping metadata for state save: %s",
                key,
                exc,
            )
            dropped = sample.model_copy(update={"metadata": {}})
            return cast(Dict[str, Any], dropped.canonical_model_dump(mode="json"))

    def save_state(self, path: Path) -> None:
        """Save current pipeline state to disk for resume."""
        from ._state import save_state

        save_state(self, path)

    @staticmethod
    def _sanitize_cached_sample(key: str, data: Any) -> Any:
        """Drop metric keys unknown to the current QualityMetrics schema.

        Older state files may reference metric fields that have since been
        removed. QualityMetrics forbids extra keys, so strip them (with a
        warning) rather than failing to restore the whole cached sample.
        """
        if not isinstance(data, dict):
            return data
        qm = data.get("quality_metrics")
        if not isinstance(qm, dict):
            return data

        from .models import QualityMetrics

        legacy_metric_keys = {"lse_c", "lse_d"}
        unknown = [
            k for k in qm if k not in QualityMetrics.model_fields and k not in legacy_metric_keys
        ]
        if not unknown:
            return data
        logger.warning(
            "Cached sample %s has %d unknown metric field(s) from an older "
            "version; dropping: %s",
            key,
            len(unknown),
            ", ".join(sorted(unknown)),
        )
        cleaned = {k: val for k, val in qm.items() if k not in unknown}
        return {**data, "quality_metrics": cleaned}

    def load_state(self, path: Path) -> None:
        """Load pipeline state from disk.

        When resuming distribution metrics, pass the full input cohort so their
        feature accumulators can be rebuilt. A missing or reordered prefix
        suppresses dataset metrics and marks the run incomplete.
        """
        from ._state import load_state

        load_state(self, path)


class ModuleInitializationError(RuntimeError):
    """A requested module could not be constructed."""

    def __init__(self, module_name: str, cause: Exception) -> None:
        self.module_name = module_name
        super().__init__(f"Error initializing module '{module_name}': {cause}")


def instantiate_module_requests(
    requests: Iterable[tuple[str, Dict[str, Any]]],
) -> List[PipelineModule]:
    """Resolve module requests, then deduplicate their canonical instances."""
    modules: List[PipelineModule] = []
    for requested_name, params in requests:
        module_cls = ModuleRegistry.get_module(requested_name)
        if module_cls is None:
            raise ValueError(f"Unknown module: {requested_name}")
        try:
            module = module_cls(config=deepcopy(params))
        except Exception as exc:
            raise ModuleInitializationError(requested_name, exc) from exc
        if requested_name == "lip_sync" and not getattr(module, "_requested_module_name", None):
            setattr(module, "_requested_module_name", "lip_sync")
        modules.append(module)
    return Pipeline._deduplicate_modules(modules)


class AyasePipeline:
    """High-level entry point for running Ayase pipelines.

    Wraps config loading, module discovery, profile instantiation,
    scanning, and async processing into a single facade.

    Usage::

        ayase = AyasePipeline()                         # all defaults
        ayase = AyasePipeline(modules=["basic", "fast_vqa"])
        ayase = AyasePipeline(profile="my_profile.toml")
        ayase = AyasePipeline(config=AyaseConfig.load("ayase.toml"))

        results = ayase.run("path/to/dataset")
        ayase.export("report.json")
    """

    def __init__(
        self,
        *,
        config: Optional[Any] = None,
        profile: Optional[Union[Path, str, Dict[str, Any]]] = None,
        modules: Optional[List[str]] = None,
        required_fields: Optional[List[str]] = None,
        required_dataset_fields: Optional[List[str]] = None,
        required_backends: Optional[Dict[str, str]] = None,
        reuse_model_weights: bool = False,
        weight_pool: Optional[ModelWeightPool] = None,
        sidecar_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
    ):
        from .config import AyaseConfig

        # Load config
        if config is None:
            self.config = AyaseConfig.load()
        elif isinstance(config, (str, Path)):
            self.config = AyaseConfig.load(Path(config))
        else:
            self.config = config

        if profile is None:
            ModuleRegistry.prepare_named_lookup(self.config.pipeline.plugin_folders)

        # Build module list from profile or explicit list
        if profile is not None:
            from .profile import instantiate_profile_modules

            self._modules = instantiate_profile_modules(profile, self.config)
        elif modules is not None:
            self._modules = self._build_modules(modules)
        elif self.config.pipeline.modules:
            self._modules = self._build_modules(self.config.pipeline.modules)
        else:
            self._modules = []

        defaults = (
            self._modules.requirements
            if isinstance(self._modules, _ProfileModules)
            else self.config.pipeline
        )
        self.requirements = defaults.merged(required_fields, required_dataset_fields, required_backends)
        self._weight_pool = weight_pool
        self._sidecar_dir = sidecar_dir
        self._run_id = run_id
        if self._weight_pool is None and reuse_model_weights:
            self._weight_pool = ModelWeightPool()
        self.pipeline: Pipeline
        self.last_phase_timings = PhaseTimings()
        self._rebuild_pipeline()

    def _clone_modules(
        self,
        templates: Optional[List[PipelineModule]] = None,
        *, fp32: bool = False,
    ) -> List[PipelineModule]:
        """Recreate module instances so each run starts from clean module state."""
        source = self._modules if templates is None else templates
        clones: List[PipelineModule] = []
        for module in source:
            borrowed = {id(v): v for k, v in module.config.items() if k in module.borrowed_config_keys}
            config = deepcopy(module.config, borrowed)
            if fp32:
                config.update(amp_enabled=False, dtype="float32", max_clip_images_per_forward=1)
            clone = module.__class__(config=config)
            for attr in (
                "_requested_module_name",
                "_legacy_output_aliases",
                "_legacy_lip_sync_protocol",
            ):
                if hasattr(module, attr):
                    setattr(clone, attr, deepcopy(getattr(module, attr)))
            clones.append(clone)
        return clones

    def _build_modules(self, names: List[str]) -> List[PipelineModule]:
        # Modules named via ``modules=`` or ``pipeline.modules`` are an explicit
        # choice, which is the provenance opt-in: adapted/own modules may run.
        requests: List[tuple[str, Dict[str, Any]]] = []
        for name in names:
            requests.append((name, opt_in_all_provenance(runtime_module_config(self.config))))
        return instantiate_module_requests(requests)

    @staticmethod
    def _clone_pipeline_hooks(
        hooks: Dict[str, Dict[str, Callable[[Sample], Sample]]],
    ) -> Dict[str, Dict[str, Callable[[Sample], Sample]]]:
        """Copy pipeline hooks without sharing inner dicts."""
        return {module_name: dict(callbacks) for module_name, callbacks in hooks.items()}

    def _rebuild_pipeline(self, preserve_public_state: bool = False) -> Pipeline:
        """Create a fresh pipeline while keeping user-visible customizations intact."""
        module_templates = self._modules
        hooks: Dict[str, Dict[str, Callable[[Sample], Sample]]] = {}
        if preserve_public_state and hasattr(self, "pipeline"):
            module_templates = self.pipeline.modules
            hooks = self._clone_pipeline_hooks(self.pipeline._hooks)
        self.pipeline = Pipeline(
            self._clone_modules(module_templates),
            execution_mode=self.config.general.execution_mode,
            _weight_pool=self._weight_pool,
            sidecar_dir=self._sidecar_dir,
            run_id=self._run_id,
            **self.requirements.model_dump(),
        )
        self.pipeline._hooks = hooks
        return self.pipeline

    def run(
        self,
        dataset_path: Union[str, Path],
        *,
        samples: Optional[Iterable[Sample]] = None,
        recursive: bool = True,
    ) -> Dict[str, Sample]:
        """Scan a dataset and process all samples through the pipeline.

        Args:
            dataset_path: Path to the dataset directory.
            samples: Pre-built samples (skip scanning if provided).
            recursive: Whether to scan subdirectories.

        Returns:
            Dict mapping file paths to processed Sample objects.
        """
        started = perf_counter()
        self.last_phase_timings = PhaseTimings()
        from .scanner import DatasetScanner

        if samples is None:
            samples = DatasetScanner(
                Path(dataset_path),
                recursive=recursive,
                parallel_jobs=self.config.general.parallel_jobs,
            ).scan()

        pipeline = self._rebuild_pipeline(preserve_public_state=True)
        with self._running(pipeline, started):
            batch_size = getattr(self.config.general, "sample_batch_size", 1)
            for _ in pipeline.iter_processed_batches(samples, batch_size=batch_size):
                pass
        return pipeline.results

    @contextmanager
    def _running(self, pipeline: Pipeline, started: float) -> Iterator[None]:
        pool = self._weight_pool
        with pool.acquire_run() if pool is not None else nullcontext():
            pipeline.start()
            try:
                yield
            finally:
                try:
                    pipeline.stop()
                finally:
                    self.last_phase_timings = times = pipeline.last_phase_timings
                    times.total_ms = (perf_counter() - started) * 1000 + times.transfer_ms + times.cuda_sync_ms

    def evaluate_rgb(
        self,
        inputs: Sequence[InMemoryMedia],
        *,
        strict_input_capabilities: bool = False,
        batch_size: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[Sample]:
        """Evaluate borrowed RGB buffers in order, checking cancellation between batches."""
        started = perf_counter()
        self.last_phase_timings = PhaseTimings()
        pipeline = self._rebuild_pipeline(preserve_public_state=True)
        if not inputs or (cancel_event is not None and cancel_event.is_set()):
            return []
        samples = [media.to_sample() for media in inputs]
        pipeline.strict_input_capabilities = strict_input_capabilities
        pipeline._prepare_rgb(samples, rgb_only=True)

        if batch_size is None:
            batch_size = getattr(self.config.general, "sample_batch_size", 1)
        results: List[Sample] = []
        with pipeline._scoped_in_memory_inputs(inputs), self._running(pipeline, started):
            if cancel_event is not None and cancel_event.is_set():
                pipeline._incomplete_cohort = True
                return []
            for batch in pipeline.iter_processed_batches(samples, batch_size=batch_size):
                results.extend(batch)
                if cancel_event is not None and cancel_event.is_set():
                    pipeline._incomplete_cohort |= len(results) < len(samples)
                    break
        return results

    def evaluate_group(
        self,
        group: CandidateGroup,
        *,
        ranking_policy: Optional[GroupRankingPolicy] = None,
        strict_input_capabilities: bool = False,
        batch_size: Optional[int] = None,
    ) -> GroupEvaluationResult:
        """Evaluate one independent candidate cohort."""
        return self.evaluate_groups(
            [group], ranking_policy=ranking_policy,
            strict_input_capabilities=strict_input_capabilities,
            batch_size=batch_size, cross_group_batching=False,
        )[0]

    def evaluate_groups(
        self,
        groups: Sequence[CandidateGroup],
        *,
        ranking_policy: Optional[GroupRankingPolicy] = None,
        strict_input_capabilities: bool = False,
        batch_size: Optional[int] = None,
        cross_group_batching: bool = True,
    ) -> List[GroupEvaluationResult]:
        """Share immutable weights and optionally pre-encode frames across groups."""
        started = perf_counter()
        self.last_phase_timings = times = PhaseTimings()
        size = self.config.general.sample_batch_size if batch_size is None else batch_size
        pool = self._weight_pool if self._weight_pool is not None else ModelWeightPool()
        try:
            with pool.acquire_run():
                reports: List[GroupEvaluationResult] = _evaluate_groups(
                    self, groups, ranking_policy, strict_input_capabilities,
                    Pipeline._coerce_batch_size(size), cross_group_batching, pool,
                )
                for report in reports:
                    times.merge(report.phase_timings)
                return reports
        finally:
            if self._weight_pool is None:
                pool.release()
            times.total_ms = (perf_counter() - started) * 1000 + times.transfer_ms + times.cuda_sync_ms

    def release_model_weights(self) -> None:
        """Release cached model weights between runs. Later runs load them again."""
        if self._weight_pool is None:
            return
        self._weight_pool.release()
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("Could not clear the CUDA allocator cache", exc_info=True)

    def export(self, path: Union[str, Path], format: str = "json", *, compact: bool = False) -> None:
        """Export the pipeline report."""
        self.pipeline.export_report(Path(path), format=format, compact=compact)

    @property
    def results(self) -> Dict[str, Sample]:
        """Access processed sample results."""
        return self.pipeline.results

    @property
    def stats(self) -> DatasetStats:
        """Access aggregated dataset statistics."""
        return self.pipeline.stats
