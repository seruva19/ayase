"""Data models for Ayase using Pydantic."""

from __future__ import annotations

import logging
import json
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterator, List, Optional, cast, get_args

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, model_serializer, model_validator

from .video_alignment import VideoAlignment

logger = logging.getLogger(__name__)

_MISSING = object()
_METRIC_WRITE_OBSERVER: ContextVar[Any] = ContextVar("ayase_metric_write_observer", default=None)


def move_lip_sync_legacy_aliases(
    document: Dict[str, Any], protocol: Optional[str]
) -> Dict[str, Any]:
    """Move one canonical lip-sync pair to legacy keys without duplicating it."""
    if protocol not in {"verse_bench", "wav2lip"}:
        return document
    suffix = "syncnet" if protocol == "wav2lip" else "verse"
    other_suffix = "verse" if suffix == "syncnet" else "syncnet"
    aliases = {f"lse_c_{suffix}": "lse_c", f"lse_d_{suffix}": "lse_d"}
    result = dict(document)
    for name in (f"lse_c_{other_suffix}", f"lse_d_{other_suffix}"):
        if result.get(name) is None:
            result.pop(name, None)
    for canonical, legacy in aliases.items():
        if canonical in result:
            result[legacy] = result.pop(canonical)
    provenance = result.get("metric_provenance")
    if isinstance(provenance, Mapping):
        provenance = dict(provenance)
        for canonical, legacy in aliases.items():
            if canonical in provenance:
                provenance[legacy] = provenance.pop(canonical)
        result["metric_provenance"] = provenance
    backends = result.get("metric_backends")
    if isinstance(backends, Mapping):
        backends = dict(backends)
        canonical_module = f"lip_sync_{suffix}"
        if canonical_module in backends:
            backends["lip_sync"] = backends.pop(canonical_module)
        result["metric_backends"] = backends
    return result


@contextmanager
def observe_metric_writes(observer: Any) -> Iterator[None]:
    """Observe QualityMetrics field assignments in the current execution context."""
    token = _METRIC_WRITE_OBSERVER.set(observer)
    try:
        yield
    finally:
        _METRIC_WRITE_OBSERVER.reset(token)


def _resolve_legacy_field(obj: Any, name: str) -> Any:
    """Resolve a renamed/removed metric field read for legacy consumers.

    Returns ``_MISSING`` when *name* is not a known legacy field so the
    caller can defer to the normal ``AttributeError`` path.
    """

    model_cls = type(obj)
    aliases = getattr(model_cls, "_DEPRECATED_FIELD_ALIASES", {})
    if name in aliases:
        new_name = aliases[name]
        warnings.warn(
            f"{model_cls.__name__}.{name} was renamed to {new_name} in 0.1.80; "
            "the alias will be removed in a later release.",
            DeprecationWarning,
            stacklevel=3,
        )
        return getattr(obj, new_name)
    if name in getattr(model_cls, "_REMOVED_FIELDS", ()):
        warnings.warn(
            f"{model_cls.__name__}.{name} was removed in 0.1.80 — the metric "
            "that produced it had no published definition or was a "
            "non-functional stub.",
            DeprecationWarning,
            stacklevel=3,
        )
        return None
    return _MISSING


def _translate_legacy_fields(model_cls: type, data: Any) -> Any:
    """Map renamed field keys onto their new names in dict input.

    Lets ``Model(**legacy_dump)`` accept pre-0.1.80 field names; removed
    stub fields are dropped silently (they never carried real values).
    """

    if not isinstance(data, Mapping):
        return data
    data = dict(data)
    aliases = getattr(model_cls, "_DEPRECATED_FIELD_ALIASES", {})
    removed = getattr(model_cls, "_REMOVED_FIELDS", ())
    for old, new in aliases.items():
        if old in data:
            data.setdefault(new, data.pop(old))
    for name in removed:
        data.pop(name, None)
    provenance = data.get("metric_provenance")
    if isinstance(provenance, Mapping):
        provenance = dict(provenance)
        for old, new in aliases.items():
            if old in provenance:
                provenance.setdefault(new, provenance.pop(old))
        for name in removed:
            provenance.pop(name, None)
        data["metric_provenance"] = provenance
    return data


class ValidationSeverity(str, Enum):
    """Severity levels for validation issues."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ValidationIssue(BaseModel):
    """A validation issue found in a sample."""

    severity: ValidationSeverity
    message: str
    # Structured, machine-stable category for aggregation (e.g. "module_error",
    # "too_dark"). Preferred over parsing ``message`` for ``issues_by_type``.
    # Optional for backward compatibility; falls back to a safe message prefix.
    issue_type: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    recommendation: Optional[str] = None  # Suggestion for fixing the issue


class VideoMetadata(BaseModel):
    """Metadata extracted from a video file."""

    width: int
    height: int
    frame_count: int
    fps: float
    duration: float  # seconds
    codec: Optional[str] = None
    bitrate: Optional[int] = None  # bits per second
    file_size: int  # bytes
    scene_changes: List[float] = Field(default_factory=list)  # List of timestamps (seconds)


class ImageMetadata(BaseModel):
    """Metadata extracted from an image file."""

    width: int
    height: int
    channels: int
    format: str
    file_size: int  # bytes


class AudioMetadata(BaseModel):
    """Metadata extracted from an audio stream."""

    sample_rate: int
    channels: int
    bitrate: Optional[int] = None
    codec: str
    duration: float  # seconds
    language: Optional[str] = None


class CaptionMetadata(BaseModel):
    """Metadata about associated caption/text."""

    text: str
    length: int
    language: Optional[str] = None
    source_file: Optional[Path] = None


def scalar_fields(model: type[BaseModel]) -> frozenset[str]:
    """Numeric outputs, including nullable scalars but excluding booleans and containers."""
    return frozenset(
        name for name, field in model.model_fields.items()
        if field.annotation in (int, float)
        or (get_args(field.annotation) in ((int, type(None)), (float, type(None))))
    )


class QualityMetrics(BaseModel):
    """Quality assessment metrics for a sample.

    All fields are Optional — modules populate only the metrics they compute.
    Use ``to_grouped_dict()`` for a structured view, or ``non_null_metrics()``
    to get only the metrics that were actually computed.
    """

    model_config = ConfigDict(extra="forbid")

    # Set only by the deprecated ``lip_sync`` facade. Canonical modules leave
    # this unset, so their public names remain unambiguous.
    _legacy_lip_sync_protocol: Optional[str] = PrivateAttr(default=None)

    # -- Field grouping registry (field name -> category) ------------------
    # Empty by design: every metric's category is declared on its producing
    # module via a `metric_groups` attribute and folded in here by
    # register_field_groups() at discovery time. Adding a self-describing
    # module needs no edit to this file.
    _FIELD_GROUPS: ClassVar[Dict[str, str]] = {}

    # Fields that carry provenance/bookkeeping rather than a computed metric.
    # They are excluded from the metric-view helpers (counts, grouping, summary)
    # so adding them does not inflate metric statistics.
    _NON_METRIC_FIELDS: ClassVar[frozenset] = frozenset({"metric_backends", "metric_provenance"})

    # Metric fields renamed in 0.1.80 (see CHANGELOG). Reading the old name
    # still resolves to the renamed field, with a DeprecationWarning, so
    # consumers migrate explicitly instead of breaking; ``extra="forbid"``
    # still applies to construction, where the before-validator below maps
    # legacy keys onto the new names.
    _DEPRECATED_FIELD_ALIASES: ClassVar[Dict[str, str]] = {
        "aesthetic_score": "aesthetic_v25_score",
        "vqa_a_score": "aesthetic_v25_dup",
        "active_speaker_best_lse_c": "active_speaker_best_conf",
        "lpdist_score": "logmel_rmse_db",
        "audio_f0_voicing_error": "audio_f0_voiced_mismatch",
        "aigv_static": "aigv_static_est",
        "aigv_temporal": "aigv_temporal_est",
        "aigv_dynamic": "aigv_dynamic_est",
        "aigv_alignment": "aigv_alignment_est",
        "celebrity_id_score": "face_id_similarity",
        "nima_onnx_score": "nima_score",
        "clifvqa_score": "clip_feel_score",
        "entitybench_identity_consistency": "entity_identity_cos",
        "entitybench_appearance_consistency": "entity_appearance_cos",
        "finevq_score": "finevq_raw_mean",
        "geneval_single_object": "clipchk_single_object",
        "geneval_two_object": "clipchk_two_object",
        "geneval_counting": "clipchk_counting",
        "geneval_colors": "clipchk_colors",
        "geneval_position": "clipchk_position",
        "geneval_color_attribution": "clipchk_color_attribution",
        "geneval_overall": "clipchk_overall",
        "graphsim_score": "local_std_uniformity_score",
        "hdr_vqm": "hdr_subband_flicker_score",
        "i2v_clip": "i2v_clip_winmed",
        "i2v_dino": "i2v_dino_winmed",
        "i2v_lpips": "i2v_lpips_winmed",
        "i2v_quality": "i2v_quality_blend",
        "magface_score": "face_emb_norm",
        "modularbvqa_score": "clip_slowfast_vq_score",
        "movie_score": "gabor_flow_score",
        "naturalness_score": "brisque_inverted",
        "pcqm_score": "mse_color_score",
        "physics_iq_score": "physics_iq_neutral_score",
        "pointssim_score": "chamfer_sim_score",
        "psnr_div": "psnr_grad",
        "psnr_hvs": "psnr_hvs_approx",
        "psnr_hvs_m": "psnr_acmask",
        "pu_psnr": "log_psnr",
        "pu_ssim": "plain_ssim",
        "ws_psnr": "ws_psnr_linw",
        "s_psnr": "psnr_sphw",
        "cpp_psnr": "psnr_cosw",
        "st_greed_score": "mscn_entropy_score",
        "st_lpips": "stlpips_selfdist",
        "t2v_score": "t2v_generic_score",
        "t2v_alignment": "t2v_generic_alignment",
        "t2v_quality": "t2v_generic_quality",
        "tcbench_object_score": "clipord_object_score",
        "tcbench_attribute_score": "clipord_attribute_score",
        "tcbench_background_score": "clipord_background_score",
        "tcbench_overall": "clipord_overall",
        "long_form_event_fulfillment": "clipord_event_fulfillment",
        "tlvqm_score": "resnet_svr_score",
        "ttsds2_score": "tts_system_dist_score",
        "unified_reward_2_score": "unified_reward_2_mean",
        "vader_score": "hpsv2_const_quality",
        "video_text_score": "video_text_logit",
        "video_text_temporal": "video_text_consistency",
        "videophy_pc_score": "vlm_pc_likert",
        "videophy_sa_score": "vlm_sa_likert",
        "videval_score": "svr60_score",
        "dynamics_range": "content_variation",
    }

    # Fields dropped together with stub modules that never computed them.
    # Reads return None (the only value those fields ever carried) with a
    # DeprecationWarning; construction silently drops the keys.
    _REMOVED_FIELDS: ClassVar[frozenset] = frozenset(
        {
            "adadqa_score",
            "aigcvqa_aesthetic",
            "aigcvqa_alignment",
            "aigcvqa_technical",
            "clipvqa_score",
            "compbench_action",
            "compbench_attribute",
            "compbench_numeracy",
            "compbench_object_rel",
            "compbench_overall",
            "compbench_scene",
            "compbench_spatial",
            "confidence_score",
            "presresq_score",
            "qclip_score",
            "sqi_score",
            "t2veval_score",
            "thqa_score",
            "ugvq_score",
            "umtscore",
            "unified_vqa_score",
            "video_atlas_score",
            "videoreward_mq",
            "videoreward_ta",
            "videoreward_vq",
            # Own constructs without a published definition (appendix F).
            "artifacts_score",
            "audio_f0_joint_coverage",
            "face_motion_blink_f1",
            "face_motion_ear_correlation",
            "gradient_detail",
            "i2i_blue_bias",
            "i2i_chroma_cb_mae",
            "i2i_chroma_cr_mae",
            "i2i_colorfulness_delta",
            "i2i_edge_f1",
            "i2i_exact_match_ratio",
            "i2i_green_bias",
            "i2i_hist_bhattacharyya_blue",
            "i2i_hist_bhattacharyya_green",
            "i2i_hist_bhattacharyya_red",
            "i2i_hue_mae_degrees",
            "i2i_luminance_mae",
            "i2i_mean_bias",
            "i2i_mutual_information",
            "i2i_red_bias",
            "i2i_spectral_cosine",
            "noise_score",
            "technical_score",
            "temporal_risk_rate",
            "voice_identity_max",
            # Own composites replaced by their published components (appendix F).
            "ref4d_overall_score",
            "unified_reward_edit_score",
        }
    )

    def __getattr__(self, name: str) -> Any:
        if name in {"lse_c", "lse_d"}:
            protocol = self._legacy_lip_sync_protocol or "verse_bench"
            suffix = "syncnet" if protocol == "wav2lip" else "verse"
            warnings.warn(
                f"QualityMetrics.{name} is deprecated; use {name}_{suffix}",
                DeprecationWarning,
                stacklevel=2,
            )
            return getattr(self, f"{name}_{suffix}")
        resolved = _resolve_legacy_field(self, name)
        if resolved is not _MISSING:
            return resolved
        return super().__getattr__(name)

    @model_validator(mode="wrap")
    @classmethod
    def _restore_legacy_lip_sync_marker(cls, data: Any, handler: Any, info: ValidationInfo) -> Any:
        provenance = data.get("metric_provenance") if isinstance(data, Mapping) else None
        has_legacy = isinstance(data, Mapping) and (
            "lse_c" in data
            or "lse_d" in data
            or (
                isinstance(provenance, Mapping) and ("lse_c" in provenance or "lse_d" in provenance)
            )
        )
        result = handler(data)
        if has_legacy:
            context = info.context if isinstance(info.context, Mapping) else {}
            protocol = context.get("lip_sync_protocol", "verse_bench")
            result._set_lip_sync_legacy_protocol(protocol)
        return result

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"lse_c", "lse_d"}:
            protocol = self._legacy_lip_sync_protocol or "verse_bench"
            suffix = "syncnet" if protocol == "wav2lip" else "verse"
            canonical = f"{name}_{suffix}"
            super().__setattr__(canonical, value)
            self._legacy_lip_sync_protocol = protocol
            observer = _METRIC_WRITE_OBSERVER.get()
            if observer is not None:
                observer(self, canonical)
            return
        super().__setattr__(name, value)
        observer = _METRIC_WRITE_OBSERVER.get()
        if observer is not None and name in type(self).model_fields:
            observer(self, name)

    @model_validator(mode="before")
    @classmethod
    def _translate_legacy_field_keys(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, Mapping):
            for key, value in data.items():
                if isinstance(value, bool) and key in SAMPLE_SCALARS:
                    raise ValueError(f"boolean is not a numeric metric: {key}")
        legacy_provenance = data.get("metric_provenance") if isinstance(data, Mapping) else None
        has_legacy_lip_sync = isinstance(data, Mapping) and (
            "lse_c" in data
            or "lse_d" in data
            or (
                isinstance(legacy_provenance, Mapping)
                and ("lse_c" in legacy_provenance or "lse_d" in legacy_provenance)
            )
        )
        if has_legacy_lip_sync:
            data = dict(data)
            context = info.context if isinstance(info.context, Mapping) else {}
            protocol = context.get("lip_sync_protocol", "verse_bench")
            if protocol not in {"verse_bench", "wav2lip"}:
                raise ValueError(f"Unknown legacy lip-sync protocol: {protocol!r}")
            suffix = "syncnet" if protocol == "wav2lip" else "verse"
            for old in ("lse_c", "lse_d"):
                if old not in data:
                    continue
                canonical = f"{old}_{suffix}"
                legacy_value = data.pop(old)
                if canonical in data and data[canonical] != legacy_value:
                    raise ValueError(f"Conflicting values for legacy {old!r} and {canonical!r}")
                data.setdefault(canonical, legacy_value)
            provenance = data.get("metric_provenance")
            if isinstance(provenance, Mapping):
                provenance = dict(provenance)
                for old in ("lse_c", "lse_d"):
                    if old not in provenance:
                        continue
                    canonical = f"{old}_{suffix}"
                    legacy_value = provenance.pop(old)
                    if canonical in provenance and provenance[canonical] != legacy_value:
                        raise ValueError(
                            f"Conflicting provenance for legacy {old!r} and {canonical!r}"
                        )
                    provenance.setdefault(canonical, legacy_value)
                data["metric_provenance"] = provenance
        return _translate_legacy_fields(cls, data)

    def method_set_lip_sync_legacy_protocol(
        self,
        protocol: str,
        lse_c: Optional[float] = None,
        lse_d: Optional[float] = None,
    ) -> None:
        """Select the deprecated ``lse_c``/``lse_d`` attribute-read target."""
        if protocol not in {"verse_bench", "wav2lip"}:
            raise ValueError(f"Unknown legacy lip-sync protocol: {protocol!r}")
        suffix = "syncnet" if protocol == "wav2lip" else "verse"
        for name, supplied in (("lse_c", lse_c), ("lse_d", lse_d)):
            canonical = getattr(self, f"{name}_{suffix}")
            if supplied is not None and canonical != supplied:
                raise ValueError(f"Legacy {name!r} does not match its {protocol!r} canonical value")
        self._legacy_lip_sync_protocol = protocol

    def set_lip_sync_legacy_protocol(self, protocol: str) -> None:
        """Backward-compatible spelling for selecting legacy attribute reads."""
        self.method_set_lip_sync_legacy_protocol(protocol)

    def _set_lip_sync_legacy_protocol(self, protocol: str) -> None:
        """Internal hook used by a canonical module reached through the legacy facade."""
        self.method_set_lip_sync_legacy_protocol(protocol)

    def canonical_model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        """Return canonical fields even when a legacy facade produced this value."""
        return cast(Dict[str, Any], super().model_dump(**kwargs))

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        """Serialize legacy-facade results with their historical field names."""
        dumped = self.canonical_model_dump(**kwargs)
        return move_lip_sync_legacy_aliases(dumped, self._legacy_lip_sync_protocol)

    def model_dump_json(self, **kwargs: Any) -> str:
        """JSON counterpart of the compatibility-aware ``model_dump``."""
        if self._legacy_lip_sync_protocol is None:
            return cast(str, super().model_dump_json(**kwargs))
        indent = kwargs.get("indent")
        canonical = json.loads(super().model_dump_json(**kwargs))
        dumped = move_lip_sync_legacy_aliases(canonical, self._legacy_lip_sync_protocol)
        return json.dumps(dumped, indent=indent, ensure_ascii=False)

    def non_null_metrics(self) -> dict[str, object]:
        """Return only the metrics that were actually computed (non-None)."""
        return {
            k: v
            for k, v in self.canonical_model_dump().items()
            if v is not None and k not in self._NON_METRIC_FIELDS
        }

    def non_null_count(self) -> int:
        """Count how many metrics were actually computed."""
        return sum(
            1
            for k, v in self.canonical_model_dump().items()
            if v is not None and k not in self._NON_METRIC_FIELDS
        )

    def to_grouped_dict(self) -> dict[str, dict[str, object]]:
        """Return non-null metrics organized by category.

        Returns a dict like::

            {
                "alignment": {"clip_score": 0.82, "blip_bleu": 0.45},
                "motion": {"flow_score": 3.2},
                "nr_quality": {"dover_score": 0.71},
                ...
            }

        Fields not mapped to a group appear under ``"other"``.
        """
        result: dict[str, dict[str, object]] = {}
        for field_name, value in self.canonical_model_dump().items():
            if value is None or field_name in self._NON_METRIC_FIELDS:
                continue
            group = self._FIELD_GROUPS.get(field_name, "other")
            result.setdefault(group, {})[field_name] = value
        return result

    def summary(self) -> str:
        """One-line summary: count of non-null metrics per group."""
        grouped = self.to_grouped_dict()
        parts = [f"{grp}={len(fields)}" for grp, fields in sorted(grouped.items())]
        total = self.non_null_count()
        return f"{total} metrics ({', '.join(parts)})" if parts else "0 metrics"

    @classmethod
    def register_field_groups(cls, mapping: Dict[str, str]) -> None:
        """Merge module-declared metric→group mappings into the registry.

        Modules own the grouping of the metrics they produce by declaring a
        ``metric_groups`` class attribute; ``ModuleRegistry.discover_modules``
        calls this for each one so the built-in ``_FIELD_GROUPS`` table need
        not be touched when a self-describing module is added. Module
        declarations win over the defaults, and a conflicting re-map is logged.
        """
        for field, group in mapping.items():
            existing = cls._FIELD_GROUPS.get(field)
            if existing is not None and existing != group:
                logger.warning("metric group for %r overridden: %r -> %r", field, existing, group)
            cls._FIELD_GROUPS[field] = group

    # -- Fields -----------------------------------------------------------

    blur_score: Optional[float] = None  # Laplacian variance
    aesthetic_v25_score: Optional[float] = None  # 0-100, normalized from aesthetic predictor
    clip_score: Optional[float] = None  # Caption-image alignment
    brightness: Optional[float] = None
    contrast: Optional[float] = None
    saturation: Optional[float] = None

    # Advanced metrics
    fast_vqa_score: Optional[float] = None  # 0-100
    motion_score: Optional[float] = None  # Scene motion intensity
    v2v_motion_retention_score: Optional[float] = None
    v2v_motion_collapse_penalty: Optional[float] = None
    camera_motion_score: Optional[float] = None  # Camera motion intensity
    kandinsky_camera_motion_score: Optional[float] = None  # Kandinsky camera motion prediction
    kandinsky_object_motion_score: Optional[float] = None  # Kandinsky object motion prediction
    kandinsky_dynamics_score: Optional[float] = None  # Kandinsky dynamics prediction
    stabilized_motion_score: Optional[float] = None  # Stabilized scene motion (camera-invariant)
    stabilized_camera_score: Optional[float] = None  # Stabilized camera motion estimate
    cpbd_score: Optional[float] = None  # CPBD perceptual blur detection (0-1, higher=sharper)
    imaging_noise_score: Optional[float] = None  # Imaging noise level (0-1, higher=cleaner)
    imaging_artifacts_score: Optional[float] = (
        None  # Imaging edge-density artifacts (0-1, higher=cleaner)
    )
    watermark_probability: Optional[float] = None  # 0-1
    ocr_area_ratio: Optional[float] = None  # 0-1
    face_count: Optional[int] = None
    nsfw_score: Optional[float] = None  # 0-1, likelihood of being NSFW
    auto_caption: Optional[str] = None  # Generated caption
    aesthetic_v25_dup: Optional[float] = None
    vqa_t_score: Optional[float] = None
    is_score: Optional[float] = None
    detection_diversity: Optional[float] = None  # Object detection category entropy
    sd_score: Optional[float] = None  # SD-reference similarity (0-1)
    blip_score: Optional[float] = None  # BLIP image-text matching score (0-1, higher=better)
    blip_bleu: Optional[float] = None
    detection_score: Optional[float] = None
    count_score: Optional[float] = None
    person_count: Optional[int] = (
        None  # Peak number of 'person' detections in a single frame (crowd size)
    )
    person_count_score: Optional[float] = (
        None  # Normalized crowd/person-count score (0-100, saturates at 10/frame)
    )
    color_score: Optional[float] = None
    face_id_similarity: Optional[float] = None
    identity_loss: Optional[float] = None  # Face identity cosine distance (0-1, lower=better)
    face_recognition_score: Optional[float] = (
        None  # Face identity cosine similarity (0-1, higher=better)
    )
    facesim_cur: Optional[float] = (
        None  # FaceSim-Cur, CurricularFace cosine to a reference face (ConsisID; higher=better)
    )
    facesim_arc: Optional[float] = (
        None  # FaceSim-Arc, ArcFace cosine to a reference face (ConsisID; higher=better)
    )
    facesim_face_frames: Optional[float] = (
        None  # FaceSim frames with a detected face / sampled frames (0-1)
    )
    csim: Optional[float] = (
        None  # CSIM, mean ArcFace cosine to the reference face (Zakharov 2019 / SadTalker; higher=better)
    )
    csim_face_frames: Optional[float] = (
        None  # CSIM frames with a detected face / evaluated frames (0-1)
    )
    sim_o: Optional[float] = (
        None  # SIM-o, WavLM-TDNN speaker similarity to the original reference audio (-1..1)
    )
    id_reveal_distance: Optional[float] = (
        None  # ID-Reveal distance to reference videos (Cozzolino 2021; lower=better)
    )
    id_reveal_tracks: Optional[float] = None  # ID-Reveal face tracks contributing to the score
    tddfa_expression_l2: Optional[float] = None
    tddfa_pose_l2: Optional[float] = None
    mouth_aperture_correlation: Optional[float] = None
    aed: Optional[float] = (
        None  # AED, mean 3DMM expression-coefficient distance to the driver video (PIRenderer; lower=better)
    )
    apd: Optional[float] = (
        None  # APD, mean 3DMM pose-coefficient distance to the driver video (PIRenderer; lower=better)
    )
    head_pose_diversity: Optional[float] = (
        None  # Head-pose diversity, temporal std of pose coefficients (SadTalker; higher=more diverse)
    )
    head_beat_align: Optional[float] = (
        None  # Head Beat Align, Bailando kernel between audio and head-motion beats (0-1, higher=better)
    )
    expr_var_3dmm: Optional[float] = (
        None  # Variation of 3DMM expression coefficients over time (higher=more varied)
    )
    pose_var_3dmm: Optional[float] = (
        None  # Variation of 3DMM pose coefficients over time (higher=more varied)
    )
    aucon: Optional[float] = (
        None  # AUCON, fraction of frames with coincident active-AU sets vs driver (MarioNETte; 0-1, higher=better)
    )
    prmse: Optional[float] = (
        None  # PRMSE, RMSE of head-pose angles vs driver (MarioNETte; lower=better)
    )
    lmd: Optional[float] = (
        None  # LMD, lip-landmark distance to the source video (Chen 2018; lower=better)
    )
    f_lmd: Optional[float] = (
        None  # F-LMD, full-face landmark distance to the source video (Chen 2018; lower=better)
    )
    akd: Optional[float] = None  # AKD, average keypoint distance vs source (FOMM; lower=better)
    mkr: Optional[float] = None  # MKR, missing keypoint rate vs source (FOMM; 0-1, lower=better)
    mpjpe: Optional[float] = (
        None  # MPJPE, mean per-joint position error vs source (Ginosar 2019; lower=better)
    )
    pck: Optional[float] = (
        None  # PCK, fraction of joints within threshold of source pose (0-1, higher=better)
    )
    beat_consistency: Optional[float] = (
        None  # Beat Consistency, audio/gesture beat kernel (BEAT; 0-1, higher=better)
    )
    lip_reading_wer: Optional[float] = (
        None  # WER of the lip-read transcript vs caption (lower=better, can exceed 1)
    )
    acc_emo: Optional[float] = (
        None  # Acc_emo, target-emotion accuracy (EAMM/EAT; 0-1, higher=better)
    )
    fdd: Optional[float] = (
        None  # FDD, upper-face vertex-motion distance vs GT (CodeTalker; lower=better)
    )
    lve: Optional[float] = None  # LVE, lip-vertex error vs GT (MeshTalk; lower=better)
    mod: Optional[float] = None  # MOD, mouth-opening distance vs GT (DiffPoseTalk; lower=better)
    srgr: Optional[float] = None  # SRGR, semantic-weighted gesture PCK (BEAT; 0-1, higher=better)
    poi_forensics_score: Optional[float] = (
        None  # POI-Forensics AV identity distance vs references (lower=better)
    )
    manner_correlation: Optional[float] = (
        None  # Mannerism-signature authenticity vs reference person (Agarwal 2019; higher=genuine)
    )
    face_gesture_correlation: Optional[float] = (
        None  # Face/gesture signature authenticity vs reference person (Bohacek 2022; higher=genuine)
    )
    behavioral_embedding_distance: Optional[float] = (
        None  # Behavioural embedding distance vs reference recordings (lower=better)
    )
    clip_image_similarity: Optional[float] = (
        None  # CLIP image-to-image cosine similarity vs reference (0-1, higher=better)
    )
    face_cross_similarity: Optional[float] = (
        None  # Avg pairwise face similarity (0-1, higher=more consistent)
    )
    face_identity_count: Optional[int] = None  # Number of unique identities detected
    dino_face_identity: Optional[float] = (
        None  # DINOv2 face identity cosine similarity (0-1, higher=better)
    )
    dino_face_identity_max: Optional[float] = (
        None  # Max DINOv2 face identity across frames (0-1, higher=better)
    )
    adaface_identity_similarity: Optional[float] = (
        None  # AdaFace cosine similarity vs reference face (0-1, higher=better)
    )
    face_identity_detection_coverage: Optional[float] = (
        None  # Detected sampled frames / all sampled frames (0-1)
    )
    face_identity_similarity_p05: Optional[float] = (
        None  # Fifth-percentile ArcFace similarity (0-1, higher=better)
    )
    face_identity_similarity_min: Optional[float] = (
        None  # Minimum ArcFace similarity (0-1, higher=better)
    )
    face_identity_below_threshold_fraction: Optional[float] = (
        None  # Detected frames below caller-supplied threshold (0-1)
    )
    face_identity_longest_below_threshold_run_fraction: Optional[float] = (
        None  # Longest low-similarity run / sampled frames (0-1)
    )
    face_identity_drift_slope: Optional[float] = (
        None  # ArcFace similarity slope per normalized sampled sequence
    )
    id_sim_distance: Optional[float] = (
        None  # ID-Sim fine-grained visual identity distance (lower=better)
    )
    nearid_identity_similarity: Optional[float] = (
        None  # NearID cosine similarity vs reference image (higher=better)
    )
    masc_concept_preservation: Optional[float] = (
        None  # MaSC masked-maxcos concept preservation (higher=better)
    )
    expression_following: Optional[float] = None  # Driver-expression fidelity (0-1, higher=better)
    expression_following_distance: Optional[float] = (
        None  # Mean blendshape L1 distance (0-1, lower=better)
    )
    expression_following_coverage: Optional[float] = None  # Joint valid-face coverage (0-1)
    expression_similarity: Optional[float] = (
        None  # Time-free expression-manner similarity (0-1, higher=better)
    )
    expression_similarity_distribution: Optional[float] = (
        None  # Expression-repertoire agreement (0-1)
    )
    expression_similarity_coactivation: Optional[float] = (
        None  # Correlation-structure agreement (0-1)
    )
    expression_similarity_dynamics: Optional[float] = None  # Change-rate agreement (0-1)
    expression_similarity_range_ratio: Optional[float] = (
        None  # Expressive spread, sample/reference (1.0=equal)
    )
    expression_similarity_coverage: Optional[float] = (
        None  # Lower per-video valid-face coverage (0-1)
    )
    gaze_blendshape_horizontal_location_difference: Optional[float] = (
        None  # Median horizontal eye-look activation difference (0=equal)
    )
    gaze_blendshape_vertical_location_difference: Optional[float] = (
        None  # Median vertical eye-look activation difference (0=equal)
    )
    gaze_blendshape_horizontal_amplitude_difference: Optional[float] = (
        None  # Horizontal eye-look P90-P10 span difference (0=equal)
    )
    gaze_blendshape_vertical_amplitude_difference: Optional[float] = (
        None  # Vertical eye-look P90-P10 span difference (0=equal)
    )
    gaze_blendshape_speed_difference: Optional[float] = (
        None  # Median 2-D eye-look activation-speed difference per second (0=equal)
    )
    gaze_blendshape_binocular_disagreement_difference: Optional[float] = (
        None  # Median left/right ocular-control disagreement difference (0=equal)
    )
    gaze_blendshape_sample_coverage: Optional[float] = (
        None  # Sample valid eye-look activation coverage (0-1)
    )
    gaze_blendshape_reference_coverage: Optional[float] = (
        None  # Reference valid eye-look activation coverage (0-1)
    )
    face_motion_x_correlation: Optional[float] = (
        None  # Frame-aligned landmark-pair x correlation (-1 to 1)
    )
    face_motion_y_correlation: Optional[float] = (
        None  # Frame-aligned landmark-pair y correlation (-1 to 1)
    )
    face_motion_cca_correlation: Optional[float] = None  # Adapted 2-D canonical correlation (0-1)
    face_motion_blink_precision: Optional[float] = None  # Adapted overlapping-blink precision (0-1)
    face_motion_blink_recall: Optional[float] = None  # Adapted overlapping-blink recall (0-1)
    face_motion_landmark_pair_coverage: Optional[float] = (
        None  # Defined pair-correlation fraction (0-1)
    )
    face_motion_frame_coverage: Optional[float] = None  # Joint valid-face frame fraction (0-1)
    ocr_score: Optional[float] = None
    ocr_fidelity: Optional[float] = (
        None  # OCR error vs expected text (mean of NED/CER/WER, lower=better)
    )
    cvtg_word_accuracy: Optional[float] = None
    cvtg_ned_score: Optional[float] = None
    cvtg_region_recall: Optional[float] = None
    ocr_cer: Optional[float] = None  # Character Error Rate (0-1, lower=better)
    ocr_wer: Optional[float] = None  # Word Error Rate (0-1, lower=better)

    # Image-to-Video reference similarity (sliding-window)
    i2v_clip_winmed: Optional[float] = None  # CLIP image-video similarity (0-1)
    i2v_dino_winmed: Optional[float] = None  # DINOv2 image-video similarity (0-1)
    i2v_lpips_winmed: Optional[float] = None  # LPIPS image-video distance (0-1, lower=better)
    i2v_quality_blend: Optional[float] = None  # Aggregated I2V quality (0-100)

    action_score: Optional[float] = None  # Caption-action fidelity (0-100)
    action_confidence: Optional[float] = None  # Top-1 action confidence (0-100)
    flow_score: Optional[float] = None
    motion_ac_score: Optional[float] = None
    warping_error: Optional[float] = None
    clip_temp: Optional[float] = None
    video_text_logit: Optional[float] = None  # Video-text alignment via X-CLIP/CLIP (0-1)
    video_text_consistency: Optional[float] = None  # Video-text temporal consistency (0-1)
    face_consistency: Optional[float] = None
    spectral_entropy: Optional[float] = None  # DINOv2 spectral entropy
    spectral_rank: Optional[float] = None  # DINOv2 effective rank ratio

    # Enhanced perceptual metrics
    vmaf: Optional[float] = None  # VMAF (0-100, higher=better)
    ms_ssim: Optional[float] = None  # Multi-Scale SSIM (0-1)
    vif: Optional[float] = None  # Visual Information Fidelity
    niqe: Optional[float] = None  # Natural Image Quality Evaluator (lower=better)

    # Text-to-Video alignment
    t2v_generic_score: Optional[float] = None  # T2VScore alignment + quality
    t2v_generic_alignment: Optional[float] = None  # Text-video semantic alignment
    t2v_generic_quality: Optional[float] = None  # Video production quality

    # Dynamics and motion
    content_variation: Optional[float] = None  # Extent of content variation
    dynamics_controllability: Optional[float] = None  # Motion control fidelity

    # Content quality
    scene_complexity: Optional[float] = None  # Visual complexity score
    compression_artifacts: Optional[float] = None  # Artifact severity (0-100)
    brisque_inverted: Optional[float] = None  # Natural scene statistics
    video_memorability: Optional[float] = None  # Memorability prediction

    # Meta quality
    usability_rate: Optional[float] = None  # Percentage of usable frames
    llm_qa_score: Optional[float] = None  # LMM descriptive quality rating (0-1)

    # Format-specific
    hdr_quality: Optional[float] = None  # HDR-specific quality
    sdr_quality: Optional[float] = None  # SDR-specific quality

    # ITU-T P.910 temporal/spatial information
    temporal_information: Optional[float] = None  # ITU-T P.910 TI (higher=more motion)
    spatial_information: Optional[float] = None  # ITU-T P.910 SI (higher=more detail)

    # Temporal stability
    flicker_score: Optional[float] = None  # Flicker severity 0-100 (lower=better)
    judder_score: Optional[float] = None  # Judder severity 0-100 (lower=better)
    stutter_score: Optional[float] = None  # Duplicate/dropped frames 0-100 (lower=better)

    # Deep perceptual similarity (full-reference)
    dists: Optional[float] = None  # DISTS (0-1, lower=more similar)
    fsim: Optional[float] = None  # Feature Similarity Index (0-1, higher=better)
    gmsd: Optional[float] = None  # Gradient Magnitude Similarity Deviation (lower=better)
    vsi_score: Optional[float] = None  # Visual Saliency Index (0-1, higher=better)

    # No-reference perceptual quality
    brisque: Optional[float] = None  # BRISQUE (0-100, lower=better)

    # Audio quality metrics
    pesq_score: Optional[float] = None  # PESQ native MOS-LQO (higher=better; WB can exceed 4.5)
    estoi_score: Optional[float] = None  # ESTOI intelligibility (0-1, higher=better)
    mcd_score: Optional[float] = None  # Mel Cepstral Distortion (dB, lower=better)
    audio_log_f0_rmse_cents: Optional[float] = None  # DTW-aligned log-F0 RMSE (cents, lower=better)
    audio_f0_voiced_mismatch: Optional[float] = (
        None  # DTW-path voiced/unvoiced mismatch rate (0-1, lower=better)
    )
    audio_relative_energy_rmse_db: Optional[float] = (
        None  # MFCC-DTW-aligned mean-centred energy RMSE in dB (0+, lower=better)
    )
    audio_energy_contour_correlation: Optional[float] = (
        None  # MFCC-DTW-aligned relative-energy Pearson correlation (-1..1, higher=better)
    )
    audio_voiced_fraction_difference: Optional[float] = (
        None  # Absolute pYIN voiced-fraction difference (0-1, lower=better)
    )
    audio_duration_ratio: Optional[float] = (
        None  # Candidate/reference duration ratio (0+, 1.0=equal)
    )
    audio_prosody_warp_ratio: Optional[float] = (
        None  # Shorter contour length / MFCC-DTW path length (0-1, higher=less repeated-frame warping)
    )
    speech_span_duration_ratio: Optional[float] = (
        None  # Candidate/reference first-to-last-speech span duration ratio (0+)
    )
    speech_activity_fraction_difference: Optional[float] = (
        None  # Absolute Silero-VAD speech-fraction difference (0-1)
    )
    speech_pause_count_difference: Optional[float] = (
        None  # Absolute internal-pause count difference (0+)
    )
    speech_pause_duration_wasserstein_ms: Optional[float] = (
        None  # Internal-pause duration Wasserstein distance in ms (0+)
    )
    speech_activity_pattern_disagreement: Optional[float] = (
        None  # Normalized speech-interval symmetric difference (0-1)
    )
    si_sdr_score: Optional[float] = None  # Scale-Invariant SDR (dB, higher=better)
    squim_stoi_score: Optional[float] = None  # SQUIM STOI estimate (0-1, higher=better)
    squim_pesq_score: Optional[float] = None  # SQUIM WB-PESQ estimate (~1-4.64, higher=better)
    squim_si_sdr_score: Optional[float] = None  # SQUIM SI-SDR estimate (dB, higher=better)
    logmel_rmse_db: Optional[float] = None  # Log-Power Spectral Distance (lower=better)
    cdpam_score: Optional[float] = None  # CDPAM perceptual audio distance (lower=better)
    utmos_score: Optional[float] = None  # UTMOS predicted MOS (1-5, higher=better)
    utmos_v2_score: Optional[float] = None  # UTMOSv2 predicted MOS (1-5, higher=better)
    distill_mos_score: Optional[float] = (
        None  # Distill-MOS overall speech quality (1-5, higher=better)
    )
    asr_cer: Optional[float] = (
        None  # ASR character error rate vs reference text (unbounded, lower=better)
    )
    asr_wer: Optional[float] = (
        None  # ASR word error rate vs reference text (unbounded, lower=better)
    )
    binaqual_score: Optional[float] = None
    binaqual_itd_sim: Optional[float] = None
    binaqual_ild_sim: Optional[float] = None
    speech_bert_score: Optional[float] = (
        None  # Matching-content speech similarity (-1..1, higher=better)
    )
    scoreq_score: Optional[float] = (
        None  # SCOREQ domain-dependent speech quality MOS (higher=better)
    )
    tts_system_dist_score: Optional[float] = (
        None  # TTSDS2 distribution score (0-100, higher=better)
    )
    human_clap_score: Optional[float] = (
        None  # Human-CLAP raw audio-text cosine (-1..1, higher=better)
    )
    laion_clap_score: Optional[float] = (
        None  # LAION-CLAP raw audio-text cosine (-1..1, higher=better)
    )
    ms_clap_score: Optional[float] = (
        None  # Microsoft CLAP raw audio-text cosine (-1..1, higher=better)
    )
    clap_score: Optional[float] = None  # Generic CLAP raw audio-text cosine (-1..1, higher=better)
    imagebind_score: Optional[float] = None  # ImageBind audio-text relevance (0-1, higher=better)
    imagebind_av_score: Optional[float] = (
        None  # Raw ImageBind audio-video semantic cosine (-1..1, higher=better)
    )
    pam_score: Optional[float] = (
        None  # PAM anti-prompt perceptual audio quality (0-1, higher=better)
    )
    aqascore_score: Optional[float] = None  # AQAScore audio question-answering alignment (0-1)
    anyaudio_judge_score: Optional[float] = None  # AnyAudio-Judge rubric satisfaction (0-1)
    av_sync_offset: Optional[float] = None  # Audio-video sync offset in ms

    # No-reference VQA
    dover_score: Optional[float] = None  # DOVER overall (higher=better)
    uvq1p5_score: Optional[float] = None  # Google UVQ 1.5 MOS (1-5, higher=better)
    dover_technical: Optional[float] = None  # DOVER technical quality
    dover_aesthetic: Optional[float] = None  # DOVER aesthetic quality
    internvqa_score: Optional[float] = None  # InternVQA video quality (higher=better)
    topiq_score: Optional[float] = None  # TOPIQ transformer-based IQA (higher=better)
    liqe_score: Optional[float] = None  # LIQE lightweight IQA (higher=better)
    clip_iqa_score: Optional[float] = None  # CLIP-IQA semantic quality (0-1, higher=better)

    # Professional production quality
    color_grading_score: Optional[float] = None  # Colour consistency 0-100
    white_balance_score: Optional[float] = None  # White balance accuracy 0-100
    exposure_consistency: Optional[float] = None  # Exposure stability 0-100
    underexposed_pixel_ratio: Optional[float] = (
        None  # Share of gray pixels < 15 (0-1, lower=better)
    )
    overexposed_pixel_ratio: Optional[float] = (
        None  # Share of gray pixels > 240 (0-1, lower=better)
    )
    focus_quality: Optional[float] = None  # Sharpness/focus quality 0-100
    banding_severity: Optional[float] = None  # Colour banding 0-100 (lower=better)

    # Vision-language quality assessment
    qalign_quality: Optional[float] = None  # Q-Align technical quality (1-5, higher=better)
    qalign_aesthetic: Optional[float] = None  # Q-Align aesthetic quality (1-5, higher=better)

    # Face quality metrics
    face_quality_score: Optional[float] = None  # Composite face quality 0-100 (higher=better)
    face_identity_consistency: Optional[float] = None  # Temporal face identity stability (0-1)
    face_expression_smoothness: Optional[float] = (
        None  # Expression smoothness 0-100 (higher=better)
    )
    face_landmark_jitter: Optional[float] = None  # Landmark jitter 0-100 (lower=better)

    # Semantic consistency metrics
    object_permanence_score: Optional[float] = (
        None  # Object tracking consistency 0-100 (higher=better)
    )
    semantic_consistency: Optional[float] = None  # Segmentation temporal IoU 0-1 (higher=better)
    world_align_static_score: Optional[float] = None
    world_align_camera_motion_reward: Optional[float] = None
    world_align_dynamic_score: Optional[float] = None
    world_align_total: Optional[float] = None
    depth_temporal_consistency: Optional[float] = None  # Depth map correlation 0-1 (higher=better)
    subject_consistency: Optional[float] = None  # Subject identity consistency (0-1, higher=better)
    background_consistency: Optional[float] = (
        None  # Background stability consistency (0-1, higher=better)
    )
    motion_smoothness: Optional[float] = None  # Motion smoothness (0-1, higher=better)

    # Codec-specific metrics
    codec_efficiency: Optional[float] = None  # Quality-per-bit efficiency 0-100 (higher=better)
    gop_quality: Optional[float] = None  # GOP structure appropriateness 0-100 (higher=better)
    codec_artifacts: Optional[float] = None  # Block artifact severity 0-100 (lower=better)

    # Ethical and safety metrics
    deepfake_probability: Optional[float] = None  # Synthetic/deepfake likelihood 0-1
    ai_generated_probability: Optional[float] = None  # AI-generated content likelihood 0-1
    harmful_content_score: Optional[float] = None  # Violence/gore severity 0-1
    watermark_strength: Optional[float] = None  # Invisible watermark strength 0-1
    watermark_robustness_score: Optional[float] = None  # Attack retention (0-1)
    long_form_transition_stability: Optional[float] = None  # Boundary stability (0-1)
    bias_score: Optional[float] = None  # Representation imbalance indicator 0-1

    # 3D and spatial quality
    depth_quality: Optional[float] = None  # Depth map quality 0-100 (higher=better)
    multiview_consistency: Optional[float] = None  # Geometric consistency 0-1 (higher=better)
    stereo_comfort_score: Optional[float] = None  # Stereo viewing comfort 0-100 (higher=better)

    # Additional IQA/VQA
    musiq_score: Optional[float] = None  # MUSIQ multi-scale IQA (higher=better)
    contrique_score: Optional[float] = None  # CONTRIQUE contrastive IQA (higher=better)
    mdtvsfa_score: Optional[float] = None  # MDTVSFA mixed-dataset mapped quality (higher=better)

    # pyiqa NR-IQA (no-reference)
    nima_score: Optional[float] = None  # NIMA aesthetic+technical (1-10, higher=better)
    dbcnn_score: Optional[float] = None  # DBCNN bilinear CNN (higher=better)
    wadiqam_score: Optional[float] = None  # WaDIQaM-NR (higher=better)
    maniqa_score: Optional[float] = None  # MANIQA multi-attention (higher=better)
    arniqa_score: Optional[float] = None  # ARNIQA (higher=better)
    qualiclip_score: Optional[float] = None  # QualiCLIP opinion-unaware (higher=better)

    # pyiqa FR-IQA (full-reference)
    pieapp: Optional[float] = None  # PieAPP pairwise preference (lower=better)
    cw_ssim: Optional[float] = None  # Complex Wavelet SSIM (0-1, higher=better)
    nlpd: Optional[float] = None  # Normalized Laplacian Pyramid Distance (lower=better)
    mad: Optional[float] = None  # Most Apparent Distortion (lower=better)
    ahiq: Optional[float] = None  # Attention Hybrid IQA (higher=better)
    topiq_fr: Optional[float] = None  # TOPIQ full-reference (higher=better)

    # Foundation model perceptual similarity
    dreamsim: Optional[float] = None  # DreamSim CLIP+DINO similarity (lower=more similar)

    # Comprehensive video quality (COVER)
    cover_score: Optional[float] = None  # COVER overall (higher=better)
    cover_technical: Optional[float] = None  # COVER technical branch
    cover_aesthetic: Optional[float] = None  # COVER aesthetic branch
    cover_semantic: Optional[float] = None  # COVER semantic branch

    # Text-visual alignment
    vqa_score_alignment: Optional[float] = (
        None  # VQAScore text-visual alignment (0-1, higher=better)
    )

    # VideoScore multi-dimensional (1-4 scale)
    videoscore_visual: Optional[float] = None  # VideoScore visual quality
    videoscore_temporal: Optional[float] = None  # VideoScore temporal consistency
    videoscore_dynamic: Optional[float] = None  # VideoScore dynamic degree
    videoscore_alignment: Optional[float] = None  # VideoScore text-video alignment
    videoscore_factual: Optional[float] = None  # VideoScore factual consistency
    videoscore2_visual: Optional[float] = None  # VideoScore2 visual quality
    videoscore2_alignment: Optional[float] = None  # VideoScore2 text-video alignment
    videoscore2_physical: Optional[float] = None  # VideoScore2 physical/common-sense consistency
    mj_video_overall_score: Optional[float] = None  # MJ-Video learned preference reward
    mj_video_alignment_score: Optional[float] = None  # MJ-Video prompt alignment aspect
    mj_video_safety_score: Optional[float] = None  # MJ-Video safety aspect
    mj_video_fineness_score: Optional[float] = None  # MJ-Video fine-detail aspect
    mj_video_coherence_score: Optional[float] = None  # MJ-Video coherence/consistency aspect
    mj_video_fairness_score: Optional[float] = None  # MJ-Video bias/fairness aspect

    # Face-specific IQA
    face_iqa_score: Optional[float] = None  # TOPIQ-face face quality (higher=better)

    # Scene stability (TransNetV2 / heuristic)
    scene_stability: Optional[float] = (
        None  # Scene stability score (0-1, 1=single continuous scene)
    )
    avg_scene_duration: Optional[float] = None  # Average scene duration in seconds
    scene_detection_count: Optional[float] = None  # Number of TransNetV2 scenes

    # RAFT optical flow (Data-Juicer)
    raft_motion_score: Optional[float] = None  # RAFT optical flow magnitude

    # RAM tagging (Data-Juicer)
    ram_tags: Optional[str] = None  # Comma-separated RAM auto-tags

    # Depth Anything (Data-Juicer)
    depth_anything_score: Optional[float] = None  # Monocular depth quality
    depth_anything_consistency: Optional[float] = None  # Temporal depth consistency

    # Video type classifier (NVIDIA Curator)
    video_type: Optional[str] = None  # Content type (real, animated, game, etc.)
    video_type_confidence: Optional[float] = None  # Classification confidence

    # TRAJAN (ICLR 2025)
    trajan_score: Optional[float] = None  # Point track motion consistency

    # PromptIQA (ECCV 2024)
    promptiqa_score: Optional[float] = None  # Few-shot NR-IQA score

    # AIGV-Assessor (CVPR 2025)
    aigv_static_est: Optional[float] = None  # AI video static quality
    aigv_temporal_est: Optional[float] = None  # AI video temporal smoothness
    aigv_dynamic_est: Optional[float] = None  # AI video dynamic degree
    aigv_alignment_est: Optional[float] = None  # AI video text-video alignment

    # VideoAlign reward (NeurIPS 2025)
    video_reward_score: Optional[float] = None  # Human preference reward

    # TIFA (ICCV 2023) — Text-to-Image Faithfulness Assessment
    tifa_score: Optional[float] = None  # VQA faithfulness (0-1, higher=better)
    soft_tifa_am_score: Optional[float] = None  # GenEval2 arithmetic atom probability mass
    soft_tifa_gm_score: Optional[float] = None  # GenEval2 geometric atom probability mass
    vgif_score: Optional[float] = None  # VGIF combined dependency-QA and rubric score (0-1)
    vgif_objective_score: Optional[float] = None  # Dependency-gated QA accuracy (0-1)
    vgif_subjective_score: Optional[float] = None  # Mean rubric rating divided by 5 (0.2-1)
    vgif_cinematography_score: Optional[float] = None  # Raw prompt-conditioned rubric (1-5)
    vgif_purity_score: Optional[float] = None  # Raw prompt-conditioned purity rubric (1-5)
    vgif_motion_score: Optional[float] = None  # Raw prompt-conditioned motion rubric (1-5)
    vgif_physics_score: Optional[float] = None  # Raw prompt-conditioned physics rubric (1-5)
    avbench_alignment_score: Optional[float] = None  # AVBench audio-video matching (0-1)
    latent_prediction_reward: Optional[float] = None  # WMReward V-JEPA 2 cosine distance
    mtr_motion_fraction: Optional[float] = None
    mtr_motion_ratio: Optional[float] = None
    mtr_texture_preservation: Optional[float] = None
    mtr_deficit: Optional[float] = None
    mtr_admitted: Optional[float] = None
    mtr_selected: Optional[float] = None
    avc_reward_score: Optional[float] = None  # Mean AVC-Reward consistency score (0-1)
    avc_macro_semantic_score: Optional[float] = None  # Global audio-video semantic harmony (0-1)
    avc_temporal_score: Optional[float] = None  # Audio-video event synchronization (0-1)
    avc_event_correspondence_score: Optional[float] = None  # Fine-grained event compatibility (0-1)
    pqsg_score: Optional[float] = None  # Dependency-propagated physics graph score (0-1)
    pqsg_raw_score: Optional[float] = None  # Raw PQSG yes-answer fraction before propagation (0-1)
    pqsg_object_score: Optional[float] = None  # Conditional object-existence accuracy (0-1)
    pqsg_action_score: Optional[float] = None  # Conditional action-verification accuracy (0-1)
    pqsg_physics_score: Optional[float] = None  # Conditional physics accuracy (0-1)
    speechjudge_candidate_score: Optional[float] = None  # Contextual candidate speech rating (1-10)
    speechjudge_comparator_score: Optional[float] = (
        None  # Contextual comparator speech rating (1-10)
    )
    speechjudge_margin: Optional[float] = None  # Candidate minus comparator rating (-9 to 9)
    speechjudge_preference: Optional[float] = None  # Candidate preference: -1, 0 (tie), or 1
    videoscience_score: Optional[float] = None  # Weighted scientific experiment score (1-4)
    videoscience_prompt_score: Optional[float] = (
        None  # Experiment setup/procedure consistency (1-4)
    )
    videoscience_phenomenon_score: Optional[float] = (
        None  # Expected scientific outcome accuracy (1-4)
    )
    videoscience_coherence_score: Optional[float] = None  # Spatiotemporal coherence (1-4)
    videoscience_immutability_score: Optional[float] = None  # Correctly unchanged properties (1-4)
    videoscience_dynamism_score: Optional[float] = None  # Consistency with physical laws (1-4)
    audiojudge_score: Optional[float] = None  # AudioJudge pointwise ordinal rating (1-5)
    audiojudge_preference: Optional[float] = None  # Candidate preference: -1, 0 (tie), or 1
    audiojudge_match: Optional[float] = None  # Pronunciation/speaker match: 0 or 1
    audiojudge_choice: Optional[float] = None  # Descriptive audio selection: 1 or 2
    cmms_score: Optional[float] = None  # Reserved CMMS score; unimplemented, never populated
    visual_chronometer_phyfps_std: Optional[float] = None  # Window-level physical FPS spread
    visual_chronometer_phyfps: Optional[float] = None  # Reserved physical FPS; unimplemented
    long_code_approx_dsa: Optional[float] = None  # Approximate structural rank correlation (-1..1)
    long_code_approx_narrative_score: Optional[float] = (
        None  # Approximate narrative consistency (0-100)
    )
    long_code_approx_causality_score: Optional[float] = (
        None  # Approximate causal consistency (0-100)
    )
    long_code_approx_identity_score: Optional[float] = (
        None  # Approximate identity persistence (0-100)
    )
    long_code_approx_semantic_score: Optional[float] = None  # Approximate semantic mean (0-100)
    long_code_approx_score: Optional[float] = (
        None  # Approximate structure/semantics mixture (0-100)
    )
    miescore_approx_visual_quality: Optional[float] = None  # Approximate edit quality (0-100)
    miescore_approx_instruction_following: Optional[float] = (
        None  # Approximate edit adherence (0-100)
    )
    miescore_approx_attribute_preservation: Optional[float] = (
        None  # Approximate source preservation (0-100)
    )
    avgen_bench_visual_score: Optional[float] = None  # Joint-video visual quality (0-100)
    avgen_bench_audio_score: Optional[float] = None  # Audio production quality (0-100)
    avgen_bench_av_sync_score: Optional[float] = None  # Audiovisual synchronization (0-100)
    avgen_bench_lip_sync_score: Optional[float] = None  # Passing-track lip synchronization (0-100)
    avgen_bench_text_score: Optional[float] = None  # Visible-text fidelity (0-100)
    avgen_bench_face_score: Optional[float] = None  # Expected-face count and consistency (0-100)
    avgen_bench_music_score: Optional[float] = None  # Musical instruction correctness (0-100)
    avgen_bench_speech_score: Optional[float] = None  # Speech instruction compliance (0-100)
    avgen_bench_low_physics_score: Optional[float] = None  # Low-level physical plausibility (0-100)
    avgen_bench_high_physics_score: Optional[float] = (
        None  # High-level physical plausibility (0-100)
    )
    avgen_bench_holistic_score: Optional[float] = (
        None  # Holistic audiovisual plot alignment (0-100)
    )
    edit_score_overall: Optional[float] = None  # EditScore image editing quality (0-10)
    edit_score_prompt_following: Optional[float] = None  # Edit instruction following (0-10)
    edit_score_consistency: Optional[float] = None  # Preservation of unedited content (0-10)
    edit_score_perceptual_quality: Optional[float] = None  # Edited image perceptual quality (0-10)

    # ImageReward (human preference for text-to-image)
    image_reward_score: Optional[float] = None  # Human preference reward (-2..+2, higher=better)
    pickscore_score: Optional[float] = (
        None  # PickScore prompt-image preference score (higher=better)
    )
    hpsv2_score: Optional[float] = None  # HPSv2 prompt-image preference score (higher=better)
    hpsv3_score: Optional[float] = None  # HPSv3 human preference reward mu (higher=better)
    cycle_reward_score: Optional[float] = None  # CycleReward-Combo alignment (higher=better)
    chipqa_score: Optional[float] = None  # ChipQA space-time-chip NR-VQA (higher=better)
    evoquality_score: Optional[float] = (
        None  # EvoQuality self-evolving VLM NR-IQA (1-5, higher=better)
    )

    # Text overlay (NVIDIA Curator)
    text_overlay_score: Optional[float] = None  # Text overlay severity (0-1)

    # ptlflow optical flow (Data-Juicer)
    ptlflow_motion_score: Optional[float] = None  # ptlflow optical flow magnitude

    # QCN (CVPR 2024)
    qcn_score: Optional[float] = None  # Geometric order blind IQA

    # Video-native VQA
    mr_iqa2_score: Optional[float] = None  # MR-IQA-2 Actor-3 quality on 1-5
    mr_iqa2_reflection: Optional[Dict[str, str]] = None  # MR-IQA-2 evidence and correction
    finevq_native_score: Optional[float] = None  # FineVQ native regression output
    finevq_raw_mean: Optional[float] = None  # FineVQ fine-grained UGC VQA (CVPR 2025)
    kvq_unweighted_score: Optional[float] = None  # KVQ local quality before saliency weighting
    kvq_score: Optional[float] = None  # KVQ saliency-guided VQA (CVPR 2025)
    rqvqa_score: Optional[float] = None  # RQ-VQA raw regression score (higher=better)
    svr60_score: Optional[float] = None  # VIDEVAL 60-feature fusion NR-VQA
    resnet_svr_score: Optional[float] = None  # TLVQM two-level video quality
    funque_score: Optional[float] = None  # FUNQUE unified quality (beats VMAF)
    gabor_flow_score: Optional[float] = None  # MOVIE motion trajectory FR
    mscn_entropy_score: Optional[float] = None  # ST-GREED variable frame rate FR
    c3dvqa_score: Optional[float] = None  # C3DVQA 3D CNN spatiotemporal FR
    flolpips: Optional[float] = None  # FloLPIPS flow-based perceptual FR
    hdr_subband_flicker_score: Optional[float] = None  # HDR-VQM HDR video quality FR
    hdr_chipqa_score: Optional[float] = None  # HDR-ChipQA HDR NR-VQA (higher=better)
    hdrmax_score: Optional[float] = None  # HDRMAX / HDR-VMAF family score (higher=better)
    brightrate_score: Optional[float] = None  # BrightRate HDR UGC NR-VQA (higher=better)
    stlpips_selfdist: Optional[float] = None  # ST-LPIPS spatiotemporal perceptual FR
    cvvdp_score: Optional[float] = None  # ColorVideoVDP quality in JOD units (max 10)
    cvvdp_ml_transformer_score: Optional[float] = None  # Learned ColorVideoVDP JOD (max 10)
    cvvdp_ml_saliency_score: Optional[float] = None  # Saliency-weighted ColorVideoVDP JOD (max 10)

    # Video curation signals
    camera_jitter_score: Optional[float] = None  # Camera stability (0-1, 1=stable)
    jump_cut_score: Optional[float] = None  # Jump cut absence (0-1, 1=no cuts)
    playback_speed_score: Optional[float] = None  # Normal speed (1.0=normal)
    flow_coherence: Optional[float] = None  # Bidirectional optical flow consistency (0-1)
    letterbox_ratio: Optional[float] = None  # Border/letterbox fraction (0-1, 0=no borders)
    tonal_dynamic_range: Optional[float] = None  # Luminance histogram span (0-100)
    vtss: Optional[float] = None  # Video Training Suitability Score (0-1)

    # Image IQA (keyframe-level)
    cnniqa_score: Optional[float] = None  # CNNIQA blind CNN IQA
    hyperiqa_score: Optional[float] = None  # HyperIQA adaptive NR-IQA
    paq2piq_score: Optional[float] = None  # PaQ-2-PiQ patch-to-picture (CVPR 2020)
    tres_score: Optional[float] = None  # TReS transformer IQA (WACV 2022)
    unique_score: Optional[float] = None  # UNIQUE unified NR-IQA (TIP 2021)
    laion_aesthetic: Optional[float] = None  # LAION Aesthetics V2 (0-10)
    aesthetic_mlp_score: Optional[float] = None  # LAION Aesthetics MLP (1-10)
    compare2score: Optional[float] = None  # Compare2Score comparison-based
    spectra_reward_score: Optional[float] = None
    quasar_quality_score: Optional[float] = None
    quasar_aesthetic_score: Optional[float] = None
    afine_score: Optional[float] = None  # A-FINE fidelity-naturalness (CVPR 2025)
    ckdn_score: Optional[float] = None  # CKDN knowledge distillation FR
    deepwsd_score: Optional[float] = None  # DeepWSD Wasserstein distance FR

    # Compression/rendering perceptual metrics
    ssimulacra2: Optional[float] = None  # SSIMULACRA 2 (-inf to 100, higher=better; 100=identical)
    butteraugli: Optional[float] = None  # Butteraugli perceptual distance (lower=better)
    flip_score: Optional[float] = None  # NVIDIA FLIP perceptual metric (0-1, lower=better)
    vmaf_neg: Optional[float] = None  # VMAF NEG (no enhancement gain, 0-100, higher=better)

    # pyiqa NR-IQA (no-reference)
    ilniqe: Optional[float] = None  # IL-NIQE Integrated Local NIQE (lower=better)
    nrqm: Optional[float] = None  # NRQM No-Reference Quality Metric (higher=better)
    pi_score: Optional[float] = None  # Perceptual Index (PIRM challenge, lower=better)
    piqe: Optional[float] = None  # PIQE perception-based NR-IQA (lower=better)
    deqa_score: Optional[float] = None  # DeQA-Score Mix3 image quality MOS (1-5, higher=better)
    maclip_score: Optional[float] = None  # MACLIP multi-attribute CLIP NR-IQA (higher=better)

    # pyiqa FR-IQA (full-reference)
    dmm: Optional[float] = None  # DMM Detail Model Metric FR (higher=better)
    wadiqam_fr: Optional[float] = None  # WaDIQaM full-reference (higher=better)
    ssimc: Optional[float] = None  # Complex Wavelet SSIM-C FR (higher=better)

    # FFmpeg-based metrics
    cambi: Optional[float] = None  # CAMBI banding index (0-24, lower=better)
    xpsnr: Optional[float] = None  # XPSNR perceptual PSNR (dB, higher=better)
    vmaf_phone: Optional[float] = None  # VMAF phone model (0-100, higher=better)
    vmaf_4k: Optional[float] = None  # VMAF 4K model (0-100, higher=better)

    # Audio quality
    visqol: Optional[float] = None  # ViSQOL audio quality MOS (1-5, higher=better)
    dnsmos_overall: Optional[float] = None  # DNSMOS overall MOS (1-5, higher=better)
    dnsmos_sig: Optional[float] = None  # DNSMOS signal quality (1-5, higher=better)
    dnsmos_bak: Optional[float] = None  # DNSMOS background quality (1-5, higher=better)
    dnsmos_p808: Optional[float] = None  # DNSMOS P.808 MOS (1-5, higher=better)

    # HDR metrics
    log_psnr: Optional[float] = None  # PU-PSNR perceptually uniform HDR (dB, higher=better)
    plain_ssim: Optional[float] = None  # PU-SSIM perceptually uniform HDR (0-1, higher=better)
    max_fall: Optional[float] = None  # MaxFALL frame average light level (nits)
    max_cll: Optional[float] = None  # MaxCLL content light level (nits)
    hdr_vdp_jod: Optional[float] = None  # HDR-VDP-3 Just Objectionable Differences
    hdr_vdp: Optional[float] = None  # HDR-VDP visual difference predictor (higher=better)
    delta_ictcp: Optional[float] = None  # Delta ICtCp HDR color difference (lower=better)
    hdr_technical_score: Optional[float] = None  # HDR/SDR-aware technical quality (0-1)

    # Color, codec, gaming, streaming
    ciede2000: Optional[float] = None  # CIEDE2000 perceptual color difference (lower=better)
    psnr_hvs_approx: Optional[float] = None  # PSNR-HVS perceptually weighted (dB, higher=better)
    psnr_acmask: Optional[float] = None  # PSNR-HVS-M with masking (dB, higher=better)
    cgvqm: Optional[float] = None  # CGVQM gaming quality (higher=better)
    strred: Optional[float] = None  # STRRED reduced-reference temporal (lower=better)
    p1203_mos: Optional[float] = None  # ITU-T P.1203 streaming QoE MOS (1-5)

    # NeMo Curator text quality
    nemo_quality_score: Optional[float] = None  # Caption text quality (0-1)
    nemo_quality_label: Optional[str] = None  # Quality label (Low/Medium/High)

    # VBench-2.0 faithfulness (arXiv:2503.21755)
    human_fidelity_score: Optional[float] = None  # Body/hand/face quality (0-1, higher=better)
    physics_score: Optional[float] = None  # Physics plausibility (0-1, higher=better)
    commonsense_score: Optional[float] = None  # Common sense adherence (0-1, higher=better)
    creativity_score: Optional[float] = None  # Artistic novelty (0-1, higher=better)

    # Morpheus annotated-video mechanics
    morpheus_physical_score: Optional[float] = None  # Physical invariants (higher=better)
    morpheus_dynamical_score: Optional[float] = None  # Dynamics fit (higher=better)

    # ChronoMagic-Bench (NeurIPS 2024, arXiv:2406.18522)
    chronomagic_mt_score: Optional[float] = None  # Metamorphic temporal (0-1, higher=better)
    chronomagic_ch_score: Optional[float] = (
        None  # CHScore = 1/TSI_sum (unbounded, higher=more coherent)
    )

    # GenEval T2I compositional (NeurIPS 2024, arXiv:2310.11513) — image-only, 0-1, higher=better
    clipchk_single_object: Optional[float] = None  # Single-object presence
    clipchk_two_object: Optional[float] = None  # Two-object co-presence
    clipchk_counting: Optional[float] = None  # Counting accuracy
    clipchk_colors: Optional[float] = None  # Color attribute match
    clipchk_position: Optional[float] = None  # Spatial position relation
    clipchk_color_attribution: Optional[float] = None  # Color↔object binding
    clipchk_overall: Optional[float] = None  # Mean of activated sub-scores

    # UnifiedReward 2.0 T2I reward (1-5, higher=better)
    unified_reward_2_mean: Optional[float] = None  # Mean alignment/coherence/style score
    unified_reward_2_alignment_score: Optional[float] = None  # Prompt-image alignment
    unified_reward_2_coherence_score: Optional[float] = None  # Logical/visual coherence
    unified_reward_2_style_score: Optional[float] = None  # Aesthetic style quality

    # Qwen-Image-Bench T2I judge (0-100, higher=better)
    qwen_image_bench_quality: Optional[float] = None  # Quality L1 score
    qwen_image_bench_aesthetics: Optional[float] = None  # Aesthetics L1 score
    qwen_image_bench_alignment: Optional[float] = None  # Prompt-image alignment L1 score
    qwen_image_bench_real_world_fidelity: Optional[float] = None  # Real-world fidelity L1
    qwen_image_bench_creative_generation: Optional[float] = None  # Creative generation L1
    qwen_image_bench_overall: Optional[float] = None  # Mean of Qwen-Image-Bench L1 scores

    # UnifiedReward Edit (instruction-guided image editing)
    unified_reward_edit_success_score: Optional[float] = None  # Instruction success (0-25)
    unified_reward_edit_overediting_score: Optional[float] = None  # Edit preservation (0-25)
    unified_reward_edit_image_1_score: Optional[float] = None  # Pairwise edit image 1 score
    unified_reward_edit_image_2_score: Optional[float] = None  # Pairwise edit image 2 score
    unified_reward_edit_winner: Optional[float] = None  # 0=tie, 1=image1, 2=image2
    dice_edit_coherence_score: Optional[float] = None  # DICE coherent localized changes (0-1)
    vebench_score: Optional[float] = None  # Comparative instruction-guided video-edit quality

    # TC-Bench temporal compositionality (T2V, 0-1, higher=better)
    clipord_attribute_score: Optional[float] = None  # Time-ordered attribute changes
    clipord_object_score: Optional[float] = None  # Time-ordered object appearance
    clipord_background_score: Optional[float] = None  # Time-ordered background changes
    clipord_overall: Optional[float] = None  # Mean TC-Bench score
    clipord_event_fulfillment: Optional[float] = None  # Grounded event fraction (0-1)

    # VideoPhy-2 VLM-based physics adherence (0-1, higher=better)
    vlm_pc_likert: Optional[float] = None  # Physical commonsense
    vlm_sa_likert: Optional[float] = None  # Semantic adherence
    videophy2_sa_rating: Optional[float] = None  # Native AutoEval semantic adherence, 1-5
    videophy2_pc_rating: Optional[float] = None  # Native AutoEval physical commonsense, 1-5
    videophy2_joint_pass: Optional[float] = None  # SA >= 4 and PC >= 4
    t2v_compbench_consistent_attribute_binding: Optional[float] = None
    t2v_compbench_dynamic_attribute_binding: Optional[float] = None
    t2v_compbench_spatial_relationships: Optional[float] = None
    t2v_compbench_motion_binding: Optional[float] = None
    t2v_compbench_action_binding: Optional[float] = None
    t2v_compbench_object_interactions: Optional[float] = None
    t2v_compbench_generative_numeracy: Optional[float] = None

    # EntityBench cross-shot identity persistence (0-1, higher=better; batch metric)
    entity_identity_cos: Optional[float] = None  # Face/identity persistence across shots
    entity_appearance_cos: Optional[float] = None  # Overall appearance persistence across shots

    # T2V-CompBench (CVPR 2025)

    # NR-VQA (new models, 2023-2025)
    rapique_score: Optional[float] = None  # RAPIQUE bandpass+CNN NR-VQA (higher=better)
    conviqt_score: Optional[float] = None  # CONVIQT contrastive NR-VQA (higher=better)
    stablevqa_score: Optional[float] = None  # StableVQA video stability (higher=better)
    maxvqa_score: Optional[float] = None  # MaxVQA explainable quality (higher=better)
    bvqi_score: Optional[float] = None  # BVQI zero-shot blind VQA (higher=better)
    clip_slowfast_vq_score: Optional[float] = None  # ModularBVQA joint LSVQ quality (higher=better)
    ptmvqa_score: Optional[float] = None  # PTM-VQA multi-PTM fusion (higher=better)
    discovqa_score: Optional[float] = None  # DisCoVQA distortion-content (higher=better)
    zoomvqa_score: Optional[float] = None  # Zoom-VQA multi-level (higher=better)
    zoomvqa_iqa_score: Optional[float] = None  # Zoom-VQA IQA (CPNet) branch score
    zoomvqa_vqa_score: Optional[float] = None  # Zoom-VQA VQA (Swin) branch score
    faver_score: Optional[float] = None  # FAVER variable frame rate (higher=better)
    siamvqa_score: Optional[float] = None  # SiamVQA Siamese high-res (higher=better)
    memoryvqa_score: Optional[float] = None  # Memory-VQA human memory (higher=better)
    sama_score: Optional[float] = None  # SAMA scaling+masking (higher=better)
    clip_feel_score: Optional[float] = None  # CLiF-VQA human feelings (higher=better)
    simplevqa_score: Optional[float] = None  # SimpleVQA Swin+SlowFast (higher=better)
    mdvqa_score: Optional[float] = None  # MD-VQA fused quality (0-1, higher=better)

    # FR-VQA (new models)
    rankdvqa_score: Optional[float] = None  # RankDVQA ranking-based FR (higher=better)
    compressed_vqa_hdr_raw: Optional[float] = None  # Uncalibrated HDR FR regression
    compressed_vqa_hdr: Optional[float] = None  # CompressedVQA-HDR (higher=better)
    deepvqa_score: Optional[float] = None  # DeepVQA spatiotemporal FR (higher=better)
    st_mad: Optional[float] = None  # ST-MAD spatiotemporal MAD (lower=better)
    avqt_score: Optional[float] = None  # Apple AVQT perceptual (higher=better)
    pvmaf_score: Optional[float] = None  # pVMAF predictive VMAF (0-100)
    sr4kvqa_score: Optional[float] = None  # SR4KVQA super-resolution 4K (higher=better)

    # AIGC-specific VQA
    crave_score: Optional[float] = None  # CRAVE next-gen AIGC (higher=better)
    crave_branch_scores: Optional[Dict[str, float]] = None
    aigvqa_score: Optional[float] = None  # AIGVQA multi-dimensional (higher=better)
    world_consistency_score: Optional[float] = None  # WCS object permanence (higher=better)
    prove_rc_s_score: Optional[float] = None  # PROVE removal spatial coherence (higher=better)
    prove_rc_t_score: Optional[float] = None  # PROVE temporal discrepancy (lower=better)

    # LLM/VLM-based VQA
    vqa2_score: Optional[float] = None  # VQA² LMM quality (higher=better)
    lmmvqa_score: Optional[float] = None  # LMM-VQA spatiotemporal (higher=better)
    vqinsight_score: Optional[float] = None  # VQ-Insight ByteDance (higher=better)
    vqinsight_spatial: Optional[float] = None  # VQ-Insight AIGC spatial dimension
    vqinsight_temporal: Optional[float] = None  # VQ-Insight AIGC temporal dimension
    vqinsight_consistency: Optional[float] = None  # VQ-Insight AIGC consistency dim
    vqathinker_score: Optional[float] = None  # VQAThinker GRPO (higher=better)

    # Video reward models
    hpsv2_const_quality: Optional[float] = None  # VADER reward alignment

    # 360/VR spherical metrics
    psnr_sphw: Optional[float] = None  # Spherical PSNR (dB, higher=better)
    ws_psnr_linw: Optional[float] = None  # Weighted Spherical PSNR (dB, higher=better)
    psnr_cosw: Optional[float] = None  # Craster Parabolic PSNR (dB, higher=better)
    ws_ssim: Optional[float] = None  # Weighted Spherical SSIM (0-1, higher=better)
    mc360iqa_score: Optional[float] = None  # MC360IQA blind 360 (higher=better)
    provqa_score: Optional[float] = None  # ProVQA progressive 360 (higher=better)

    # Point cloud quality
    pc_d1_psnr: Optional[float] = None  # Point-to-point PSNR (dB)
    pc_d2_psnr: Optional[float] = None  # Point-to-plane PSNR (dB)
    mse_color_score: Optional[float] = None  # PCQM geometry+color (higher=better)
    local_std_uniformity_score: Optional[float] = None  # GraphSIM gradient (higher=better)
    chamfer_sim_score: Optional[float] = None  # PointSSIM structural (higher=better)
    mm_pcqa_score: Optional[float] = None  # MM-PCQA multi-modal (higher=better)

    # Streaming QoE
    p1204_mean_inter_qp: Optional[float] = None  # P.1204.3 non-intra block QP
    p1204_mos: Optional[float] = None  # ITU-T P.1204.3 bitstream MOS (1-5)

    # Face quality (recognition-aware)
    serfiq_score: Optional[float] = None  # SER-FIQ embedding robustness (higher=better)
    crfiqa_score: Optional[float] = None  # CR-FIQA classifiability (higher=better)
    face_emb_norm: Optional[float] = None  # MagFace magnitude quality (higher=better)
    grafiqs_score: Optional[float] = None  # GraFIQs raw |grad| sum (lower=better)

    # Niche domains
    uiqm_score: Optional[float] = None  # UIQM underwater quality (higher=better)
    uciqe_score: Optional[float] = None  # UCIQE underwater color (higher=better)
    oavqa_score: Optional[float] = None  # OAVQA omnidirectional AV (higher=better)

    # Classic NR-VQA (missed from first round)
    viideo_score: Optional[float] = None  # VIIDEO blind natural video statistics (lower=better)
    vbliinds_score: Optional[float] = None  # V-BLIINDS DCT-domain NSS (higher=better)
    vsfa_score: Optional[float] = None  # VSFA quality-aware feature aggregation (higher=better)
    speedqa_score: Optional[float] = None  # SpEED-QA entropic differencing (higher=better)
    gamival_score: Optional[float] = None  # GAMIVAL cloud gaming NR-VQA (higher=better)
    nr_gvqm_score: Optional[float] = None  # NR-GVQM cloud gaming VQA (higher=better)

    # Task-specific FR metrics
    erqa_score: Optional[float] = None  # ERQA edge restoration quality (0-1, higher=better)
    vfips_score: Optional[float] = None  # VFIPS frame interpolation perceptual (lower=better)
    artfid_score: Optional[float] = None  # ArtFID style transfer quality (lower=better)
    psnr_grad: Optional[float] = None  # PSNR_DIV motion-weighted PSNR (dB, higher=better)
    psnr99: Optional[float] = None  # PSNR99 worst-case region quality (dB, higher=better)

    # pyiqa built-ins
    rqi_sr_score: Optional[float] = None
    deepdc_score: Optional[float] = None  # Full-reference DeepDC distance (lower=better)

    # NISQA multidimensional speech quality (arXiv:2104.09494, 1-5 MOS, higher=better)
    nisqa_mos: Optional[float] = None  # Overall predicted MOS
    nisqa_noisiness: Optional[float] = None  # Noisiness sub-score
    nisqa_coloration: Optional[float] = None  # Coloration sub-score
    nisqa_discontinuity: Optional[float] = None  # Discontinuity sub-score
    nisqa_loudness: Optional[float] = None  # Loudness sub-score

    # PEAQ reference-based audio codec quality (ITU-R BS.1387)
    peaq_odg: Optional[float] = None  # Objective Difference Grade (-4..0, higher=better)
    peaq_di: Optional[float] = None  # Distortion Index (higher=better)

    # Audio aesthetics
    audiobox_production: Optional[float] = None  # Audiobox production quality (PQ)
    audiobox_enjoyment: Optional[float] = None  # Audiobox content enjoyment (CE)
    audiobox_pc: Optional[float] = None  # Audiobox production complexity (PC)
    audiobox_cu: Optional[float] = None  # Audiobox content usefulness (CU)
    song_eval_coherence: Optional[float] = None  # SongEval overall coherence (1-5, higher=better)
    song_eval_musicality: Optional[float] = None  # SongEval overall musicality (1-5, higher=better)
    song_eval_memorability: Optional[float] = None  # SongEval memorability (1-5, higher=better)
    song_eval_clarity: Optional[float] = (
        None  # SongEval clarity of song structure (1-5, higher=better)
    )
    song_eval_naturalness: Optional[float] = (
        None  # SongEval vocal breathing/phrasing naturalness (1-5, higher=better)
    )
    muq_eval_mi_score: Optional[float] = (
        None  # MuQ-Eval musical impression MOS (1-5, higher=better)
    )

    # Talking head / lip sync
    lse_d_verse: Optional[float] = None  # VERSE LSE-D distance (lower=better)
    lse_c_verse: Optional[float] = None  # VERSE LSE-C confidence (higher=better)
    lse_d_syncnet: Optional[float] = None  # SyncNet LSE-D distance (lower=better)
    lse_c_syncnet: Optional[float] = None  # SyncNet LSE-C confidence (higher=better)
    silent_lip_stability: Optional[float] = (
        None  # THEval silent-mouth lip-opening MAD (lower=better)
    )
    lip_dynamics_score: Optional[float] = (
        None  # THEval mouth-shape distance variation (higher=more dynamic)
    )
    eyebrow_dynamics_score: Optional[float] = (
        None  # THEval normalized brow-motion intensity (higher=more dynamic)
    )
    head_motion_dynamics_mediapipe_score: Optional[float] = None  # Approximate THEval head motion
    head_motion_dynamics_score: Optional[float] = (
        None  # THEval pose/translation complexity (higher=more dynamic)
    )
    mouth_quality_score: Optional[float] = None  # THEval MUSIQ on mouth crops (higher=better)
    video_edit_motion_fidelity: Optional[float] = (
        None  # Source/edit trajectory-motion similarity (higher=better)
    )

    # Video segmentation
    davis_j: Optional[float] = None  # DAVIS J region similarity IoU (higher=better)
    davis_f: Optional[float] = None  # DAVIS F boundary accuracy (higher=better)

    # Video colorization
    cdc_score: Optional[float] = None  # CDC color distribution consistency (lower=better)

    # Dance/motion generation
    bas_score: Optional[float] = None  # BAS beat alignment score (higher=better)

    # Scene graph faithfulness
    dsg_raw_score: Optional[float] = None  # DSG unadjusted binary VQA accuracy
    dsg_score: Optional[float] = None  # DSG Davidsonian Scene Graph (higher=better)

    # Image LPIPS (FR perceptual distance)
    image_lpips: Optional[float] = (
        None  # LPIPS perceptual distance vs reference (0-1, lower=more similar)
    )

    # Concept presence detection
    concept_presence: Optional[float] = (
        None  # Concept presence confidence (0-1, higher=more confident)
    )
    concept_count: Optional[int] = None  # Number of detected instances of target concept
    concept_face_count: Optional[int] = None  # Number of faces detected

    # Fine-grained preference reward (VisionReward, AAAI 2026)
    vision_reward_score: Optional[float] = (
        None  # VisionReward weighted judgment score (higher=better)
    )

    # Physics-IQ reference-based physical understanding (ICCV 2025)
    physics_iq_neutral_score: Optional[float] = (
        None  # Combined Physics-IQ score (0-100, higher=better)
    )
    physics_iq_spatial_iou: Optional[float] = None  # Spatial IoU vs real continuation (0-1)
    physics_iq_spatiotemporal_iou: Optional[float] = (
        None  # Spatiotemporal IoU vs real continuation (0-1)
    )
    physics_iq_weighted_spatial_iou: Optional[float] = (
        None  # Weighted spatial IoU vs real continuation (0-1)
    )
    physics_iq_mse: Optional[float] = None  # MSE vs real continuation (lower=better)
    physics_iq_verified_score: Optional[float] = None  # Two-real-take verified score (0-100)
    physics_iq_verified_spatial_score: Optional[float] = None  # Variance-normalized spatial IoU
    physics_iq_verified_spatiotemporal_score: Optional[float] = None  # Variance-normalized ST-IoU
    physics_iq_verified_weighted_spatial_score: Optional[float] = None  # Normalized weighted IoU
    physics_iq_verified_mse_score: Optional[float] = None  # Inverse variance-normalized MSE
    physics_iq_st_star: Optional[float] = None
    physics_iq_p00: Optional[float] = None
    physics_iq_ref_activity: Optional[float] = None
    physics_iq_valid_frames: Optional[int] = None
    phyprobe_violation: Optional[float] = (
        None  # PhyProbe physical consistency violation score (0-1, lower=better)
    )
    dense_reward_vq: Optional[float] = (
        None  # DenseReward visual quality score (higher=better)
    )
    dense_reward_mq: Optional[float] = (
        None  # DenseReward motion quality score (higher=better)
    )
    dense_reward_ta: Optional[float] = (
        None  # DenseReward text alignment score (higher=better)
    )
    dynsc_break_track_ratio: Optional[float] = (
        None  # DynSC-Eval fraction of valid tracks with >=1 identity break (0-1, lower=better)
    )
    dynsc_events_per_100s: Optional[float] = (
        None  # DynSC-Eval identity break events per 100 valid track-seconds (lower=better)
    )
    dynsc_adjacent_distance: Optional[float] = (
        None  # DynSC-Eval mean adjacent cosine distance along valid tracks (0-2, lower=better)
    )
    dynsc_endpoint_drift: Optional[float] = (
        None  # DynSC-Eval mean first-to-last cosine drift along valid tracks (0-2, lower=better)
    )
    dynsc_mean_deviation: Optional[float] = (
        None  # DynSC-Eval mean cosine deviation from track reference (0-2, lower=better)
    )
    dynsc_max_deviation: Optional[float] = (
        None  # DynSC-Eval worst-frame cosine deviation from track reference (0-2, lower=better)
    )
    geophys_curvature: Optional[float] = (
        None  # GeoPhys mean turning-angle curvature of latent trajectory (radians, lower=smoother)
    )
    geophys_angular_consistency: Optional[float] = (
        None  # GeoPhys std of turning angles along latent trajectory (radians, lower=more consistent)
    )
    geophys_speed_variation: Optional[float] = (
        None  # GeoPhys coefficient of variation of trajectory step speeds (lower=steadier)
    )
    geophys_acceleration: Optional[float] = (
        None  # GeoPhys mean squared trajectory acceleration (lower=smoother)
    )
    geophys_prediction_error: Optional[float] = (
        None  # GeoPhys mean linear-prediction residual along trajectory (lower=more predictable)
    )
    geophys_anomaly: Optional[float] = (
        None  # GeoPhys calibrated physical anomaly percentile mean (0-1, 0.5=typical, lower=better)
    )

    # 2025-2026 reference video-generation evaluator result adapters
    love_perception_score: Optional[float] = None  # LOVE raw perception regressor score
    love_correspondence_score: Optional[float] = None  # LOVE raw prompt correspondence score
    ref4d_semantic_score: Optional[float] = None  # Ref4D semantic score (0-100)
    ref4d_event_score: Optional[float] = None  # Ref4D event-temporal score (0-100)
    ref4d_motion_score: Optional[float] = None  # Ref4D motion-dynamics score (0-100)
    ref4d_world_score: Optional[float] = None  # Ref4D world-knowledge score
    phyground_spatial_alignment_score: Optional[float] = None  # SA judge score (1-5)
    phyground_prompt_temporal_validity_score: Optional[float] = None  # PTV judge score (1-5)
    phyground_persistence_score: Optional[float] = None  # Persistence judge score (1-5)
    phyground_general_score: Optional[float] = None  # Mean general judge score (1-5)
    phyground_physical_score: Optional[float] = None  # Mean applicable-law score (1-5)
    phys_exam_observability: Optional[float] = None
    ivebench_video_quality: Optional[float] = None
    ivebench_instruction_compliance: Optional[float] = None
    ivebench_video_fidelity: Optional[float] = None
    ivebench_overall: Optional[float] = None
    msvbench_global_score: Optional[float] = None
    msvbench_scene_consistency: Optional[float] = None
    msvbench_shot_alignment: Optional[float] = None
    msvbench_overall: Optional[float] = None
    director_script_score: Optional[float] = None
    director_visual_score: Optional[float] = None
    director_audio_score: Optional[float] = None
    director_crossmodal_score: Optional[float] = None
    director_stability_score: Optional[float] = None
    director_overall: Optional[float] = None
    tmd_music_quality: Optional[float] = None
    tmd_dance_consistency: Optional[float] = None
    tmd_rhythmic_alignment: Optional[float] = None
    tmd_overall: Optional[float] = None
    longvqu_local_score: Optional[float] = None
    longvqu_cross_event_score: Optional[float] = None
    longvqu_global_score: Optional[float] = None
    longvqu_needle_distortion_score: Optional[float] = None
    viva_edit_score: Optional[float] = None
    nrve_instruction_acc: Optional[float] = None
    nrve_deformation_plausibility: Optional[float] = None
    nrve_temporal_coherence: Optional[float] = None
    humanscore_anatomy: Optional[float] = None
    humanscore_kinematics: Optional[float] = None
    humanscore_kinetics: Optional[float] = None
    humanscore_overall: Optional[float] = None
    compressedvqa_aev_fr: Optional[float] = None
    compressedvqa_aev_nr: Optional[float] = None
    sg_pvr_score: Optional[float] = None
    iqa_t1_score: Optional[float] = None
    tool_iqa_score: Optional[float] = None
    prism_iqa_overall: Optional[float] = None
    prism_iqa_defects: Optional[Dict[str, str]] = None
    visualquality_r1_score: Optional[float] = None
    q_insight_score: Optional[float] = None
    zoom_iqa_score: Optional[float] = None
    gamma_iqa_score: Optional[float] = None
    miqa_machine_score: Optional[float] = None
    poster_visual_quality: Optional[float] = None
    poster_ai_artifacts: Optional[float] = None
    poster_text_accuracy: Optional[float] = None
    poster_prompt_fidelity: Optional[float] = None
    poster_aesthetics: Optional[float] = None
    poster_overall: Optional[float] = None
    deqa_doc_score: Optional[float] = None
    edit_reward_score: Optional[float] = None
    edit_reward_harness_score: Optional[float] = None
    evr_consistency_score: Optional[float] = None
    evr_harmony_score: Optional[float] = None
    evr_overall: Optional[float] = None
    unified_reward_flex_score: Optional[float] = None
    unified_reward_think_score: Optional[float] = None
    pref_rubric_aesthetic: Optional[float] = None
    pref_rubric_faithfulness: Optional[float] = None
    pref_rubric_composite_score: Optional[float] = None
    dit_reward_score: Optional[float] = None
    av_hubert_lipsync_score: Optional[float] = None
    av_hubert_lip_leakage: Optional[float] = None
    save_av_forgery_score: Optional[float] = None
    va_judger_visual: Optional[float] = None
    va_judger_audio: Optional[float] = None
    va_judger_text_align: Optional[float] = None
    va_judger_semantic: Optional[float] = None
    va_judger_av_sync: Optional[float] = None
    va_judger_overall: Optional[float] = None
    vabench_t2v: Optional[float] = None
    vabench_t2a: Optional[float] = None
    vabench_v2a: Optional[float] = None
    vabench_av_sync: Optional[float] = None
    vabench_stereo_spatial: Optional[float] = None
    vabench_overall: Optional[float] = None
    savg_spatial_alignment_score: Optional[float] = None
    savg_doa_visual_error_deg: Optional[float] = None
    musecritic_coherence: Optional[float] = None
    musecritic_musicality: Optional[float] = None
    musecritic_memorability: Optional[float] = None
    musecritic_structure: Optional[float] = None
    musecritic_vocal_naturalness: Optional[float] = None
    musecritic_overall: Optional[float] = None
    meva_music_score: Optional[float] = None
    meva_token_loss: Optional[float] = None
    meva_prediction_entropy: Optional[float] = None
    cmi_rm_musicality: Optional[float] = None
    cmi_rm_text_align: Optional[float] = None
    cmi_rm_instruction_adherence: Optional[float] = None
    cmi_rm_overall: Optional[float] = None
    utmost_qmos: Optional[float] = None
    utmost_emos: Optional[float] = None
    utmost_valence: Optional[float] = None
    utmost_arousal: Optional[float] = None
    utmost_dominance: Optional[float] = None
    urgent_mos_score: Optional[float] = None
    accent_similarity_mos: Optional[float] = None
    speechllm_quality_score: Optional[float] = None
    speechllm_deepfake_prob: Optional[float] = None
    duplex_takeover_rate: Optional[float] = None
    duplex_response_latency_ms: Optional[float] = None
    duplex_barge_in_recovery: Optional[float] = None
    duplex_backchannel_jsd: Optional[float] = None
    avenue_edit_execution: Optional[float] = None
    avenue_non_target_preservation: Optional[float] = None
    avenue_crossmodal_leakage: Optional[float] = None
    avenue_overall: Optional[float] = None
    msav_video_score: Optional[float] = None
    msav_audio_score: Optional[float] = None
    msav_shot_continuity: Optional[float] = None
    msav_overall: Optional[float] = None
    mtavg_acting_score: Optional[float] = None
    mtavg_atmosphere_score: Optional[float] = None
    mtavg_cinematography_score: Optional[float] = None
    mtavg_turn_taking_score: Optional[float] = None
    savu_perception_score: Optional[float] = None
    savu_alignment_score: Optional[float] = None
    savu_reasoning_score: Optional[float] = None
    sarl_azimuth_r2: Optional[float] = None
    sarl_rt60_mae: Optional[float] = None
    arr_balanced_av_score: Optional[float] = None
    ttscore_intelligibility: Optional[float] = None
    ttscore_prosody: Optional[float] = None
    codec_arena_identity: Optional[float] = None
    codec_arena_objects: Optional[float] = None
    codec_arena_text: Optional[float] = None
    codec_arena_texture: Optional[float] = None
    codec_arena_temporal: Optional[float] = None
    codec_arena_overall: Optional[float] = None
    hdr_q_score: Optional[float] = None
    hdr_q_highlight_clipping: Optional[float] = None
    hdr_q_shadow_crush: Optional[float] = None
    aes3d_score: Optional[float] = None
    gscomp_quality_score: Optional[float] = None
    lot_pass_bit_accuracy: Optional[float] = None
    lot_pass_survival_frames: Optional[float] = None
    safegen_i2v_risk_score: Optional[float] = None
    mute_action_erasure_rate: Optional[float] = None
    mute_collateral_preservation: Optional[float] = None
    chronolock_imperceptibility: Optional[float] = None
    chronolock_temporal_disruption: Optional[float] = None
    chronolock_boundary_discontinuity: Optional[float] = None
    chronolock_protection_score: Optional[float] = None
    wise_consistency: Optional[float] = None
    wise_realism: Optional[float] = None
    wise_aesthetic: Optional[float] = None
    wise_wiscore: Optional[float] = None
    tiif_instruction_score: Optional[float] = None
    infographic_data_accuracy: Optional[float] = None
    infographic_layout_score: Optional[float] = None
    infographic_typography_score: Optional[float] = None
    omnicontext_subject_consistency: Optional[float] = None
    iworld_trajectory_tolerance: Optional[float] = None
    iworld_memory_recall: Optional[float] = None
    iworld_sharpness_retention: Optional[float] = None
    phyworld_realism_score: Optional[float] = None
    phyworld_anti_physics_adherence: Optional[float] = None
    wbench_video_quality: Optional[float] = None
    wbench_setting_adherence: Optional[float] = None
    wbench_interaction_adherence: Optional[float] = None
    wbench_consistency: Optional[float] = None
    wbench_physics: Optional[float] = None
    wbench_total: Optional[float] = None
    worldphy_eic: Optional[float] = None
    worldphy_gmp: Optional[float] = None
    worldphy_cjc: Optional[float] = None
    worldphy_penetration: Optional[float] = None
    worldphy_cic: Optional[float] = None
    worldphy_smd: Optional[float] = None
    worldphy_if: Optional[float] = None
    worldphy_overall: Optional[float] = None
    worldbench_gravity_r2: Optional[float] = None
    worldbench_gravity_rel_err: Optional[float] = None
    worldbench_permanence_score: Optional[float] = None
    phys_exam_measurement_score: Optional[float] = None
    phyground_physical_coverage: Optional[float] = None  # Fraction of laws scored (0-1)

    # Image-to-image fidelity diagnostics
    i2i_mse: Optional[float] = None
    i2i_mae: Optional[float] = None
    i2i_gradient_similarity_mean: Optional[float] = None
    i2i_dinov2_cls_similarity: Optional[float] = None
    i2i_dinov2_patch_similarity: Optional[float] = None
    i2i_clip_similarity: Optional[float] = None
    i2i_siglip_similarity: Optional[float] = None
    i2i_lpips_alex: Optional[float] = None

    # Camera trajectory adherence (CamI2V-style pose errors)
    scene_coverage_3d: Optional[float] = None
    camera_ate_rmse: Optional[float] = None
    camera_rpe_trans: Optional[float] = None
    camera_rpe_rot: Optional[float] = None
    camera_rot_error: Optional[float] = (
        None  # RotErr: rotation error vs target trajectory (deg, lower=better)
    )
    camera_trans_error: Optional[float] = (
        None  # TransErr: translation error vs target trajectory (lower=better)
    )
    camera_traj_consistency: Optional[float] = (
        None  # CamMC: camera motion consistency (lower=better)
    )

    # Camera motion taxonomy (CameraBench)
    camera_motion_class_confidence: Optional[float] = (
        None  # Confidence of predicted camera-motion class (0-1)
    )

    # Audio-visual generation sync
    desync_score: Optional[float] = None  # Synchformer predicted AV offset (seconds, lower=better)
    av_align_score: Optional[float] = None  # AV-Align onset/flow-peak IoU (0-1, higher=better)
    syncreward_score: Optional[float] = (
        None  # SyncReward human-aligned AV sync (0-2, higher=better)
    )
    beyond_time_shifts_score: Optional[float] = (
        None  # Beyond Time Shifts raw AV sync (higher=better)
    )

    # Subject-driven generation consistency (OpenS2V-Eval)
    opens2v_nexus_score: Optional[float] = (
        None  # NexusScore detected-subject-crop consistency (higher=better)
    )
    opens2v_natural_score: Optional[float] = None  # NaturalScore VLM naturalness (higher=better)

    # Human anatomy plausibility
    anatomy_score: Optional[float] = (
        None  # Keypoint-based limb-count/anatomy plausibility (0-1, higher=better)
    )

    # RTMPose pose/gesture plausibility
    rtmpose_score: Optional[float] = (
        None  # RTMPose keypoint-confidence pose plausibility (0-1, higher=better)
    )
    pose_driver_fidelity: Optional[float] = (
        None  # Body-pose fidelity to a driving video, PCK over normalised skeletons (0-1, higher=better)
    )
    pose_driver_fidelity_min: Optional[float] = (
        None  # Worst matched moment of the same measure (0-1, higher=better)
    )
    pose_driver_fidelity_coverage: Optional[float] = (
        None  # Share of compared moments where both skeletons were found (0-1)
    )
    pose_heat_ssim: Optional[float] = (
        None  # Aligned 133-joint pose-heatmap SSIM (0-1, higher=better)
    )
    pose_heat_ssim_coverage: Optional[float] = (
        None  # Share of corresponding frames with one valid pose in both clips (0-1)
    )
    motion_manner_similarity: Optional[float] = (
        None  # Movement-manner similarity to a reference clip, no time alignment (0-1, higher=better)
    )
    motion_manner_speed_agreement: Optional[float] = (
        None  # Whole-body speed-distribution agreement with the reference (0-1, higher=better)
    )
    motion_manner_head_agreement: Optional[float] = (
        None  # Head-keypoint speed-distribution agreement (0-1, higher=better)
    )
    motion_manner_arm_agreement: Optional[float] = (
        None  # Arm-keypoint speed-distribution agreement; unset when the wrists are out of frame (0-1, higher=better)
    )
    motion_manner_amplitude_ratio: Optional[float] = (
        None  # Speed spread of the sample over the reference (1.0 = equal)
    )
    motion_manner_coverage: Optional[float] = (
        None  # Lower of the two per-clip shares of moments with a detected person (0-1)
    )
    motion_manner_arm_coverage: Optional[float] = (
        None  # Lower of the two per-clip shares of moments with a visible wrist (0-1)
    )
    body_motion_speed_ratio: Optional[float] = (
        None  # Median normalized joint speed, sample/reference (1.0 = equal)
    )
    body_motion_acceleration_ratio: Optional[float] = (
        None  # Median normalized joint acceleration, sample/reference (1.0 = equal)
    )
    body_motion_jerk_ratio: Optional[float] = (
        None  # Median normalized joint jerk, sample/reference (1.0 = equal)
    )
    body_motion_range_ratio: Optional[float] = (
        None  # Median joint trajectory range, sample/reference (1.0 = equal)
    )
    body_motion_left_right_symmetry_difference: Optional[float] = (
        None  # Absolute left/right motion-balance difference (0-1, lower=closer)
    )
    body_motion_idle_fraction_difference: Optional[float] = (
        None  # Absolute low-speed frame-fraction difference (0-1, lower=closer)
    )
    body_motion_pose_coverage: Optional[float] = (
        None  # Minimum generated/reference usable-pose coverage (0-1, higher=more observable)
    )
    body_motion_arm_coverage: Optional[float] = (
        None  # Minimum generated/reference coverage with at least one complete arm chain (0-1, higher=more observable)
    )
    hand_gesture_sample_coverage: Optional[float] = (
        None  # Sample frames with at least one normalizable hand (0-1)
    )
    hand_gesture_reference_coverage: Optional[float] = (
        None  # Reference frames with at least one normalizable hand (0-1)
    )
    hand_gesture_sample_joint_observability: Optional[float] = (
        None  # Confident sample hand joints among 42 per sampled frame (0-1)
    )
    hand_gesture_reference_joint_observability: Optional[float] = (
        None  # Confident reference hand joints among 42 per sampled frame (0-1)
    )
    hand_gesture_articulation_location_difference: Optional[float] = (
        None  # Median finger-straightness difference (0-1, 0=equal)
    )
    hand_gesture_articulation_amplitude_difference: Optional[float] = (
        None  # Finger-straightness p90-p10 span difference (0-1, 0=equal)
    )
    hand_gesture_openness_location_difference: Optional[float] = (
        None  # Median palm-normalized openness difference (0=equal)
    )
    hand_gesture_openness_amplitude_difference: Optional[float] = (
        None  # Palm-normalized openness span difference (0=equal)
    )
    hand_gesture_pinch_location_difference: Optional[float] = (
        None  # Median palm-normalized thumb-index distance difference (0=equal)
    )
    hand_gesture_pinch_amplitude_difference: Optional[float] = (
        None  # Palm-normalized pinch span difference (0=equal)
    )
    hand_gesture_articulation_speed_difference: Optional[float] = (
        None  # Median normalized hand-shape speed difference per second (0=equal)
    )
    hand_gesture_left_right_asymmetry_difference: Optional[float] = (
        None  # Normalized left/right shape-speed asymmetry difference (0-1, 0=equal)
    )
    head_pose_similarity: Optional[float] = (
        None  # Head-motion manner similarity to a reference clip, no time alignment (0-1, higher=better)
    )
    head_pose_angle_agreement: Optional[float] = (
        None  # Agreement of the head-angle distributions; carries camera placement (0-1)
    )
    head_pose_rate_agreement: Optional[float] = (
        None  # Agreement of the angular-rate distributions; survives a change of camera (0-1)
    )
    head_pose_similarity_coverage: Optional[float] = (
        None  # Lower of the two per-clip shares of sampled frames with a head pose (0-1)
    )
    voice_identity: Optional[float] = (
        None  # Mean speaker-embedding cosine similarity to a reference set of the person (higher=better)
    )
    voice_identity_coverage: Optional[float] = (
        None  # Share of reference files that yielded a speaker embedding (0-1)
    )
    voice_identity_window_coverage: Optional[float] = (
        None  # Valid ECAPA candidate windows / scheduled windows (0-1)
    )
    voice_identity_reference_coverage: Optional[float] = (
        None  # Valid ECAPA reference embeddings / selected references (0-1)
    )
    voice_identity_similarity_p05: Optional[float] = (
        None  # Fifth-percentile window cosine similarity to reference centroid (-1 to 1)
    )
    voice_identity_similarity_min: Optional[float] = (
        None  # Minimum window cosine similarity to reference centroid (-1 to 1)
    )
    voice_identity_below_threshold_fraction: Optional[float] = (
        None  # Valid windows below caller threshold (0-1)
    )
    voice_identity_longest_below_threshold_run_fraction: Optional[float] = (
        None  # Longest below-threshold run / scheduled windows (0-1)
    )
    voice_identity_drift_slope: Optional[float] = (
        None  # Cosine-similarity trend per normalized scheduled sequence
    )
    multi_subject_identity_worst: Optional[float] = (
        None  # Lowest per-subject identity similarity in a multi-person clip (higher=better)
    )
    multi_subject_identity_mean: Optional[float] = (
        None  # Mean per-subject identity similarity in a multi-person clip (higher=better)
    )
    multi_subject_identity_coverage: Optional[float] = (
        None  # Share of sampled frames covered by the assigned face tracks (0-1)
    )
    multi_subject_identity_tracks: Optional[float] = (
        None  # Number of face tracks the assignment was built from
    )
    active_speaker_margin: Optional[float] = (
        None  # Lip-sync confidence gap between the best-synced face and the runner-up (higher=cleaner)
    )
    active_speaker_best_conf: Optional[float] = (
        None  # Lip-sync confidence of the best-synced face (higher=better)
    )
    active_speaker_silent_faces: Optional[float] = (
        None  # Faces for which no talking mouth was detected
    )
    object_permanence_interior_vanish: Optional[float] = (
        None  # Tracks that ended away from the frame border (disappearance, not exit)
    )
    object_permanence_border_exit: Optional[float] = (
        None  # Tracks that ended at the frame border (a legitimate exit)
    )
    object_permanence_occlusion_share: Optional[float] = (
        None  # Share of frames with overlapping boxes; how far the two counts above can be trusted
    )

    # VMBench Object Integrity Score (human bone-length/joint-angle temporal integrity)
    object_integrity_score: Optional[float] = None  # VMBench OIS (0-1, higher=better)

    # VMBench Motion Smoothness Score (Q-Align per-frame quality jump detection)
    vmbench_mss: Optional[float] = None  # VMBench MSS (0-1, higher=smoother)

    # VMBench Perceptible Amplitude Score (subject-vs-background motion magnitude)
    perceptible_amplitude_score: Optional[float] = None  # VMBench PAS (0-1, subject motion degree)

    # VMBench Temporal Coherence Score (implausible object vanish/emerge)
    temporal_coherence_score: Optional[float] = None  # VMBench TCS (0-1, higher=more coherent)

    # VMBench Commonsense Adherence Score (physical-commonsense plausibility)
    commonsense_adherence_score: Optional[float] = None  # VMBench CAS (0-1, higher=more plausible)

    # Layout artifacts
    grid_layout_score: Optional[float] = (
        None  # Split-screen/grid-collage likelihood (0-1, higher=more likely)
    )

    # -- Provenance (not a metric) ----------------------------------------
    # Maps ``module.name`` -> the backend/tier that produced its metrics for
    # this sample (e.g. "pyiqa", "proxy", "heuristic"). Populated automatically
    # by the pipeline from each module's ``_backend`` attribute; modules need
    # not touch it. Excluded from metric counts/grouping via _NON_METRIC_FIELDS.
    metric_backends: Dict[str, str] = Field(default_factory=dict)

    # Maps ``field_name`` -> provenance class ("published" | "adapted" | "own" |
    # "utility"), populated automatically by the pipeline from each module's
    # ``provenance`` declaration for every field that holds a value. Every
    # number in the output can thus be traced to whether it is computed per its
    # published definition. Excluded from metric counts/grouping via
    # _NON_METRIC_FIELDS.
    metric_provenance: Dict[str, str] = Field(default_factory=dict)


class Sample(BaseModel):
    """A single sample (video/image) in the dataset."""

    path: Path
    is_video: bool
    input_version: Optional[str] = None  # Caller-supplied generation identifier.
    reference_path: Optional[Path] = None
    reference_mask_path: Optional[Path] = None
    style_reference_path: Optional[Path] = None
    source_video: Optional[Path] = None
    edit_instruction: Optional[str] = None
    video_alignment: Optional[VideoAlignment] = None
    video_metadata: Optional[VideoMetadata] = None
    image_metadata: Optional[ImageMetadata] = None
    audio_metadata: Optional[AudioMetadata] = None
    caption: Optional[CaptionMetadata] = None
    quality_metrics: Optional[QualityMetrics] = None
    validation_issues: List[ValidationIssue] = Field(default_factory=list)
    detections: List[Dict[str, Any]] = Field(
        default_factory=list
    )  # [{'label': 'person', 'box': [x,y,w,h], 'conf': 0.9}, ...]
    embedding: Optional[List[float]] = None  # X-CLIP embedding
    # Names of modules that raised (or returned invalid output) while processing
    # this sample. A non-empty list marks the sample as INCOMPLETE so the
    # pipeline reprocesses it on the next run / resume instead of serving a
    # partial result from cache. Populated by the pipeline; empty by default so
    # legacy state files load cleanly.
    failed_modules: List[str] = Field(default_factory=list)
    # Free-form, structured annotations a module attaches to a sample when the
    # information is not a numeric metric field — e.g. grid_layout stores the
    # detected layout string ("2x2") and camerabench the predicted camera-motion
    # class. Serialised with the sample state; empty by default so legacy state
    # files load cleanly.
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _serialize_edit_inputs(self, handler: Any) -> Dict[str, Any]:
        document = cast(Dict[str, Any], handler(self))
        for field in ("source_video", "edit_instruction", "video_alignment", "input_version"):
            if document.get(field) is None:
                document.pop(field, None)
        return document

    def canonical_model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        """Serialize sample state with canonical metric names."""
        return cast(Dict[str, Any], super().model_dump(**kwargs))

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        """Preserve legacy lip-sync keys for samples produced by the old facade."""
        dumped = self.canonical_model_dump(**kwargs)
        if self.quality_metrics is None:
            return dumped
        metrics = dumped.get("quality_metrics")
        if isinstance(metrics, dict):
            dumped["quality_metrics"] = move_lip_sync_legacy_aliases(
                metrics, self.quality_metrics._legacy_lip_sync_protocol
            )
        return dumped

    def model_dump_json(self, **kwargs: Any) -> str:
        """JSON counterpart of the compatibility-aware ``model_dump``."""
        protocol = (
            self.quality_metrics._legacy_lip_sync_protocol
            if self.quality_metrics is not None
            else None
        )
        if protocol is None:
            return cast(str, super().model_dump_json(**kwargs))
        indent = kwargs.get("indent")
        canonical = json.loads(super().model_dump_json(**kwargs))
        metrics = canonical.get("quality_metrics")
        if isinstance(metrics, dict):
            canonical["quality_metrics"] = move_lip_sync_legacy_aliases(metrics, protocol)
        return json.dumps(canonical, indent=indent, ensure_ascii=False)

    @property
    def is_valid(self) -> bool:
        """Check if sample has no ERROR-level issues."""
        return not any(
            issue.severity == ValidationSeverity.ERROR for issue in self.validation_issues
        )

    @property
    def width(self) -> Optional[int]:
        """Get width from appropriate metadata."""
        if self.video_metadata:
            return self.video_metadata.width
        if self.image_metadata:
            return self.image_metadata.width
        return None

    @property
    def height(self) -> Optional[int]:
        """Get height from appropriate metadata."""
        if self.video_metadata:
            return self.video_metadata.height
        if self.image_metadata:
            return self.image_metadata.height
        return None

    @property
    def aspect_ratio(self) -> Optional[float]:
        """Calculate aspect ratio."""
        if self.width is not None and self.height is not None:
            return self.width / self.height
        return None

    def load_image(self) -> Any:
        """Load an image array for either image files or a representative video frame."""
        import cv2

        if self.is_video:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                return None
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
            ok, frame = cap.read()
            cap.release()
            return frame if ok else None

        return cv2.imread(str(self.path))


class DatasetStats(BaseModel):
    """Aggregated statistics for the entire dataset."""

    # Dataset-level metric fields renamed in 0.1.80 — reads of the old names
    # resolve to the renamed fields with a DeprecationWarning (see
    # QualityMetrics._DEPRECATED_FIELD_ALIASES for the mechanism).
    _DEPRECATED_FIELD_ALIASES: ClassVar[Dict[str, str]] = {
        "jedi": "mmd_selfsplit",
        "verse_bench_breakdown": "verse_bench_breakdown_est",
        "verse_bench_overall": "verse_bench_overall_est",
    }

    # Dropped together with stub modules that never computed them, plus the
    # FVD variants whose values were degenerate or falsely attributed.
    _REMOVED_FIELDS: ClassVar[frozenset] = frozenset(
        {"fmd", "fvd_content_debiased", "fvd_dinov2", "stream_spatial"}
    )

    def __getattr__(self, name: str) -> Any:
        resolved = _resolve_legacy_field(self, name)
        if resolved is not _MISSING:
            return resolved
        return super().__getattr__(name)

    @model_validator(mode="before")
    @classmethod
    def _translate_legacy_field_keys(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for key, value in data.items():
                if isinstance(value, bool) and key in DATASET_SCALARS:
                    raise ValueError(f"boolean is not a numeric metric: {key}")
        return _translate_legacy_fields(cls, data)

    total_samples: int
    valid_samples: int
    invalid_samples: int
    total_size: int  # bytes

    # Aggregated metrics (averages)
    avg_technical_score: Optional[float] = None
    avg_aesthetic_score: Optional[float] = None
    avg_motion_score: Optional[float] = None
    usability_ratio: Optional[float] = None
    size_distribution: Optional[Dict[str, int]] = None
    duration_distribution: Optional[Dict[str, int]] = None

    # Issue distribution
    issues_by_type: Dict[str, int] = Field(default_factory=dict)
    severity_distribution: Dict[str, int] = Field(default_factory=dict)
    resolution_distribution: Dict[str, int] = Field(default_factory=dict)
    aspect_ratio_distribution: Dict[str, int] = Field(default_factory=dict)
    format_distribution: Dict[str, int] = Field(default_factory=dict)
    avg_quality_score: Optional[float] = None
    quality_score_distribution: Dict[str, int] = Field(default_factory=dict)

    # Distribution metrics (dataset-level)
    fvd: Optional[float] = None  # Fréchet Video Distance
    kvd: Optional[float] = None  # Kernel Video Distance
    fvmd: Optional[float] = None  # Fréchet Video Motion Distance
    fid: Optional[float] = None  # Fréchet Inception Distance
    cmmd: Optional[float] = None  # CLIP Maximum Mean Discrepancy (lower=better)
    chd_1d: Optional[float] = None  # Released TiTok-L32 unigram Hellinger distance (0-1)
    chd_metadata: Optional[Dict[str, Any]] = None  # CHD set counts and pinned protocol identity
    palate_score: Optional[float] = None  # PALATE training memorization ratio (0-1)
    m_palate_score: Optional[float] = None  # M_PALATE holistic distribution score (lower=better)
    palate_baseline_score: Optional[float] = None  # Scaled test/generated Gaussian MMD
    palate_retained_fraction: Optional[float] = None  # Generated fraction retained by KDE
    palate_metadata: Optional[Dict[str, Any]] = None  # PALATE components and three-set protocol
    t2is_set_coherence: Optional[float] = None
    avgen_bench_score: Optional[float] = None  # Dataset Scheme-2 score (0-100, higher=better)
    avgen_bench_basic_score: Optional[float] = None  # Available visual/audio mean (0-100)
    avgen_bench_cross_score: Optional[float] = None  # Available AV/lip synchronization mean (0-100)
    avgen_bench_fine_score: Optional[float] = None  # Available fine-grained dimension mean (0-100)
    avgen_bench_coverage: Optional[float] = None  # Available global dimension weight (0-1)
    avgen_bench_metrics: Optional[Dict[str, Any]] = (
        None  # Raw means, counts, identities and evidence
    )
    mmd_selfsplit_shuffled: Optional[float] = None  # Mean over shuffled splits
    mmd_selfsplit_shuffled_std: Optional[float] = None  # Population standard deviation
    mmd_selfsplit: Optional[float] = None  # Within-dataset V-JEPA2 self-split diagnostic
    jedi_score: Optional[float] = None  # Official V-JEPA polynomial MMD (lower=better)
    jedi_generated_count: Optional[int] = None
    jedi_reference_count: Optional[int] = None
    jedi_reference_manifest_sha256: Optional[str] = None
    jedi_preprocessing_sha256: Optional[str] = None
    t2v_compbench_consistent_attribute_binding_avg: Optional[float] = None
    t2v_compbench_dynamic_attribute_binding_avg: Optional[float] = None
    t2v_compbench_spatial_relationships_avg: Optional[float] = None
    t2v_compbench_motion_binding_avg: Optional[float] = None
    t2v_compbench_action_binding_avg: Optional[float] = None
    t2v_compbench_object_interactions_avg: Optional[float] = None
    t2v_compbench_generative_numeracy_avg: Optional[float] = None
    kid: Optional[float] = None  # Kernel Inception Distance (lower=better)
    kid_std: Optional[float] = None  # KID standard deviation
    prdc_precision: Optional[float] = None  # PRDC precision in DINOv2 space (0-1)
    prdc_recall: Optional[float] = None  # PRDC recall in DINOv2 space (0-1)
    prdc_density: Optional[float] = None  # PRDC density in DINOv2 space
    prdc_coverage: Optional[float] = None  # PRDC coverage in DINOv2 space (0-1)

    # Generative distribution metrics (dataset-level)
    precision: Optional[float] = None  # Quality of generated samples (0-1)
    recall: Optional[float] = None  # Coverage of real distribution (0-1)
    coverage: Optional[float] = None  # Diversity of generated samples (0-1)
    density: Optional[float] = None  # Concentration around real samples

    # Dataset-level analytics
    diversity_score: Optional[float] = None  # Visual diversity 0-1 (higher=more diverse)
    semantic_coverage: Optional[float] = None  # Embedding space coverage 0-1
    outlier_count: Optional[int] = None  # Number of statistical outliers
    class_balance_score: Optional[float] = None  # Category balance 0-1 (higher=balanced)
    duplicate_pairs: Optional[int] = None  # Count of near-duplicate pairs

    # Face cross-similarity (dataset-level)
    face_similarity_matrix: Optional[List[List[float]]] = None  # NxN pairwise similarity
    avg_face_cross_similarity: Optional[float] = None  # Dataset-level average
    identity_cluster_count: Optional[int] = None  # Number of identity clusters

    # UMAP projection (dataset-level)
    umap_spread: Optional[float] = None  # UMAP projection spread
    umap_coverage: Optional[float] = None  # UMAP projection coverage (0-1)

    # Batch distribution metrics (dataset-level)
    fad: Optional[float] = None  # Frechet Audio Distance (lower=better)
    fad_infinity: Optional[float] = None  # FAD extrapolated to infinite sample size (lower=better)
    fad_vggish: Optional[float] = None  # Frechet Audio Distance with VGGish backbone (lower=better)
    fad_vggish_infinity: Optional[float] = (
        None  # VGGish FAD extrapolated to infinite sample size (lower=better)
    )
    fad_panns: Optional[float] = (
        None  # Frechet Audio Distance with PANNs CNN14 backbone (lower=better)
    )
    fad_panns_infinity: Optional[float] = (
        None  # PANNs FAD extrapolated to infinite sample size (lower=better)
    )
    fad_passt: Optional[float] = None  # Frechet Audio Distance with PaSST backbone (lower=better)
    fad_passt_infinity: Optional[float] = (
        None  # PaSST FAD extrapolated to infinite sample size (lower=better)
    )
    audio_isc_mean: Optional[float] = None  # Inception Score for Audio mean (higher=better)
    audio_isc_std: Optional[float] = None  # Inception Score for Audio standard deviation
    audio_kl: Optional[float] = None  # Audio classifier distribution KL divergence (lower=better)
    mauve_audio_divergence: Optional[float] = None  # MAD -log(MAUVE), lower=better
    kad: Optional[float] = None  # Kernel Audio Distance (lower=better)
    msswd: Optional[float] = None  # Multi-Scale Sliced Wasserstein (lower=better)
    sfid: Optional[float] = None  # Spatial FID (lower=better)
    web_physics_r2: Optional[float] = None
    web_physics_rmse: Optional[float] = None
    web_retrieval_ndcg: Optional[float] = None
    divid_semantic: Optional[float] = None  # Semantic diversity
    divid_style: Optional[float] = None  # Visual style diversity
    divid_subject: Optional[float] = None  # Foreground subject diversity
    divid_scene: Optional[float] = None  # Background scene diversity
    divid_motion: Optional[float] = None  # Foreground motion diversity
    divid_camera: Optional[float] = None  # Camera motion diversity
    divid_overall: Optional[float] = None  # Mean diversity over all six axes
    rediverse_effective_rank: Optional[float] = None
    rediverse_top1_energy_ratio: Optional[float] = None
    mem2fair_demographic_skew: Optional[float] = None
    vendi: Optional[float] = None  # Vendi Score diversity (higher=better)
    is_score: Optional[float] = None  # Dataset-level Inception Score (higher=better)
    stream_F: Optional[float] = None  # STREAM-S spatial fidelity (prdc precision)
    stream_D: Optional[float] = None  # STREAM-S spatial diversity (prdc recall)
    stream_temporal: Optional[float] = None  # STREAM temporal naturalness
    worldscore_static: Optional[float] = None  # WorldScore static overall (0-100)
    worldscore_dynamic: Optional[float] = None  # WorldScore dynamic overall (0-100)
    worldscore_components: Optional[Dict[str, float]] = None  # WorldScore aspect scores
    worldscore: Optional[float] = None  # WorldScore generation quality
    fd_3dmm_expression: Optional[float] = (
        None  # Frechet distance on 3DMM expression-coefficient distributions vs reference set (lower=better)
    )
    fd_3dmm_pose: Optional[float] = (
        None  # Frechet distance on 3DMM pose-coefficient distributions vs reference set (lower=better)
    )
    fd_g: Optional[float] = (
        None  # FD_g, Frechet on body-pose distributions vs reference set (Audio2Photoreal; lower=better)
    )
    fd_k: Optional[float] = (
        None  # FD_k, Frechet on body-velocity distributions vs reference set (Audio2Photoreal; lower=better)
    )
    fgd: Optional[float] = (
        None  # FGD, Frechet on gesture-autoencoder latents vs reference set (Yoon 2020; lower=better)
    )
    l1_diversity: Optional[float] = (
        None  # L1 gesture diversity across the set (EMAGE; higher=more diverse)
    )

    # Reference VBench 2.0 intrinsic-faithfulness suite (dataset-level)
    vbench2_human_anatomy: Optional[float] = None
    vbench2_human_identity: Optional[float] = None
    vbench2_human_clothes: Optional[float] = None
    vbench2_diversity: Optional[float] = None
    vbench2_composition: Optional[float] = None
    vbench2_dynamic_spatial_relationship: Optional[float] = None
    vbench2_dynamic_attribute: Optional[float] = None
    vbench2_motion_order_understanding: Optional[float] = None
    vbench2_human_interaction: Optional[float] = None
    vbench2_complex_landscape: Optional[float] = None
    vbench2_complex_plot: Optional[float] = None
    vbench2_camera_motion: Optional[float] = None
    vbench2_motion_rationality: Optional[float] = None
    vbench2_instance_preservation: Optional[float] = None
    vbench2_mechanics: Optional[float] = None
    vbench2_thermotics: Optional[float] = None
    vbench2_material: Optional[float] = None
    vbench2_multiview_consistency: Optional[float] = None
    vbench2_creativity_score: Optional[float] = None
    vbench2_commonsense_score: Optional[float] = None
    vbench2_controllability_score: Optional[float] = None
    vbench2_human_fidelity_score: Optional[float] = None
    vbench2_physics_score: Optional[float] = None
    vbench2_total_score: Optional[float] = None

    # WorldModelBench (CVPR 2025 workshop, dataset-level; higher=better)
    worldmodelbench_instruction_score: Optional[float] = None  # Range 0-3
    worldmodelbench_newton_adherence: Optional[float] = None  # Fraction without violation
    worldmodelbench_mass_solid_adherence: Optional[float] = None
    worldmodelbench_fluid_adherence: Optional[float] = None
    worldmodelbench_penetration_adherence: Optional[float] = None
    worldmodelbench_gravity_adherence: Optional[float] = None
    worldmodelbench_aesthetics_adherence: Optional[float] = None
    worldmodelbench_temporal_adherence: Optional[float] = None
    worldmodelbench_physical_score: Optional[float] = None  # Sum of five adherence rates, 0-5
    worldmodelbench_common_sense_score: Optional[float] = None  # Sum of two rates, 0-2
    worldmodelbench_total_score: Optional[float] = None  # Raw total, 0-10

    # GenEval2 benchmark (complete prompt set, percentage scale)
    geneval2_am_score: Optional[float] = None
    geneval2_gm_score: Optional[float] = None
    geneval2_coverage: Optional[float] = None  # Fraction of benchmark prompts scored

    # Physics-IQ motion-only cohort normalization
    physics_iq_star: Optional[float] = None
    physics_iq_star_valid_pairs: Optional[int] = None
    physics_iq_star_status: Optional[str] = None

    # Codec comparison (dataset-level)
    bd_rate: Optional[float] = None  # BD-Rate compression efficiency (%, negative=better)
    bd_psnr: Optional[float] = None  # BD-PSNR quality delta (dB, positive=better)

    # Image LPIPS diversity (dataset-level)
    lpips_diversity: Optional[float] = (
        None  # Average pairwise LPIPS across dataset (higher=more diverse)
    )

    # Verse-Bench benchmark (dataset-level)
    verse_bench_overall_est: Optional[float] = None  # Verse-Bench final score
    verse_bench_metrics: Optional[Dict[str, float]] = None  # Raw Verse-Bench component metrics
    verse_bench_breakdown_est: Optional[Dict[str, float]] = (
        None  # Verse-Bench subscores and overall
    )

    # Maps dataset-level ``field_name`` -> provenance class, populated by
    # ``Pipeline.add_dataset_metric()`` from the producing module's
    # ``provenance`` declaration. Bookkeeping, not a metric.
    metric_provenance: Dict[str, str] = Field(default_factory=dict)

SAMPLE_SCALARS = scalar_fields(QualityMetrics)
DATASET_SCALARS = scalar_fields(DatasetStats)
