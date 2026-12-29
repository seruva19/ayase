"""GeoPhys latent-trajectory physical plausibility evaluator.

Computes five training-free geometric trajectory signals from frozen vision
backbone representations (DINOv3 ViT-L/16 block 18 by default, or versioned
open DINOv2 variants with separate calibration fingerprints): curvature,
angular consistency, speed variation, acceleration, and linear-prediction
residual.

Separates ``rate``, ``compare``, and ``pick`` workflows and standardizes raw
signals with exact mid-rank percentiles against an immutable external
calibration pool (with SHA-256 fingerprint and feature cache) or within a
candidate cohort. Single-sample ``rate`` requests without an external
calibration pool are explicitly rejected for relative scoring while preserving
the five raw trajectory features.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ayase.in_memory import InMemoryMedia, is_in_memory_path
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

GEOPHYS_PAPER_URL = "https://arxiv.org/abs/2606.20707"
GEOPHYS_REPO_URL = "https://github.com/ChristianInterno/GeoPhys"
GEOPHYS_FEATURES_URL = "https://huggingface.co/datasets/CInterno/GeoPhys-features"

GEOPHYS_SCHEMA_VERSION = 1
GEOPHYS_POOL_SCHEMA_VERSION = 1
GEOPHYS_TMAX = 60
GEOPHYS_MIN_FRAMES = 4
GEOPHYS_EPS = 1e-9

# Canonical order matching upstream geophys/score.py:SIGNALS
GEOPHYS_SIGNAL_KEYS: Tuple[str, ...] = (
    "curv",
    "angcons",
    "speedcv",
    "accel",
    "prederr",
)

GEOPHYS_SIGNAL_TO_FIELD: Dict[str, str] = {
    "curv": "geophys_curvature",
    "angcons": "geophys_angular_consistency",
    "speedcv": "geophys_speed_variation",
    "accel": "geophys_acceleration",
    "prederr": "geophys_prediction_error",
}

_GEOPHYS_RAW_FIELDS: Tuple[str, ...] = tuple(
    GEOPHYS_SIGNAL_TO_FIELD[k] for k in GEOPHYS_SIGNAL_KEYS
)
_GEOPHYS_ALL_FIELDS: Tuple[str, ...] = _GEOPHYS_RAW_FIELDS + ("geophys_anomaly",)

GEOPHYS_VIDEO_EXTS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".webm", ".mkv")

# Versioned encoder registry. Changing variant, layer, preprocessing, or TMAX
# changes the encoder_signature so calibrations are never mixed across variants.
GEOPHYS_ENCODER_VARIANTS: Dict[str, Dict[str, Any]] = {
    "dinov3_vitl16": {
        "model_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "readout_layer": 18,
        "num_special_tokens": 5,  # CLS + 4 register tokens (upstream backbones.py)
        "provenance": "published",
        "gated": True,
    },
    "dinov2_vitl14": {
        "model_id": "facebook/dinov2-large",
        "readout_layer": 12,
        "num_special_tokens": 1,  # CLS token (upstream READOUT["dinov2"] = "12")
        "provenance": "published",
        "gated": False,
    },
    "dinov2_vitb14": {
        "model_id": "facebook/dinov2-base",
        "readout_layer": 6,
        "num_special_tokens": 1,
        "provenance": "adapted",
        "gated": False,
    },
}


class CalibrationMismatchError(ValueError):
    """Raised when a GeoPhys calibration pool does not match encoder/fingerprint contracts."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def compute_file_fingerprint(path: Path) -> str:
    """Fast deterministic content fingerprint (size + SHA-256 of head/tail 64 KiB)."""
    p = Path(path)
    st = p.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    h.update(f"size:{size}:".encode("utf-8"))
    chunk = 65536
    with p.open("rb") as fh:
        head = fh.read(chunk)
        h.update(head)
        if size > chunk:
            fh.seek(max(chunk, size - chunk))
            h.update(fh.read(chunk))
    return h.hexdigest()


def build_encoder_config(
    encoder_variant: str = "dinov3_vitl16",
    *,
    model_id: Optional[str] = None,
    readout_layer: Optional[int] = None,
    num_special_tokens: Optional[int] = None,
    preprocessing: str = "direct",
    max_frames: int = GEOPHYS_TMAX,
) -> Dict[str, Any]:
    """Return canonical encoder configuration dictionary used for calibration binding."""
    if encoder_variant not in GEOPHYS_ENCODER_VARIANTS:
        raise ValueError(
            f"Unsupported GeoPhys encoder_variant={encoder_variant!r}. "
            f"Expected one of {sorted(GEOPHYS_ENCODER_VARIANTS)}."
        )
    if preprocessing not in ("direct", "hf"):
        raise ValueError(
            f"Unsupported GeoPhys preprocessing={preprocessing!r}. Expected 'direct' or 'hf'."
        )
    if int(max_frames) < GEOPHYS_MIN_FRAMES:
        raise ValueError(f"max_frames must be >= {GEOPHYS_MIN_FRAMES}, got {max_frames}")

    spec = GEOPHYS_ENCODER_VARIANTS[encoder_variant]
    resolved_model = str(model_id or spec["model_id"])
    resolved_layer = int(spec["readout_layer"] if readout_layer is None else readout_layer)
    resolved_nsp = int(
        spec["num_special_tokens"] if num_special_tokens is None else num_special_tokens
    )
    if resolved_layer < 1:
        raise ValueError(f"readout_layer must be >= 1, got {resolved_layer}")
    if resolved_nsp < 0:
        raise ValueError(f"num_special_tokens must be >= 0, got {resolved_nsp}")

    return {
        "encoder_variant": str(encoder_variant),
        "model_id": resolved_model,
        "readout_layer": resolved_layer,
        "num_special_tokens": resolved_nsp,
        "preprocessing": str(preprocessing),
        "max_frames": int(max_frames),
    }


def compute_encoder_signature(encoder_config: Dict[str, Any]) -> str:
    """SHA-256 signature binding calibration data to one exact encoder/layer/prep spec."""
    canonical = {
        "encoder_variant": str(encoder_config["encoder_variant"]),
        "model_id": str(encoder_config["model_id"]),
        "readout_layer": int(encoder_config["readout_layer"]),
        "num_special_tokens": int(encoder_config["num_special_tokens"]),
        "preprocessing": str(encoder_config["preprocessing"]),
        "max_frames": int(encoder_config["max_frames"]),
    }
    return _sha256_json(canonical)


def sample_video_frames(
    frames: Sequence[np.ndarray],
    max_frames: int = GEOPHYS_TMAX,
) -> List[np.ndarray]:
    """Upstream GeoPhys frame subsampling (backbones.py:load_frames).

    If ``len(frames) > max_frames``, keep every ``k``-th frame where
    ``k = len(frames) // max_frames`` and take the first ``max_frames`` of those.
    """
    n = len(frames)
    if n <= max_frames:
        return [np.asarray(f) for f in frames]
    step = max(1, n // int(max_frames))
    return [np.asarray(frames[i]) for i in range(0, n, step)[: int(max_frames)]]


def preprocess_frames(
    frames_rgb: Sequence[np.ndarray],
    prep: str = "direct",
) -> np.ndarray:
    """Upstream GeoPhys preprocessing (backbones.py:prep_frames).

    - ``direct``: PIL BICUBIC resize straight to ``224x224``.
    - ``hf``: PIL BICUBIC resize short side to ``256``, then center-crop ``224x224``.
    """
    if prep not in ("direct", "hf"):
        raise ValueError(f"Unknown GeoPhys preprocessing: {prep!r} (expected 'direct' or 'hf')")
    if not frames_rgb:
        return np.zeros((0, 224, 224, 3), dtype=np.uint8)

    from PIL import Image

    out: List[np.ndarray] = []
    for arr in frames_rgb:
        im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
        if im.mode != "RGB":
            im = im.convert("RGB")
        if prep == "direct":
            im = im.resize((224, 224), Image.BICUBIC)
        else:
            w, h = im.size
            scale = 256.0 / float(min(w, h))
            im = im.resize(
                (int(round(w * scale)), int(round(h * scale))),
                Image.BICUBIC,
            )
            w, h = im.size
            left = (w - 224) // 2
            top = (h - 224) // 2
            im = im.crop((left, top, left + 224, top + 224))
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out, axis=0)


def compute_gram_signals_from_gram(gram: np.ndarray) -> Dict[str, float]:
    """Compute the five GeoPhys geometric trajectory signals from a ``[T, T]`` Gram matrix.

    Exact upstream arithmetic from ``ChristianInterno/GeoPhys/geophys/signals.py``.
    """
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Expected square [T, T] Gram matrix, got shape {g.shape}")
    if g.shape[0] < GEOPHYS_MIN_FRAMES:
        raise ValueError(
            f"GeoPhys requires at least {GEOPHYS_MIN_FRAMES} frames, got {g.shape[0]}"
        )

    gv = g[1:, 1:] - g[1:, :-1] - g[:-1, 1:] + g[:-1, :-1]
    sq = np.diagonal(gv).copy()  # [T-1] squared step norms
    dot = np.diagonal(gv, offset=1).copy()  # [T-2] consecutive step inner products
    s = np.sqrt(np.clip(sq, 0.0, None))  # [T-1] step speeds
    cos = dot / (s[:-1] * s[1:] + GEOPHYS_EPS)
    ang = np.arccos(np.clip(cos, -1.0 + 1e-7, 1.0 - 1e-7))  # [T-2] turning angles
    a2 = sq[1:] - 2.0 * dot + sq[:-1]  # [T-2] squared acceleration
    an = np.sqrt(np.clip(a2, 0.0, None))

    curv = float(np.nanmean(ang))
    angcons = float(np.nanstd(ang))
    speedcv = float(np.nanstd(s) / (np.nanmean(s) + GEOPHYS_EPS))
    accel = float(np.nanmean(a2))
    prederr = float(np.nanmean(an / (s[:-1] + GEOPHYS_EPS)))
    return {
        "curv": curv,
        "angcons": angcons,
        "speedcv": speedcv,
        "accel": accel,
        "prederr": prederr,
    }


def compute_gram_signals(features: np.ndarray) -> Dict[str, float]:
    """Compute the five GeoPhys geometric signals from frame features ``[T, D]``."""
    z = np.asarray(features, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"Expected [T, D] feature matrix, got shape {z.shape}")
    if z.shape[0] < GEOPHYS_MIN_FRAMES:
        raise ValueError(
            f"GeoPhys requires at least {GEOPHYS_MIN_FRAMES} frames, got {z.shape[0]}"
        )
    gram = z @ z.T
    return compute_gram_signals_from_gram(gram)


def midrank_percentiles(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Exact mid-rank percentiles in ``[0, 1]`` for each column of ``values`` vs ``reference``.

    Matches ``ChristianInterno/GeoPhys/geophys/score.py:percentiles``:
    ``(searchsorted(r, x, 'left') + searchsorted(r, x, 'right')) / (2 * len(r))``.
    """
    x = np.asarray(values, dtype=np.float64)
    r_mat = np.asarray(reference, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if r_mat.ndim == 1:
        r_mat = r_mat[None, :]
    if x.shape[1] != r_mat.shape[1]:
        raise ValueError(
            f"Feature column mismatch: values has {x.shape[1]}, reference has {r_mat.shape[1]}"
        )

    out = np.full(x.shape, np.nan, dtype=np.float64)
    for k in range(x.shape[1]):
        col_r = r_mat[:, k]
        col_r = col_r[np.isfinite(col_r)]
        if col_r.size == 0:
            continue
        r_sorted = np.sort(col_r)
        col_x = x[:, k]
        finite_mask = np.isfinite(col_x)
        if not np.any(finite_mask):
            continue
        left = np.searchsorted(r_sorted, col_x[finite_mask], side="left")
        right = np.searchsorted(r_sorted, col_x[finite_mask], side="right")
        out[finite_mask, k] = (left + right) / (2.0 * float(r_sorted.size))
    return out


def compute_anomaly_scores(
    values: np.ndarray,
    reference: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(anomaly_scores [N], per_signal_percentiles [N, 5])``."""
    pcts = midrank_percentiles(values, reference)
    anomalies = np.full((pcts.shape[0],), np.nan, dtype=np.float64)
    for i in range(pcts.shape[0]):
        finite = pcts[i][np.isfinite(pcts[i])]
        if finite.size > 0:
            anomalies[i] = float(np.mean(finite))
    return anomalies, pcts


def signals_dict_to_vector(signals: Dict[str, float]) -> np.ndarray:
    """Convert canonical 5-signal dict to ``[5]`` float64 vector."""
    return np.asarray([float(signals[k]) for k in GEOPHYS_SIGNAL_KEYS], dtype=np.float64)


@dataclass(frozen=True)
class CalibrationPoolEntry:
    """One immutable video entry stored in a GeoPhys calibration pool."""

    entry_id: str
    content_fingerprint: str
    signals: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "content_fingerprint": self.content_fingerprint,
            "signals": {k: float(self.signals[k]) for k in GEOPHYS_SIGNAL_KEYS},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationPoolEntry":
        raw_sig = data["signals"]
        sigs = {k: float(raw_sig[k]) for k in GEOPHYS_SIGNAL_KEYS}
        if any(not math.isfinite(v) for v in sigs.values()):
            raise CalibrationMismatchError(
                f"Non-finite calibration signal in entry {data.get('entry_id')!r}"
            )
        return cls(
            entry_id=str(data["entry_id"]),
            content_fingerprint=str(data["content_fingerprint"]),
            signals=sigs,
        )


@dataclass(frozen=True)
class GeoPhysCalibrationPool:
    """Immutable external calibration pool with SHA-256 fingerprint and cached signals."""

    encoder_config: Dict[str, Any]
    encoder_signature: str
    pool_fingerprint: str
    entries: Tuple[CalibrationPoolEntry, ...]
    schema_version: int = GEOPHYS_POOL_SCHEMA_VERSION
    source_description: str = ""

    @staticmethod
    def compute_pool_fingerprint(
        encoder_signature: str,
        entries: Sequence[CalibrationPoolEntry],
    ) -> str:
        manifest = sorted(
            ((e.entry_id, e.content_fingerprint) for e in entries),
            key=lambda pair: (pair[0], pair[1]),
        )
        return _sha256_json(
            {
                "schema_version": GEOPHYS_POOL_SCHEMA_VERSION,
                "encoder_signature": encoder_signature,
                "entries": manifest,
            }
        )

    @classmethod
    def build(
        cls,
        entries: Sequence[CalibrationPoolEntry],
        encoder_config: Dict[str, Any],
        *,
        source_description: str = "",
    ) -> "GeoPhysCalibrationPool":
        if not entries:
            raise CalibrationMismatchError("Calibration pool must contain at least 1 valid entry")
        ordered = tuple(sorted(entries, key=lambda e: (e.entry_id, e.content_fingerprint)))
        enc_sig = compute_encoder_signature(encoder_config)
        pool_fp = cls.compute_pool_fingerprint(enc_sig, ordered)
        return cls(
            encoder_config=dict(encoder_config),
            encoder_signature=enc_sig,
            pool_fingerprint=pool_fp,
            entries=ordered,
            schema_version=GEOPHYS_POOL_SCHEMA_VERSION,
            source_description=source_description,
        )

    def verify_integrity(self) -> None:
        if int(self.schema_version) != GEOPHYS_POOL_SCHEMA_VERSION:
            raise CalibrationMismatchError(
                f"Unsupported calibration pool schema_version={self.schema_version}"
            )
        if not self.entries:
            raise CalibrationMismatchError("Calibration pool has 0 entries")
        expected_enc = compute_encoder_signature(self.encoder_config)
        if self.encoder_signature != expected_enc:
            raise CalibrationMismatchError(
                f"Calibration pool encoder_signature tampered: "
                f"{self.encoder_signature} != {expected_enc}"
            )
        expected_fp = self.compute_pool_fingerprint(self.encoder_signature, self.entries)
        if self.pool_fingerprint != expected_fp:
            raise CalibrationMismatchError(
                f"Calibration pool fingerprint mismatch: "
                f"{self.pool_fingerprint} != {expected_fp}"
            )

    def verify_compatible(self, encoder_config: Dict[str, Any]) -> None:
        self.verify_integrity()
        active_sig = compute_encoder_signature(encoder_config)
        if self.encoder_signature != active_sig:
            raise CalibrationMismatchError(
                "GeoPhys calibration pool encoder mismatch: "
                f"pool={self.encoder_config} ({self.encoder_signature[:12]}) != "
                f"active={encoder_config} ({active_sig[:12]}). "
                "Create a separate calibration pool for each encoder/layer/preprocessing variant."
            )

    def signal_matrix(self) -> np.ndarray:
        return np.stack([signals_dict_to_vector(e.signals) for e in self.entries], axis=0)

    def content_fingerprints(self) -> set[str]:
        return {e.content_fingerprint for e in self.entries}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "encoder_config": dict(self.encoder_config),
            "encoder_signature": self.encoder_signature,
            "pool_fingerprint": self.pool_fingerprint,
            "pool_size": len(self.entries),
            "source_description": self.source_description,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeoPhysCalibrationPool":
        entries = tuple(CalibrationPoolEntry.from_dict(e) for e in data["entries"])
        pool = cls(
            encoder_config=dict(data["encoder_config"]),
            encoder_signature=str(data["encoder_signature"]),
            pool_fingerprint=str(data["pool_fingerprint"]),
            entries=entries,
            schema_version=int(data.get("schema_version", GEOPHYS_POOL_SCHEMA_VERSION)),
            source_description=str(data.get("source_description", "")),
        )
        pool.verify_integrity()
        return pool

    def save(self, path: Union[str, Path]) -> Path:
        self.verify_integrity()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(dest)
        return dest

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GeoPhysCalibrationPool":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass
class GeoPhysCompareResult:
    """Structured result of ``GeoPhysModule.compare(a, b)``."""

    sample_a_id: str
    sample_b_id: str
    score_a: float
    score_b: float
    winner: str  # "a" | "b" | "tie" (lower anomaly wins)
    plausible_id: Optional[str]
    implausible_id: Optional[str]
    margin: float
    confidence: float
    calibration_source: str
    encoder_signature: str
    pool_fingerprint: Optional[str]
    signals_a: Dict[str, float]
    signals_b: Dict[str, float]
    percentiles_a: Dict[str, float]
    percentiles_b: Dict[str, float]


@dataclass
class GeoPhysPickResult:
    """Structured result of ``GeoPhysModule.pick(candidates)``."""

    winner_index: int
    winner_id: str
    tied_indices: List[int]
    scores: List[Optional[float]]
    ranking: List[int]
    calibration_source: str
    encoder_signature: str
    pool_fingerprint: Optional[str]
    group_size: int
    signals: List[Optional[Dict[str, float]]]
    percentiles: List[Optional[Dict[str, float]]]


def _resolve_precision(requested: str, device: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    req = str(requested or "auto").lower()
    if req not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported GeoPhys dtype: {requested!r}")
    if not str(device).startswith("cuda"):
        return ("float32" if req == "auto" else req), None
    try:
        import torch

        cap = torch.cuda.get_device_capability(torch.device(device))
    except Exception:
        cap = None
    if req == "auto":
        if cap is not None and cap[0] < 8:
            return "float16", cap
        return "bfloat16", cap
    return req, cap


def _list_pool_videos(pool_path: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    if isinstance(pool_path, (str, Path)):
        p = Path(pool_path)
        if p.is_dir():
            found = [
                f
                for f in sorted(p.rglob("*"))
                if f.is_file() and f.suffix.lower() in GEOPHYS_VIDEO_EXTS
            ]
            return found
        if p.is_file():
            return [p]
        raise FileNotFoundError(f"Calibration pool path does not exist: {p}")
    return [Path(x) for x in pool_path]


def _sample_id(sample: Sample, fallback_idx: int = 0) -> str:
    cid = sample.metadata.get("candidate_id") if isinstance(sample.metadata, dict) else None
    if cid is not None:
        return str(cid)
    return str(sample.path) if sample.path is not None else f"sample_{fallback_idx}"


def _sample_key(sample: Sample) -> str:
    return str(sample.path) if sample.path is not None else "__unknown__"


class GeoPhysModule(PipelineModule):
    """GeoPhys latent-trajectory physical plausibility evaluator.

    Computes 5 raw trajectory features (curvature, angular consistency, speed
    variation, acceleration, linear-prediction error) plus calibrated
    ``geophys_anomaly`` (lower = more physically plausible).

    Supports explicit ``rate``, ``compare``, and ``pick`` operation modes,
    immutable external calibration pools with SHA-256 fingerprints and feature
    caches, exact mid-rank percentiles, and versioned DINOv3 / DINOv2 backbones.
    """

    name = "geophys"
    description = (
        "GeoPhys latent-trajectory physical plausibility (5 geometric signals + "
        "calibrated mid-rank anomaly across rate/compare/pick)"
    )
    input_type = "video"
    cohort_policy = "replay"
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    borrowed_config_keys = ("encoder_fn", "calibration_pool")
    implementation_status = "implemented"
    implementation_notes = (
        "Implements the 5 GeoPhys Gram-trajectory signals with mid-rank calibration "
        "against immutable external pools and versioned DINOv3/DINOv2 frame encoders."
    )
    implementation_review = (
        "Offline unit/contract tests and pretrained GPU inference verified."
    )
    provenance = {fname: "published" for fname in _GEOPHYS_ALL_FIELDS}
    metric_groups = {fname: "motion" for fname in _GEOPHYS_ALL_FIELDS}
    metric_info = {
        "geophys_curvature": (
            "GeoPhys mean turning-angle curvature of DINO frame trajectory (radians, lower=smoother)"
        ),
        "geophys_angular_consistency": (
            "GeoPhys turning-angle std along DINO frame trajectory (radians, lower=more consistent)"
        ),
        "geophys_speed_variation": (
            "GeoPhys step-speed coefficient of variation along DINO trajectory (lower=steadier)"
        ),
        "geophys_acceleration": (
            "GeoPhys mean squared acceleration along DINO trajectory (lower=smoother)"
        ),
        "geophys_prediction_error": (
            "GeoPhys mean normalized linear-prediction residual (lower=more predictable)"
        ),
        "geophys_anomaly": (
            "GeoPhys mean of 5 mid-rank percentiles vs calibration pool (0-1, 0.5=typical, lower=better)"
        ),
    }
    sources = {
        fname: f"GeoPhys (arXiv:2606.20707) — {GEOPHYS_PAPER_URL}"
        for fname in _GEOPHYS_ALL_FIELDS
    }
    models = [
        {
            "id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "type": "huggingface",
            "task": "GeoPhys official frozen frame encoder (block 18, gated)",
            "notes": "Gated HuggingFace repo; fails closed without token — never silently substituted.",
        },
        {
            "id": "facebook/dinov2-large",
            "type": "huggingface",
            "task": "GeoPhys open frozen frame encoder (block 12, upstream READOUT['dinov2'])",
        },
        {
            "id": "facebook/dinov2-base",
            "type": "huggingface",
            "task": "GeoPhys lightweight open frame encoder (block 6, adapted calibration)",
        },
    ]

    default_config: Dict[str, Any] = {
        "mode": "rate",  # "rate" | "compare" | "pick"
        "encoder_variant": "dinov3_vitl16",  # "dinov3_vitl16" | "dinov2_vitl14" | "dinov2_vitb14"
        "model_id": None,
        "readout_layer": None,
        "num_special_tokens": None,
        "preprocessing": "direct",  # "direct" | "hf"
        "max_frames": GEOPHYS_TMAX,
        "frame_batch_size": 16,
        "device": "auto",
        "dtype": "auto",
        "models_dir": "models",
        # Calibration pool controls
        "calibration_pool": None,  # Optional[GeoPhysCalibrationPool] (in-memory)
        "calibration_pool_path": None,  # Optional[str|Path|Sequence[Path]] video pool
        "calibration_cache_path": None,  # Optional[str|Path] immutable JSON feature cache
        "expected_pool_fingerprint": None,  # Optional[str] pin exact pool SHA-256
        "allow_batch_calibration": False,  # Strict default: rate requires external pool
        "warn_on_pool_overlap": True,  # Flag if eval sample appears in calibration pool
        "tie_tolerance": 1e-9,
        # Test/injection hook: callable(frames_rgb_uint8_T_H_W_3) -> features [T, D]
        "encoder_fn": None,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.mode = str(self.config.get("mode", "rate")).lower()
        if self.mode not in ("rate", "compare", "pick"):
            raise ValueError(
                f"Unsupported GeoPhys mode={self.mode!r}. Expected 'rate', 'compare', or 'pick'."
            )

        self.encoder_variant = str(self.config.get("encoder_variant", "dinov3_vitl16"))
        self.encoder_config = build_encoder_config(
            self.encoder_variant,
            model_id=self.config.get("model_id"),
            readout_layer=self.config.get("readout_layer"),
            num_special_tokens=self.config.get("num_special_tokens"),
            preprocessing=str(self.config.get("preprocessing", "direct")),
            max_frames=int(self.config.get("max_frames", GEOPHYS_TMAX)),
        )
        self.encoder_signature = compute_encoder_signature(self.encoder_config)
        self.frame_batch_size = max(1, int(self.config.get("frame_batch_size", 16)))
        self.device_pref = str(self.config.get("device", "auto"))
        self.dtype_pref = str(self.config.get("dtype", "auto"))
        self.models_dir = str(self.config.get("models_dir", "models"))

        self.calibration_pool_path = self.config.get("calibration_pool_path")
        self.calibration_cache_path = self.config.get("calibration_cache_path")
        self.expected_pool_fingerprint = self.config.get("expected_pool_fingerprint")
        self.allow_batch_calibration = bool(self.config.get("allow_batch_calibration", False))
        self.warn_on_pool_overlap = bool(self.config.get("warn_on_pool_overlap", True))
        self.tie_tolerance = float(self.config.get("tie_tolerance", 1e-9))

        self._encoder_fn: Optional[Callable[[np.ndarray], np.ndarray]] = self.config.get(
            "encoder_fn"
        )
        self._pool: Optional[GeoPhysCalibrationPool] = None
        self._pool_matrix: Optional[np.ndarray] = None
        self._pool_fingerprints: set[str] = set()
        self._pool_cache_hit: Optional[bool] = None
        self._calibration_error: Optional[str] = None

        self._model: Any = None
        self._mean: Any = None
        self._std: Any = None
        self._device: str = "cpu"
        self._precision: str = "float32"
        self._cuda_cap: Optional[Tuple[int, int]] = None
        self._ml_available: bool = False
        self._backend: Optional[str] = None

        # Per-run state for post_process (in-group compare/pick or opt-in batch rate)
        self._pending_samples: List[Tuple[Sample, Dict[str, float], Dict[str, Any]]] = []
        # Ephemeral lookup for direct InMemoryMedia passed to rate()/compare()/pick()
        self._direct_in_memory: Dict[Path, InMemoryMedia] = {}

        # Validate any in-memory calibration pool passed at construction time.
        initial_pool = self.config.get("calibration_pool")
        if initial_pool is not None:
            self.set_calibration_pool(initial_pool)
        if (
            self._pool is not None
            or self.calibration_pool_path is not None
            or self.calibration_cache_path is not None
        ):
            self.cohort_policy = "independent"
        if self._encoder_fn is None and self.variant_provenance != "published":
            self.provenance = {fname: self.variant_provenance for fname in _GEOPHYS_ALL_FIELDS}
            self.deviations = {
                fname: (
                    f"Uses {self.encoder_variant} ({self.encoder_config['model_id']}, "
                    f"layer {self.encoder_config['readout_layer']}) instead of the published "
                    "DINOv3/DINOv2-L reference configuration."
                )
                for fname in _GEOPHYS_ALL_FIELDS
            }

    @property
    def variant_provenance(self) -> str:
        spec = GEOPHYS_ENCODER_VARIANTS[self.encoder_variant]
        if (
            self._encoder_fn is None
            and self.encoder_config["model_id"] == spec["model_id"]
            and self.encoder_config["readout_layer"] == spec["readout_layer"]
            and self.encoder_config["num_special_tokens"] == spec["num_special_tokens"]
        ):
            return str(spec["provenance"])
        return "adapted"

    @property
    def calibration_pool(self) -> Optional[GeoPhysCalibrationPool]:
        return self._pool

    def set_calibration_pool(
        self,
        pool: Union[GeoPhysCalibrationPool, Dict[str, Any]],
    ) -> GeoPhysCalibrationPool:
        """Validate and bind an immutable calibration pool to this module."""
        obj = (
            pool
            if isinstance(pool, GeoPhysCalibrationPool)
            else GeoPhysCalibrationPool.from_dict(pool)
        )
        obj.verify_compatible(self.encoder_config)
        if (
            self.expected_pool_fingerprint is not None
            and obj.pool_fingerprint != str(self.expected_pool_fingerprint)
        ):
            raise CalibrationMismatchError(
                f"Calibration pool fingerprint {obj.pool_fingerprint} != "
                f"expected {self.expected_pool_fingerprint}"
            )
        self._pool = obj
        self._pool_matrix = obj.signal_matrix()
        self._pool_fingerprints = obj.content_fingerprints()
        self._calibration_error = None
        self.cohort_policy = "independent"
        return obj

    def on_mount(self) -> None:
        if self._encoder_fn is not None:
            self.setup()
            self._mounted = True
            return
        super().on_mount()

    def setup(self) -> None:
        """Load the frozen DINO encoder and resolve/verify any external calibration pool."""
        self._pending_samples = []
        self._calibration_error = None

        # Inject encoder_fn bypasses torch/HF loading (offline deterministic unit tests).
        if self._encoder_fn is not None:
            self._device = "cpu"
            self._precision = "float32"
            self._ml_available = True
            self._backend = f"geophys:injected:{self.encoder_variant}"
            self._prepare_calibration_pool()
            return

        if self.test_mode:
            logger.info("Test mode active; skipping GeoPhys model download/load.")
            self._ml_available = False
            self._backend = None
            return

        try:
            import torch
            from transformers import AutoModel
            from ayase.config import resolve_model_path

            if self.device_pref == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = self.device_pref
            self._precision, self._cuda_cap = _resolve_precision(self.dtype_pref, self._device)

            model_id = self.encoder_config["model_id"]
            resolved = resolve_model_path(model_id, self.models_dir)
            try:
                model = AutoModel.from_pretrained(resolved, local_files_only=True)
            except Exception:
                model = AutoModel.from_pretrained(resolved)

            model = model.eval().to(self._device)
            self._model = model
            self._mean = torch.tensor(
                [0.485, 0.456, 0.406], dtype=torch.float32, device=self._device
            ).view(1, 3, 1, 1)
            self._std = torch.tensor(
                [0.229, 0.224, 0.225], dtype=torch.float32, device=self._device
            ).view(1, 3, 1, 1)
            self._ml_available = True
            self._backend = (
                f"geophys:{self.encoder_variant}:L{self.encoder_config['readout_layer']}:"
                f"{self.encoder_config['preprocessing']}:{self._precision}"
            )
        except Exception as exc:
            msg = str(exc)
            if self.encoder_variant == "dinov3_vitl16" and (
                "gated" in msg.lower() or "401" in msg or "restricted" in msg.lower()
            ):
                logger.warning(
                    "GeoPhys encoder 'dinov3_vitl16' (%s) is unavailable/gated: %s. "
                    "Provide HuggingFace access or switch explicitly to "
                    "encoder_variant='dinov2_vitl14' with its own calibration pool "
                    "(never silently substituting encoders).",
                    self.encoder_config["model_id"],
                    exc,
                )
            else:
                logger.warning("GeoPhys setup failed: %s", exc)
            self._model = None
            self._ml_available = False
            self._backend = None
            return

        self._prepare_calibration_pool()

    def on_execute(self) -> None:
        self._pending_samples = []
        self._direct_in_memory.clear()

    def reset_cohort(self) -> None:
        self._pending_samples = []
        self._direct_in_memory.clear()

    def on_dispose(self) -> None:
        self._pending_samples = []
        self._direct_in_memory.clear()
        self._model = None
        self._mean = None
        self._std = None
        self._ml_available = False
        self._backend = None
        super().on_dispose()

    def _default_cache_path_for_pool(self, pool_root: Path) -> Path:
        base = pool_root if pool_root.is_dir() else pool_root.parent
        return base / f".geophys_calibration_{self.encoder_signature[:12]}.json"

    def _prepare_calibration_pool(self) -> None:
        """Load, verify, or build the external immutable calibration pool if configured."""
        if self._pool is not None:
            self._pool.verify_compatible(self.encoder_config)
            self._pool_cache_hit = True
            return

        cache_path: Optional[Path] = (
            Path(self.calibration_cache_path) if self.calibration_cache_path else None
        )
        pool_videos: Optional[List[Path]] = None
        pool_root: Optional[Path] = None

        if self.calibration_pool_path is not None:
            pool_videos = _list_pool_videos(self.calibration_pool_path)
            if isinstance(self.calibration_pool_path, (str, Path)):
                pool_root = Path(self.calibration_pool_path)
                if cache_path is None:
                    cache_path = self._default_cache_path_for_pool(pool_root)

        if cache_path is not None and cache_path.is_file():
            loaded = GeoPhysCalibrationPool.load(cache_path)
            loaded.verify_compatible(self.encoder_config)
            if (
                self.expected_pool_fingerprint is not None
                and loaded.pool_fingerprint != str(self.expected_pool_fingerprint)
            ):
                raise CalibrationMismatchError(
                    f"Cached calibration pool fingerprint {loaded.pool_fingerprint} != "
                    f"expected {self.expected_pool_fingerprint}"
                )
            if pool_videos is not None:
                live_manifest = sorted(
                    (
                        (
                            (
                                v.relative_to(pool_root).as_posix()
                                if (pool_root is not None and pool_root.is_dir())
                                else v.name
                            ),
                            compute_file_fingerprint(v),
                        )
                        for v in pool_videos
                    ),
                    key=lambda pair: (pair[0], pair[1]),
                )
                live_fp = _sha256_json(
                    {
                        "schema_version": GEOPHYS_POOL_SCHEMA_VERSION,
                        "encoder_signature": self.encoder_signature,
                        "entries": live_manifest,
                    }
                )
                if live_fp != loaded.pool_fingerprint:
                    raise CalibrationMismatchError(
                        "Calibration pool directory changed relative to immutable cache: "
                        f"live={live_fp[:12]} != cached={loaded.pool_fingerprint[:12]}. "
                        "Use a new cache path or restore the immutable calibration pool."
                    )
            self.set_calibration_pool(loaded)
            self._pool_cache_hit = True
            return

        if pool_videos is not None:
            if not pool_videos:
                raise CalibrationMismatchError(
                    f"No video files found in calibration_pool_path={self.calibration_pool_path!r}"
                )
            entries: List[CalibrationPoolEntry] = []
            for vpath in pool_videos:
                entry_id = (
                    vpath.relative_to(pool_root).as_posix()
                    if (pool_root is not None and pool_root.is_dir())
                    else vpath.name
                )
                fp = compute_file_fingerprint(vpath)
                s = Sample(path=vpath, is_video=True)
                sigs, _ = self._extract_sample_signals(s)
                if sigs is None:
                    logger.warning(
                        "Skipping calibration pool video %s (fewer than %d valid frames).",
                        vpath,
                        GEOPHYS_MIN_FRAMES,
                    )
                    continue
                entries.append(
                    CalibrationPoolEntry(
                        entry_id=entry_id,
                        content_fingerprint=fp,
                        signals=sigs,
                    )
                )
            built = GeoPhysCalibrationPool.build(
                entries,
                self.encoder_config,
                source_description=str(self.calibration_pool_path),
            )
            self.set_calibration_pool(built)
            self._pool_cache_hit = False
            if cache_path is not None:
                built.save(cache_path)
            return

        if cache_path is not None and not cache_path.is_file():
            raise FileNotFoundError(
                f"GeoPhys calibration_cache_path does not exist: {cache_path}"
            )

    def _decode_frames(self, sample: Sample) -> Tuple[List[np.ndarray], int]:
        """Decode RGB frames from in-memory media or video file and apply TMAX sampling."""
        max_f = int(self.encoder_config["max_frames"])

        if is_in_memory_path(sample.path):
            media = self._direct_in_memory.get(sample.path)
            if media is None and self.pipeline is not None:
                media = self.pipeline._memory_input(sample.path)
            if media is None:
                from ayase.runtime import current_pipeline

                cur_pipe = current_pipeline()
                if cur_pipe is not None:
                    media = cur_pipe._memory_input(sample.path)
            if media is None:
                raise ValueError("In-memory media handle unavailable")
            arr = np.asarray(media.frames)
            if arr.ndim == 3:
                arr = arr[None, ...]
            if arr.ndim != 4 or arr.shape[-1] != 3:
                raise ValueError(f"Expected [T,H,W,3] RGB array, got {arr.shape}")
            raw_list = [np.ascontiguousarray(arr[i], dtype=np.uint8) for i in range(arr.shape[0])]
            return sample_video_frames(raw_list, max_frames=max_f), len(raw_list)

        import cv2

        cap = cv2.VideoCapture(str(sample.path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {sample.path}")
        raw_frames: List[np.ndarray] = []
        try:
            while cap.isOpened():
                ok, bgr = cap.read()
                if not ok:
                    break
                raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return sample_video_frames(raw_frames, max_frames=max_f), len(raw_frames)

    def _encode_frames(self, prepped_rgb: np.ndarray) -> np.ndarray:
        """Encode ``[T, 224, 224, 3]`` RGB frames into mean-pooled patch features ``[T, D]``."""
        if self._encoder_fn is not None:
            feats = np.asarray(self._encoder_fn(prepped_rgb), dtype=np.float64)
            if feats.ndim != 2 or feats.shape[0] != prepped_rgb.shape[0]:
                raise ValueError(
                    f"encoder_fn returned shape {feats.shape}, expected ({prepped_rgb.shape[0]}, D)"
                )
            return feats

        import torch

        layer_idx = int(self.encoder_config["readout_layer"])
        nsp = int(self.encoder_config["num_special_tokens"])
        use_amp = self._device.startswith("cuda") and self._precision in ("float16", "bfloat16")
        amp_dtype = torch.float16 if self._precision == "float16" else torch.bfloat16

        chunks: List[np.ndarray] = []
        total = int(prepped_rgb.shape[0])
        with torch.inference_mode():
            for start in range(0, total, self.frame_batch_size):
                batch_np = prepped_rgb[start : start + self.frame_batch_size]
                x = (
                    torch.from_numpy(np.ascontiguousarray(batch_np))
                    .permute(0, 3, 1, 2)
                    .float()
                    .to(self._device, non_blocking=True)
                    / 255.0
                )
                x = (x - self._mean) / self._std
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        hs = self._model(x, output_hidden_states=True).hidden_states
                else:
                    hs = self._model(x, output_hidden_states=True).hidden_states
                if layer_idx >= len(hs):
                    raise ValueError(
                        f"readout_layer={layer_idx} out of range for model with "
                        f"{len(hs) - 1} transformer blocks"
                    )
                h = hs[layer_idx].float()
                if h.shape[1] <= nsp:
                    raise ValueError(
                        f"Token count {h.shape[1]} <= num_special_tokens={nsp}"
                    )
                pat = h[:, nsp:, :]
                pooled = pat.mean(dim=1).double().cpu().numpy()
                chunks.append(pooled)
        return np.concatenate(chunks, axis=0)

    def _extract_sample_signals(
        self, sample: Sample
    ) -> Tuple[Optional[Dict[str, float]], Dict[str, Any]]:
        t0 = time.perf_counter()
        sampled, n_decoded = self._decode_frames(sample)
        t_decode = time.perf_counter() - t0

        diag: Dict[str, Any] = {
            "num_frames_decoded": int(n_decoded),
            "num_frames_used": int(len(sampled)),
            "timings_sec": {"decode": round(t_decode, 6), "encode": 0.0, "signals": 0.0, "total": 0.0},
        }
        if len(sampled) < GEOPHYS_MIN_FRAMES:
            diag["timings_sec"]["total"] = round(time.perf_counter() - t0, 6)
            return None, diag

        t1 = time.perf_counter()
        prepped = preprocess_frames(sampled, prep=self.encoder_config["preprocessing"])
        feats = self._encode_frames(prepped)
        t_encode = time.perf_counter() - t1

        t2 = time.perf_counter()
        sigs = compute_gram_signals(feats)
        t_sig = time.perf_counter() - t2

        diag["timings_sec"] = {
            "decode": round(t_decode, 6),
            "encode": round(t_encode, 6),
            "signals": round(t_sig, 6),
            "total": round(time.perf_counter() - t0, 6),
        }
        return sigs, diag

    def _apply_raw_signals(self, sample: Sample, sigs: Dict[str, float]) -> None:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        prov = self.variant_provenance if self._encoder_fn is None else None
        for sig_key, field_name in GEOPHYS_SIGNAL_TO_FIELD.items():
            val = float(sigs[sig_key])
            setattr(sample.quality_metrics, field_name, val if math.isfinite(val) else None)
            if prov is not None and prov != "published":
                sample.quality_metrics.metric_provenance[field_name] = prov

    def _check_pool_overlap(self, sample: Sample) -> bool:
        if (
            not self.warn_on_pool_overlap
            or self._pool is None
            or sample.path is None
            or is_in_memory_path(sample.path)
        ):
            return False
        try:
            p = Path(sample.path)
            if p.is_file():
                return compute_file_fingerprint(p) in self._pool_fingerprints
        except Exception:
            pass
        return False

    def _emit_sidecar(
        self,
        sample: Sample,
        *,
        status: str,
        operation_mode: str,
        calibration_source: str,
        diag: Dict[str, Any],
        raw_signals: Optional[Dict[str, float]],
        signal_percentiles: Optional[Dict[str, float]],
        anomaly: Optional[float],
        group_size: int = 1,
        pool_overlap: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "schema_version": GEOPHYS_SCHEMA_VERSION,
            "status": status,
            "operation_mode": operation_mode,
            "calibration_source": calibration_source,
            "encoder_config": dict(self.encoder_config),
            "encoder_signature": self.encoder_signature,
            "variant_provenance": self.variant_provenance,
            "backend": self._backend,
            "pool_fingerprint": self._pool.pool_fingerprint if self._pool is not None else None,
            "pool_size": len(self._pool.entries) if self._pool is not None else 0,
            "pool_cache_hit": self._pool_cache_hit,
            "pool_overlap_warning": bool(pool_overlap),
            "group_size": int(group_size),
            "num_frames_decoded": diag.get("num_frames_decoded", 0),
            "num_frames_used": diag.get("num_frames_used", 0),
            "raw_signals": (
                {k: round(float(v), 8) for k, v in raw_signals.items()}
                if raw_signals is not None
                else None
            ),
            "signal_percentiles": (
                {k: round(float(v), 8) for k, v in signal_percentiles.items()}
                if signal_percentiles is not None
                else None
            ),
            "geophys_anomaly": round(float(anomaly), 8) if anomaly is not None else None,
            "timings_sec": diag.get("timings_sec", {}),
        }
        if extra:
            payload.update(extra)

        summary: Dict[str, Any] = {
            "status": status,
            "operation_mode": operation_mode,
            "calibration_source": calibration_source,
            "encoder_variant": self.encoder_variant,
            "geophys_anomaly": round(float(anomaly), 6) if anomaly is not None else None,
        }
        if self.pipeline is None:
            return
        self.pipeline.record_sidecar(
            sample,
            self.name,
            payload,
            summary=summary,
            coverage=1.0 if status == "ok" else 0.0,
            schema_version=GEOPHYS_SCHEMA_VERSION,
        )

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available:
            return sample
        if not sample.is_video:
            return sample

        try:
            sigs, diag = self._extract_sample_signals(sample)
        except Exception as exc:
            logger.warning("GeoPhys failed on %s: %s", sample.path, exc)
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"GeoPhys extraction failed: {exc}",
                    details={"module": self.name, "mode": self.mode},
                )
            )
            self._emit_sidecar(
                sample,
                status="error",
                operation_mode=self.mode,
                calibration_source="none",
                diag={"num_frames_decoded": 0, "num_frames_used": 0, "timings_sec": {}},
                raw_signals=None,
                signal_percentiles=None,
                anomaly=None,
                extra={"error": str(exc)},
            )
            return sample

        if sigs is None:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"GeoPhys skipped: fewer than {GEOPHYS_MIN_FRAMES} frames "
                        f"(got {diag.get('num_frames_used', 0)})."
                    ),
                    details={"module": self.name, "mode": self.mode},
                )
            )
            self._emit_sidecar(
                sample,
                status="too_few_frames",
                operation_mode=self.mode,
                calibration_source="none",
                diag=diag,
                raw_signals=None,
                signal_percentiles=None,
                anomaly=None,
            )
            return sample

        self._apply_raw_signals(sample, sigs)

        # External immutable calibration pool: score immediately & independently of neighbors.
        if self._pool is not None and self._pool_matrix is not None:
            overlap = self._check_pool_overlap(sample)
            if overlap:
                sample.validation_issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        message=(
                            "GeoPhys evaluation sample matches an entry inside the external "
                            "calibration pool; keep calibration pools disjoint from eval data."
                        ),
                        details={
                            "module": self.name,
                            "pool_fingerprint": self._pool.pool_fingerprint,
                        },
                    )
                )
            vec = signals_dict_to_vector(sigs)[None, :]
            anomalies, pcts = compute_anomaly_scores(vec, self._pool_matrix)
            anomaly = float(anomalies[0]) if math.isfinite(anomalies[0]) else None
            pct_map = {
                k: float(pcts[0, j])
                for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)
                if math.isfinite(pcts[0, j])
            }
            if sample.quality_metrics is not None:
                sample.quality_metrics.geophys_anomaly = anomaly
            self._emit_sidecar(
                sample,
                status="ok" if anomaly is not None else "error",
                operation_mode=self.mode,
                calibration_source="external_pool",
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=pct_map,
                anomaly=anomaly,
                group_size=1,
                pool_overlap=overlap,
            )
            return sample

        # No external pool: defer relative calibration to post_process (compare/pick/batch)
        # or reject single-sample rate explicitly.
        self._pending_samples.append((sample, sigs, diag))
        if self.mode == "rate" and not self.allow_batch_calibration:
            if sample.quality_metrics is not None:
                sample.quality_metrics.geophys_anomaly = None
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=(
                        "GeoPhys rate rejected relative geophys_anomaly: external immutable "
                        "calibration pool is required (5 raw trajectory features were preserved)."
                    ),
                    details={"module": self.name, "mode": self.mode},
                )
            )
            self._emit_sidecar(
                sample,
                status="missing_calibration_pool",
                operation_mode="rate",
                calibration_source="missing_calibration_pool",
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=None,
                anomaly=None,
                group_size=1,
            )
        return sample

    def post_process(self, all_samples: List[Sample]) -> None:
        """Finalize in-group relative calibration for ``compare``/``pick`` or opt-in batch ``rate``."""
        if not self._ml_available or self._pool is not None:
            self._pending_samples = []
            return
        if not self._pending_samples:
            return

        pending = list(self._pending_samples)
        self._pending_samples = []

        # Strict rate mode already rejected & emitted sidecars in process().
        if self.mode == "rate" and not self.allow_batch_calibration:
            return

        n = len(pending)
        if n < 2:
            sample, sigs, diag = pending[0]
            if sample.quality_metrics is not None:
                sample.quality_metrics.geophys_anomaly = None
            reason = (
                "GeoPhys rate rejected relative geophys_anomaly for a single sample without an "
                "external calibration pool."
                if self.mode == "rate"
                else f"GeoPhys {self.mode} requires at least 2 valid videos without an external pool."
            )
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=reason,
                    details={"module": self.name, "mode": self.mode, "group_size": n},
                )
            )
            self._emit_sidecar(
                sample,
                status=(
                    "missing_calibration_pool"
                    if self.mode == "rate"
                    else "insufficient_candidates"
                ),
                operation_mode=self.mode,
                calibration_source="missing_calibration_pool",
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=None,
                anomaly=None,
                group_size=n,
            )
            return

        mat = np.stack([signals_dict_to_vector(sigs) for _, sigs, _ in pending], axis=0)
        anomalies, pcts = compute_anomaly_scores(mat, mat)
        cal_source = "in_group" if self.mode in ("compare", "pick") else "in_batch_relative"

        for idx, (sample, sigs, diag) in enumerate(pending):
            anomaly = float(anomalies[idx]) if math.isfinite(anomalies[idx]) else None
            pct_map = {
                k: float(pcts[idx, j])
                for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)
                if math.isfinite(pcts[idx, j])
            }
            if sample.quality_metrics is not None:
                sample.quality_metrics.geophys_anomaly = anomaly
            self._emit_sidecar(
                sample,
                status="ok" if anomaly is not None else "error",
                operation_mode=self.mode,
                calibration_source=cal_source,
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=pct_map,
                anomaly=anomaly,
                group_size=n,
            )

    # ------------------------------------------------------------------
    # Explicit high-level APIs separating rate, compare, and pick
    # ------------------------------------------------------------------

    def _ensure_ready(self) -> None:
        if not self._ml_available:
            self.setup()
        if not self._ml_available:
            raise RuntimeError(
                f"GeoPhys encoder {self.encoder_variant!r} is not available (setup failed)."
            )

    def _as_sample(self, item: Union[Sample, InMemoryMedia, str, Path]) -> Sample:
        if isinstance(item, InMemoryMedia):
            sample = item.to_sample()
            self._direct_in_memory[sample.path] = item
            return sample
        if isinstance(item, Sample):
            return item
        return Sample(path=Path(item), is_video=True)

    def _resolve_pool_override(
        self,
        calibration_pool: Optional[GeoPhysCalibrationPool],
    ) -> Optional[GeoPhysCalibrationPool]:
        if calibration_pool is not None:
            calibration_pool.verify_compatible(self.encoder_config)
            return calibration_pool
        return self._pool

    def rate(
        self,
        samples: Sequence[Union[Sample, InMemoryMedia, str, Path]],
        *,
        calibration_pool: Optional[GeoPhysCalibrationPool] = None,
        allow_batch_calibration: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Rate videos on physical anomaly (lower = better).

        Always rejects a single video when no external immutable calibration
        pool is provided.
        """
        self._ensure_ready()
        pool = self._resolve_pool_override(calibration_pool)
        allow_batch = (
            self.allow_batch_calibration
            if allow_batch_calibration is None
            else bool(allow_batch_calibration)
        )
        prev_mem = self._direct_in_memory
        self._direct_in_memory = dict(prev_mem)
        try:
            return self._rate_impl(samples, pool=pool, allow_batch=allow_batch)
        finally:
            self._direct_in_memory = prev_mem

    def _rate_impl(
        self,
        samples: Sequence[Union[Sample, InMemoryMedia, str, Path]],
        *,
        pool: Optional[GeoPhysCalibrationPool],
        allow_batch: bool,
    ) -> List[Dict[str, Any]]:
        items = [self._as_sample(x) for x in samples]
        if pool is None:
            if len(items) < 2:
                raise ValueError(
                    "GeoPhys rate rejects single-video relative scoring without an external "
                    "immutable calibration pool."
                )
            if not allow_batch:
                raise ValueError(
                    "GeoPhys rate requires an external immutable calibration pool "
                    "(pass calibration_pool=... or opt in via allow_batch_calibration=True)."
                )

        extracted: List[Tuple[Sample, Optional[Dict[str, float]], Dict[str, Any]]] = []
        for s in items:
            sigs, diag = self._extract_sample_signals(s)
            if sigs is not None:
                self._apply_raw_signals(s, sigs)
            extracted.append((s, sigs, diag))

        valid_indices = [i for i, (_, sigs, _) in enumerate(extracted) if sigs is not None]
        if not valid_indices:
            return [
                {
                    "sample_id": _sample_id(s, i),
                    "status": "too_few_frames",
                    "operation_mode": "rate",
                    "calibration_source": "external_pool" if pool is not None else "in_batch_relative",
                    "encoder_signature": self.encoder_signature,
                    "pool_fingerprint": pool.pool_fingerprint if pool is not None else None,
                    "geophys_anomaly": None,
                    "raw_signals": None,
                    "signal_percentiles": None,
                }
                for i, (s, _, _) in enumerate(extracted)
            ]

        if pool is None and len(valid_indices) < 2:
            raise ValueError(
                "GeoPhys rate requires at least 2 valid videos when no external pool is provided."
            )

        x_mat = np.stack(
            [signals_dict_to_vector(extracted[i][1]) for i in valid_indices],  # type: ignore[arg-type]
            axis=0,
        )
        ref_mat = pool.signal_matrix() if pool is not None else x_mat
        cal_source = "external_pool" if pool is not None else "in_batch_relative"
        anomalies, pcts = compute_anomaly_scores(x_mat, ref_mat)

        valid_pos = {orig_i: pos for pos, orig_i in enumerate(valid_indices)}
        results: List[Dict[str, Any]] = []
        for i, (s, sigs, diag) in enumerate(extracted):
            if i not in valid_pos:
                results.append(
                    {
                        "sample_id": _sample_id(s, i),
                        "status": "too_few_frames",
                        "operation_mode": "rate",
                        "calibration_source": cal_source,
                        "encoder_signature": self.encoder_signature,
                        "pool_fingerprint": pool.pool_fingerprint if pool is not None else None,
                        "geophys_anomaly": None,
                        "raw_signals": None,
                        "signal_percentiles": None,
                    }
                )
                continue
            pos = valid_pos[i]
            anom = float(anomalies[pos]) if math.isfinite(anomalies[pos]) else None
            pct_map = {
                k: float(pcts[pos, j])
                for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)
                if math.isfinite(pcts[pos, j])
            }
            if s.quality_metrics is not None:
                s.quality_metrics.geophys_anomaly = anom
            self._emit_sidecar(
                s,
                status="ok",
                operation_mode="rate",
                calibration_source=cal_source,
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=pct_map,
                anomaly=anom,
                group_size=len(valid_indices) if pool is None else 1,
            )
            results.append(
                {
                    "sample_id": _sample_id(s, i),
                    "status": "ok",
                    "operation_mode": "rate",
                    "calibration_source": cal_source,
                    "encoder_signature": self.encoder_signature,
                    "pool_fingerprint": pool.pool_fingerprint if pool is not None else None,
                    "geophys_anomaly": anom,
                    "raw_signals": dict(sigs) if sigs is not None else None,
                    "signal_percentiles": pct_map,
                }
            )
        return results

    def compare(
        self,
        sample_a: Union[Sample, InMemoryMedia, str, Path],
        sample_b: Union[Sample, InMemoryMedia, str, Path],
        *,
        calibration_pool: Optional[GeoPhysCalibrationPool] = None,
    ) -> GeoPhysCompareResult:
        """Compare two videos; lower ``geophys_anomaly`` is more physically plausible."""
        self._ensure_ready()
        pool = self._resolve_pool_override(calibration_pool)
        prev_mem = self._direct_in_memory
        self._direct_in_memory = dict(prev_mem)
        try:
            return self._compare_impl(sample_a, sample_b, pool=pool)
        finally:
            self._direct_in_memory = prev_mem

    def _compare_impl(
        self,
        sample_a: Union[Sample, InMemoryMedia, str, Path],
        sample_b: Union[Sample, InMemoryMedia, str, Path],
        *,
        pool: Optional[GeoPhysCalibrationPool],
    ) -> GeoPhysCompareResult:
        sa = self._as_sample(sample_a)
        sb = self._as_sample(sample_b)

        sigs_a, diag_a = self._extract_sample_signals(sa)
        sigs_b, diag_b = self._extract_sample_signals(sb)
        if sigs_a is None or sigs_b is None:
            raise ValueError(
                f"GeoPhys compare requires at least {GEOPHYS_MIN_FRAMES} frames in both videos."
            )

        self._apply_raw_signals(sa, sigs_a)
        self._apply_raw_signals(sb, sigs_b)

        x_mat = np.stack([signals_dict_to_vector(sigs_a), signals_dict_to_vector(sigs_b)], axis=0)
        ref_mat = pool.signal_matrix() if pool is not None else x_mat
        cal_source = "external_pool" if pool is not None else "in_group_pair"
        anomalies, pcts = compute_anomaly_scores(x_mat, ref_mat)

        score_a = float(anomalies[0])
        score_b = float(anomalies[1])
        pct_a = {k: float(pcts[0, j]) for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)}
        pct_b = {k: float(pcts[1, j]) for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)}
        if sa.quality_metrics is not None:
            sa.quality_metrics.geophys_anomaly = score_a
        if sb.quality_metrics is not None:
            sb.quality_metrics.geophys_anomaly = score_b

        id_a = _sample_id(sa, 0)
        id_b = _sample_id(sb, 1)
        diff = score_b - score_a  # >0 => A has lower anomaly (more plausible)
        if abs(diff) <= self.tie_tolerance:
            winner = "tie"
            plausible_id = None
            implausible_id = None
            confidence = 0.0
        elif diff > 0:
            winner = "a"
            plausible_id = id_a
            implausible_id = id_b
            confidence = float(min(1.0, abs(diff)))
        else:
            winner = "b"
            plausible_id = id_b
            implausible_id = id_a
            confidence = float(min(1.0, abs(diff)))

        for s, sigs, diag, pct_map, sc in (
            (sa, sigs_a, diag_a, pct_a, score_a),
            (sb, sigs_b, diag_b, pct_b, score_b),
        ):
            self._emit_sidecar(
                s,
                status="ok",
                operation_mode="compare",
                calibration_source=cal_source,
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=pct_map,
                anomaly=sc,
                group_size=2,
                extra={"compare_winner": winner, "compare_margin": round(abs(diff), 8)},
            )

        return GeoPhysCompareResult(
            sample_a_id=id_a,
            sample_b_id=id_b,
            score_a=score_a,
            score_b=score_b,
            winner=winner,
            plausible_id=plausible_id,
            implausible_id=implausible_id,
            margin=float(abs(diff)),
            confidence=confidence,
            calibration_source=cal_source,
            encoder_signature=self.encoder_signature,
            pool_fingerprint=pool.pool_fingerprint if pool is not None else None,
            signals_a=sigs_a,
            signals_b=sigs_b,
            percentiles_a=pct_a,
            percentiles_b=pct_b,
        )

    def pick(
        self,
        candidates: Sequence[Union[Sample, InMemoryMedia, str, Path]],
        *,
        calibration_pool: Optional[GeoPhysCalibrationPool] = None,
    ) -> GeoPhysPickResult:
        """Select the most physically plausible candidate (lowest ``geophys_anomaly``)."""
        self._ensure_ready()
        pool = self._resolve_pool_override(calibration_pool)
        prev_mem = self._direct_in_memory
        self._direct_in_memory = dict(prev_mem)
        try:
            return self._pick_impl(candidates, pool=pool)
        finally:
            self._direct_in_memory = prev_mem

    def _pick_impl(
        self,
        candidates: Sequence[Union[Sample, InMemoryMedia, str, Path]],
        *,
        pool: Optional[GeoPhysCalibrationPool],
    ) -> GeoPhysPickResult:
        items = [self._as_sample(c) for c in candidates]
        if len(items) < 2:
            raise ValueError("GeoPhys pick requires at least 2 candidates.")

        extracted: List[Tuple[Sample, Optional[Dict[str, float]], Dict[str, Any]]] = []
        for s in items:
            sigs, diag = self._extract_sample_signals(s)
            if sigs is not None:
                self._apply_raw_signals(s, sigs)
            extracted.append((s, sigs, diag))

        valid_indices = [i for i, (_, sigs, _) in enumerate(extracted) if sigs is not None]
        if pool is None and len(valid_indices) < 2:
            raise ValueError(
                f"GeoPhys pick requires at least 2 valid candidates (with >= {GEOPHYS_MIN_FRAMES} frames)."
            )
        if not valid_indices:
            raise ValueError("GeoPhys pick received 0 valid candidates.")

        x_mat = np.stack(
            [signals_dict_to_vector(extracted[i][1]) for i in valid_indices],  # type: ignore[arg-type]
            axis=0,
        )
        ref_mat = pool.signal_matrix() if pool is not None else x_mat
        cal_source = "external_pool" if pool is not None else "in_group"
        anomalies, pcts = compute_anomaly_scores(x_mat, ref_mat)

        scores: List[Optional[float]] = [None] * len(items)
        signals_out: List[Optional[Dict[str, float]]] = [None] * len(items)
        pcts_out: List[Optional[Dict[str, float]]] = [None] * len(items)

        for pos, orig_i in enumerate(valid_indices):
            s, sigs, diag = extracted[orig_i]
            sc = float(anomalies[pos]) if math.isfinite(anomalies[pos]) else None
            pct_map = {
                k: float(pcts[pos, j])
                for j, k in enumerate(GEOPHYS_SIGNAL_KEYS)
                if math.isfinite(pcts[pos, j])
            }
            scores[orig_i] = sc
            signals_out[orig_i] = sigs
            pcts_out[orig_i] = pct_map
            if s.quality_metrics is not None:
                s.quality_metrics.geophys_anomaly = sc

        scored_indices = [i for i, sc in enumerate(scores) if sc is not None]
        ranking = sorted(scored_indices, key=lambda i: (float(scores[i]), i))  # type: ignore[arg-type]
        best_score = float(scores[ranking[0]])  # type: ignore[arg-type]
        tied_indices = [
            i for i in ranking if abs(float(scores[i]) - best_score) <= self.tie_tolerance  # type: ignore[arg-type]
        ]
        winner_idx = ranking[0]
        winner_id = _sample_id(items[winner_idx], winner_idx)

        for pos, orig_i in enumerate(valid_indices):
            s, sigs, diag = extracted[orig_i]
            self._emit_sidecar(
                s,
                status="ok",
                operation_mode="pick",
                calibration_source=cal_source,
                diag=diag,
                raw_signals=sigs,
                signal_percentiles=pcts_out[orig_i],
                anomaly=scores[orig_i],
                group_size=len(valid_indices),
                extra={
                    "pick_rank": int(ranking.index(orig_i) + 1),
                    "pick_winner_id": winner_id,
                    "pick_is_tied_winner": orig_i in tied_indices,
                },
            )

        return GeoPhysPickResult(
            winner_index=winner_idx,
            winner_id=winner_id,
            tied_indices=tied_indices,
            scores=scores,
            ranking=ranking,
            calibration_source=cal_source,
            encoder_signature=self.encoder_signature,
            pool_fingerprint=pool.pool_fingerprint if pool is not None else None,
            group_size=len(valid_indices),
            signals=signals_out,
            percentiles=pcts_out,
        )
