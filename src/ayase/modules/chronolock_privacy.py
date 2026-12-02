"""Audit ChronoLock-style proactive video protection against T2V personalization.

Compares a protected video (``sample.path``) against its clean source video
(``sample.reference_path``) on visual imperceptibility, intra-chunk temporal
perturbation disruption, and inter-chunk boundary discontinuity. Higher scores
indicate stronger imperceptible temporal protection (0–1). This is a
signal-level diagnostic adaptation of ChronoLock (arXiv:2606.21146) that does
not run diffusion model fine-tuning.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)

_EPS = 1e-12


def _read_video_rgb(path: Path, max_frames: int, max_size: int) -> Optional[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            return None
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            if min(h, w) < 4:
                return None
            scale = min(1.0, max_size / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(
                    frame,
                    (max(4, round(w * scale)), max(4, round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 2:
        return None
    return np.stack(frames, axis=0).astype(np.float32) / 255.0


def _chronolock_metrics(
    protected: np.ndarray,
    clean: np.ndarray,
    *,
    chunk_size: int = 8,
    linf_budget: float = 16.0 / 255.0,
    min_energy: float = 1e-4,
) -> Optional[Tuple[float, float, float, float]]:
    """Compute (imperceptibility, temporal_disruption, boundary_discontinuity, protection)."""
    if (
        protected.ndim != 4
        or clean.ndim != 4
        or protected.shape != clean.shape
        or protected.shape[0] < 2
        or protected.shape[-1] != 3
        or not np.isfinite(protected).all()
        or not np.isfinite(clean).all()
    ):
        return None
    if chunk_size < 2 or not math.isfinite(linf_budget) or linf_budget <= 0:
        return None

    delta = protected - clean
    mse = float(np.mean(delta * delta))
    rms = math.sqrt(mse)
    linf = float(np.max(np.abs(delta)))

    if mse <= _EPS:
        return 1.0, 0.0, 0.0, 0.0

    # Visual imperceptibility: combine PSNR (normalized over [20, 45] dB) and L-inf budget adherence.
    psnr = -10.0 * math.log10(max(mse, 1e-10))
    psnr_norm = float(np.clip((psnr - 20.0) / 25.0, 0.0, 1.0))
    linf_norm = float(np.exp(-max(0.0, linf - linf_budget) / max(linf_budget, 1e-6)))
    imperceptibility = float(np.clip(0.5 * (psnr_norm + linf_norm), 0.0, 1.0))

    # Intra-chunk temporal disruption: compare frame-to-frame perturbation changes
    # against total perturbation magnitude (static perturbations score ~0).
    temporal_diff = np.diff(delta, axis=0)  # (T-1, H, W, 3)
    pair_rms = np.sqrt(np.mean(temporal_diff * temporal_diff, axis=(1, 2, 3)))
    temporal_rms = float(np.sqrt(np.mean(temporal_diff * temporal_diff)))
    # For independent or alternating perturbations, temporal_rms / (2 * rms) -> [0.7, 1.0];
    # for purely static perturbations, temporal_rms == 0.
    temporal_ratio = float(np.clip(temporal_rms / max(2.0 * rms, _EPS), 0.0, 1.0))
    # Gate by nonzero perturbation strength so imperceptible 1-LSB rounding noise does not saturate.
    strength_gate = float(1.0 - math.exp(-rms / max(min_energy, 1e-6)))
    temporal_disruption = float(np.clip(temporal_ratio * strength_gate, 0.0, 1.0))

    # Inter-chunk boundary discontinuity: excess transition energy at chunk boundaries
    # t = k * chunk_size (index k*chunk_size - 1 in np.diff) vs within-chunk transitions.
    num_transitions = len(pair_rms)
    boundary_mask = np.zeros(num_transitions, dtype=bool)
    for idx in range(chunk_size - 1, num_transitions, chunk_size):
        boundary_mask[idx] = True

    if boundary_mask.any() and (~boundary_mask).any():
        boundary_mean = float(np.mean(pair_rms[boundary_mask]))
        intra_mean = float(np.mean(pair_rms[~boundary_mask]))
        if boundary_mean <= max(1e-5 * rms, _EPS):
            boundary_discontinuity = 0.0
        else:
            excess = max(0.0, boundary_mean - intra_mean) / (boundary_mean + intra_mean + _EPS)
            # Combine absolute boundary jump presence and excess discontinuity over intra-chunk steps.
            boundary_discontinuity = float(np.clip(excess * 2.0 * strength_gate, 0.0, 1.0))
    else:
        # Clips shorter than chunk_size cannot exhibit inter-chunk boundaries.
        boundary_discontinuity = 0.0

    # Aggregate protection score: requires BOTH imperceptibility and temporal disruption.
    disruption = 0.65 * temporal_disruption + 0.35 * boundary_discontinuity
    protection = float(np.clip(math.sqrt(max(0.0, imperceptibility * disruption)), 0.0, 1.0))
    return imperceptibility, temporal_disruption, boundary_discontinuity, protection


class ChronoLockPrivacyModule(ReferenceBasedModule):
    """Evaluate ChronoLock-style imperceptible temporal protection on video pairs."""

    name = "chronolock_privacy"
    description = "ChronoLock proactive T2V video-protection imperceptibility and temporal disruption"
    input_type = "video +ref"
    implementation_status = "approximate"
    implementation_notes = (
        "Signal-level audit of visual imperceptibility, intra-chunk temporal perturbation "
        "energy, and inter-chunk boundary discontinuity; does not run diffusion personalization."
    )
    provenance = "adapted"
    sources = {"*": "ChronoLock (arXiv:2606.21146): https://arxiv.org/abs/2606.21146"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "*": (
            "Measures perturbation imperceptibility, frame-relative temporal energy, and "
            "inter-chunk boundary mismatch directly on (protected, clean) video pairs "
            "without fine-tuning a T2V diffusion model."
        )
    }
    models = []
    default_config = {
        "max_frames": 64,
        "max_size": 256,
        "chunk_size": 8,
        "linf_budget": 16.0 / 255.0,
        "min_energy": 0.004,
    }
    metric_info = {
        "chronolock_imperceptibility": "Visual imperceptibility of protection vs clean source (0–1, higher=better)",
        "chronolock_temporal_disruption": "Intra-chunk temporal perturbation disruption strength (0–1, higher=stronger)",
        "chronolock_boundary_discontinuity": "Excess inter-chunk boundary discontinuity over within-chunk steps (0–1, higher=stronger)",
        "chronolock_protection_score": "Combined imperceptible temporal protection effectiveness (0–1, higher=better)",
    }
    metric_groups = dict.fromkeys(metric_info, "safety")

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "opencv_numpy"

    def compute_reference_score(self, sample_path: Path, reference_path: Path) -> Optional[float]:
        result = self._score_pair(sample_path, reference_path)
        return result[3] if result is not None else None

    def _score_pair(
        self, protected_path: Path, clean_path: Path
    ) -> Optional[Tuple[float, float, float, float]]:
        import cv2

        max_frames = max(2, int(self.config["max_frames"]))
        max_size = max(16, int(self.config["max_size"]))
        chunk_size = int(self.config["chunk_size"])
        linf_budget = float(self.config["linf_budget"])
        min_energy = float(self.config["min_energy"])

        protected = _read_video_rgb(Path(protected_path), max_frames, max_size)
        clean = _read_video_rgb(Path(clean_path), max_frames, max_size)
        if protected is None or clean is None:
            return None

        count = min(len(protected), len(clean))
        if count < 2:
            return None
        protected, clean = protected[:count], clean[:count]

        if protected.shape[1:3] != clean.shape[1:3]:
            h, w = clean.shape[1:3]
            protected = np.stack(
                [cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) for frame in protected],
                axis=0,
            )

        return _chronolock_metrics(
            protected,
            clean,
            chunk_size=chunk_size,
            linf_budget=linf_budget,
            min_energy=min_energy,
        )

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or sample.reference_path is None:
            return sample
        try:
            result = self._score_pair(sample.path, sample.reference_path)
            if result is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            m = sample.quality_metrics
            (
                m.chronolock_imperceptibility,
                m.chronolock_temporal_disruption,
                m.chronolock_boundary_discontinuity,
                m.chronolock_protection_score,
            ) = result
        except Exception as exc:
            logger.warning("ChronoLock privacy audit failed for %s: %s", sample.path, exc)
        return sample
