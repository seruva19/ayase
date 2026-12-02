"""Compare spatial cues in stereo audio and its reference.

This BINAQUAL-inspired adaptation compares ERB-band time and level
differences with spectral agreement. Higher values indicate closer agreement.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ayase.audio import load_audio
from ayase.base_modules import ReferenceBasedModule
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)


class BinaqualModule(ReferenceBasedModule):
    name = "binaqual"
    description = "Full-reference binaural similarity from time, level and spectral cues"
    input_type = "audio +ref"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {"*": "Shariat Panah et al., https://arxiv.org/abs/2505.11915"}
    implementation_notes = 'Full-reference binaural similarity from time, level and spectral cues.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "ITD/ILD and spectral energy similarity in place of published VNSIM"}
    models = []
    default_config = {"sample_rate": 16000, "bands": 16, "max_seconds": 30.0}
    metric_groups = {
        "binaqual_score": "audio",
        "binaqual_itd_sim": "audio",
        "binaqual_ild_sim": "audio",
    }
    metric_info = {
        "binaqual_score": "Mean time, level and spectral similarity (0–1)",
        "binaqual_itd_sim": "Interaural time difference similarity (0–1)",
        "binaqual_ild_sim": "Interaural level difference similarity (0–1)",
    }

    def process(self, sample: Sample) -> Sample:
        if sample.reference_path is None:
            return sample

        try:
            scores = self._score_paths(sample.path, sample.reference_path)
            if scores is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                metrics = sample.quality_metrics
                metrics.binaqual_score, metrics.binaqual_itd_sim, metrics.binaqual_ild_sim = scores
        except Exception as exc:
            logger.warning("Binaural comparison failed for %s: %s", sample.path, exc)
        return sample

    def compute_reference_score(self, sample_path: Path, reference_path: Path) -> Optional[float]:
        scores = self._score_paths(sample_path, reference_path)
        return scores[0] if scores is not None else None

    def _score_paths(self, sample_path: Path, reference_path: Path):
        rate = int(self.config["sample_rate"])
        duration = self.config["max_seconds"]
        sample = load_audio(sample_path, target_sr=rate, mono=False, duration=duration)
        reference = load_audio(reference_path, target_sr=rate, mono=False, duration=duration)
        if sample is None or reference is None:
            return None
        return self._compare(sample, reference, rate)

    def _compare(self, sample: np.ndarray, reference: np.ndarray, rate: int):
        from scipy import signal

        if any(audio.ndim != 2 or audio.shape[1] != 2 for audio in (sample, reference)):
            return None

        length = min(len(sample), len(reference))
        if length < rate // 10 or rate < 1000:
            return None
        sample, reference = sample[:length], reference[:length]
        if not np.isfinite(sample).all() or not np.isfinite(reference).all():
            return None

        # Use equal spacing on the ERB-number scale.
        lower, upper = 80, min(7500, 0.44 * rate)
        erb_bounds = 21.4 * np.log10(1 + 0.00437 * np.array([lower, upper]))
        freqs = np.expm1(np.linspace(*erb_bounds, int(self.config["bands"])) * np.log(10) / 21.4)
        freqs /= 0.00437
        max_lag = max(1, round(0.001 * rate))

        sample_cues, reference_cues = [], []
        for freq in freqs:
            impulse, _ = signal.gammatone(freq, "fir", numtaps=round(0.06 * rate), fs=rate)
            for audio, cues in ((sample, sample_cues), (reference, reference_cues)):
                band = signal.fftconvolve(audio, impulse[:, None], mode="same", axes=0)
                left, right = band.T
                powers = np.mean(band ** 2, axis=0)
                corr = signal.correlate(left, right, mode="full", method="fft")
                local = corr[length - 1 - max_lag:length + max_lag]
                lag = (np.argmax(local) - max_lag) / rate
                ild = 10.0 * np.log10((powers[0] + 1e-12) / (powers[1] + 1e-12))
                cues.append((lag, ild, powers.sum()))

        x, y = np.asarray(sample_cues), np.asarray(reference_cues)
        pooled = np.sqrt(x[:, 2] * y[:, 2])
        if pooled.sum() <= 1e-12:
            return None

        weights = pooled / pooled.sum()
        itd = float(weights @ np.exp(-np.abs(x[:, 0] - y[:, 0]) / 0.0004))
        ild = float(weights @ np.exp(-np.abs(x[:, 1] - y[:, 1]) / 6.0))
        spectrum = float(np.clip(pooled.sum() / np.sqrt(x[:, 2].sum() * y[:, 2].sum()), 0, 1))
        return (itd + ild + spectrum) / 3.0, itd, ild
