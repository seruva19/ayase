"""Fit held-out linear probes for spatial cues in multichannel recordings.

Provide non-overlapping labeled windows in sample.metadata["sarl_spatial_labels"].
Each row has start, end, split ("train"/"test"), azimuth_deg or rt60_seconds,
and optionally distance_m. Evaluation uses only the explicit test partition.
"""

import logging
import math

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.modules.savu_spatial_av import _load_channels, _SR, _stereo_cues
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _features(wave):
    absolute_power = np.mean(np.square(wave, dtype=np.float64), axis=0)
    total_power = float(absolute_power.mean())
    if not np.isfinite(total_power) or total_power <= 1e-12:
        return None
    onset, tail = np.array_split(wave, 2)
    decay = float(np.log((np.mean(onset ** 2) + 1e-10) / (np.mean(tail ** 2) + 1e-10)))
    features = [math.log(total_power), decay]
    for channel in range(1, wave.shape[1]):
        first, second = wave[:, 0], wave[:, channel]
        ild, delay = _stereo_cues(first, second)
        correlation = np.mean(first * second) / (np.sqrt(absolute_power[0] * absolute_power[channel]) + 1e-10)
        features.extend((ild, delay, float(correlation)))
    return features


def _probe(rows, label, alpha, circular=False):
    fitted, evaluated = [], []
    for features, record in rows:
        try:
            value = float(record[label])
        except (KeyError, ValueError, TypeError):
            continue
        if math.isfinite(value):
            if record["split"] == "train":
                fitted.append((features, value))
            else:
                evaluated.append((features, value))
    if len(fitted) < 2 or len(evaluated) < (2 if circular else 1):
        return None
    x, y = zip(*fitted)
    xt, yt = zip(*evaluated)
    x, y, xt, yt = map(lambda value: np.asarray(value, dtype=np.float64), (x, y, xt, yt))
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    x, xt = (x - mean) / scale, (xt - mean) / scale
    if circular:
        y = np.stack((np.cos(np.deg2rad(y)), np.sin(np.deg2rad(y))), axis=1)
    intercept = y.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - intercept))
    predicted = xt @ weights + intercept
    if not circular:
        return float(np.mean(np.abs(predicted - yt)))
    angles = np.rad2deg(np.arctan2(predicted[:, 1], predicted[:, 0]))
    center = np.rad2deg(np.angle(np.mean(np.exp(1j * np.deg2rad(yt)))))
    residual = ((angles - yt + 180) % 360) - 180
    variation = ((yt - center + 180) % 360) - 180
    baseline = float(variation @ variation)
    return float(1 - (residual @ residual) / baseline) if baseline > 1e-8 else None


class SARLSpatialProbeModule(PipelineModule):
    name = "sarl_spatial_probe"
    description = "Held-out linear probes of multichannel audio spatial cues"
    input_type = "audio"
    implementation_status = "approximate"
    default_config = {"ridge_alpha": 1.0, "labels": None}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2606.05544"}
    implementation_notes = 'Held-out linear probes of multichannel audio spatial cues.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Transparent interchannel and decay features instead of a fixed pretrained encoder."}
    metric_info = {
        "sarl_azimuth_r2": "Held-out circular azimuth R², which can be negative",
        "sarl_rt60_mae": "Held-out reverberation time mean absolute error in seconds",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def process(self, sample: Sample) -> Sample:
        try:
            labels = sample.metadata.get("sarl_spatial_labels", self.config["labels"])
            if not labels:
                return sample
            waveform = _load_channels(sample.path)
            if waveform is None or waveform.ndim != 2 or waveform.shape[1] < 2:
                return sample
            rows = []
            cursor = 0
            bounds = []
            for label in labels:
                start, end = round(float(label["start"]) * _SR), round(float(label["end"]) * _SR)
                if label["split"] not in ("train", "test") or start < 0 or end > len(waveform) or end - start < 64:
                    raise ValueError("SARL labels require valid nonempty train and test windows")
                bounds.append((start, end, label))
            for start, end, label in sorted(bounds, key=lambda row: row[0]):
                if start < cursor:
                    raise ValueError("SARL windows must not overlap")
                cursor = end
                features = _features(waveform[start:end])
                if features is not None:
                    rows.append((features, label))
            alpha = float(self.config["ridge_alpha"])
            if not math.isfinite(alpha) or alpha <= 0:
                return sample
            azimuth = _probe(rows, "azimuth_deg", alpha, circular=True)
            rt60 = _probe(rows, "rt60_seconds", alpha)
            distance = _probe(rows, "distance_m", alpha)
            if azimuth is not None or rt60 is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.sarl_azimuth_r2 = azimuth
                sample.quality_metrics.sarl_rt60_mae = rt60
            if distance is not None:
                sample.metadata["sarl_distance_mae_m"] = distance
        except Exception as exc:
            logger.warning("SARL spatial probe could not score %s: %s", sample.path, exc)
        return sample
