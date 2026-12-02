"""Estimate audiovisual forgery cues with AV-HuBERT and mouth texture flicker."""

import logging

import numpy as np

from ayase.models import QualityMetrics
from ayase.modules._av_hubert_utils import alignment_scores
from ayase.modules.av_hubert_lipsync import AVHubertLipSyncModule

logger = logging.getLogger(__name__)


def _mouth_flicker(mouth):
    import cv2

    values = np.asarray(mouth, dtype=np.float32) / 255
    if values.ndim != 3 or len(values) < 3 or not np.isfinite(values).all():
        return None
    detail = np.stack([frame - cv2.GaussianBlur(frame, (0, 0), 1.2) for frame in values])
    jumps = np.abs(np.diff(detail, axis=0)).mean(axis=(1, 2))
    return float(np.clip(np.quantile(jumps, 0.9) * 8, 0, 1))


class SAVeAVDeepfakeModule(AVHubertLipSyncModule):
    name = "save_av_deepfake"
    description = "SAVe-inspired mouth artifact and cross-modal mismatch score"
    implementation_status = "approximate"
    provenance = {"*": "adapted"}
    sources = {"*": "SAVe https://arxiv.org/abs/2603.25140"}
    implementation_notes = 'SAVe-inspired mouth artifact and cross-modal mismatch score.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses AV-HuBERT alignment and mouth flicker without the trained SAVe branches."}
    metric_info = {"save_av_forgery_score": "Mouth flicker and audiovisual mismatch proxy (0–1, lower is better)"}
    metric_groups = {"save_av_forgery_score": "safety"}

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            features = self._avhubert.predict(sample.path)
            if features is None:
                return sample
            visual, audio, silence, mouth = features
            aligned, control = alignment_scores(visual, audio, silence, int(self.config["shift_frames"]))
            flicker = _mouth_flicker(mouth)
            if aligned is not None and flicker is not None:
                mismatch = max(1 - aligned, (control or 0) - aligned)
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.save_av_forgery_score = (mismatch + flicker) / 2
        except Exception as exc:
            logger.warning("SAVe-style evaluation failed for %s: %s", sample.path, exc)
        return sample
