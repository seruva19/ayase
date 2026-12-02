"""Compare AV-HuBERT mouth and speech features with negative controls."""

import logging

from ayase.models import QualityMetrics
from ayase.modules._av_hubert_utils import AVHubertBackend, _JOINT, _LICENSE, alignment_scores
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class AVHubertLipSyncModule(PipelineModule):
    name = "av_hubert_lipsync"
    description = "AV-HuBERT aligned similarity and negative-control leakage"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "AV-HuBERT https://arxiv.org/abs/2201.02184"}
    implementation_notes = 'AV-HuBERT aligned similarity and negative-control leakage.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Compares AV-HuBERT mouth and speech representations with negative controls rather than the full upstream benchmark training harness.'}
    default_config = {"max_frames": 300, "backend_timeout": 300, "shift_frames": 8}
    models = [{"id": "AV-HuBERT noise-augmented base", "type": "other", "url": _JOINT,
               "notes": f"Non-commercial research only. {_LICENSE}"}]
    metric_info = {
        "av_hubert_lipsync_score": "Aligned audiovisual cosine mapped to 0–1",
        "av_hubert_lip_leakage": "Highest similarity with silent or shifted audio, lower is better",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._avhubert = AVHubertBackend(self.config, "embeddings")

    def setup(self):
        if not self.test_mode:
            try:
                self._avhubert.setup()
            except Exception as exc:
                logger.warning("AV-HuBERT embedding setup failed: %s", exc)

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            features = self._avhubert.predict(sample.path)
            if features is None:
                return sample
            visual, audio, silence, _ = features
            aligned, leakage = alignment_scores(visual, audio, silence, int(self.config["shift_frames"]))
            if aligned is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.av_hubert_lipsync_score = aligned
                sample.quality_metrics.av_hubert_lip_leakage = leakage
        except Exception as exc:
            logger.warning("AV-HuBERT sync failed for %s: %s", sample.path, exc)
        return sample
