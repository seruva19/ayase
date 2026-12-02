"""Measure word error rate from a visual-only AV-HuBERT transcript."""

import logging

from ayase.models import QualityMetrics
from ayase.modules._av_hubert_utils import AVHubertBackend, _LICENSE, _VISUAL, word_error_rate
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class LipReadingWERModule(PipelineModule):
    name = "lip_reading_wer"
    description = "Visual-only word error rate against the expected utterance"
    input_type = "video"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"lip_reading_wer": "AV-HuBERT https://github.com/facebookresearch/av_hubert"}
    implementation_notes = 'Visual-only word error rate against the expected utterance.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Computes word error rate from visual-only AV-HuBERT transcripts against supplied reference captions or transcripts.'}
    models = [{"id": "AV-HuBERT VSR base", "type": "other", "url": _VISUAL,
               "notes": f"Non-commercial research only. {_LICENSE}"}]
    default_config = {"fps": 25, "max_frames": 300, "backend_timeout": 300}
    metric_info = {"lip_reading_wer": "Visual-only word error rate (lower is better, can exceed 1)"}
    metric_groups = {"lip_reading_wer": "face"}

    def __init__(self, config=None):
        super().__init__(config)
        self._avhubert = AVHubertBackend(self.config, "transcript")

    def setup(self):
        if not self.test_mode:
            try:
                self._avhubert.setup()
            except Exception as exc:
                logger.warning("AV-HuBERT VSR setup failed: %s", exc)

    def process(self, sample):
        if not sample.is_video or not sample.caption or not sample.caption.text.strip():
            return sample
        try:
            transcript = self._avhubert.predict(sample.path)
            if isinstance(transcript, str):
                score = word_error_rate(sample.caption.text, transcript)
                if score is not None:
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    sample.quality_metrics.lip_reading_wer = score
        except Exception as exc:
            logger.warning("Lip reading failed for %s: %s", sample.path, exc)
        return sample
