"""Rate image quality with VisualQuality-R1, averaging sampled video scores."""

import logging

from ayase.models import QualityMetrics
from ayase.modules._image_grpo_iqa import ImageGRPOQualityModule

logger = logging.getLogger(__name__)


class VisualQualityR1Module(ImageGRPOQualityModule):
    name = "visualquality_r1"
    description = "VisualQuality-R1 no-reference image quality"
    input_type = "both"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "VisualQuality-R1 https://arxiv.org/abs/2505.14460"}
    implementation_notes = 'VisualQuality-R1 no-reference image quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses deterministic generation and averages image scores on sampled videos."}
    model_id = "TianheWu/VisualQuality-R1-7B"
    revision = "12852ce5718dac0d1bd32845d462a6027374ceec"
    default_config = {**ImageGRPOQualityModule.default_config, "model_id": model_id}
    prompt = (
        "Rate the visual quality of this picture from 1 (very poor) to 5 (excellent). "
        "Round to two decimal places. Return only the final score in <answer>...</answer>."
    )
    models = [{"id": model_id, "type": "huggingface", "revision": revision,
               "task": "VisualQuality-R1 image quality judge"}]
    metric_info = {"visualquality_r1_score": "VisualQuality-R1 rating from 1 to 5"}
    metric_groups = {"visualquality_r1_score": "nr_quality"}

    def process(self, sample):
        try:
            score = self._score_sample(sample)
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.visualquality_r1_score = score
        except Exception as exc:
            logger.warning("VisualQuality-R1 failed for %s: %s", sample.path, exc)
        return sample
