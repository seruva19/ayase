"""Rate image quality with the Q-Insight score-degradation checkpoint."""

import logging

from ayase.models import QualityMetrics
from ayase.modules._image_grpo_iqa import ImageGRPOQualityModule

logger = logging.getLogger(__name__)


class QInsightModule(ImageGRPOQualityModule):
    name = "q_insight"
    description = "Q-Insight no-reference image quality"
    input_type = "both"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "Q-Insight https://arxiv.org/abs/2503.22679"}
    implementation_notes = 'Q-Insight no-reference image quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses deterministic generation and averages image scores on sampled videos."}
    model_id = "ByteDance/Q-Insight"
    revision = "8dc8e4c3c119fe589c1f48143126d7e2be2f19c7"
    subfolder = "score_degradation"
    rating_key = "rating"
    system_prompt = (
        "Analyze image quality within <think>...</think> tags and return the final "
        "answer within <answer>...</answer> tags."
    )
    default_config = {**ImageGRPOQualityModule.default_config, "model_id": model_id}
    prompt = (
        "Rate overall image quality from 1 (very poor) to 5 (excellent) to two decimal places. "
        'Report the final rating as <answer>{"rating": 3.00}</answer>.'
    )
    models = [{"id": model_id, "type": "huggingface", "revision": revision,
               "url": "https://huggingface.co/ByteDance/Q-Insight/tree/main/score_degradation",
               "task": "Q-Insight image quality judge"}]
    metric_info = {"q_insight_score": "Q-Insight image quality rating from 1 to 5"}
    metric_groups = {"q_insight_score": "nr_quality"}

    def process(self, sample):
        try:
            score = self._score_sample(sample)
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.q_insight_score = score
        except Exception as exc:
            logger.warning("Q-Insight failed for %s: %s", sample.path, exc)
        return sample
