"""Balance decoupled audiovisual quality and alignment rewards."""

import logging
import math

from ayase.models import Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
# Each tuple gives the score at the poor and good calibration endpoints.
_AXES = {
    "video": (("va_judger_visual", 0.0, 1.0), ("dover_technical", 0.0, 1.0)),
    "audio": (("va_judger_audio", 0.0, 1.0), ("urgent_mos_score", 1.0, 5.0)),
    "text_video": (("vabench_t2v", -1.0, 1.0), ("clip_score", -1.0, 1.0),
                   ("va_judger_text_align", 0.0, 1.0)),
    "text_audio": (("vabench_t2a", -1.0, 1.0), ("laion_clap_score", -1.0, 1.0)),
    "sync": (("vabench_av_sync", 0.0, 1.0), ("va_judger_av_sync", 0.0, 1.0),
             ("desync_score", 2.0, 0.0)),
}
_PRIORS = {"video": 0.2, "audio": 0.2, "text_video": 0.125, "text_audio": 0.125, "sync": 0.35}


class ARRAVAggregatorModule(PipelineModule):
    name = "arr_av_aggregator"
    cohort_policy = "rows"
    description = "Adaptive Reward Routing-inspired balanced audiovisual reward"
    input_type = "video"
    implementation_status = "implemented"
    default_config = {"axes": _AXES, "preference_weights": _PRIORS}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2609.37200 · https://arxiv.org/abs/2609.29816"}
    implementation_notes = 'Adaptive Reward Routing-inspired balanced audiovisual reward.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Evaluation-only geometric balancing with fixed modality preference priors."}
    metric_info = {"arr_balanced_av_score": "Preference-weighted geometric mean of calibrated AV axes (0–1)"}
    metric_groups = {"arr_balanced_av_score": "audio"}

    def process(self, sample: Sample) -> Sample:
        metrics = sample.quality_metrics
        if not sample.is_video or metrics is None:
            return sample
        try:
            axes = {}
            priors = self.config["preference_weights"]
            for axis, fields in self.config["axes"].items():
                weight = float(priors.get(axis, 0.0))
                if not math.isfinite(weight) or weight <= 0:
                    continue
                for field, poor, good in fields:
                    value = getattr(metrics, field, None)
                    if value is not None and math.isfinite(value) and poor != good:
                        normalized = (value - poor) / (good - poor)
                        axes[axis] = (max(0.0, min(1.0, normalized)), weight)
                        break
            if len(axes) < 2 or "sync" not in axes:
                return sample
            total = sum(weight for _, weight in axes.values())
            metrics.arr_balanced_av_score = math.prod(value ** (weight / total) for value, weight in axes.values())
        except Exception as exc:
            logger.warning("ARR audiovisual aggregation failed for %s: %s", sample.path, exc)
        return sample

    def post_process(self, all_samples):
        for sample in all_samples:
            self.process(sample)
