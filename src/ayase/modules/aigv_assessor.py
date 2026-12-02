"""Native AIGV-Assessor regression for four AI-generated video dimensions."""

import logging

from ayase._internvl_regression import _STATIC, load_regressor, predict_regression
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_PROJECT = "AIGV-Assessor"
_ROOT = "IntMeGroup/AIGV-Assessor-"
_DIMENSIONS = {
    "static": (_STATIC, "static quality", "good"),
    "temporal": ((_ROOT + "temporal_smoothness", "aad71601887338537d9fdbe96c893cd896044a93"),
                 "temporal smoothness", "good"),
    "dynamic": ((_ROOT + "dynamic_degree", "5e14896fcfa424d6f06b3362e4803618dabdcd44"),
                "motion degree", "fair"),
    "alignment": ((_ROOT + "TV_correspondence", "44e26f31f6f459216ec29b53d115ff73e0328dac"),
                  "correspondence of this video and its prompt", "good"),
}


class AIGVAssessorModule(PipelineModule):
    name = "aigv_assessor"
    description = "AI-generated video quality by dimension using native AIGV-Assessor regressors"
    input_type = "video"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/IntMeGroup/AIGV-Assessor"}
    implementation_notes = 'AI-generated video quality by dimension using native AIGV-Assessor regressors.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses Ayase frame decoding and configurable uniform sampling."}
    default_config = {"subsample": 8, "dimensions": ["static"], "device": "auto"}
    models = [
        {"id": repo, "revision": revision, "type": "huggingface", "task": f"{label} regression"}
        for ((repo, revision), label, _) in _DIMENSIONS.values()
    ]
    metric_groups = {
        "aigv_alignment_est": "alignment", "aigv_dynamic_est": "motion",
        "aigv_static_est": "nr_quality", "aigv_temporal_est": "temporal",
    }
    metric_info = {
        "aigv_static_est": "Native static quality regression score",
        "aigv_temporal_est": "Native temporal smoothness regression score",
        "aigv_dynamic_est": "Native motion degree regression score",
        "aigv_alignment_est": "Native caption correspondence regression score",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._regressors = {}

    @property
    def _ml_available(self):
        return bool(self._regressors)

    def setup(self):
        if self.test_mode:
            return
        configured = self.config["dimensions"]
        if isinstance(configured, str):
            configured = [configured]
        for dimension in dict.fromkeys(configured):
            try:
                checkpoint, _, _ = _DIMENSIONS[dimension]
                self._regressors[dimension] = load_regressor(_PROJECT, checkpoint, self.config)
            except Exception as exc:
                logger.warning("AIGV-Assessor %s setup failed: %s", dimension, exc)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        for dimension, (model, tokenizer) in self._regressors.items():
            try:
                _, label, grade = _DIMENSIONS[dimension]
                if dimension == "alignment":
                    caption = sample.caption.text if sample.caption else None
                    if not caption:
                        continue
                    prompt = f"How would you rate the {label}? prompt: {caption}"
                    answer = f"The correspondence of the video and its prompt is {grade}."
                else:
                    prompt = f"How would you rate the {label} of this video?"
                    answer = f"The {label} of the video is {grade}."
                score = predict_regression(
                    model, tokenizer, sample.path, int(self.config["subsample"]), prompt, answer,
                )
                if score is not None:
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    setattr(sample.quality_metrics, f"aigv_{dimension}_est", score)
            except Exception as exc:
                logger.warning("AIGV-Assessor %s inference failed: %s", dimension, exc)
        return sample

    def on_dispose(self):
        self._regressors.clear()
        super().on_dispose()
