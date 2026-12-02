"""Score video quality with the author-published FineVQ InternVL regressor."""

import logging

from ayase._internvl_regression import _FINEVQ, load_regressor, predict_regression
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class FineVQModule(PipelineModule):
    name = "finevq_raw"
    description = "FineVQ native video quality regression (CVPR 2025)"
    input_type = "video"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/IntMeGroup/FineVQ"}
    implementation_notes = 'FineVQ native video quality regression (CVPR 2025).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses Ayase video decoding and caps the dense motion stream."}
    default_config = {"subsample": 8, "motion_frames": 32, "device": "auto"}
    models = [{"id": _FINEVQ[0], "revision": _FINEVQ[1], "type": "huggingface",
               "task": "FineVQ overall quality regression"}]
    metric_groups = {"finevq_native_score": "nr_quality", "finevq_raw_mean": "nr_quality"}
    metric_info = {
        "finevq_native_score": "Native FineVQ video quality regressor score",
        "finevq_raw_mean": "Compatibility field carrying the native FineVQ regressor score",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._regressor = None

    @property
    def _ml_available(self):
        return self._regressor is not None

    def setup(self):
        if self.test_mode:
            return
        try:
            self._regressor = load_regressor("FineVQ", _FINEVQ, self.config)
        except Exception as exc:
            logger.warning("FineVQ setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self._regressor is None:
            return sample
        try:
            score = predict_regression(
                *self._regressor, sample.path, int(self.config["subsample"]),
                "How would you rate the overall quality of this video?",
                "The overall quality of the video is excellent.",
                motion_frames=max(4, int(self.config["motion_frames"])),
            )
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.finevq_native_score = score
                sample.quality_metrics.finevq_raw_mean = score
        except Exception as exc:
            logger.warning("FineVQ inference failed: %s", exc)
        return sample

    def on_dispose(self):
        self._regressor = None
        super().on_dispose()
