"""Score emotional speech quality and affect with the native UTMOST model."""

import logging
import math

from ayase.audio import load_audio
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "sarulab-speech/UTMOST"


class UTMOSTEMOSModule(PipelineModule):
    name = "utmost_emos"
    description = "UTMOST quality, target emotion similarity, and valence/arousal/dominance"
    default_config = {"device": "auto", "target_emotion": None, "model_path": None}
    input_type = "audio"
    implementation_status = "unimplemented"
    requires_external_backend = True
    implementation_notes = "Author implementation integrated. Checkpoints were unreleased at integration."
    models = [{"id": _MODEL, "type": "huggingface", "task": "UTMOST emotional speech assessment"}]
    metric_info = {
        "utmost_qmos": "Speech quality MOS (1–5)",
        "utmost_emos": "Target emotion similarity MOS (1–5)",
        "utmost_valence": "Valence (1–5)",
        "utmost_arousal": "Arousal (1–5)",
        "utmost_dominance": "Dominance (1–5)",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")
    provenance = "published"
    sources = {"*": "https://github.com/sarulab-speech/UTMOST"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from utmost import load

            from ayase.runtime import resolve_torch_device

            self._model = load(
                self.config["model_path"] or _MODEL,
                device=resolve_torch_device(self.config["device"]),
            )
        except Exception as exc:
            logger.warning("UTMOST setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if self._model is None:
            return sample
        try:
            audio = load_audio(sample.path, target_sr=16000, mono=True)
            if audio is None or not len(audio):
                return sample
            prediction = self._model.predict(
                audio, emotion=self.config["target_emotion"], sample_rate=16000,
            )
            scores = tuple(float(prediction[key]) for key in ("qmos", "emos", "valence", "arousal", "dominance"))
            if not all(math.isfinite(value) for value in scores):
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            (metrics.utmost_qmos, metrics.utmost_emos, metrics.utmost_valence,
             metrics.utmost_arousal, metrics.utmost_dominance) = (
                max(1.0, min(5.0, value)) for value in scores
            )
        except Exception as exc:
            logger.warning("UTMOST could not score %s: %s", sample.path, exc)
        return sample
