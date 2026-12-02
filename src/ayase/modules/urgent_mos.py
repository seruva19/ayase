"""Predict enhanced speech absolute MOS with the released URGENT-MOS checkpoint."""

import logging
import math

from ayase.audio import load_audio
from ayase.config import download_hf_snapshot
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "urgent-challenge/urgent-mos-f1c1m5dcorpus"
_REVISION = "3b7037122bdec18bcc83b48266d71e29e8e63ca0"


class UrgentMOSModule(PipelineModule):
    name = "urgent_mos"
    description = "URGENT-MOS absolute category rating for enhanced speech"
    default_config = {"device": "auto"}
    input_type = "audio"
    implementation_status = "implemented"
    models = [{"id": _MODEL, "type": "huggingface", "revision": _REVISION,
               "task": "Enhanced speech absolute MOS"}]
    metric_info = {"urgent_mos_score": "Predicted enhanced speech absolute MOS (1–5)"}
    metric_groups = {"urgent_mos_score": "audio"}
    provenance = "published"
    sources = {"*": "https://github.com/vvwangvv/URGENT-MOS"}
    implementation_notes = 'URGENT-MOS absolute category rating for enhanced speech.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'

    def __init__(self, config=None):
        super().__init__(config)
        self._predict = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from functools import partial

            from urgent_mos import infer, load_model_from_checkpoint

            from ayase.runtime import resolve_torch_device

            device = resolve_torch_device(self.config["device"])
            root = download_hf_snapshot(
                _MODEL, self.config.get("models_dir", "models"),
                revision=_REVISION, allow_patterns=["model.pt"],
            )
            model = load_model_from_checkpoint(str(root / "model.pt"), device=str(device))
            self._predict = partial(infer, model, num_workers=0)
        except Exception as exc:
            logger.warning("URGENT-MOS setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if self._predict is None:
            return sample
        try:
            waveform = load_audio(sample.path, target_sr=16000, mono=True)
            if waveform is None or not len(waveform):
                return sample
            result = self._predict([waveform], sample_rate=16000)
            score = float(result[0]["mos_overall"])
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.urgent_mos_score = max(1.0, min(5.0, score))
        except Exception as exc:
            logger.warning("URGENT-MOS could not score %s: %s", sample.path, exc)
        return sample
