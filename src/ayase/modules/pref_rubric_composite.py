"""Combine learned preferences with a prompt-faithfulness gate for images."""

import json
import logging
import math

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _unit(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def _compose(aesthetic, faithfulness):
    if not (_unit(aesthetic) and _unit(faithfulness)):
        raise ValueError("Both scores must be on the unit interval")
    return aesthetic * faithfulness**2


def _rubric_scores(response):
    payload = json.loads(response)
    if not isinstance(payload, list) or not 1 <= len(payload) <= 16:
        return None
    criteria = set()
    passed = 0
    for item in payload:
        if not isinstance(item, dict):
            return None
        criterion = item.get("criterion")
        value = item.get("satisfied")
        if not isinstance(criterion, str) or type(value) is not bool:
            return None
        key = criterion.strip().casefold()
        if not key or len(key) > 400 or key in criteria:
            return None
        criteria.add(key)
        passed += value
    return passed / len(criteria)


class PrefRubricCompositeModule(PipelineModule):
    name = "pref_rubric_composite"
    description = "PickScore preference with a nonlinear prompt-faithfulness gate"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "Preference and Rubric Rewards https://arxiv.org/abs/2610.02967"}
    implementation_notes = 'PickScore preference with a nonlinear prompt-faithfulness gate.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses PickScore and a local rubric judge with a squared faithfulness gate."}
    default_config = {"instruction": None, "device": "auto", "pickscore_anchor": 20.0}
    models = [
        {"id": "yuvalkirstain/PickScore_v1", "type": "huggingface", "task": "Learned preference"},
        {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "type": "huggingface", "task": "Prompt rubric judge"},
    ]
    metric_info = {
        "pref_rubric_aesthetic": "PickScore preference probability against a fixed logit anchor (0–1)",
        "pref_rubric_faithfulness": "Fraction of distinct prompt conditions satisfied (0–1)",
        "pref_rubric_composite_score": "Preference multiplied by squared faithfulness (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")

    def __init__(self, config=None):
        super().__init__(config)
        self._preference = self._judge = None

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.evr_multiref import EVRMultiRefModule
        from ayase.modules.pickscore import PickScoreModule

        self._preference = PickScoreModule(self.config)
        self._preference.setup()
        self._judge = EVRMultiRefModule(self.config)
        self._judge.setup()

    def _aesthetic_score(self, image, instruction):
        if self._preference is None or self._preference._backend != "pickscore":
            return None
        score = self._preference._score_frames([image], instruction)
        if score is None or not math.isfinite(score):
            return None
        anchor = float(self.config["pickscore_anchor"])
        if not math.isfinite(anchor):
            raise ValueError("Preference anchor must be finite")
        return 1 / (1 + math.exp(-max(-60, min(60, score - anchor))))

    def _faithfulness_score(self, image, instruction):
        if self._judge is None or self._judge._model is None:
            return None
        response = self._judge._ask([image], (
            "Assess prompt faithfulness. Enumerate mutually exclusive, collectively exhaustive "
            "visual requirements from the prompt, including requested absences. Evaluate each "
            "condition only once, excluding stylistic preferences the prompt did not specify. "
            "Return only a JSON list of up to 16 objects, each with a string criterion and "
            f"a boolean satisfied. Prompt: {json.dumps(instruction)}"
        ), 768)
        return _rubric_scores(response)

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            from PIL import Image

            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            if not instruction.strip():
                return sample
            with Image.open(sample.path) as opened:
                image = opened.convert("RGB")
            aesthetic = self._aesthetic_score(image, instruction)
            faithfulness = self._faithfulness_score(image, instruction)
            if _unit(aesthetic) and _unit(faithfulness):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                metrics = sample.quality_metrics
                metrics.pref_rubric_aesthetic = aesthetic
                metrics.pref_rubric_faithfulness = faithfulness
                metrics.pref_rubric_composite_score = _compose(aesthetic, faithfulness)
        except Exception as exc:
            logger.warning("Preference rubric scoring failed for %s: %s", sample.path, exc)
        return sample
