"""Evaluate world-knowledge consistency, realism and aesthetics with a local VLM."""

import json
import logging

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_JUDGE = "Qwen/Qwen2.5-VL-7B-Instruct"
_AXES = ("consistency", "realism", "aesthetic")


def _wise_ratings(text):
    ratings = json.loads(text)
    if not isinstance(ratings, dict) or set(ratings) != set(_AXES):
        raise ValueError("WISE requires ratings for consistency, realism and aesthetic")
    scores = tuple(ratings[axis] for axis in _AXES)
    if any(type(score) not in (int, float) or not 0 <= score <= 2 for score in scores):
        raise ValueError("WISE ratings must be numbers from 0 to 2")
    return scores


def _wiscore(consistency, realism, aesthetic):
    return (0.7 * consistency + 0.2 * realism + 0.1 * aesthetic) / 2


class _LocalImageJudgeModule(PipelineModule):
    default_config = {"instruction": None, "device": "auto"}
    models = [{"id": _JUDGE, "type": "huggingface", "task": "Local image judge"}]

    def __init__(self, config=None):
        super().__init__(config)
        self._judge = None

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.evr_multiref import EVRMultiRefModule

        self._judge = EVRMultiRefModule(self.config)
        self._judge.setup()

    def _instruction(self, sample):
        configured = self.config["instruction"]
        return (configured or (sample.caption.text if sample.caption else "")).strip()

    def _ask(self, image, prompt, tokens):
        if self._judge is None or self._judge._model is None:
            return None
        return self._judge._ask([image], prompt, tokens)


class WISEScoreModule(_LocalImageJudgeModule):
    name = "wise_score"
    description = "World-knowledge image evaluation with legacy WiScore weights"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "WISE https://github.com/PKU-YuanGroup/WISE; https://arxiv.org/abs/2503.07265"}
    implementation_notes = 'World-knowledge image evaluation with legacy WiScore weights.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses local Qwen and the original three-axis WiScore. WISE_Verified uses a "
                       "separate binary protocol."}
    metric_info = {
        "wise_consistency": "World-knowledge consistency rating (0–2)",
        "wise_realism": "Visual realism rating (0–2)",
        "wise_aesthetic": "Aesthetic rating (0–2)",
        "wise_wiscore": "Weighted consistency, realism and aesthetic score (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            from PIL import Image

            instruction = self._instruction(sample)
            if not instruction:
                return sample
            with Image.open(sample.path) as source:
                image = source.convert("RGB")
            response = self._ask(image, (
                "Identify the real-world knowledge needed to interpret the instruction, then "
                "compare it with visible evidence. Independently rate consistency with that "
                "knowledge, visual realism, and aesthetic quality from 0 (poor) to 2 (strong). "
                "Return only a JSON object with keys consistency, realism and aesthetic. "
                f"Instruction: {json.dumps(instruction)}"
            ), 384)
            if response is None:
                return sample
            consistency, realism, aesthetic = _wise_ratings(response)
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.wise_consistency = consistency
            sample.quality_metrics.wise_realism = realism
            sample.quality_metrics.wise_aesthetic = aesthetic
            sample.quality_metrics.wise_wiscore = _wiscore(consistency, realism, aesthetic)
        except Exception as exc:
            logger.warning("WISE scoring failed for %s: %s", sample.path, exc)
        return sample
