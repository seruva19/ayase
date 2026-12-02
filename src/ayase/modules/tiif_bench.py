"""Assess long, multi-condition instructions using binary visual verification."""

import json
import logging

from ayase.models import QualityMetrics
from ayase.modules.wise_score import _LocalImageJudgeModule

logger = logging.getLogger(__name__)


def _conditions(text):
    value = json.loads(text)
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError("TIIF expects one to 32 visual conditions")
    if any(not isinstance(item, str) or not 1 <= len(item.strip()) <= 500 for item in value):
        raise ValueError("TIIF conditions must be short text")
    return list(dict.fromkeys(item.strip() for item in value))


class TIIFBenchModule(_LocalImageJudgeModule):
    name = "tiif_bench"
    description = "Local TIIF-style multi-condition instruction following"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "TIIF-Bench https://arxiv.org/abs/2506.02161; OneIG https://arxiv.org/abs/2506.07977"}
    implementation_notes = 'Local TIIF-style multi-condition instruction following.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Judges arbitrary prompts via condition decomposition, "
                       "without benchmark annotations and separate text or style metrics."}
    metric_info = {"tiif_instruction_score": "Fraction of visual requirements verified (0–1)"}
    metric_groups = {"tiif_instruction_score": "alignment"}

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
                "Break the instruction into separate objectively observable image requirements. "
                "Include counts, relations, attributes, exact requested text and style where "
                "specified. Do not invent requirements or evaluate them yet. "
                f"Return only a JSON list of up to 32 strings. Instruction: {json.dumps(instruction)}"
            ), 1024)
            if response is None:
                return sample
            conditions = _conditions(response)
            verdicts = self._ask(image, (
                "Check each condition against the image. Return only a JSON array of booleans "
                "in the same order, true only when the image satisfies the condition. "
                f"Conditions: {json.dumps(conditions)}"
            ), 256)
            if verdicts is None:
                return sample
            verdicts = json.loads(verdicts)
            if (not isinstance(verdicts, list) or len(verdicts) != len(conditions)
                    or any(type(value) is not bool for value in verdicts)):
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.tiif_instruction_score = sum(verdicts) / len(verdicts)
        except Exception as exc:
            logger.warning("TIIF scoring failed for %s: %s", sample.path, exc)
        return sample
