"""Evaluate infographic data, layout, and typography with a local judge and OCR."""

import json
import logging
import re
from collections import Counter
from decimal import Decimal

from ayase.models import QualityMetrics
from ayase.modules.wise_score import _LocalImageJudgeModule

logger = logging.getLogger(__name__)
_NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w.])")


def _numeric_tokens(text):
    return [
        (Decimal(token.rstrip("%").replace(",", "").replace("−", "-")), token.endswith("%"))
        for token in _NUMBER.findall(text)
    ]


def _value_recall(expected, recognized):
    required = Counter(_numeric_tokens(expected))
    if not required:
        return None
    satisfied = sum((required & Counter(_numeric_tokens(recognized))).values())
    return satisfied / sum(required.values())


def _ratings(text):
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError("Expected infographic ratings")
    scores = tuple(document[key] for key in ("data", "layout", "typography"))
    if any(type(score) not in (int, float) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Expected infographic ratings in [0, 1]")
    return scores


class InfographicEvalModule(_LocalImageJudgeModule):
    name = "infographic_eval"
    description = "Infographic data accuracy, layout, and typography with numeric OCR"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "BizGenEval https://github.com/microsoft/BizGenEval; "
                    "IGenBench https://arxiv.org/abs/2601.04498; "
                    "ChartAnno https://arxiv.org/abs/2608.03464; "
                    "GraphicDesignBench https://arxiv.org/abs/2604.04192"}
    implementation_notes = 'Infographic data accuracy, layout, and typography with numeric OCR.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Evaluates infographic data accuracy, layout, and typography with a local VLM judge and OCR rather than proprietary API judges.'}
    default_config = {**_LocalImageJudgeModule.default_config, "expected_values": None}
    models = [*_LocalImageJudgeModule.models,
              {"id": "paddleocr", "type": "pip_package", "task": "Numeric label recognition"}]
    metric_info = {
        "infographic_data_accuracy": "Visual data accuracy bounded by OCR recall when values are supplied",
        "infographic_layout_score": "Logical grouping, axes and layout rating (0–1)",
        "infographic_typography_score": "Legibility and typography rating (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "text")

    def __init__(self, config=None):
        super().__init__(config)
        self._ocr_module = None

    def setup(self):
        super().setup()
        if self.test_mode:
            return
        from ayase.modules.ocr_fidelity import OCRFidelityModule

        self._ocr_module = OCRFidelityModule(self.config)
        self._ocr_module.setup()

    def _recognize(self, image):
        if self._ocr_module is None or not self._ocr_module._ocr_available:
            return None
        import numpy as np

        adapter = self._ocr_module
        frame = np.asarray(image)[:, :, ::-1].copy()
        if adapter._ocr_api == "v3":
            result = adapter._ocr.predict(frame)
            return " ".join(result[0].get("rec_texts", ())) if result else ""
        result = adapter._ocr.ocr(frame, cls=True)
        return " ".join(line[1][0] for line in (result[0] or []) if line) if result else ""

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            from PIL import Image

            with Image.open(sample.path) as source:
                image = source.convert("RGB")
            instruction = self._instruction(sample)
            expected = self.config["expected_values"]
            if isinstance(expected, (list, tuple)):
                expected = " ".join(str(value) for value in expected)
            observed = None
            try:
                observed = self._recognize(image)
            except Exception as exc:
                logger.warning("Infographic OCR failed for %s: %s", sample.path, exc)
            numeric = _value_recall(str(expected), observed) if expected is not None and observed is not None else None
            response = self._ask(image, (
                "Check the infographic for correct numbers, axis labels and visual encoding, "
                "logical layout, and readable typography. Compare it with the requested data "
                "where provided. Return only JSON with data, layout, typography ratings in [0,1]. "
                f"Instruction: {json.dumps(instruction)}. Expected values: {json.dumps(expected, default=str)}. "
                f"OCR observation: {json.dumps(observed[:4000] if observed else None)}."
            ), 384)
            if response is None:
                return sample
            data, layout, typography = _ratings(response)
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.infographic_data_accuracy = min(data, numeric) if numeric is not None else data
            metrics.infographic_layout_score = layout
            metrics.infographic_typography_score = typography
        except Exception as exc:
            logger.warning("Infographic evaluation failed for %s: %s", sample.path, exc)
        return sample
