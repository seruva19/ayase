"""Score separately requested text regions with local OCR and optimal matching.

Higher is better. A text region is an OCR line or a configured target string.
Videos average the scores of uniformly sampled frames.
"""

import logging
from typing import Optional

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class CVTGOCRNEDModule(PipelineModule):
    name = "cvtg_ocr_ned"
    description = "Multi-region text rendering accuracy and recall"
    input_type = "img/vid +cap"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {"*": "Tai et al., CVTG-2K, https://arxiv.org/abs/2503.23461"}
    implementation_notes = 'Multi-region text rendering accuracy and recall.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Pairs detected OCR lines by text similarity without spatial annotations"}
    default_config = {
        "expected_regions": None,
        "subsample": 8,
        "region_similarity_threshold": 0.5,
        "lang": "en",
        "text_recognition_model_name": None,
    }
    models = [{"id": "paddleocr", "type": "pip_package", "task": "Text detection and recognition"}]
    metric_groups = {
        "cvtg_word_accuracy": "text",
        "cvtg_ned_score": "text",
        "cvtg_region_recall": "text",
    }
    metric_info = {
        "cvtg_word_accuracy": "Matched word accuracy, with missing target words counted as errors",
        "cvtg_ned_score": "Mean normalized edit similarity over expected regions",
        "cvtg_region_recall": "Fraction of expected regions above the match threshold",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._ocr = None
        self._ocr_api = None
        self._backend = None

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            from ayase.modules.ocr_fidelity import OCRFidelityModule
            from ayase.runtime import shared_runtime_resource

            language = self.config["lang"]
            recognition_model = self.config["text_recognition_model_name"]

            def load():
                backend = OCRFidelityModule({
                    "lang": language,
                    "text_recognition_model_name": recognition_model,
                })
                backend.setup()
                return backend._ocr, backend._ocr_api

            self._ocr, self._ocr_api = shared_runtime_resource(
                self, ("cvtg_ocr_ned", language, recognition_model), load
            )
            if self._ocr is not None:
                self._backend = "paddleocr"
        except Exception as exc:
            logger.warning("CVTG OCR setup failed: %s", exc)

    @staticmethod
    def _normalize(text: str) -> str:
        from unicodedata import normalize

        return " ".join(normalize("NFC", text).split())

    def _expected(self, sample: Sample) -> list:
        regions = self.config["expected_regions"]
        if regions is None:
            from ayase.modules.ocr_fidelity import _extract_quoted_text

            return _extract_quoted_text(sample.caption.text) if sample.caption else []
        if isinstance(regions, str):
            return [regions]
        return list(regions)

    def _recognize(self, frame: np.ndarray) -> list:
        if self._ocr_api == "v3":
            results = self._ocr.predict(frame) or []
            return [text for result in results if result for text in (result.get("rec_texts") or []) if text]

        results = self._ocr.ocr(frame, cls=True) or []
        return [line[1][0] for page in results if page for line in page if line and line[1]]

    def _score_regions(self, expected: list, recognized: list) -> Optional[tuple]:
        from scipy.optimize import linear_sum_assignment
        from ayase.modules.ocr_fidelity import _levenshtein_dp, _normalized_edit_distance

        truth = [text for raw in expected if (text := self._normalize(raw))]
        if not truth:
            return None
        predictions = [text for raw in recognized if raw and (text := self._normalize(raw))]
        if not predictions:
            return 0.0, 0.0, 0.0

        distances = np.array([
            [_normalized_edit_distance(ref, pred) for pred in predictions] for ref in truth
        ])
        rows, columns = linear_sum_assignment(distances)
        similarities = 1.0 - distances[rows, columns]
        truth_words = [text.split() for text in truth]
        total_words = sum(map(len, truth_words))
        errors = sum(
            _levenshtein_dp(truth_words[row], predictions[column].split())
            for row, column in zip(rows, columns)
        )
        errors += sum(len(words) for index, words in enumerate(truth_words) if index not in rows)
        return (
            max(0.0, 1.0 - errors / total_words),
            float(similarities.sum() / len(truth)),
            float(np.count_nonzero(similarities >= self.config["region_similarity_threshold"]) / len(truth)),
        )

    def process(self, sample: Sample) -> Sample:
        if self._ocr is None:
            return sample

        try:
            from ayase.image import sample_frames

            expected = self._expected(sample)
            if not any(self._normalize(text) for text in expected):
                return sample

            scores = []
            for frame in sample_frames(sample.path, max_frames=self.config["subsample"], color="bgr"):
                scores.append(self._score_regions(expected, self._recognize(frame)))
            if scores:
                accuracy, similarity, recall = map(float, np.mean(scores, axis=0))
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                metrics = sample.quality_metrics
                metrics.cvtg_word_accuracy = accuracy
                metrics.cvtg_ned_score = similarity
                metrics.cvtg_region_recall = recall
        except Exception as exc:
            logger.warning("CVTG OCR failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._ocr = self._ocr_api = self._backend = None
        super().on_dispose()
