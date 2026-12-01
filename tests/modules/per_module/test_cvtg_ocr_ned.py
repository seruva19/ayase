"""Offline unit tests for optimal OCR region assignment."""

from unittest.mock import Mock

import pytest

from ..conftest import _test_module_basics


def test_cvtg_ocr_ned_basics():
    from ayase.modules.cvtg_ocr_ned import CVTGOCRNEDModule

    _test_module_basics(CVTGOCRNEDModule, "cvtg_ocr_ned")


@pytest.mark.parametrize(
    ("recognized", "expected_scores"),
    [
        (["HELLO", "WORLD"], (1, 1, 1)),
        (["WORLD", "HELLO"], (1, 1, 1)),
        (["WORLD", "HELLA"], (0.5, 0.9, 1)),
        (["HELLO"], (0.5, 0.5, 0.5)),
        ([], (0, 0, 0)),
    ],
)
def test_cvtg_ocr_assigns_regions_and_scores_missing_targets(recognized, expected_scores):
    from ayase.modules.cvtg_ocr_ned import CVTGOCRNEDModule

    result = CVTGOCRNEDModule()._score_regions(["HELLO", "WORLD"], recognized)
    assert result == pytest.approx(expected_scores)


def test_cvtg_ocr_parses_caption_and_handles_missing_expectation(image_sample, monkeypatch):
    from ayase import image
    from ayase.models import CaptionMetadata
    from ayase.modules.cvtg_ocr_ned import CVTGOCRNEDModule

    module = CVTGOCRNEDModule()
    module._ocr = Mock()
    module._ocr_api = "v3"
    module._ocr.predict.return_value = [{"rec_texts": ["WORLD", "HELLO"]}]
    frames = Mock(return_value=[object()])
    monkeypatch.setattr(image, "sample_frames", frames)

    caption = "A sign with no quoted text"
    image_sample.caption = CaptionMetadata(text=caption, length=len(caption))
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    frames.assert_not_called()

    caption = 'Two signs reading "HELLO" and "WORLD"'
    image_sample.caption = CaptionMetadata(text=caption, length=len(caption))
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.cvtg_word_accuracy == 1
    assert image_sample.quality_metrics.cvtg_ned_score == 1
    assert image_sample.quality_metrics.cvtg_region_recall == 1
    module._ocr.predict.assert_called_once()
