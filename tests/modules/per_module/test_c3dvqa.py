"""Contracts for full-reference C3DVQA video scoring."""

from unittest.mock import Mock

import pytest

from ..conftest import _test_module_basics


def test_c3dvqa_basics():
    from ayase.modules.c3dvqa import C3DVQAModule
    _test_module_basics(C3DVQAModule, "c3dvqa")


def test_test_mode_skips_download(monkeypatch):
    from ayase.modules import c3dvqa

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    monkeypatch.setattr(c3dvqa, "download_model_file", Mock(side_effect=AssertionError))
    c3dvqa.C3DVQAModule().setup()
    c3dvqa.download_model_file.assert_not_called()


def test_requires_video_and_reference(video_sample, image_sample):
    from ayase.modules.c3dvqa import C3DVQAModule

    module = C3DVQAModule()
    module._model = object()
    module._score = Mock(side_effect=AssertionError)
    image_sample.reference_path = image_sample.path
    for sample in (video_sample, image_sample):
        assert module.process(sample) is sample
    module._score.assert_not_called()


@pytest.mark.parametrize("value", [7.25, float("nan"), ValueError("invalid video")])
def test_paired_prediction(video_sample, value):
    from ayase.modules.c3dvqa import C3DVQAModule

    module = C3DVQAModule()
    module._model = object()
    module._score = Mock(side_effect=value) if isinstance(value, Exception) else Mock(return_value=value)
    video_sample.reference_path = video_sample.path
    assert module.process(video_sample) is video_sample
    score = video_sample.quality_metrics.c3dvqa_score if video_sample.quality_metrics else None
    assert score == (7.25 if value == 7.25 else None)


def test_centered_patches_preserve_temporal_axis(monkeypatch):
    import numpy as np

    from ayase.modules import c3dvqa

    # A 192 x 208 image yields four overlapping patches after centering.
    luma = np.broadcast_to(np.arange(208, dtype=np.uint8), (3, 192, 208)).copy()
    monkeypatch.setattr(c3dvqa, "_sample_luma", lambda path: (luma, 6, 24.0))
    module = c3dvqa.C3DVQAModule()
    module._device = "cpu"
    patches = []

    def predict(reference, distorted):
        assert reference.shape == distorted.shape == (1, 1, 3, 112, 112)
        patches.append(round(reference[0, 0, 0, 0, 0].item() * 255))
        return distorted.mean()

    module._model = predict
    assert module._score("distorted", "reference") == pytest.approx(luma[:, :, 8:200].mean() / 255)
    assert patches == [8, 88, 8, 88]
