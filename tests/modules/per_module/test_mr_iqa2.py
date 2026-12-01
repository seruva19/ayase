"""Offline tests for the published MR-IQA-2 Actor-3 output contract."""

import pytest

_VALID = '{"reasoning":{"evidence":"Blur on the left sign.","solution":"Sharpen the sign locally."},"rating":"3.25"}'


def test_mr_iqa2_sets_rating_and_reflection(image_sample, monkeypatch):
    from ayase.modules.mr_iqa2 import MRIQA2Module, _PREFIX

    module = MRIQA2Module()
    module._model = object()
    monkeypatch.setattr(module, "_generate", lambda path: _PREFIX + _VALID)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.mr_iqa2_score == 3.25
    assert image_sample.quality_metrics.mr_iqa2_reflection["evidence"] == "Blur on the left sign."


@pytest.mark.parametrize("rating", ['"5.01"', '"3.2"', '3.25', '"0.99"', 'null'])
def test_mr_iqa2_rejects_malformed_rating(rating):
    from ayase.modules.mr_iqa2 import _parse

    with pytest.raises(ValueError):
        _parse(_VALID.replace('"3.25"', rating))


def test_mr_iqa2_test_mode_does_not_mount_backend(image_sample, monkeypatch):
    from ayase.modules import mr_iqa2

    def unexpected(*args, **kwargs):
        pytest.fail("test mode attempted a download")

    monkeypatch.setattr(mr_iqa2, "download_hf_snapshot", unexpected)
    module = mr_iqa2.MRIQA2Module({"test_mode": True})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
