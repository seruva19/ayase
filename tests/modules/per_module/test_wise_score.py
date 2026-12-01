import pytest

from tests.modules.conftest import _test_module_basics


def test_wise_score_uses_documented_axis_weights(image_sample, monkeypatch):
    from ayase.modules.wise_score import WISEScoreModule, _wise_ratings, _wiscore

    _test_module_basics(WISEScoreModule, "wise_score")
    assert _wiscore(2, 0, 0) == pytest.approx(0.7)
    assert _wiscore(0, 2, 2) == pytest.approx(0.3)
    module = WISEScoreModule({"test_mode": True, "instruction": "The flag of Switzerland"})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    monkeypatch.setattr(module, "_ask", lambda *args: '{"consistency":2,"realism":1,"aesthetic":0}')
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.wise_wiscore == pytest.approx(0.8)
    with pytest.raises(ValueError):
        _wise_ratings('{"consistency":true,"realism":1,"aesthetic":0}')
