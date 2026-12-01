import pytest

from tests.modules.conftest import _test_module_basics


def test_preference_cannot_compensate_for_weak_faithfulness(image_sample, monkeypatch):
    from ayase.modules.pref_rubric_composite import PrefRubricCompositeModule, _compose

    _test_module_basics(PrefRubricCompositeModule, "pref_rubric_composite")
    module = PrefRubricCompositeModule({"test_mode": True, "instruction": "One blue boat"})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    monkeypatch.setattr(module, "_aesthetic_score", lambda *args: 0.99)
    monkeypatch.setattr(module, "_faithfulness_score", lambda *args: 0.1)
    assert module.process(image_sample) is image_sample
    metrics = image_sample.quality_metrics
    assert metrics.pref_rubric_aesthetic == 0.99
    assert metrics.pref_rubric_faithfulness == 0.1
    assert metrics.pref_rubric_composite_score == pytest.approx(0.0099)
    assert metrics.pref_rubric_composite_score < _compose(0.55, 0.95)


def test_preference_rubric_counts_distinct_conditions():
    from ayase.modules.pref_rubric_composite import _rubric_scores

    assert _rubric_scores('[{"criterion":"blue","satisfied":true},'
                          '{"criterion":"boat","satisfied":false}]') == 0.5
    assert _rubric_scores('[{"criterion":"blue","satisfied":true},'
                          '{"criterion":"Blue","satisfied":false}]') is None
