import pytest

from tests.modules.conftest import _test_module_basics


def test_poster_reward_lite_keeps_native_scalar(image_sample, monkeypatch):
    from ayase.modules.poster_reward import PosterRewardModule

    _test_module_basics(PosterRewardModule, "poster_reward")
    module = PosterRewardModule({"prompt": "Concert poster", "test_mode": True})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    monkeypatch.setattr(module, "_evaluate", lambda path, prompt: {"score": "-0.75"})
    assert module.process(image_sample) is image_sample
    metrics = image_sample.quality_metrics
    assert metrics.poster_overall == -0.75
    assert metrics.poster_visual_quality is None


def test_poster_reward_analyser_scores_five_axes(image_sample, monkeypatch):
    from ayase.modules.poster_reward import PosterRewardModule

    module = PosterRewardModule({"prompt": "Concert poster", "mode": "analyser", "test_mode": True})
    report = {
        "score": 2.4,
        "analysis": 'Good typography. <ratings>{"visual_quality":4,"ai_artifacts":5,'
                    '"text_accuracy":3,"prompt_fidelity":2,"aesthetics":1}</ratings>',
    }
    monkeypatch.setattr(module, "_evaluate", lambda path, prompt: report)
    assert module.process(image_sample) is image_sample
    m = image_sample.quality_metrics
    assert (m.poster_visual_quality, m.poster_ai_artifacts, m.poster_text_accuracy,
            m.poster_prompt_fidelity, m.poster_aesthetics, m.poster_overall) == pytest.approx(
        (0.75, 1, 0.5, 0.25, 0, 2.4),
    )


def test_poster_reward_does_not_guess_malformed_ratings():
    from ayase.modules.poster_reward import _axes

    assert _axes('Text 3. <ratings>{"visual_quality": true, "aesthetics": 7}</ratings>') == {}
