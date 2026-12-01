import pytest

from tests.modules.conftest import _test_module_basics


@pytest.mark.parametrize("mode", ["flex", "think"])
@pytest.mark.parametrize("fixture_name", ["image_sample", "video_sample"])
def test_unified_reward_local_modes(mode, fixture_name, request, monkeypatch):
    from ayase.modules.unified_reward_flex import UnifiedRewardFlexModule

    _test_module_basics(UnifiedRewardFlexModule, "unified_reward_flex")
    sample = request.getfixturevalue(fixture_name)
    module = UnifiedRewardFlexModule({"mode": mode, "test_mode": True, "instruction": "A red boat"})
    module.setup()
    assert module.process(sample).quality_metrics is None
    module._model = object()

    def infer(frames, is_video, prompt, sampled_fps):
        assert is_video == (fixture_name == "video_sample")
        assert len(frames) >= (2 if is_video else 1)
        assert sampled_fps > 0
        assert "A red boat" in prompt
        assert ("hierarchy" in prompt) == (mode == "flex")
        return "Evaluation details. <score>72.5</score>"

    monkeypatch.setattr(module, "_infer", infer)
    assert module.process(sample) is sample
    assert getattr(sample.quality_metrics, f"unified_reward_{mode}_score") == pytest.approx(0.725)


def test_unified_reward_rejects_bad_scores():
    from ayase.modules.unified_reward_flex import _reward

    assert _reward("<score>101</score>") is None
    assert _reward("<score>51</score><score>52</score>") is None
    assert _reward("No explicit rating.") is None
