import pytest

from tests.modules.conftest import _test_module_basics


@pytest.mark.parametrize("use_harness,field", [
    (False, "edit_reward_score"), (True, "edit_reward_harness_score"),
])
def test_edit_reward_pair_and_missing_reference(image_sample, monkeypatch, use_harness, field):
    from ayase.models import CaptionMetadata
    from ayase.modules.edit_reward import EditRewardModule

    _test_module_basics(EditRewardModule, "edit_reward")
    model = EditRewardModule({"test_mode": True, "use_harness": use_harness})
    model.setup()
    image_sample.caption = CaptionMetadata(text="Make the sky blue", length=17)
    assert model.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    image_sample.reference_path = image_sample.path
    calls = []

    def score(edited, source, instruction):
        calls.append((edited, source, instruction))
        return 0.75

    monkeypatch.setattr(model, "_harness_score" if use_harness else "_native_score", score)
    assert model.process(image_sample) is image_sample
    assert getattr(image_sample.quality_metrics, field) == 0.75
    assert calls == [(image_sample.path, image_sample.reference_path, "Make the sky blue")]


def test_harness_uses_only_valid_ordinal_ratings():
    from ayase.modules.edit_reward import _rubric_rating

    assert _rubric_rating("<score>4</score>") == 4
    assert _rubric_rating("score of 5") is None
