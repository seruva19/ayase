from types import SimpleNamespace

import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_viva_edit_missing_reference(video_sample):
    from ayase.modules.viva_edit_reward import VIVAEditRewardModule

    _test_module_basics(VIVAEditRewardModule, "viva_edit_reward")
    module = VIVAEditRewardModule({"test_mode": True})
    module.setup()
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None


def test_viva_edit_combines_judgments_with_motion(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata
    from ayase.modules.viva_edit_reward import VIVAEditRewardModule

    video_sample.reference_path = video_sample.path
    video_sample.caption = CaptionMetadata(text="Make the sky orange", length=19)
    module = VIVAEditRewardModule()
    frames = np.zeros((4, 32, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(module, "_evidence", lambda sample: (frames, 0.5))
    responses = iter(["5", "4", "5"])
    prompts = []

    def ask(received_frames, prompt):
        assert received_frames is frames
        prompts.append(prompt)
        return next(responses)

    module._judge = SimpleNamespace(active_backend="vlm", _ask_vlm=ask)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.viva_edit_score == pytest.approx((1 + 0.75 + 0.75) / 3)
    assert len(prompts) == 3
    assert all("Make the sky orange" in prompt for prompt in prompts)
