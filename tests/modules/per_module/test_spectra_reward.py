"""Offline tests for SpectraReward caption scoring."""

from ..conftest import _test_module_basics


def test_spectra_reward_basics():
    from ayase.modules.spectra_reward import SpectraRewardModule

    _test_module_basics(SpectraRewardModule, "spectra_reward")


def test_spectra_reward_scores_only_causal_caption_tokens(image_sample, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    import pytest
    import torch

    from ayase.modules.spectra_reward import SpectraRewardModule

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    prefix = Inputs(input_ids=torch.tensor([[7, 6, 5]]))
    full = Inputs(input_ids=torch.tensor([[7, 6, 5, 1, 2, 4, 3]]))
    logits = torch.zeros(1, 7, 8)
    logits[0, 2, 1] = 3.0
    logits[0, 3, 2] = 5.0
    logits[0, 0, 6] = 100.0
    logits[0, 4, 4] = -100.0
    processor = Mock()
    processor.tokenizer.all_special_tokens = ["<visual>", "<end>"]
    processor.tokenizer.all_special_ids = [7, 4]
    processor.apply_chat_template.side_effect = [prefix, full]

    module = SpectraRewardModule()
    module._processor = processor
    module._model = Mock(return_value=SimpleNamespace(logits=logits))
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    score = module._score(frame, "a blue bird")
    expected = ((3 - np.log(np.exp(3) + 7)) + (5 - np.log(np.exp(5) + 7))) / 2
    assert score == pytest.approx(expected, abs=1e-6)
    module._model.assert_called_once_with(**full, use_cache=False)
    assert processor.apply_chat_template.call_args_list[0].kwargs["add_generation_prompt"]
    assert not processor.apply_chat_template.call_args_list[1].kwargs["add_generation_prompt"]


def test_spectra_reward_skips_missing_caption(image_sample):
    from unittest.mock import Mock

    from ayase.modules.spectra_reward import SpectraRewardModule

    image_sample.caption = None
    module = SpectraRewardModule()
    module._model = Mock()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    module._model.assert_not_called()
