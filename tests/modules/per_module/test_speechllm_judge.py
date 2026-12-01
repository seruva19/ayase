from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("text", [
    "<think>Overall Quality: 2.5/5</think><answer>Mild distortion.</answer>",
    '<answer>{"quality_score": 2.5}</answer>',
])
def test_speechllm_judge_parses_quality_and_recommendation(video_sample, monkeypatch, text):
    from ayase.modules.speechllm_judge import SpeechLLMJudgeModule

    module = SpeechLLMJudgeModule()
    module._model = object()
    generate = Mock(side_effect=[
        (text, None),
        ('<answer>{"deepfake_prob": 0.8}</answer>', None),
        ("<think>Background hiss.</think><answer>Reduce background noise.</answer>", None),
    ])
    monkeypatch.setattr(module, "_generate", generate)
    monkeypatch.setattr(
        "ayase.modules.speechllm_judge.load_audio", lambda *a, **k: np.ones(512, dtype=np.float32)
    )

    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.speechllm_quality_score == 2.5
    assert video_sample.quality_metrics.speechllm_deepfake_prob == 0.8
    assert video_sample.validation_issues[-1].recommendation == "Reduce background noise."
    assert generate.call_args_list[1].kwargs == {"logits": True}


def test_speechllm_judge_skips_video_without_audio(video_sample, monkeypatch):
    from ayase.modules.speechllm_judge import SpeechLLMJudgeModule

    module = SpeechLLMJudgeModule()
    module._model = object()
    generate = Mock()
    monkeypatch.setattr(module, "_generate", generate)
    monkeypatch.setattr("ayase.modules.speechllm_judge.load_audio", lambda *a, **k: None)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    generate.assert_not_called()

def test_speechllm_authenticity_uses_label_logits():
    from types import SimpleNamespace

    import torch

    from ayase.modules.speechllm_judge import SpeechLLMJudgeModule

    tokenizer = Mock()
    tokenizer.decode.return_value = " fake"
    tokenizer.encode.side_effect = lambda text, **kwargs: [0 if text == " real" else 1]
    module = SpeechLLMJudgeModule()
    module._processor = SimpleNamespace(tokenizer=tokenizer)
    result = module._auth_probability(
        "<think></think><answer>fake</answer>", [1], [torch.tensor([[0.0, 1.0]])]
    )
    assert result == pytest.approx(0.7310586)
