import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_arr_weak_sync_constrains_other_rewards(video_sample):
    from ayase.models import QualityMetrics
    from ayase.modules.arr_av_aggregator import ARRAVAggregatorModule

    sample = video_sample
    sample.quality_metrics = QualityMetrics(va_judger_visual=0.99, va_judger_audio=0.99)
    module = ARRAVAggregatorModule()
    assert module.process(sample) is sample
    assert sample.quality_metrics.arr_balanced_av_score is None
    sample.quality_metrics.desync_score = 1.8
    module.post_process([sample])
    weak = sample.quality_metrics.arr_balanced_av_score
    assert 0 < weak < 0.5
    sample.quality_metrics.desync_score = 0.2
    assert module.process(sample) is sample
    assert sample.quality_metrics.arr_balanced_av_score > 0.9


def test_ttscore_teacher_forces_both_axes(video_sample):
    import torch

    from ayase.modules.ttscore import TTScoreModule

    preferred = math.log(3)
    model = Mock(return_value=SimpleNamespace(
        logits=torch.tensor([[[preferred, 0.0], [0.0, preferred]]])
    ))
    module = TTScoreModule()
    module._device = torch.device("cpu")
    module._models = {"content_ids": model, "prosody_ids": model}
    video_sample.metadata["ttscore_tokens"] = {
        "phoneme_ids": [2, 3], "content_ids": [0, 1], "prosody_ids": [1, 0],
    }
    assert module.process(video_sample) is video_sample
    assert [call.kwargs["labels"].tolist() for call in model.call_args_list] == [[[0, 1]], [[1, 0]]]
    assert all(call.kwargs["input_ids"].tolist() == [[2, 3]] for call in model.call_args_list)
    assert video_sample.quality_metrics.ttscore_intelligibility == pytest.approx(math.log(0.75))
    assert video_sample.quality_metrics.ttscore_prosody == pytest.approx(math.log(0.25))
