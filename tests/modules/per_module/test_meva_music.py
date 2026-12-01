import math
from unittest.mock import Mock

import numpy as np
import pytest


def test_meva_token_curves():
    import torch

    from ayase.modules.meva_music import _token_curves

    logits = torch.tensor([[[0.0, math.log(3)], [0.0, 0.0]]])
    loss, entropy = _token_curves(logits, torch.tensor([[1, 0]]))
    assert loss[0].tolist() == pytest.approx([-math.log(0.75), math.log(2)])
    assert entropy[0].tolist() == pytest.approx(
        [-0.75 * math.log(0.75) - 0.25 * math.log(0.25), math.log(2)]
    )


def test_meva_full_score(video_sample, monkeypatch):
    import torch

    from ayase.modules.meva_music import MEvaMusicModule

    module = MEvaMusicModule()
    module._model = object()
    module._device = "cpu"

    def regress(curves, features, curve_length, feature_length):
        assert (curve_length, feature_length) == (5, 6)
        assert torch.all(curves[0, :4, :5] == 2)
        assert torch.all(curves[0, 4:8, :5] == 3)
        assert torch.all(curves[0, 8, :5] == 1)
        assert torch.count_nonzero(curves[..., 5:]) == 0
        assert torch.all(features[0, :6] == 4)
        return torch.tensor([3.5])

    module._regressor = Mock(side_effect=regress)
    monkeypatch.setattr(
        module, "_chunk_features",
        lambda audio: (torch.full((4, 5), 2.0), torch.full((4, 5), 3.0), torch.full((6, 8), 4.0)),
    )
    monkeypatch.setattr(
        "ayase.modules.meva_music.load_audio", lambda *a, **k: np.ones(6400, dtype=np.float32)
    )

    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert (result.meva_music_score, result.meva_token_loss, result.meva_prediction_entropy) == (
        3.5, 2.0, 3.0,
    )
