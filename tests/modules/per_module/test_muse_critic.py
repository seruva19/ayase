from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("scores", [[1, 2, 3, 4, 5], [0, 2, 3, 4, 5], [1, 2, 3, 4, float("nan")]])
def test_muse_critic_full_track(video_sample, monkeypatch, scores):
    from ayase.modules.muse_critic import MuseCriticModule

    module = MuseCriticModule()
    module._model = object()
    module._processor = SimpleNamespace(config=SimpleNamespace(mel_sr=24000))
    audio = np.ones(512, dtype=np.float32)
    decode = Mock(return_value=audio)
    monkeypatch.setattr("ayase.modules.muse_critic.load_audio", decode)
    infer = Mock(return_value=(scores, "The chorus introduces a recurring hook."))
    monkeypatch.setattr(module, "_infer", infer)
    assert module.process(video_sample) is video_sample
    decode.assert_called_once_with(video_sample.path, target_sr=24000, mono=True, duration=None)
    assert infer.call_args.args[0] is audio
    if scores != [1, 2, 3, 4, 5]:
        assert video_sample.quality_metrics is None
        assert "musecritic_critique" not in video_sample.metadata
        return
    metrics = video_sample.quality_metrics
    assert (metrics.musecritic_coherence, metrics.musecritic_musicality,
            metrics.musecritic_memorability, metrics.musecritic_structure,
            metrics.musecritic_vocal_naturalness) == (1, 2, 3, 4, 5)
    assert metrics.musecritic_overall == 3
    assert video_sample.metadata["musecritic_critique"] == "The chorus introduces a recurring hook."
