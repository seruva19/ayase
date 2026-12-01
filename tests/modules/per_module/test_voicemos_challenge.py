from pathlib import Path
from unittest.mock import Mock

import numpy as np


def test_utmost_emos_fields_and_target(video_sample, monkeypatch):
    from ayase.modules.utmost_emos import UTMOSTEMOSModule

    audio = np.zeros(100, dtype=np.float32)
    monkeypatch.setattr("ayase.modules.utmost_emos.load_audio", lambda *a, **k: audio)
    module = UTMOSTEMOSModule({"target_emotion": "Happy"})
    module._model = Mock()
    module._model.predict.return_value = {
        "qmos": 4.1, "emos": 3.2, "valence": 5.2, "arousal": 2.4, "dominance": 0.8,
    }
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert (result.utmost_qmos, result.utmost_emos) == (4.1, 3.2)
    assert (result.utmost_valence, result.utmost_arousal, result.utmost_dominance) == (5, 2.4, 1)
    module._model.predict.assert_called_once_with(audio, emotion="Happy", sample_rate=16000)


def test_urgent_mos_uses_absolute_rating(video_sample, monkeypatch):
    from ayase.modules.urgent_mos import UrgentMOSModule

    audio = np.zeros(100, dtype=np.float32)
    monkeypatch.setattr("ayase.modules.urgent_mos.load_audio", lambda *a, **k: audio)
    module = UrgentMOSModule()
    module._predict = Mock(return_value=[{"mos_overall": 6.0}])
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.urgent_mos_score == 5
    module._predict.assert_called_once_with([audio], sample_rate=16000)


def test_accent_mos_requires_reference(video_sample, monkeypatch):
    from ayase.modules.accent_mos import AccentMOSModule

    module = AccentMOSModule()
    module._model = object()
    call = Mock(return_value=-1)
    monkeypatch.setattr(module, "_infer", call)
    samples = [np.zeros(100, dtype=np.float32), np.ones(120, dtype=np.float32)]
    decode = Mock(side_effect=samples)
    monkeypatch.setattr("ayase.modules.accent_mos.load_audio", decode)

    assert module.process(video_sample) is video_sample
    decode.assert_not_called()
    video_sample.reference_path = Path("reference.wav")
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.accent_similarity_mos == 1
    call.assert_called_once_with(*samples)
