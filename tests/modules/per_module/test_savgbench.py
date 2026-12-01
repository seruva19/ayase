from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("channel, score, error", [(0, 1.0, 0.0), (1, 0.0, 120.0)])
def test_savgbench_spatial_alignment(video_sample, monkeypatch, channel, score, error):
    from ayase.modules.savgbench import SAVGBenchModule

    frame = np.zeros((32, 101, 3), dtype=np.uint8)
    frame[8:24, :5] = 255
    audio = np.zeros((1600, 2))
    audio[:, channel] = np.sin(np.arange(len(audio)))
    monkeypatch.setattr("ayase.modules.savgbench.sample_frames", lambda *a, **k: [frame] * 2)
    monkeypatch.setattr("ayase.modules.savgbench.load_audio", lambda *a, **k: audio)
    monkeypatch.setattr(
        "ayase.modules.savgbench.get_audio_metadata", lambda path: SimpleNamespace(channels=2)
    )
    assert SAVGBenchModule().process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.savg_spatial_alignment_score == score
    assert result.savg_doa_visual_error_deg == pytest.approx(error, abs=3)


def test_savgbench_silent_clip(video_sample, monkeypatch):
    from ayase.modules.savgbench import SAVGBenchModule

    monkeypatch.setattr(
        "ayase.modules.savgbench.get_audio_metadata", lambda path: SimpleNamespace(channels=2)
    )
    monkeypatch.setattr("ayase.modules.savgbench.load_audio", lambda *a, **k: np.zeros((16, 2)))
    monkeypatch.setattr(
        "ayase.modules.savgbench.sample_frames", lambda *a, **k: [np.zeros((4, 4, 3))]
    )
    assert SAVGBenchModule().process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
