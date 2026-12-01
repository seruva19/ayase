from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_full_duplex_stereo_timing(video_sample, monkeypatch):
    from ayase.modules.full_duplex_bench import FullDuplexBenchModule

    sr = 16000
    stereo = np.zeros((sr * 7, 2), dtype=np.float32)
    user = [(0.5, 1.5), (2.5, 3.5), (5.0, 6.5)]
    agent = [(0.7, 0.8), (1.75, 2.8), (3.75, 4.2), (5.2, 6.6)]

    def intervals(active):
        waveform = np.zeros(sr * 7, dtype=np.float32)
        for start, end in active:
            region = slice(round(start * sr), round(end * sr))
            waveform[region] = np.sin(2 * np.pi * 220 * np.arange(region.stop - region.start) / sr)
        return waveform

    stereo[:, 0] = intervals(user)
    stereo[:, 1] = intervals(agent)

    def timestamps(wave, model, **kwargs):
        assert kwargs["sampling_rate"] == sr
        source = user if np.array_equal(wave, stereo[:, 0]) else agent
        return [{"start": round(a * sr), "end": round(b * sr)} for a, b in source]

    video_sample.audio_metadata = None
    monkeypatch.setattr(
        "ayase.modules.full_duplex_bench.get_audio_metadata",
        lambda path: SimpleNamespace(channels=2),
    )
    load = Mock(return_value=stereo)
    monkeypatch.setattr("ayase.modules.full_duplex_bench.load_audio", load)
    module = FullDuplexBenchModule({"backchannel_reference_histogram": [1, 0]})
    module._vad = object()
    module._timestamps = timestamps

    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.duplex_takeover_rate == pytest.approx(1 / 3)
    assert result.duplex_response_latency_ms == pytest.approx(250)
    assert result.duplex_barge_in_recovery == 1
    assert result.duplex_backchannel_jsd == pytest.approx(0)
    load.assert_called_once_with(video_sample.path, target_sr=sr, mono=False)


def test_full_duplex_independent_tracks(video_sample, monkeypatch):
    from ayase.modules.full_duplex_bench import FullDuplexBenchModule, _backchannel_jsd

    video_sample.reference_path = Path("agent.wav")
    load = Mock(return_value=np.ones(8, np.float32))
    monkeypatch.setattr("ayase.modules.full_duplex_bench.load_audio", load)
    module = FullDuplexBenchModule()
    module._vad = object()
    module._timestamps = Mock(return_value=[])
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    assert [call.args[0] for call in load.call_args_list] == [video_sample.path, video_sample.reference_path]
    assert _backchannel_jsd([0.75], [1, 0]) == pytest.approx(1)
