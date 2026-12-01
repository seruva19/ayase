import numpy as np
import pytest


def test_savu_passes_foa_cues_to_judge(video_sample, monkeypatch):
    from ayase.modules.savu_spatial_av import SAVUSpatialAVModule, _parse

    video_sample.video_metadata = None
    waveform = np.zeros((16000, 4), dtype=np.float32)
    waveform[:, 0] = waveform[:, 1] = np.sin(np.arange(16000) / 8)
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    moving = black.copy()
    moving[:, :8] = 255
    monkeypatch.setattr("ayase.modules.savu_spatial_av._load_channels", lambda *a, **k: waveform)
    monkeypatch.setattr("ayase.modules.savu_spatial_av.sample_frames", lambda *a, **k: [black, moving])
    module = SAVUSpatialAVModule({"audio_layout": "foa_acn", "cue_windows": 2})
    module._model = object()

    def judge(frames, mono, duration, cues, question):
        assert np.array_equal(mono, waveform[:, 0])
        assert duration == pytest.approx(1.0)
        assert [row["azimuth_deg_left_positive"] for row in cues["audio"]] == [90.0, 90.0]
        assert cues["visual"][0]["visual_motion_x"] < 0.3
        return _parse('Evidence. {"perception": 5, "alignment": 4, "reasoning": 3}')

    monkeypatch.setattr(module, "_infer", judge)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert (result.savu_perception_score, result.savu_alignment_score, result.savu_reasoning_score) == (1, 0.8, 0.6)


def test_savu_stereo_direction():
    from ayase.modules.savu_spatial_av import _stereo_cues

    left = np.random.default_rng(42).standard_normal(2048)
    right = np.pad(left[:-8], (8, 0)) * 0.5
    ild, delay = _stereo_cues(left, right)
    assert ild == pytest.approx(-6, abs=0.1)
    assert delay == pytest.approx(0.5)


def test_sarl_fit_and_test_are_disjoint(video_sample, monkeypatch):
    from ayase.modules.sarl_spatial_probe import SARLSpatialProbeModule

    coordinates = [-20, -10, 10, 20, -15, 15]
    chunk_size = 1600
    audio = np.repeat(np.array(coordinates, np.float32), chunk_size)
    stereo = np.stack((audio, audio), axis=1)
    labels = [{
        "start": index / 10, "end": (index + 1) / 10,
        "split": "train" if index < 4 else "test",
        "azimuth_deg": value,
        "rt60_seconds": 1 + value / 100,
        "distance_m": 2 + value / 100,
    } for index, value in enumerate(coordinates)]
    video_sample.metadata["sarl_spatial_labels"] = labels
    monkeypatch.setattr("ayase.modules.sarl_spatial_probe._load_channels", lambda path: stereo)
    monkeypatch.setattr("ayase.modules.sarl_spatial_probe._features", lambda wave: [wave[0, 0]])
    module = SARLSpatialProbeModule({"ridge_alpha": 1e-6})
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.sarl_azimuth_r2 > 0.99
    assert video_sample.quality_metrics.sarl_rt60_mae == pytest.approx(0, abs=1e-6)
    assert video_sample.metadata["sarl_distance_mae_m"] == pytest.approx(0, abs=1e-6)
