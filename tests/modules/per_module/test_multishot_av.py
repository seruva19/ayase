import numpy as np
import pytest


def test_msav_matches_acoustic_scores_to_cut(video_sample, monkeypatch):
    from ayase.modules.msavbench import MSAVBenchModule

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    waveform = np.concatenate((np.sin(2 * np.pi * 500 * t), np.sin(2 * np.pi * 2500 * t)))
    module = MSAVBenchModule()
    monkeypatch.setattr(module, "_boundaries", lambda path: [1.0])
    monkeypatch.setattr(module, "_visual_scores", lambda path, cuts: [0.81])
    monkeypatch.setattr("ayase.modules.msavbench.load_audio", lambda *args, **kwargs: waveform)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.msav_video_score == pytest.approx(0.81)
    assert result.msav_audio_score < module._audio_at_cut(np.tile(waveform[:sr], 2), 1.0, 0.25)
    assert result.msav_shot_continuity == pytest.approx(np.sqrt(0.81 * result.msav_audio_score))
    assert result.msav_overall == pytest.approx(
        (result.msav_video_score + result.msav_audio_score + result.msav_shot_continuity) / 3
    )


def test_mtavg_includes_active_face_evidence(video_sample, monkeypatch):
    from ayase.modules.mtavg_bench2 import MTAVGBench2Module, _ratings

    module = MTAVGBench2Module({"num_frames": 4})
    module._judge = object()
    audio = np.zeros(3 * 16000, dtype=np.float32)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8)] * 4
    video_sample.video_metadata = None
    monkeypatch.setattr("ayase.modules.mtavg_bench2.load_audio", lambda *a, **k: audio)
    monkeypatch.setattr("ayase.modules.mtavg_bench2.sample_frames", lambda *a, **k: frames)
    monkeypatch.setattr(module, "_diarize", lambda waveform: [(0, 2, 0), (2, 3, 1)])
    faces = [
        [(0.2, 0.1, 0.3), (0.8, 0.0, -0.5)],
        [(0.2, 0.5, 0.3), (0.8, 0.0, -0.5)],
        [], [],
    ]
    monkeypatch.setattr(module, "_track_faces", lambda frames, times: faces)

    def fake_score(frames, waveform, duration, evidence):
        assert len(frames) == 4 and duration == 3
        assert evidence[0] == {
            "start": 0, "end": 2, "speaker": 0,
            "speaker_face_x": 0.2, "speaker_gaze_horizontal": 0.3,
        }
        assert evidence[1] == {"start": 2, "end": 3, "speaker": 1}
        return _ratings('Rating: {"acting": 4, "atmosphere": 5, "cinematography": 3, "turn_taking": 2}')

    monkeypatch.setattr(module, "_score", fake_score)
    assert module.process(video_sample) is video_sample
    metrics = video_sample.quality_metrics
    assert (metrics.mtavg_acting_score, metrics.mtavg_atmosphere_score,
            metrics.mtavg_cinematography_score, metrics.mtavg_turn_taking_score) == (0.8, 1, 0.6, 0.4)
    assert _ratings('{"acting": 6, "atmosphere": 5, "cinematography": 3, "turn_taking": 2}') is None
