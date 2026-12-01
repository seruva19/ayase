import numpy as np
import pytest


@pytest.mark.parametrize("edits_video", [False, True])
def test_avenue_audio_edit_crossmodal_leakage(video_sample, tmp_path, monkeypatch, edits_video):
    from ayase.modules.avenue_av_edit import AvenueAVEditModule

    reference = tmp_path / "source.mp4"
    reference.touch()
    video_sample.reference_path = reference
    video_sample.edit_instruction = "Replace traffic noise with rainfall"
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    monkeypatch.setattr(
        "ayase.modules.avenue_av_edit.sample_frames",
        lambda path, **kwargs: [white if edits_video and path != reference else black] * 2,
    )
    module = AvenueAVEditModule({"edit_target": "audio"})
    module._scorers = {"audio": object()}
    monkeypatch.setattr(module, "_model_score", lambda axis, probe: 0.81)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.avenue_edit_execution == pytest.approx(0.81)
    assert result.avenue_crossmodal_leakage > 0.99 if edits_video else result.avenue_crossmodal_leakage == 0
    assert result.avenue_overall < 0.1 if edits_video else result.avenue_overall == pytest.approx(0.9)


def test_avenue_joint_edit_requires_sync(video_sample, tmp_path, monkeypatch):
    from ayase.modules.avenue_av_edit import AvenueAVEditModule

    reference = tmp_path / "source.mp4"
    reference.touch()
    video_sample.reference_path = reference
    module = AvenueAVEditModule({"edit_target": "both", "instruction": "Thunder over a stormy sea"})
    module._scorers = {"sync": object()}
    monkeypatch.setattr(
        module, "_model_score", lambda axis, sample: {"audio": 1.0, "video": 1.0, "sync": 0.125}[axis]
    )
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.avenue_edit_execution == pytest.approx(0.5)
    assert result.avenue_overall == pytest.approx(0.5)
    assert result.avenue_non_target_preservation is None
    assert result.avenue_crossmodal_leakage is None

def test_avenue_video_edit_preserves_audio(video_sample, tmp_path, monkeypatch):
    from ayase.modules.avenue_av_edit import AvenueAVEditModule

    reference = tmp_path / "source.mp4"
    reference.touch()
    video_sample.reference_path = reference
    wave = np.sin(np.arange(1600, dtype=np.float32) / 8)
    stereo = np.stack((wave, 0.8 * wave), axis=-1)
    monkeypatch.setattr("ayase.modules.avenue_av_edit.load_audio", lambda *a, **k: stereo)
    assert AvenueAVEditModule({"edit_target": "video"}).process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.avenue_non_target_preservation == pytest.approx(1.0)
    assert result.avenue_crossmodal_leakage == pytest.approx(0.0)
