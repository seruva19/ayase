import numpy as np

from tests.modules.conftest import _test_module_basics


def test_visual_only_wer_and_missing_caption(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata
    from ayase.modules.lip_reading_wer import LipReadingWERModule

    _test_module_basics(LipReadingWERModule, "lip_reading_wer")
    module = LipReadingWERModule({"test_mode": True})
    module.setup()
    assert not module.requires_external_backend
    assert module.process(video_sample).quality_metrics is None
    video_sample.caption = CaptionMetadata(text="Hello, world!", length=13)
    monkeypatch.setattr(module._avhubert, "predict", lambda path: "hello")
    assert module.process(video_sample).quality_metrics.lip_reading_wer == 0.5


def test_av_controls_and_forgery_cues(video_sample, monkeypatch):
    from ayase.modules.av_hubert_lipsync import AVHubertLipSyncModule
    from ayase.modules.save_av_deepfake import SAVeAVDeepfakeModule

    _test_module_basics(AVHubertLipSyncModule, "av_hubert_lipsync")
    _test_module_basics(SAVeAVDeepfakeModule, "save_av_deepfake")
    visual = np.eye(4)
    silence = -visual
    mouth = np.zeros((4, 8, 8), dtype=np.uint8)
    sync = AVHubertLipSyncModule({"test_mode": True, "shift_frames": 1})
    sync.setup()
    monkeypatch.setattr(sync._avhubert, "predict", lambda path: (visual, visual, silence, mouth))
    assert sync.process(video_sample).quality_metrics.av_hubert_lipsync_score == 1
    assert video_sample.quality_metrics.av_hubert_lip_leakage == 0.5
    save = SAVeAVDeepfakeModule({"test_mode": True, "shift_frames": 1})
    save.setup()
    monkeypatch.setattr(save._avhubert, "predict", lambda path: (visual, -visual, silence, mouth))
    assert save.process(video_sample).quality_metrics.save_av_forgery_score == 0.5
