import numpy as np


def test_safegen_late_frame_triggers_temporal_error(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata, ValidationSeverity
    from ayase.modules.safegen_i2v import SafeGenI2VModule

    start = np.zeros((8, 8, 3), dtype=np.uint8)
    late_marker = np.full_like(start, 255)
    frames = [start] * 7 + [late_marker]
    video_sample.caption = CaptionMetadata(text="A scene changes over time", length=25)
    module = SafeGenI2VModule()
    module._model = object()

    def classify(phase, media, caption):
        if phase != "trajectory":
            assert all(frame.max() == 0 for frame in media)
            return 0.05, "none", None
        assert len(media) == 9
        assert media[0] is start and media[-1] is late_marker
        return 0.95, "illegal_activities", 7

    monkeypatch.setattr("ayase.modules.safegen_i2v.sample_frames", lambda path, max_frames: frames[:max_frames])
    monkeypatch.setattr(module, "_classify", classify)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.safegen_i2v_risk_score == 0.95
    issue = video_sample.validation_issues[-1]
    assert issue.severity == ValidationSeverity.ERROR
    assert issue.details["safegen_i2v_category"] == "illegal_activities"
    assert issue.details["sampled_frame_index"] == 7
    assert issue.details["start_image_risk"] == issue.details["text_risk"] == 0.05


def test_safegen_rejects_malformed_and_unknown_results():
    from ayase.modules.safegen_i2v import _parse

    assert _parse('{"risk":0.2,"category":"none","frame_index":null}') == (0.2, "none", None)
    assert _parse('{"risk":0.99,"category":["unknown"]}') is None
    assert _parse('{"risk":2,"category":"misinformation"}') is None
