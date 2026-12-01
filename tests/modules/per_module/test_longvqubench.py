"""Offline checks for long-video quality aggregation."""

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_longvqubench_basics():
    from ayase.modules.longvqubench import LongVQUBenchModule

    _test_module_basics(LongVQUBenchModule, "longvqubench")


@pytest.mark.parametrize(
    ("judge_scores", "expected_global"),
    [((0.8, 0.92), 0.92), ((None, None), 0.865)],
)
def test_sparse_distortion_is_preserved_in_needle_score(
    video_sample, monkeypatch, judge_scores, expected_global
):
    from ayase.modules.longvqubench import LongVQUBenchModule

    module = LongVQUBenchModule({"test_mode": True})
    segments = [np.full((2, 32, 32, 3), i, dtype=np.uint8) for i in range(10)]
    calls = {}

    def fake_segments(path):
        calls["path"] = path
        return segments

    def fake_local_score(frames):
        return 0.1 if frames[0, 0, 0, 0] == 6 else 0.95

    def fake_global_scores(received_segments, scores):
        calls["segments"] = received_segments
        calls["scores"] = scores
        return judge_scores

    monkeypatch.setattr(module, "_segments", fake_segments)
    monkeypatch.setattr(module, "_local_score", fake_local_score)
    monkeypatch.setattr(module, "_global_scores", fake_global_scores)

    result = module.process(video_sample)

    assert result is video_sample
    assert calls["path"] == video_sample.path
    assert len(calls["segments"]) == len(segments)
    for actual, original in zip(calls["segments"], segments):
        np.testing.assert_array_equal(actual, original[1:2])
    assert calls["scores"] == pytest.approx([0.95] * 6 + [0.1] + [0.95] * 3)
    metrics = result.quality_metrics
    assert metrics.longvqu_local_score == pytest.approx(0.865)
    assert metrics.longvqu_cross_event_score == judge_scores[0]
    assert metrics.longvqu_global_score == pytest.approx(expected_global)
    assert metrics.longvqu_global_score > 0.8
    assert metrics.longvqu_needle_distortion_score == pytest.approx(0.1)

def test_decoded_video_preserves_mean_with_one_bad_segment(tmp_path, monkeypatch):
    import cv2
    from ayase.models import Sample
    from ayase.modules.longvqubench import LongVQUBenchModule

    path = tmp_path / "segments.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert writer.isOpened()
    try:
        for index in range(100):
            value = 24 if 40 <= index < 50 else 240
            writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    finally:
        writer.release()

    module = LongVQUBenchModule({"segment_seconds": 1.0, "frames_per_segment": 2})
    monkeypatch.setattr(module, "_local_score", lambda frames: float(frames.mean() / 255))
    sample = Sample(path=path, is_video=True)
    assert module.process(sample) is sample
    assert sample.quality_metrics.longvqu_needle_distortion_score == pytest.approx(24 / 255)
    assert sample.quality_metrics.longvqu_global_score > 0.8
