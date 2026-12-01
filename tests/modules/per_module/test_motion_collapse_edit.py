"""Offline CPU tests for the approximate source-to-edit motion metric."""

import cv2
import numpy as np
import pytest

from ayase.models import QualityMetrics, Sample
from ayase.modules.motion_collapse_edit import (
    MotionCollapseEditModule,
    _sampling_plan,
    _temporal_agreement,
    motion_retention_scores,
)
from ayase.video_alignment import VideoAlignment
from tests.modules.conftest import _test_module_basics


def _moving_frames(count=12, size=80):
    rng = np.random.default_rng(27)
    texture = rng.integers(0, 256, (size, size + count * 2 + 4, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0)
    return np.stack([texture[:, 2 * i:2 * i + size] for i in range(count)])


def _localized_motion(count=10, size=96):
    rng = np.random.default_rng(19)
    patch = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    patch = cv2.GaussianBlur(patch, (3, 3), 0)
    frames = []
    for i in range(count):
        frame = np.full((size, size, 3), 128, dtype=np.uint8)
        frame[32:64, 8 + 2 * i:40 + 2 * i] = patch
        frames.append(frame)
    return np.stack(frames)


def _energy(frames):
    delta = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32))
    return float(np.maximum(delta - 2.0, 0.0).mean() / 255.0)


def _write_video(path, frames, fps=12):
    height, width = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened(), "OpenCV must provide the MJPG video writer for this test"
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return path


def _values(sample):
    metrics = sample.quality_metrics
    assert metrics is not None
    retention = metrics.v2v_motion_retention_score
    penalty = metrics.v2v_motion_collapse_penalty
    assert retention is not None and penalty is not None
    assert 0.0 <= retention <= 1.0
    assert 0.0 <= penalty <= 1.0
    assert retention + penalty == pytest.approx(1.0)
    return retention, penalty


def test_basics_metadata_and_offline_test_mode():
    _test_module_basics(MotionCollapseEditModule, "motion_collapse_edit")
    module = MotionCollapseEditModule({"test_mode": True})
    module.on_mount()
    assert module._backend == "opencv_farneback"
    assert module.implementation_status == "approximate"
    assert module.provenance == "adapted"
    assert "2611.22495" in module.sources["*"]
    assert not module.models
    assert set(module.metric_groups.values()) == {"motion"}
    assert set(module.metric_info) == {
        "v2v_motion_retention_score", "v2v_motion_collapse_penalty"
    }


def test_identical_motion_frozen_and_independent_noise():
    source = _moving_frames()
    frozen = np.repeat(source[:1], len(source), axis=0)
    noise = np.random.default_rng(17).integers(0, 256, source.shape, dtype=np.uint8)
    same = motion_retention_scores(source, source.copy())
    stopped = motion_retention_scores(source, frozen)
    noisy = motion_retention_scores(source, noise)
    assert same is not None and stopped is not None and noisy is not None
    assert same[0] == pytest.approx(1.0, abs=1e-5)
    assert same[1] == pytest.approx(0.0, abs=1e-5)
    assert stopped == pytest.approx((0.0, 1.0), abs=1e-7)
    assert noisy[0] < 0.35
    assert noisy[1] > 0.65


def test_noise_with_matched_average_energy_is_not_rewarded():
    source = _localized_motion()
    # Match the average RGB difference rather than making this easy solely
    # through a huge noise-to-source energy ratio.
    amplitude = max(3, round(1.5 * (255 * _energy(source) + 2)))
    rng = np.random.default_rng(91)
    perturbation = rng.integers(-amplitude, amplitude + 1, source.shape, dtype=np.int16)
    noise = (128 + perturbation).astype(np.uint8)
    assert 0.5 < _energy(noise) / _energy(source) < 2.0
    result = motion_retention_scores(source, noise)
    assert result is not None
    assert result[0] < 0.4
    assert result[1] > 0.6


def test_reversing_textured_motion_is_not_retention():
    source = _moving_frames()
    same = motion_retention_scores(source, source.copy())
    reverse = motion_retention_scores(source, source[::-1].copy())
    assert same is not None and reverse is not None
    assert same[0] > 0.99
    assert reverse[0] < 0.5


def test_static_source_is_neither_a_freeze_nor_a_noise_exemption():
    static = np.zeros((6, 64, 64, 3), dtype=np.uint8)
    different_static = np.full_like(static, 190)
    noise = np.random.default_rng(22).integers(0, 256, static.shape, dtype=np.uint8)
    assert motion_retention_scores(static, different_static) == pytest.approx((1.0, 0.0))
    assert motion_retention_scores(static, noise) == pytest.approx((0.0, 1.0))


def test_temporal_activity_and_degenerate_correlation():
    early = np.array([3.0, 2.0, 0.0, 0.0])
    late = np.array([0.0, 0.0, 2.0, 3.0])
    constant = np.ones(4)
    assert _temporal_agreement(early, early * 2) == pytest.approx(1.0)
    assert _temporal_agreement(early, late) == pytest.approx(0.0)
    assert _temporal_agreement(constant, constant) == pytest.approx(1.0)
    assert 0.0 < _temporal_agreement(constant, np.array([0.0, 2.0, 1.0, 1.0])) < 1.0
    assert _temporal_agreement(np.zeros(4), np.zeros(4)) == 1.0
    assert _temporal_agreement(np.zeros(4), constant) == 0.0


def test_usable_flow_affects_score_and_unusable_source_flow_is_not_compared(monkeypatch):
    import ayase.modules.motion_collapse_edit as metric

    source = _moving_frames(count=3, size=48)
    calls = []

    def opposite_flow(first, second, min_flow):
        height, width = first.shape[:2]
        flow = np.zeros((height, width, 2), dtype=np.float32)
        flow[..., 0] = 1.0 if len(calls) % 2 == 0 else -1.0
        calls.append(1)
        return flow, np.ones((height, width), np.float32), np.ones((height, width), bool)

    monkeypatch.setattr(metric, "_flow_stats", opposite_flow)
    assert metric.motion_retention_scores(source, source) == pytest.approx((0.0, 1.0))
    assert len(calls) == 2 * (len(source) - 1)

    def no_flow(first, second, min_flow):
        height, width = first.shape[:2]
        return (
            np.zeros((height, width, 2), np.float32),
            np.zeros((height, width), np.float32),
            np.zeros((height, width), bool),
        )

    monkeypatch.setattr(metric, "_flow_stats", no_flow)
    assert metric.motion_retention_scores(source, source) == pytest.approx((1.0, 0.0))


def test_missing_candidate_flow_is_disagreement_not_a_fallback(monkeypatch):
    import ayase.modules.motion_collapse_edit as metric

    source = _moving_frames(count=3, size=48)
    calls = []

    def missing_edit_flow(first, second, min_flow):
        height, width = first.shape[:2]
        flow = np.zeros((height, width, 2), dtype=np.float32)
        flow[..., 0] = 1
        is_source = len(calls) % 2 == 0
        calls.append(1)
        magnitude = np.ones((height, width), np.float32) if is_source else np.zeros((height, width), np.float32)
        return flow, magnitude, magnitude > 0

    monkeypatch.setattr(metric, "_flow_stats", missing_edit_flow)
    assert metric.motion_retention_scores(source, source) == pytest.approx((0.0, 1.0))


def test_invalid_arrays_and_flow_are_not_scored(monkeypatch):
    source = _moving_frames(count=3, size=32)
    assert motion_retention_scores(source[:1], source[:1]) is None
    assert motion_retention_scores(source, source[:-1]) is None
    assert motion_retention_scores(source[..., 0], source[..., 0]) is None
    assert motion_retention_scores(source[:, :8], source[:, :8]) is None
    assert motion_retention_scores(source.astype(float), source.astype(float)) is None
    assert motion_retention_scores(np.full(source.shape, np.nan), source) is None
    assert motion_retention_scores(source, source, static_threshold=float("nan")) is None
    assert motion_retention_scores(source, source, min_flow=0.0) is None
    assert motion_retention_scores([], []) is None
    assert motion_retention_scores([source[0], source[0, :16]], source) is None

    def invalid_flow(first, second, *args):
        return np.full((*first.shape, 2), np.nan, dtype=np.float32)

    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", invalid_flow)
    assert motion_retention_scores(source, source) is None


def test_real_video_process_identical_frozen_and_noise(tmp_path):
    source = _moving_frames()
    frozen = np.repeat(source[:1], len(source), axis=0)
    noise = np.random.default_rng(4).integers(0, 256, source.shape, dtype=np.uint8)
    reference = _write_video(tmp_path / "source.avi", source)
    good_path = _write_video(tmp_path / "good.avi", source)
    frozen_path = _write_video(tmp_path / "frozen.avi", frozen)
    noise_path = _write_video(tmp_path / "noise.avi", noise)
    module = MotionCollapseEditModule({"test_mode": True, "max_pairs": 8})
    module.on_mount()
    good = Sample(path=good_path, reference_path=reference, is_video=True)
    stopped = Sample(path=frozen_path, reference_path=reference, is_video=True)
    noisy = Sample(path=noise_path, reference_path=reference, is_video=True)
    for sample in (good, stopped, noisy):
        assert module.process(sample) is sample
    good_value, _ = _values(good)
    stopped_value, stopped_penalty = _values(stopped)
    noisy_value, noisy_penalty = _values(noisy)
    assert good_value > 0.99
    assert stopped_value < 0.01 and stopped_penalty > 0.99
    assert noisy_value < 0.35 and noisy_penalty > 0.65
    assert module.compute_reference_score(good_path, reference) == pytest.approx(good_value)


def test_pair_sampling_uses_adjacent_intervals_and_common_time():
    source, edited, coverage = _sampling_plan(64, 24, 64, 24, 4, 0.1)
    assert source == edited
    assert source[0] == (0, 1) and source[-1] == (62, 63)
    assert all(b == a + 1 for a, b in source)
    assert coverage == 1.0
    source, edited, coverage = _sampling_plan(12, 12, 24, 24, 32, 0.1)
    assert all((2 * a, 2 * b) == pair for (a, b), pair in zip(source, edited))
    assert coverage == 1.0
    assert _sampling_plan(12, 12, 6, 12, 8, 0.1) is None
    assert _sampling_plan(12, float("nan"), 12, 12, 8, 0.1) is None
    assert _sampling_plan(12, 12, 12, 12, 0, 0.1) is None


def test_video_fps_duration_and_sampling_behavior(tmp_path):
    source = _moving_frames()
    reference = _write_video(tmp_path / "source.avi", source, fps=12)
    doubled = _write_video(tmp_path / "doubled.avi", np.repeat(source, 2, axis=0), fps=24)
    slightly_short = _write_video(tmp_path / "short.avi", source[:-1], fps=12)
    truncated = _write_video(tmp_path / "truncated.avi", source[:6], fps=12)
    module = MotionCollapseEditModule({"test_mode": True, "max_pairs": 8})
    same_time = Sample(path=doubled, reference_path=reference, is_video=True)
    shorter = Sample(path=slightly_short, reference_path=reference, is_video=True)
    too_short = Sample(path=truncated, reference_path=reference, is_video=True)
    module.process(same_time)
    module.process(shorter)
    module.process(too_short)
    assert _values(same_time)[0] > 0.99
    assert _values(shorter)[0] == pytest.approx(11 / 12, abs=0.01)
    assert too_short.quality_metrics is None


def test_resize_same_aspect_and_reject_reframing(tmp_path):
    source = _moving_frames(count=7, size=64)
    enlarged = np.stack([cv2.resize(frame, (128, 128), interpolation=cv2.INTER_NEAREST) for frame in source])
    cropped = source[:, :, :32]
    reference = _write_video(tmp_path / "source.avi", source)
    resized = _write_video(tmp_path / "resized.avi", enlarged)
    reframed = _write_video(tmp_path / "reframed.avi", cropped)
    module = MotionCollapseEditModule({"test_mode": True})
    aligned = Sample(path=resized, reference_path=reference, is_video=True)
    wrong_aspect = Sample(path=reframed, reference_path=reference, is_video=True)
    module.process(aligned)
    module.process(wrong_aspect)
    assert _values(aligned)[0] > 0.65
    assert wrong_aspect.quality_metrics is None


def test_missing_bad_and_unsupported_inputs_clear_only_own_scores(tmp_path):
    module = MotionCollapseEditModule({"test_mode": True})
    stale = QualityMetrics(
        blur_score=0.42,
        v2v_motion_retention_score=0.8,
        v2v_motion_collapse_penalty=0.2,
    )
    missing_ref = Sample(path=tmp_path / "edited.avi", is_video=True, quality_metrics=stale)
    assert module.process(missing_ref) is missing_ref
    assert stale.v2v_motion_retention_score is None
    assert stale.v2v_motion_collapse_penalty is None
    assert stale.blur_score == 0.42

    invalid = tmp_path / "invalid.avi"
    invalid.write_text("not a video", encoding="utf-8")
    cases = [
        Sample(path=tmp_path / "edited.avi", reference_path=invalid, is_video=True),
        Sample(path=invalid, reference_path=tmp_path / "missing.avi", is_video=True),
        Sample(path=invalid, reference_path=invalid, is_video=True),
        Sample(path=invalid, reference_path=invalid, is_video=False),
        Sample(
            path=invalid, reference_path=invalid, is_video=True,
            video_alignment=VideoAlignment(mode="normalized"),
        ),
    ]
    for sample in cases:
        assert module.process(sample) is sample
        assert sample.quality_metrics is None


def test_single_frame_and_invalid_configuration_are_unscored(tmp_path):
    source = _moving_frames(count=4, size=64)
    reference = _write_video(tmp_path / "source.avi", source)
    single = _write_video(tmp_path / "single.avi", source[:1])
    one = Sample(path=single, reference_path=reference, is_video=True)
    MotionCollapseEditModule().process(one)
    assert one.quality_metrics is None
    for config in (
        {"max_pairs": 0},
        {"max_size": float("inf")},
        {"duration_tolerance": float("nan")},
        {"static_threshold": float("nan")},
        {"min_flow": -1.0},
    ):
        sample = Sample(path=reference, reference_path=reference, is_video=True)
        assert MotionCollapseEditModule(config).process(sample) is sample
        assert sample.quality_metrics is None


def test_bad_metadata_and_decode_failure_release_both_captures(tmp_path, monkeypatch):
    paths = (tmp_path / "source.avi", tmp_path / "edited.avi")
    for path in paths:
        path.touch()
    captures = []

    class Capture:
        fps = float("nan")

        def __init__(self, path):
            self.position = 0
            self.released = False
            captures.append(self)

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 12.0
            if prop == cv2.CAP_PROP_FPS:
                return self.fps
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return float(self.position)
            return 0.0

        def set(self, prop, value):
            self.position = int(value)
            return True

        def read(self):
            self.position += 1
            if self.position > 1:
                return False, None
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    sample = Sample(path=paths[1], reference_path=paths[0], is_video=True)
    module = MotionCollapseEditModule({"max_pairs": 4})
    assert module.process(sample) is sample
    assert sample.quality_metrics is None
    assert len(captures) == 2 and all(cap.released for cap in captures)

    captures.clear()
    Capture.fps = 12.0
    assert module.process(sample) is sample
    assert sample.quality_metrics is None
    assert len(captures) == 2 and all(cap.released for cap in captures)
