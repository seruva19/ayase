"""Controlled synthetic tests for the adapted Phys Last Exam measurements."""

import cv2
import numpy as np
import pytest

from ayase.models import QualityMetrics, Sample
from ..conftest import _test_module_basics


def _video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (128, 128))
    assert writer.isOpened(), "OpenCV mp4v video writer unavailable"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def _frame():
    return np.zeros((128, 128, 3), dtype=np.uint8)


def _circle(frame, x, y, radius=5):
    cv2.circle(frame, (int(x), int(y)), radius, (255, 255, 255), -1)


def _run(path, domain, **config):
    from ayase.modules.phys_last_exam import PhysLastExamModule

    sample = Sample(path=path, is_video=True)
    module = PhysLastExamModule({"physics_domain": domain, "test_mode": True, **config})
    assert module.process(sample) is sample
    return sample.quality_metrics


def test_basics():
    from ayase.modules.phys_last_exam import PhysLastExamModule

    _test_module_basics(PhysLastExamModule, "phys_last_exam")
    metadata = PhysLastExamModule.get_metadata()
    for field in ("phys_exam_observability", "phys_exam_measurement_score"):
        assert metadata["provenance"][field] == "adapted"
        assert metadata["deviations"][field]


@pytest.mark.parametrize("acceleration", [0.45, 0.65])
def test_free_fall_beats_linear_motion_and_teleport(tmp_path, acceleration):
    videos = {}
    for kind in ("parabolic", "linear", "teleport"):
        frames = []
        for i in range(12):
            frame = _frame()
            y = 15 + acceleration * i * i if kind != "linear" else 15 + acceleration * 11 * i
            if kind == "teleport" and i == 5:
                y += 25
            _circle(frame, 64, y)
            frames.append(frame)
        videos[kind] = _video(tmp_path / f"{kind}.mp4", frames)
    metrics = {name: _run(path, "mechanics") for name, path in videos.items()}
    assert all(value.phys_exam_observability == 1 for value in metrics.values())
    scores = {name: value.phys_exam_measurement_score for name, value in metrics.items()}
    assert scores["parabolic"] > 0.65
    assert scores["parabolic"] > scores["linear"] + 0.3
    assert scores["parabolic"] > scores["teleport"] + 0.25


def test_visibility_and_ambiguous_objects_gate_measurement(tmp_path):
    from ayase.modules.phys_last_exam import PhysLastExamModule

    frames = []
    for i in range(10):
        frame = _frame()
        if i < 6:
            _circle(frame, 64, 15 + i * i)
        frames.append(frame)
    path = _video(tmp_path / "intermittent.mp4", frames)
    sample = Sample(path=path, is_video=True, quality_metrics=QualityMetrics(
        phys_exam_measurement_score=0.9
    ))
    module = PhysLastExamModule({"physics_domain": "mechanics"})
    assert module.process(sample) is sample
    assert sample.quality_metrics.phys_exam_observability == pytest.approx(0.6)
    assert sample.quality_metrics.phys_exam_measurement_score is None

    ambiguous = []
    for i in range(8):
        frame = _frame()
        _circle(frame, 35, 20 + i * i)
        _circle(frame, 90, 20 + i * i)
        ambiguous.append(frame)
    metrics = _run(_video(tmp_path / "ambiguous.mp4", ambiguous), "mechanics")
    assert metrics.phys_exam_observability == 0
    assert metrics.phys_exam_measurement_score is None


def test_missing_event_and_invalid_setup_do_not_produce_score(tmp_path):
    frames = []
    for _ in range(8):
        frame = _frame()
        _circle(frame, 64, 64)
        frames.append(frame)
    path = _video(tmp_path / "stationary.mp4", frames)
    metrics = _run(path, "mechanics")
    assert metrics.phys_exam_observability == 0
    assert metrics.phys_exam_measurement_score is None
    assert _run(path, "optics") is None  # Two ROIs and a mirror are required.
    assert _run(path, "em") is None  # Relation and two ROIs are required.
    assert _run(path, "invalid") is None
    assert _run(path, ["mechanics"]) is None


def test_optics_uses_mirror_geometry(tmp_path):
    videos = []
    for offset in (0, 10):
        frames = []
        for i in range(10):
            frame = _frame()
            y = 20 + i
            _circle(frame, 50, y)
            _circle(frame, 50 + offset, 128 - y)
            frames.append(frame)
        videos.append(_video(tmp_path / f"mirror-{offset}.mp4", frames))
    cfg = {"object_roi": [0, 0, 128, 62], "secondary_roi": [0, 66, 128, 62],
           "mirror_y": 64}
    good, bad = (_run(path, "optics", **cfg) for path in videos)
    assert good.phys_exam_observability == bad.phys_exam_observability == 1
    assert good.phys_exam_measurement_score > 0.95
    assert bad.phys_exam_measurement_score < 0.15


def test_fluid_area_conservation(tmp_path):
    videos = []
    for conserved in (True, False):
        frames = []
        for i in range(10):
            frame = _frame()
            axes = (10 + i, round(190 / (10 + i))) if conserved else (19 - i, 10 - i // 2)
            cv2.ellipse(frame, (64, 64), axes, 0, 0, 360, (255, 255, 255), -1)
            frames.append(frame)
        videos.append(_video(tmp_path / f"fluid-{conserved}.mp4", frames))
    good, bad = (_run(path, "fluids") for path in videos)
    assert good.phys_exam_observability == bad.phys_exam_observability == 1
    assert good.phys_exam_measurement_score > bad.phys_exam_measurement_score + 0.35


def test_thermal_column_cooling_direction(tmp_path):
    videos = []
    for cooling in (True, False):
        frames = []
        for i in range(10):
            frame = _frame()
            top = 25 + i * 3 if cooling else 52 - i * 3
            cv2.rectangle(frame, (55, top), (64, 100), (255, 255, 255), -1)
            frames.append(frame)
        videos.append(_video(tmp_path / f"thermal-{cooling}.mp4", frames))
    good, bad = (_run(path, "thermal") for path in videos)
    assert good.phys_exam_observability == bad.phys_exam_observability == 1
    assert good.phys_exam_measurement_score == pytest.approx(1)
    assert bad.phys_exam_measurement_score == pytest.approx(0)


def test_thermal_moving_base_is_unobservable(tmp_path):
    frames = []
    for i in range(10):
        frame = _frame()
        cv2.rectangle(frame, (55, 25 + i), (64, 75 + i), (255, 255, 255), -1)
        frames.append(frame)
    metrics = _run(_video(tmp_path / "moving-column.mp4", frames), "thermal")
    assert metrics.phys_exam_observability == 0
    assert metrics.phys_exam_measurement_score is None


@pytest.mark.parametrize("relation", ["attract", "repel"])
def test_em_configured_separation_direction(tmp_path, relation):
    videos = []
    for attracting in (True, False):
        frames = []
        for i in range(10):
            frame = _frame()
            left = 30 + i if attracting else 39 - i
            right = 98 - i if attracting else 89 + i
            _circle(frame, left, 64)
            _circle(frame, right, 64)
            frames.append(frame)
        videos.append(_video(tmp_path / f"em-{attracting}.mp4", frames))
    cfg = {"object_roi": [0, 0, 64, 128], "secondary_roi": [64, 0, 64, 128],
           "em_relation": relation}
    attracting, repelling = (_run(path, "em", **cfg) for path in videos)
    assert attracting.phys_exam_observability == repelling.phys_exam_observability == 1
    expected = (1, 0) if relation == "attract" else (0, 1)
    assert attracting.phys_exam_measurement_score == pytest.approx(expected[0])
    assert repelling.phys_exam_measurement_score == pytest.approx(expected[1])


def test_surface_tension_relaxation_and_area(tmp_path):
    videos = []
    for relaxing in (True, False):
        frames = []
        for i in range(9):
            frame = _frame()
            a = 20 - i // 2 if relaxing else 16 + i // 2
            b = round(240 / a)
            cv2.ellipse(frame, (64, 64), (a, b), 0, 0, 360, (255, 255, 255), -1)
            frames.append(frame)
        videos.append(_video(tmp_path / f"drop-{relaxing}.mp4", frames))
    good, bad = (_run(path, "surface_tension") for path in videos)
    assert good.phys_exam_observability == bad.phys_exam_observability == 1
    assert good.phys_exam_measurement_score > bad.phys_exam_measurement_score + 0.25


def test_isotropic_cross_does_not_count_as_circular():
    from ayase.modules.phys_last_exam import PhysLastExamModule

    circle = np.zeros((128, 128), dtype=np.uint8)
    cross = circle.copy()
    cv2.circle(circle, (64, 64), 15, 255, -1)
    cv2.rectangle(cross, (46, 59), (82, 69), 255, -1)
    cv2.rectangle(cross, (59, 46), (69, 82), 255, -1)
    module = PhysLastExamModule()
    circle_shape = module._object(circle, (0, 0, 128, 128))
    cross_shape = module._object(cross, (0, 0, 128, 128))
    assert circle_shape.roundness > cross_shape.roundness + 0.2


def test_non_video_and_undecodable_inputs_are_skipped(tmp_path):
    from ayase.modules.phys_last_exam import PhysLastExamModule

    module = PhysLastExamModule({"physics_domain": "mechanics"})
    for is_video in (False, True):
        sample = Sample(path=tmp_path / "missing.mp4", is_video=is_video)
        assert module.process(sample) is sample
        assert sample.quality_metrics is None
