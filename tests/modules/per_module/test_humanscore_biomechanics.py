"""Offline biomechanical proxy and MediaPipe integration tests."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ..conftest import _test_module_basics


def _poses(count=8):
    pose = np.zeros((33, 4), dtype=float)
    positions = {
        11: (0.40, 0.20), 12: (0.60, 0.20),
        13: (0.35, 0.34), 14: (0.65, 0.34),
        15: (0.30, 0.48), 16: (0.70, 0.48),
        23: (0.42, 0.50), 24: (0.58, 0.50),
        25: (0.42, 0.70), 26: (0.58, 0.70),
        27: (0.42, 0.90), 28: (0.58, 0.90),
        29: (0.40, 0.91), 30: (0.56, 0.91),
        31: (0.45, 0.91), 32: (0.61, 0.91),
    }
    for joint, position in positions.items():
        pose[joint, :2] = position
        pose[joint, 3] = 1
    return np.repeat(pose[None, :, :], count, axis=0)


def _score(poses, indices=None, **kwargs):
    from ayase.modules.humanscore_biomechanics import _biomechanics_scores

    if indices is None:
        indices = np.arange(len(poses))
    return _biomechanics_scores(poses, indices, fps=24.0, stride=1, **kwargs)


def test_basics():
    from ayase.modules.humanscore_biomechanics import HumanScoreBiomechanicsModule

    _test_module_basics(HumanScoreBiomechanicsModule, "humanscore_biomechanics")


def test_joint_fold_and_temporal_bone_distortion_are_penalized():
    normal = _poses()
    folded = normal.copy()
    folded[:, 15, :2] = normal[:, 11, :2] + [0.005, 0.005]
    distorted = normal.copy()
    distorted[4:, 15, 0] -= 0.2

    baseline = _score(normal)
    folded_score = _score(folded)
    distorted_score = _score(distorted)
    assert baseline == pytest.approx((1, 1, 1))
    assert folded_score[1] < baseline[1]
    assert distorted_score[0] < baseline[0]


def test_planted_sliding_is_penalized_but_lifted_motion_is_not():
    normal = _poses()
    sliding = normal.copy()
    lifted = normal.copy()
    for frame in range(len(normal)):
        sliding[frame, (27, 29, 31), 0] += frame * 0.02
        lifted[frame, (27, 29, 31), 0] += frame * 0.02
        lifted[frame, (27, 29, 31), 1] -= 0.2
    assert _score(sliding)[2] < _score(normal)[2]
    assert _score(lifted)[2] == pytest.approx(1.0)


def test_visibility_missing_frames_and_no_stance_are_handled():
    normal = _poses()
    hidden = normal.copy()
    hidden[:, 15, 3] = 0
    hidden[:, 15, 0] += np.arange(len(hidden)) * 3
    assert _score(hidden)[0] < _score(normal)[0]
    assert _score(hidden)[1] == pytest.approx(1)
    assert _score(normal, expected_frames=16)[0] == pytest.approx(0.5)

    hidden[:, :, 3] = 0
    assert _score(hidden) == (None, None, None)
    assert _score(normal[:2], indices=[0, 3])[1:] == (None, None)
    lifted = normal.copy()
    lifted[:, (27, 28, 29, 30, 31, 32), 1] += np.arange(len(lifted))[:, None] * 0.05
    assert _score(lifted)[2] is None


def test_angular_smoothness_ignores_gaps_and_penalizes_jitter():
    normal = _poses()
    jitter = normal.copy()
    jitter[3, 15, :2] = [0.50, 0.38]
    sustained_bend = normal.copy()
    sustained_bend[:, 15, :2] = [0.50, 0.38]
    assert _score(sustained_bend)[1] == pytest.approx(1)
    assert _score(jitter)[1] < _score(normal)[1]
    assert _score(jitter[:3], indices=[0, 2, 4])[1] is None


def test_process_handles_no_pose_and_writes_scores(video_sample, monkeypatch):
    from ayase.modules.humanscore_biomechanics import HumanScoreBiomechanicsModule

    monkeypatch.setattr(HumanScoreBiomechanicsModule, "test_mode", property(lambda self: False))
    module = HumanScoreBiomechanicsModule()
    module._backend = "solutions"
    monkeypatch.setattr(module, "_pose_sequence", lambda *args: None)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None

    monkeypatch.setattr(module, "_pose_sequence", lambda *args: (_poses(64), np.arange(64)))
    assert module.process(video_sample) is video_sample
    metrics = video_sample.quality_metrics
    assert metrics.humanscore_anatomy == pytest.approx(1)
    assert metrics.humanscore_kinematics == pytest.approx(1)
    assert metrics.humanscore_kinetics == pytest.approx(1)
    assert metrics.humanscore_overall == pytest.approx(1)


def test_setup_selects_legacy_and_task_backends_without_download_in_test_mode(monkeypatch):
    import ayase.config
    from ayase.modules.humanscore_biomechanics import HumanScoreBiomechanicsModule
    from ayase.modules.tmd_bench import _POSE_URL

    calls = []
    monkeypatch.setattr(ayase.config, "download_model_file", lambda *args: calls.append(args) or "pose.task")
    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace())
    HumanScoreBiomechanicsModule({"test_mode": True}).setup()
    assert calls == []

    monkeypatch.setattr(HumanScoreBiomechanicsModule, "test_mode", property(lambda self: False))
    task = HumanScoreBiomechanicsModule()
    task.setup()
    assert task._backend == "tasks"
    assert calls[0][1] == _POSE_URL
    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace(solutions=SimpleNamespace(pose=object())))
    legacy = HumanScoreBiomechanicsModule()
    legacy.setup()
    assert legacy._backend == "solutions"
    assert len(calls) == 1


def test_pose_extraction_selects_the_configured_backend(monkeypatch):
    from ayase.modules import _mp_seq, tmd_bench
    from ayase.modules.humanscore_biomechanics import HumanScoreBiomechanicsModule

    calls = []
    monkeypatch.setattr(_mp_seq, "body_pose_seq", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(tmd_bench, "_task_pose_sequence", lambda *a: calls.append((a, {})))
    module = HumanScoreBiomechanicsModule({"pose_fps": 12})
    module._backend = "solutions"
    module._pose_sequence("video.mp4", 24, 2, 50)
    assert calls[-1] == (("video.mp4",), {"fps": 12.0, "max_frames": 50})
    module._backend = "tasks"
    module._pose_model = "pose.task"
    module._pose_sequence("video.mp4", 24, 2, 50)
    assert calls[-1] == (("video.mp4", 24, 2, 50, "pose.task"), {})
