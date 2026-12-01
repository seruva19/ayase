"""Focused tests for THEval head-motion dynamics."""

import numpy as np
import pytest


def test_module_basics():
    from ayase.modules.head_motion_dynamics import HeadMotionDynamicsModule
    from tests.modules.conftest import _test_module_basics
    _test_module_basics(HeadMotionDynamicsModule, "head_motion_dynamics")


def test_head_motion_dynamics_matches_theval_equation():
    from ayase.modules.head_motion_dynamics import head_motion_dynamics
    pitch = [0.0, 1.0, 3.0]
    yaw = roll = [0.0, 0.0, 0.0]
    tx = [0.0, 2.0, 4.0]
    ty = [0.0, 0.0, 0.0]
    avg_std = np.std(pitch) / 3.0
    avg_deriv_var = np.var(np.diff(pitch)) / 3.0
    avg_trans_var = np.var(tx) / 2.0
    expected = np.sqrt(avg_std * avg_deriv_var + avg_trans_var)
    assert head_motion_dynamics(pitch, yaw, roll, tx, ty) == pytest.approx(expected)


def test_process_sets_metric(video_sample, monkeypatch):
    from ayase.modules.head_motion_dynamics import HeadMotionDynamicsModule
    module = HeadMotionDynamicsModule()
    module._ml_available = True
    module._backend = "facexformer"
    monkeypatch.setattr(module, "_score_facexformer", lambda _path: 2.5)
    result = module.process(video_sample)
    assert result is video_sample
    assert result.quality_metrics.head_motion_dynamics_score == pytest.approx(2.5)


def test_process_skips_without_backend(video_sample):
    from ayase.modules.head_motion_dynamics import HeadMotionDynamicsModule
    result = HeadMotionDynamicsModule().process(video_sample)
    assert result is video_sample and result.quality_metrics is None

def test_head_motion_fallback_is_adapted(video_sample, monkeypatch):
    from ayase.modules.head_motion_dynamics import HeadMotionDynamicsModule

    module = HeadMotionDynamicsModule()
    module._ml_available = True
    module._backend = "mediapipe"
    monkeypatch.setattr(module, "_score_video", lambda path: 3.25)
    module.process(video_sample)
    assert video_sample.quality_metrics.head_motion_dynamics_score is None
    assert video_sample.quality_metrics.head_motion_dynamics_mediapipe_score == 3.25
    assert module.field_provenance()["head_motion_dynamics_mediapipe_score"] == "adapted"


def test_facexformer_takes_task_two_and_converts_radians():
    torch = pytest.importorskip("torch")
    from ayase.modules.head_motion_dynamics import HeadMotionDynamicsModule

    module = HeadMotionDynamicsModule()

    def model(pixels, labels, task):
        assert pixels.shape == (2, 3, 224, 224)
        assert tuple(labels["headpose"].shape) == (2, 3)
        assert task.tolist() == [2, 2]
        return None, torch.tensor([[0, np.pi / 4, 0], [0, 0, np.pi / 2]])

    module._facexformer = model
    batch = [torch.zeros(3, 224, 224), torch.zeros(3, 224, 224)]
    assert module._facexformer_batch(batch) == pytest.approx(np.array([[0, 45, 0], [0, 0, 90]]))

def test_facexformer_uses_retinaface_box_translation(video_sample, monkeypatch):
    from types import SimpleNamespace
    from ayase.modules import head_motion_dynamics as native

    pytest.importorskip("torchvision")
    module = native.HeadMotionDynamicsModule({"batch_size": 2})
    areas = iter([[1, 1, 9, 9], [3, 1, 11, 9], [5, 1, 13, 9]])
    module._retinaface = SimpleNamespace(
        detect_faces=lambda frame: {"face_1": {"facial_area": next(areas)}},
    )

    class Capture:
        def __init__(self):
            self.frames = iter([np.zeros((16, 16, 3), dtype=np.uint8)] * 3)

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            pass

    monkeypatch.setattr(native.cv2, "VideoCapture", lambda path: Capture())
    monkeypatch.setattr(module, "_facexformer_batch", lambda images: np.zeros((len(images), 3)))
    assert module._score_facexformer(video_sample.path) == pytest.approx(np.sqrt(np.var([5, 7, 9]) / 2))
