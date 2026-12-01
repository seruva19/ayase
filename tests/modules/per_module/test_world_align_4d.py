"""CPU coverage for the WorldAlign approximation."""

import cv2
import numpy as np

from ayase.models import Sample
from ..conftest import _test_module_basics


def _write_video(path, moving):
    rng = np.random.default_rng(42)
    scene = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    scene = cv2.GaussianBlur(scene, (3, 3), 0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (192, 192))
    assert writer.isOpened()
    try:
        for i in range(16):
            x = i * 3 if moving else 0
            writer.write(scene[:192, x:x + 192])
    finally:
        writer.release()


def test_world_align_basics():
    from ayase.modules.world_align_4d import WorldAlign4DModule

    _test_module_basics(WorldAlign4DModule, "world_align_4d")
    assert WorldAlign4DModule.resolved_implementation_status() == "approximate"
    assert WorldAlign4DModule.resolved_metric_status("world_align_dynamic_score") == "unimplemented"


def test_frozen_video_scores_lower_than_consistent_camera_motion(tmp_path, monkeypatch):
    from ayase.modules.world_align_4d import WorldAlign4DModule

    frozen_path = tmp_path / "frozen.avi"
    moving_path = tmp_path / "moving.avi"
    _write_video(frozen_path, moving=False)
    _write_video(moving_path, moving=True)
    module = WorldAlign4DModule({"test_mode": True})
    # These synthetic crops depict a frontoparallel plane of constant depth.
    monkeypatch.setattr(
        module, "_estimate_depth", lambda frame: np.ones(frame.shape[:2], dtype=np.float32)
    )
    frozen = Sample(path=frozen_path, is_video=True)
    moving = Sample(path=moving_path, is_video=True)
    assert module.process(frozen) is frozen
    assert module.process(moving) is moving
    a, b = frozen.quality_metrics, moving.quality_metrics
    assert a.world_align_static_score > 0.9
    assert b.world_align_static_score > 0.8
    assert b.world_align_camera_motion_reward > a.world_align_camera_motion_reward + 0.3
    assert b.world_align_total > a.world_align_total + 0.1
    assert a.world_align_dynamic_score is None
    assert b.world_align_dynamic_score is None


def test_static_agreement_detects_color_and_depth_changes():
    from ayase.modules.world_align_4d import _static_score

    rng = np.random.default_rng(8)
    image = rng.integers(20, 220, (80, 80, 3), dtype=np.uint8)
    depth = np.tile(np.linspace(0, 1, 80, dtype=np.float32), (80, 1))
    transform = np.eye(3)
    same = _static_score(image, image, depth, depth, transform, 1000)
    altered_color = _static_score(image, 255 - image, depth, depth, transform, 1000)
    altered_depth = _static_score(image, image, depth, depth[:, ::-1], transform, 1000)
    assert same == 1.0
    assert altered_color < same
    assert altered_depth < same


def test_motion_mask_excludes_a_moving_subject_over_static_background():
    from ayase.modules.world_align_4d import _align_pair, _static_score

    rng = np.random.default_rng(42)
    background = cv2.GaussianBlur(rng.integers(0, 256, (160, 160, 3), dtype=np.uint8), (3, 3), 0)
    subject = cv2.GaussianBlur(rng.integers(0, 256, (42, 42, 3), dtype=np.uint8), (3, 3), 0)
    first, second = background.copy(), background.copy()
    first[55:97, 45:87] = subject
    second[55:97, 57:99] = subject
    depth = np.ones((160, 160), dtype=np.float32)
    alignment = _align_pair(first, second)
    assert alignment is not None
    matrix, camera_motion = alignment
    assert camera_motion < 0.001
    unmasked = _static_score(first, second, depth, depth, matrix, 1000)
    masked = _static_score(first, second, depth, depth, matrix, 1.5)
    assert masked > unmasked


def test_invalid_depth_is_not_scored():
    from ayase.modules.world_align_4d import _static_score

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    finite = np.ones((64, 64), dtype=np.float32)
    invalid = np.full((64, 64), np.nan, dtype=np.float32)
    assert _static_score(image, image, invalid, finite, np.eye(3), 1.5) is None
    assert _static_score(image, image, finite[:10], finite, np.eye(3), 1.5) is None


def test_depth_backend_uses_ayase_model_settings(monkeypatch, tmp_path):
    from ayase.modules.depth_map_quality import DepthMapQualityModule
    from ayase.modules.world_align_4d import WorldAlign4DModule

    def fake_setup(depth_module):
        depth_module._ml_available = True

    monkeypatch.setattr(WorldAlign4DModule, "test_mode", property(lambda _: False))
    monkeypatch.setattr(DepthMapQualityModule, "setup", fake_setup)
    module = WorldAlign4DModule({"models_dir": str(tmp_path), "device": "cpu"})
    module.setup()
    assert module._depth_model.config["models_dir"] == str(tmp_path)
    assert module._depth_model.config["device"] == "cpu"
    assert module._depth_model.config["model_type"] == "MiDaS_small"
    assert module._backend == "midas+homography"
    module.teardown()
    assert module._depth_model is None


def test_missing_depth_does_not_fabricate_static_or_total(tmp_path):
    from ayase.modules.world_align_4d import WorldAlign4DModule

    path = tmp_path / "moving.avi"
    _write_video(path, moving=True)
    sample = Sample(path=path, is_video=True)
    module = WorldAlign4DModule({"test_mode": True})
    module.on_mount()
    assert module.process(sample) is sample
    assert sample.quality_metrics.world_align_camera_motion_reward is not None
    assert sample.quality_metrics.world_align_static_score is None
    assert sample.quality_metrics.world_align_total is None
    sample.quality_metrics.world_align_static_score = 0.9
    sample.quality_metrics.world_align_dynamic_score = 0.8
    sample.quality_metrics.world_align_total = 0.9
    module.process(sample)
    assert sample.quality_metrics.world_align_static_score is None
    assert sample.quality_metrics.world_align_dynamic_score is None
    assert sample.quality_metrics.world_align_total is None


def test_unusable_or_non_video_input_returns_sample(tmp_path):
    from ayase.modules.world_align_4d import WorldAlign4DModule

    module = WorldAlign4DModule({"test_mode": True})
    image = Sample(path=tmp_path / "still.png", is_video=False)
    missing = Sample(path=tmp_path / "missing.avi", is_video=True)
    assert module.process(image) is image
    assert module.process(missing) is missing
    assert image.quality_metrics is None
    assert missing.quality_metrics is None


def test_untextured_video_does_not_fabricate_camera_motion(monkeypatch, tmp_path):
    import ayase.image
    from ayase.modules import world_align_4d

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(ayase.image, "sample_frames", lambda *a, **k: [frame, frame])
    sample = Sample(path=tmp_path / "flat.avi", is_video=True)
    assert world_align_4d.WorldAlign4DModule({"test_mode": True}).process(sample) is sample
    assert sample.quality_metrics is None
