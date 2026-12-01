"""CPU-only checks of VGGT coverage geometry and camera trajectory handling."""

import sys
from types import ModuleType

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.models import Sample


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _poses(centers, angles=None):
    poses = np.repeat(np.eye(4)[None], len(centers), axis=0)
    poses[:, :3, 3] = centers
    if angles is not None:
        poses[:, :3, :3] = [_rot_z(angle) for angle in angles]
    return poses


def test_module_basics_and_test_mode():
    from ayase.modules.scene_coverage_vggt import SceneCoverageVGGTModule

    _test_module_basics(SceneCoverageVGGTModule, "scene_coverage_vggt")
    module = SceneCoverageVGGTModule({"test_mode": True})
    module.setup()
    assert module._vggt is None and not module._ml_available


def test_setup_resolves_model_path_without_network(monkeypatch):
    import ayase.config
    import ayase.runtime
    from ayase.modules.scene_coverage_vggt import SceneCoverageVGGTModule

    requested = []

    class FakeVGGT:
        @classmethod
        def from_pretrained(cls, model_path):
            requested.append(model_path)
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    backend = ModuleType("vggt.models.vggt")
    backend.VGGT = FakeVGGT
    monkeypatch.setattr(SceneCoverageVGGTModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setattr(ayase.config, "resolve_model_path", lambda name, directory: "local/resolved")
    monkeypatch.setattr(ayase.runtime, "resolve_torch_device", lambda device: "cpu")
    module = SceneCoverageVGGTModule({"models_dir": "custom", "model_id": "custom/model"})
    module.setup()
    assert requested == ["local/resolved"]
    assert module._backend == "vggt" and module._ml_available
    module.teardown()
    assert module._vggt is None


def test_reprojection_requires_visibility_confidence_and_consistent_depth():
    from ayase.modules.scene_coverage_vggt import _support_counts

    depth = np.full((2, 2, 3), 2.0)
    conf = np.full_like(depth, 2.0)
    intrinsics = np.repeat(np.diag([2.0, 2.0, 1.0])[None], 2, axis=0)
    poses = _poses([[0, 0, 0], [0, 0, 0]])

    def counts():
        return _support_counts(depth, conf, intrinsics, poses, 1.5, 0.1, 0.0, 1)

    assert counts() == (12, 12, 12)
    poses[1, 0, 3] = 1.0
    assert counts() == (8, 12, 12)  # one column is out of view in each direction
    poses[1, 0, 3] = 0.0
    depth[1] = 1.0
    assert counts() == (0, 12, 12)  # depth disagreement, including foreground occlusion
    depth[1] = 2.0
    conf[1] = 1.0
    assert counts() == (0, 12, 6)  # target confidence, and invalid source confidence
    conf[1] = 2.0
    poses[1, :3, :3] = np.diag([-1.0, 1.0, -1.0])
    assert counts() == (0, 12, 12)  # both views put the other plane behind the camera


def test_reprojection_excludes_invalid_source_depth_and_confidence():
    from ayase.modules.scene_coverage_vggt import _support_counts

    depth = np.ones((2, 2, 2))
    confidence = np.full_like(depth, 2.0)
    depth[0, 0, 0] = 0
    confidence[0, 0, 1] = np.nan
    poses = _poses([[0, 0, 0], [0, 0, 0]])
    intrinsics = np.repeat(np.eye(3)[None], 2, axis=0)
    assert _support_counts(depth, confidence, intrinsics, poses, 1.5, 0.1, 0.0, 1) == (4, 8, 6)


def test_join_uses_overlap_depth_scale_and_rotates_camera_orientations():
    from ayase.modules.scene_coverage_vggt import _join_window

    local = _poses([[0, 0, 0], [1, 0, 0], [2, 1, 0]], [0.2, 0.3, 0.5])
    rotation, scale, translation = _rot_z(0.7), 2.5, np.array([4.0, -3.0, 1.0])
    expected = local.copy()
    expected[:, :3, :3] = rotation @ local[:, :3, :3]
    expected[:, :3, 3] = scale * (local[:, :3, 3] @ rotation.T) + translation
    depth = np.full((3, 8, 8), 3.0)
    confidence = np.full_like(depth, 2.0)
    joined, actual_scale = _join_window(
        local, expected[:2], depth, depth[:2] * scale, confidence, confidence[:2], 1.5
    )
    assert actual_scale == pytest.approx(scale)
    np.testing.assert_allclose(joined, expected, atol=1e-12)


def test_join_without_depth_uses_camera_motion_and_rejects_undefined_scale():
    from ayase.modules.scene_coverage_vggt import _join_window

    local = _poses([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    previous = _poses([[4, 1, 0], [6, 1, 0]])
    zeros = np.zeros((3, 4, 4))
    result, scale = _join_window(local, previous, zeros, zeros[:2], zeros, zeros[:2], 1.5)
    assert scale == pytest.approx(2)
    np.testing.assert_allclose(result[:, :3, 3], [[4, 1, 0], [6, 1, 0], [8, 1, 0]])
    local[1] = local[0]
    assert _join_window(local, previous, zeros, zeros[:2], zeros, zeros[:2], 1.5) is None


def test_umeyama_alignment_preserves_rotations_and_reference_scale():
    from ayase.modules.scene_coverage_vggt import _trajectory_errors

    estimate = _poses([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 2]], [0.1, 0.3, 0.4, 0.7])
    rotation, scale = _rot_z(0.8), 3.0
    reference = estimate.copy()
    reference[:, :3, :3] = rotation @ estimate[:, :3, :3]
    reference[:, :3, 3] = scale * (estimate[:, :3, 3] @ rotation.T) + [2, -4, 1]
    ate, trans, angle = _trajectory_errors(estimate, reference)
    assert ate == pytest.approx(0, abs=1e-10)
    assert trans == pytest.approx(0, abs=1e-10)
    assert angle == pytest.approx(0, abs=3e-8)

    estimate[1, :3, :3] = estimate[1, :3, :3] @ _rot_z(np.pi / 2)
    _, trans, angle = _trajectory_errors(estimate, reference)
    assert angle == pytest.approx(np.sqrt(2 / 3) * np.pi / 2)
    # Rotation of one camera alters the next relative translation in local axes.
    assert trans == pytest.approx(np.sqrt(3.0 ** 2 * 4.0 / 3.0))


def test_trajectory_rejects_unmatched_malformed_and_undefined_scale():
    from ayase.modules.scene_coverage_vggt import _trajectory_errors

    poses = _poses([[0, 0, 0], [1, 0, 0], [2, 1, 0]])
    assert _trajectory_errors(poses, poses[:2]) is None
    bad = poses.copy()
    bad[0, 0, 0] = 3
    assert _trajectory_errors(bad, poses) is None
    stationary = _poses([[0, 0, 0]] * 3)
    assert _trajectory_errors(stationary, poses) is None


def test_stock_adapter_uses_depth_confidence_and_world_to_camera(monkeypatch):
    import torch
    from ayase.modules.scene_coverage_vggt import SceneCoverageVGGTModule

    pose_enc = ModuleType("vggt.utils.pose_enc")

    def decode(encoding, image_size):
        extrinsic = torch.eye(4)[:3].repeat(1, 2, 1, 1)
        extrinsic[0, 1, 0, 3] = 2
        intrinsic = torch.eye(3).repeat(1, 2, 1, 1)
        return extrinsic, intrinsic

    pose_enc.pose_encoding_to_extri_intri = decode
    monkeypatch.setitem(sys.modules, "vggt.utils.pose_enc", pose_enc)
    module = SceneCoverageVGGTModule()

    def fake_model(images):
        assert images.shape[:2] == (2, 3)
        assert images.shape[-1] == 518 and images.shape[-2] % 14 == 0
        h, w = images.shape[-2:]
        return {
            "pose_enc": torch.zeros(1, 2, 9),
            "depth": torch.ones(1, 2, h, w, 1) * 2,
            "depth_conf": torch.ones(1, 2, h, w) * 3,
        }

    module._vggt = fake_model
    depth, confidence, intrinsics, c2w = module._infer_window([np.zeros((20, 40, 3), dtype=np.uint8)] * 2)
    assert depth.shape == confidence.shape
    assert depth[1, 0, 0] == 2 and confidence[1, 0, 0] == 3
    assert intrinsics.shape == (2, 3, 3)
    assert c2w[1, 0, 3] == -2


def test_process_streams_all_frames_stitches_overlaps_and_matches_reference(monkeypatch, tmp_path):
    import cv2
    from ayase.modules.scene_coverage_vggt import SceneCoverageVGGTModule

    class Capture:
        def __init__(self, path):
            self.reads = 0
            self.released = False
            instances.append(self)

        def read(self):
            if self.reads == 9:
                return False, None
            image = np.full((8, 8, 3), self.reads, dtype=np.uint8)
            self.reads += 1
            return True, image

        def release(self):
            self.released = True

    instances = []
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    centers = [[i * 0.1, (i % 3) * 0.1, 0] for i in range(9)]
    expected = _poses(centers, [i * 0.04 for i in range(9)])
    windows = []

    def fake_inference(frames):
        ids = [int(frame[0, 0, 0]) for frame in frames]
        windows.append(ids)
        assert len(frames) <= 4
        if len(windows) == 1:
            assert instances[0].reads == 4  # inference begins before video is fully read
        transform = _rot_z(ids[0] * 0.07)
        scale = 1 + ids[0] * 0.2
        translation = np.array([0.3 * ids[0], -0.2, 0])
        local = expected[ids].copy()
        local[:, :3, :3] = transform.T @ local[:, :3, :3]
        local[:, :3, 3] = ((local[:, :3, 3] - translation) @ transform) / scale
        depth = np.full((len(ids), 8, 8), 2.0 / scale)
        conf = np.full_like(depth, 2.0)
        intrinsic = np.repeat(np.diag([2.0, 2.0, 1.0])[None], len(ids), axis=0)
        return depth, conf, intrinsic, local

    module = SceneCoverageVGGTModule({
        "window_size": 4, "window_overlap": 2, "pixel_stride": 1,
        "reference_trajectory": expected.tolist(),
    })
    module._ml_available = True
    module._infer_window = fake_inference
    sample = Sample(path=tmp_path / "video.mp4", is_video=True)
    assert module.process(sample) is sample
    assert windows == [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [6, 7, 8]]
    assert instances[0].released
    assert 0 < sample.quality_metrics.scene_coverage_3d <= 1
    assert sample.quality_metrics.camera_ate_rmse == pytest.approx(0, abs=1e-9)
    assert sample.quality_metrics.camera_rpe_trans == pytest.approx(0, abs=1e-9)
    assert sample.quality_metrics.camera_rpe_rot == pytest.approx(0, abs=3e-8)


def test_unavailable_model_keeps_sample(video_sample):
    from ayase.modules.scene_coverage_vggt import SceneCoverageVGGTModule

    module = SceneCoverageVGGTModule()
    assert module.process(video_sample) is video_sample


def test_no_trusted_depth_leaves_coverage_unset(monkeypatch, video_sample):
    import ayase.modules.scene_coverage_vggt as coverage

    module = coverage.SceneCoverageVGGTModule()
    module._ml_available = True
    monkeypatch.setattr(coverage, "_windows", lambda *args: iter([([0, 1], [0, 1])]))
    module._infer_window = lambda frames: (
        np.ones((2, 2, 2)), np.zeros((2, 2, 2)),
        np.repeat(np.eye(3)[None], 2, axis=0), _poses([[0, 0, 0], [1, 0, 0]]),
    )
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    module._vggt = object()
    module.teardown()
    assert module._vggt is None and not module._ml_available


def test_process_counts_untrusted_pixels_and_rejects_mismatched_reference(monkeypatch, video_sample):
    import ayase.modules.scene_coverage_vggt as coverage

    module = coverage.SceneCoverageVGGTModule({
        "pixel_stride": 1,
        "reference_trajectory": _poses([[0, 0, 0], [1, 0, 0], [2, 0, 0]]).tolist(),
    })
    module._ml_available = True
    monkeypatch.setattr(coverage, "_windows", lambda *args: iter([([0, 1], [0, 1])]))
    depths = np.ones((2, 2, 2))
    confidence = np.full_like(depths, 2.0)
    confidence[0, 0, 0] = 0
    module._infer_window = lambda frames: (
        depths, confidence, np.repeat(np.eye(3)[None], 2, axis=0),
        _poses([[0, 0, 0], [0, 0, 0]]),
    )
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.scene_coverage_3d == pytest.approx(6 / 8)
    assert video_sample.quality_metrics.camera_ate_rmse is None
    assert video_sample.quality_metrics.camera_rpe_trans is None
    assert video_sample.quality_metrics.camera_rpe_rot is None
