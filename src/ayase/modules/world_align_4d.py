"""Approximate WorldAlign-style static consistency and camera-motion reward.

MiDaS inverse-depth maps and a RANSAC image homography are compared across
sampled video frames. A residual-flow mask excludes independently moving areas;
the result is not the paper's semantic subject mask or 3D point-cloud
reprojection. Low texture, parallax, dominant foreground motion, occlusion,
cuts and monocular depth errors can invalidate these approximations. The dynamic
VLM score is unavailable. Scores are in [0, 1], with higher values better;
the total is emitted only when both static and camera scores are measurable.

Method inspiration: https://arxiv.org/abs/2610.12382, sections 3.2 and 3.3.
"""

import logging
from typing import Optional

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class WorldAlign4DModule(PipelineModule):
    name = "world_align_4d"
    description = "Approximate world consistency and anti-freeze camera reward"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = (
        "MiDaS depth and RANSAC planar alignment with residual-flow masking; "
        "no semantic subject tracking, 3D reconstruction, or VLM judge."
    )
    implementation_review = "Synthetic CPU tests; pretrained depth inference not validated."
    provenance = "adapted"
    sources = {"*": "WorldAlign (He et al. 2026), https://arxiv.org/abs/2610.12382"}
    deviations = {
        "*": (
            "MiDaS relative inverse depth and optical-flow/RANSAC homography replace "
            "VGGT 3D reprojection and SAM3 tracking; image displacement replaces "
            "camera pose, the reward and aggregation are rescaled, and no VLM is used."
        )
    }
    metric_status = {"world_align_dynamic_score": "unimplemented"}
    metric_groups = {
        "world_align_static_score": "temporal",
        "world_align_camera_motion_reward": "temporal",
        "world_align_dynamic_score": "temporal",
        "world_align_total": "temporal",
    }
    metric_info = {
        "world_align_static_score": "Approximate masked image and relative-depth agreement (0-1)",
        "world_align_camera_motion_reward": "Sigmoid of estimated image-plane camera motion (0-1)",
        "world_align_dynamic_score": "Unavailable: no VLM dynamic-subject checklist",
        "world_align_total": "Mean of measurable static and camera scores (0-1)",
    }
    models = [{
        "id": "midas_v21_small_256.pt",
        "type": "local",
        "task": "MiDaS small relative inverse depth",
        "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
               "depth_map_quality/midas_v21_small_256.pt",
        "auto_download": True,
    }]
    default_config = {
        "subsample": 8,
        "max_size": 512,
        "device": "auto",
        "motion_midpoint": 0.01,
        "motion_scale": 0.005,
        "foreground_flow_threshold": 1.5,
        "min_pair_fraction": 0.5,
    }

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._depth_model = None
        self._backend = "homography"

    def setup(self) -> None:
        if self.test_mode:
            return
        try:
            from ayase.modules.depth_map_quality import DepthMapQualityModule

            depth_config = {
                "model_type": "MiDaS_small",
                "device": self.config.get("device", "auto"),
                "models_dir": self.config.get("models_dir", "models"),
            }
            self._depth_model = DepthMapQualityModule(depth_config)
            self._depth_model.setup()
            if self._depth_model._ml_available:
                self._backend = "midas+homography"
            else:
                self._depth_model = None
        except Exception as exc:
            self._depth_model = None
            logger.warning("WorldAlign depth model unavailable: %s", exc)

    def teardown(self) -> None:
        if self._depth_model is not None:
            self._depth_model.on_dispose()
            self._depth_model = None
        self._backend = "homography"

    def _estimate_depth(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if self._depth_model is None:
            return None
        return self._depth_model._estimate_depth(frame)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        if sample.quality_metrics is not None:
            sample.quality_metrics.world_align_static_score = None
            sample.quality_metrics.world_align_camera_motion_reward = None
            sample.quality_metrics.world_align_dynamic_score = None
            sample.quality_metrics.world_align_total = None
        try:
            import cv2
            from ayase.image import sample_frames

            count = max(2, int(self.config.get("subsample", 8)))
            frames = sample_frames(sample.path, max_frames=count, color="bgr")
            if len(frames) < 2:
                return sample
            max_size = max(64, int(self.config.get("max_size", 512)))
            prepared = []
            for frame in frames:
                h, w = frame.shape[:2]
                scale = min(1.0, max_size / max(h, w))
                if scale < 1:
                    frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
                prepared.append(frame)

            depths = [self._estimate_depth(frame) for frame in prepared]
            motions, statics = [], []
            for index in range(len(prepared) - 1):
                first, second = prepared[index:index + 2]
                if first.shape != second.shape:
                    continue
                alignment = _align_pair(first, second)
                if alignment is None:
                    continue
                matrix, motion = alignment
                motions.append(motion)
                score = _static_score(
                    first, second, depths[index], depths[index + 1], matrix,
                    float(self.config.get("foreground_flow_threshold", 1.5)),
                )
                if score is not None:
                    statics.append(score)

            min_fraction = float(np.clip(self.config.get("min_pair_fraction", 0.5), 0.0, 1.0))
            required = max(1, int(np.ceil((len(prepared) - 1) * min_fraction)))
            if len(motions) < required:
                return sample
            midpoint = float(self.config.get("motion_midpoint", 0.01))
            scale = max(float(self.config.get("motion_scale", 0.005)), 1e-8)
            argument = float(np.clip((float(np.mean(motions)) - midpoint) / scale, -50, 50))
            camera = float(1.0 / (1.0 + np.exp(-argument)))
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.world_align_camera_motion_reward = camera
            if len(statics) >= required:
                static = float(np.mean(statics))
                sample.quality_metrics.world_align_static_score = static
                sample.quality_metrics.world_align_total = (static + camera) / 2.0
        except Exception as exc:
            logger.warning("WorldAlign processing failed for %s: %s", sample.path, exc)
        return sample


def _align_pair(first: np.ndarray, second: np.ndarray):
    """Estimate a spatially supported planar transform and normalized displacement."""
    import cv2

    gray1 = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(gray1, 600, 0.01, 5)
    if points is None or len(points) < 12:
        return None
    target, forward, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, points, None)
    if target is None or forward is None:
        return None
    back, backward, _ = cv2.calcOpticalFlowPyrLK(gray2, gray1, target, None)
    if back is None or backward is None:
        return None
    source = points.reshape(-1, 2)
    target = target.reshape(-1, 2)
    error = np.linalg.norm(back.reshape(-1, 2) - source, axis=1)
    keep = (forward.ravel() > 0) & (backward.ravel() > 0) & (error < 1.0)
    source, target = source[keep], target[keep]
    if len(source) < 12:
        return None
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 2.0)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    inliers = source[mask.ravel().astype(bool)]
    h, w = gray1.shape
    if len(inliers) < 12 or len(inliers) < 0.5 * len(source):
        return None
    hull_area = cv2.contourArea(cv2.convexHull(inliers.astype(np.float32)))
    if hull_area < 0.08 * h * w:
        return None
    xs = np.linspace(w * 0.2, w * 0.8, 3)
    ys = np.linspace(h * 0.2, h * 0.8, 3)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(grid, matrix)
    if not np.isfinite(projected).all():
        return None
    displacement = np.linalg.norm(projected - grid, axis=2)
    motion = float(np.median(displacement) / np.hypot(w, h))
    if motion > 0.5:
        return None
    return matrix, motion


def _static_score(first, second, depth1, depth2, matrix, flow_threshold):
    """Compare planar-warped color and relative depth on the supported background."""
    if depth1 is None or depth2 is None:
        return None
    import cv2

    h, w = first.shape[:2]
    depth1, depth2 = np.asarray(depth1), np.asarray(depth2)
    if depth1.shape != (h, w) or depth2.shape != (h, w):
        return None
    finite1, finite2 = np.isfinite(depth1), np.isfinite(depth2)
    warped_finite = cv2.warpPerspective(finite1.astype(np.uint8), matrix, (w, h)) > 0
    valid = warped_finite & finite2
    warped = cv2.warpPerspective(first, matrix, (w, h))
    gray1 = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    moving = (np.linalg.norm(flow, axis=2) > max(flow_threshold, 0.0)).astype(np.uint8)
    moving = cv2.dilate(moving, np.ones((7, 7), np.uint8)) > 0
    valid &= ~moving
    if np.count_nonzero(valid) < 0.2 * h * w:
        return None
    warped_depth = cv2.warpPerspective(
        np.where(finite1, depth1, 0).astype(np.float32), matrix, (w, h)
    )
    values1, values2 = warped_depth[valid], depth2[valid]
    depth_error = float(np.mean(np.abs(_normalize_depth(values1) - _normalize_depth(values2))))
    color_delta = (warped[valid].astype(np.float32) - second[valid].astype(np.float32)) / 255.0
    color_mse = float(np.mean(color_delta ** 2))
    return float(np.exp(-4.0 * color_mse - 2.0 * depth_error))


def _normalize_depth(values: np.ndarray) -> np.ndarray:
    low, high = np.percentile(values, [5, 95])
    if high - low <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0)
