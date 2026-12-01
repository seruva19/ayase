"""Estimate cross-view scene support and camera errors using stock VGGT.

Every decoded video frame is processed in bounded overlapping windows. Coverage
is the fraction of all sampled pixels whose confident depth is supported by
another view in the same window, not a reconstruction of the entire scene or an
independent quality ground truth. Pixels are sampled on a regular grid, with
``pixel_stride=1`` evaluating every output pixel. The pretrained model's crop
preprocessing and monocular scale ambiguity apply. Window poses are joined using their overlapping cameras
and depth maps; this is not a published streaming variant of VGGT.

An optional ``reference_trajectory`` is a frame-matched list of OpenCV c2w 4x4
matrices. Estimated camera centers are aligned to the reference by a single
Umeyama similarity transform. ATE is the translation RMSE in reference units;
consecutive-frame RPE translation is RMSE in reference units and rotation is
geodesic-angle RMSE in radians. A trajectory with an undefined scale, malformed
poses, or a different number of frames leaves all trajectory metrics unset.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _windows(path, size: int, overlap: int):
    """Yield frame indices and RGB frames, keeping at most one window in memory."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames, indices = [], []
    index = 0
    try:
        while True:
            added = 0
            ended = False
            while len(frames) < size:
                ok, frame = capture.read()
                if not ok:
                    ended = True
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                indices.append(index)
                index += 1
                added += 1
            if len(frames) >= 2 and added:
                yield indices, frames
            if ended:
                break
            indices, frames = indices[-overlap:], frames[-overlap:]
    finally:
        capture.release()


def _support_counts(depths, confidence, intrinsics, c2w, threshold, rel_tol, abs_tol, stride,
                    first_source=0):
    """Count supported, all sampled, and trusted source pixels across the window."""
    n, height, width = depths.shape
    yy, xx = np.mgrid[0:height:stride, 0:width:stride]
    x, y = xx.ravel(), yy.ravel()
    pixels = np.stack((x, y, np.ones_like(x)), axis=0)
    supported_count = eligible_count = 0
    inverse_poses = np.linalg.inv(c2w)
    for source in range(first_source, n):
        depth = depths[source, y, x]
        conf = confidence[source, y, x]
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(conf) & (conf >= threshold)
        if not np.any(valid):
            continue
        points = np.linalg.solve(intrinsics[source], pixels[:, valid]) * depth[valid]
        points = np.concatenate((points, np.ones((1, points.shape[1]))), axis=0)
        supported = np.zeros(points.shape[1], dtype=bool)
        for target in range(n):
            if target == source:
                continue
            target_points = (inverse_poses[target] @ c2w[source] @ points)[:3]
            z = target_points[2]
            projected = intrinsics[target] @ target_points
            valid_z = np.isfinite(z) & (z > 0) & np.isfinite(projected).all(axis=0)
            safe_z = np.where(valid_z, projected[2], 1.0)
            valid_z &= np.isfinite(safe_z) & (np.abs(safe_z) > 1e-12)
            safe_z = np.where(valid_z, safe_z, 1.0)
            u, v = projected[0] / safe_z, projected[1] / safe_z
            inside = valid_z & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
            candidates = np.flatnonzero(inside & ~supported)
            if not len(candidates):
                continue
            ix = np.rint(u[candidates]).astype(int)
            iy = np.rint(v[candidates]).astype(int)
            other_depth = depths[target, iy, ix]
            other_conf = confidence[target, iy, ix]
            agrees = (
                np.isfinite(other_depth)
                & (other_depth > 0)
                & np.isfinite(other_conf)
                & (other_conf >= threshold)
                & (np.abs(z[candidates] - other_depth) <= abs_tol + rel_tol * other_depth)
            )
            supported[candidates[agrees]] = True
            if supported.all():
                break
        supported_count += int(supported.sum())
        eligible_count += int(valid.sum())
    return supported_count, (n - first_source) * len(x), eligible_count


def _proper_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def _join_window(local_poses, old_poses, local_depth, old_depth, local_conf, old_conf,
                 threshold):
    """Place local poses in the preceding window's frame using overlap and Sim(3)."""
    count = len(old_poses)
    candidates = old_poses[:, :3, :3] @ np.swapaxes(local_poses[:count, :3, :3], 1, 2)
    rotation = _proper_rotation(candidates.mean(axis=0))

    # Corresponding overlap-frame depths give scale even for a stationary camera.
    local_d = local_depth[:count, ::4, ::4]
    old_d = old_depth[:, ::4, ::4]
    local_c = local_conf[:count, ::4, ::4]
    old_c = old_conf[:, ::4, ::4]
    valid = (
        np.isfinite(local_d) & np.isfinite(old_d) & (local_d > 0) & (old_d > 0)
        & np.isfinite(local_c) & np.isfinite(old_c)
        & (local_c >= threshold) & (old_c >= threshold)
    )
    scale = float(np.median(old_d[valid] / local_d[valid])) if np.any(valid) else float("nan")
    local_centers = local_poses[:count, :3, 3] @ rotation.T
    old_centers = old_poses[:, :3, 3]
    if not np.isfinite(scale) or scale <= 0:
        x = local_centers - local_centers.mean(axis=0)
        y = old_centers - old_centers.mean(axis=0)
        denom = float(np.sum(x * x))
        if denom <= 1e-12:
            return None
        scale = float(np.sum(x * y) / denom)
        if not np.isfinite(scale) or scale <= 0:
            return None
    translation = (old_centers - scale * local_centers).mean(axis=0)
    result = np.array(local_poses, dtype=np.float64, copy=True)
    result[:, :3, :3] = rotation @ local_poses[:, :3, :3]
    result[:, :3, 3] = scale * (local_poses[:, :3, 3] @ rotation.T) + translation
    return result, scale


def _valid_poses(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2:
        return False
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        return False
    rotations = poses[:, :3, :3]
    return bool(
        np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), atol=1e-4)
        and np.allclose(np.linalg.det(rotations), 1.0, atol=1e-4)
    )


def _trajectory_errors(estimated, reference):
    """Return Umeyama-aligned ATE and consecutive 6DoF RPE, or None."""
    est = np.asarray(estimated, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if not _valid_poses(est) or not _valid_poses(ref) or len(est) != len(ref):
        return None
    x, y = est[:, :3, 3], ref[:, :3, 3]
    xmean, ymean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xmean, y - ymean
    variance = float(np.sum(xc * xc) / len(x))
    if variance <= 1e-12:
        return None
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(signs) @ vt
    scale = float(np.dot(singular, signs) / variance)
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    translation = ymean - scale * (rotation @ xmean)
    aligned = est.copy()
    aligned[:, :3, :3] = rotation @ est[:, :3, :3]
    aligned[:, :3, 3] = scale * (x @ rotation.T) + translation
    ate = np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - y) ** 2, axis=1)))
    est_relative = np.linalg.inv(aligned[:-1]) @ aligned[1:]
    ref_relative = np.linalg.inv(ref[:-1]) @ ref[1:]
    error = np.linalg.inv(ref_relative) @ est_relative
    trans = np.linalg.norm(error[:, :3, 3], axis=1)
    cos = np.clip((np.trace(error[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
    angle = np.arccos(cos)
    return float(ate), float(np.sqrt(np.mean(trans ** 2))), float(np.sqrt(np.mean(angle ** 2)))


class SceneCoverageVGGTModule(PipelineModule):
    name = "scene_coverage_vggt"
    input_type = "video"
    description = "Cross-view 3D support and reference camera trajectory errors with VGGT"
    implementation_status = "approximate"
    implementation_notes = (
        "Stock VGGT in overlapping windows; cross-view depth support is a self-consistency "
        "proxy, not independent geometric validation or a published streaming method."
    )
    implementation_review = "Pinned source inspected; synthetic CPU tests; pretrained inference unvalidated."
    provenance = "own"
    sources = {"*": "VGGT model: https://github.com/facebookresearch/vggt"}
    deviations = {"*": "Ayase-defined cross-view support and window stitching using stock VGGT; no published streaming variant is implemented."}
    default_config = {
        "model_id": "facebook/VGGT-1B",
        "device": "auto",
        "window_size": 8,
        "window_overlap": 2,
        "pixel_stride": 4,
        "confidence_threshold": 1.5,
        "depth_relative_tolerance": 0.1,
        "depth_absolute_tolerance": 0.0,
        "reference_trajectory": None,
    }
    metric_groups = {
        "scene_coverage_3d": "spatial",
        "camera_ate_rmse": "motion",
        "camera_rpe_trans": "motion",
        "camera_rpe_rot": "motion",
    }
    metric_info = {
        "scene_coverage_3d": "Fraction of regular-grid pixels with confident depth and cross-view reprojection support (0-1; higher is better; pixel_stride=1 checks every output pixel)",
        "camera_ate_rmse": "Camera-center ATE RMSE after Umeyama similarity alignment (reference units; lower is better)",
        "camera_rpe_trans": "Consecutive 6DoF RPE translation RMSE after similarity alignment (reference units; lower is better)",
        "camera_rpe_rot": "Consecutive 6DoF RPE geodesic rotation RMSE (radians; lower is better)",
    }
    models = [{"id": "facebook/VGGT-1B", "type": "huggingface", "task": "Depth and camera reconstruction"}]

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._vggt = None
        self._backend = None
        self._ml_available = False
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device, shared_runtime_resource
            from vggt.models.vggt import VGGT

            self._device = resolve_torch_device(self.config.get("device", "auto"))
            model_id = self.config.get("model_id", "facebook/VGGT-1B")
            model_path = resolve_model_path(model_id, self.config.get("models_dir", "models"))
            self._vggt = shared_runtime_resource(
                self, ("vggt", model_path, str(self._device)),
                lambda: VGGT.from_pretrained(model_path).to(self._device).eval(),
            )
            self._backend = "vggt"
            self._ml_available = True
        except Exception as exc:
            logger.warning("scene_coverage_vggt: could not load VGGT: %s", exc)

    def teardown(self):
        self._vggt = None
        self._backend = None
        self._ml_available = False

    def _infer_window(self, frames):
        import torch
        from PIL import Image
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        prepared = []
        for frame in frames:
            height, width = frame.shape[:2]
            resized_height = max(14, round(height * (518 / width) / 14) * 14)
            resized = Image.fromarray(frame).resize((518, resized_height), Image.Resampling.BICUBIC)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            if resized_height > 518:
                top = (resized_height - 518) // 2
                array = array[top:top + 518]
            prepared.append(array.transpose(2, 0, 1))
        images = torch.from_numpy(np.stack(prepared)).to(self._device)
        with torch.inference_mode():
            prediction = self._vggt(images)
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                prediction["pose_enc"], images.shape[-2:]
            )
            def to_numpy(tensor):
                return tensor.detach().cpu().float().numpy()

            extrinsic = to_numpy(extrinsic)[0]
            intrinsic = to_numpy(intrinsic)[0]
            depth = to_numpy(prediction["depth"])[0, ..., 0]
            confidence = to_numpy(prediction["depth_conf"])[0]
        n = len(frames)
        if (extrinsic.shape != (n, 3, 4) or intrinsic.shape != (n, 3, 3)
                or depth.ndim != 3 or depth.shape[0] != n or confidence.shape != depth.shape):
            raise ValueError("unexpected VGGT output shapes")
        world_to_camera = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        world_to_camera[:, :3, :] = extrinsic
        return depth, confidence, intrinsic, np.linalg.inv(world_to_camera)

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video:
            return sample
        try:
            size = int(self.config.get("window_size", 8))
            overlap = int(self.config.get("window_overlap", 2))
            stride = int(self.config.get("pixel_stride", 4))
            threshold = float(self.config.get("confidence_threshold", 1.5))
            rel_tol = float(self.config.get("depth_relative_tolerance", 0.1))
            abs_tol = float(self.config.get("depth_absolute_tolerance", 0.0))
            if size < 2 or not 1 <= overlap < size or stride < 1:
                raise ValueError("window_size must be >= 2, 0 < window_overlap < window_size, and pixel_stride >= 1")
            if not all(np.isfinite(v) for v in (threshold, rel_tol, abs_tol)) or min(rel_tol, abs_tol) < 0:
                raise ValueError("confidence threshold and nonnegative depth tolerances must be finite")
            supported = sampled = trusted = 0
            poses = []
            previous = None
            pose_chain_valid = True
            for indices, frames in _windows(sample.path, size, overlap):
                depth, confidence, intrinsic, local_poses = self._infer_window(frames)
                first_source = 0 if previous is None else overlap
                good, total, valid = _support_counts(
                    depth, confidence, intrinsic, local_poses, threshold, rel_tol, abs_tol,
                    stride, first_source,
                )
                supported += good
                sampled += total
                trusted += valid
                scale = 1.0
                world_poses = local_poses
                if previous is not None and pose_chain_valid:
                    old_ids, old_poses, old_depth, old_conf = previous
                    if indices[:len(old_ids)] != old_ids:
                        raise ValueError("window overlap does not match")
                    joined = _join_window(
                        local_poses, old_poses, depth, old_depth, confidence, old_conf, threshold
                    )
                    if joined is None:
                        pose_chain_valid = False
                    else:
                        world_poses, scale = joined
                if pose_chain_valid:
                    poses.extend(world_poses[first_source:])
                previous = (
                    indices[-overlap:], world_poses[-overlap:],
                    depth[-overlap:] * scale, confidence[-overlap:],
                )
            if trusted and sampled:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.scene_coverage_3d = supported / sampled
            reference = self.config.get("reference_trajectory")
            if reference is not None and pose_chain_valid and poses:
                errors = _trajectory_errors(np.stack(poses), reference)
                if errors is None:
                    logger.warning("scene_coverage_vggt: trajectory is invalid, unmatched, or scale-degenerate")
                else:
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    (sample.quality_metrics.camera_ate_rmse,
                     sample.quality_metrics.camera_rpe_trans,
                     sample.quality_metrics.camera_rpe_rot) = errors
        except Exception as exc:
            logger.warning("scene_coverage_vggt failed: %s", exc)
        return sample
