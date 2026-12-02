"""Estimate human anatomy, joint continuity and foot skating from video pose.

This is a heuristic Ayase adaptation inspired by HumanScore and HuM-Eval, not
their published scores. It uses image-space MediaPipe landmarks, so perspective,
occlusion, camera movement and pose-estimation errors can affect the result.
All scores are in [0, 1], with higher indicating fewer observed violations.
"""

import logging

import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_BODY = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
_BONES = ((11, 13), (13, 15), (12, 14), (14, 16),
          (23, 25), (25, 27), (24, 26), (26, 28))
_ANGLES = ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28))
_FEET = (27, 28, 29, 30, 31, 32)


def _biomechanics_scores(points, indices, fps, stride, visibility=0.5,
                         expected_frames=None, aspect_ratio=1.0,
                         min_joint_angle=20.0, acceleration_limit=7200.0,
                         floor_tolerance=0.15, vertical_limit=0.2,
                         skate_limit=0.2):
    """Return anatomy, kinematics and foot-skating proxies, or None if unobserved.

    Lengths are normalized by the shoulder-to-hip midpoint distance. Angular
    acceleration uses three consecutive sampled frames. Foot thresholds are
    expressed in torso lengths (or torso lengths/second for velocities).
    """
    points = np.asarray(points, dtype=float)
    indices = np.asarray(indices)
    if (points.ndim != 3 or points.shape[1] < 33 or points.shape[2] < 4
            or len(points) != len(indices) or len(points) == 0
            or not np.isfinite(fps) or fps <= 0 or stride < 1
            or not np.isfinite(aspect_ratio) or aspect_ratio <= 0
            or not np.isfinite(visibility) or not 0 <= visibility <= 1
            or not np.isfinite(min_joint_angle) or min_joint_angle <= 0
            or not np.isfinite(acceleration_limit) or acceleration_limit <= 0
            or not np.isfinite(floor_tolerance) or floor_tolerance < 0
            or not np.isfinite(vertical_limit) or vertical_limit < 0
            or not np.isfinite(skate_limit) or skate_limit <= 0):
        return None, None, None
    if (indices.ndim != 1 or not np.all(np.isfinite(indices))
            or np.any(indices < 0) or np.any(np.diff(indices) <= 0)):
        return None, None, None

    xy = points[:, :, :2].copy()
    xy[:, :, 0] *= aspect_ratio
    visible = np.isfinite(points[:, :, :4]).all(axis=-1) & (points[:, :, 3] >= visibility)
    if not visible[:, _BODY].any():
        return None, None, None
    torso_visible = visible[:, (11, 12, 23, 24)].all(axis=1)
    shoulders = (xy[:, 11] + xy[:, 12]) / 2
    hips = (xy[:, 23] + xy[:, 24]) / 2
    scale = np.linalg.norm(shoulders - hips, axis=-1)
    torso_visible &= np.isfinite(scale) & (scale > 1e-8)

    # Compare each limb's torso-normalized length to its own temporal median.
    deviations = []
    for first, second in _BONES:
        valid = torso_visible & visible[:, first] & visible[:, second]
        lengths = np.linalg.norm(xy[:, first] - xy[:, second], axis=-1)
        valid &= np.isfinite(lengths) & (lengths > 1e-8)
        if valid.sum() < 2:
            continue
        ratios = lengths[valid] / scale[valid]
        median = np.median(ratios)
        deviations.extend(np.clip(np.abs(ratios / median - 1) / 0.5, 0, 1))
    anatomy = None
    if deviations:
        inferred = int(indices[-1] // stride) + 1
        frame_count = max(len(points), inferred, int(expected_frames or 0))
        coverage = visible[:, _BODY].sum() / (frame_count * len(_BODY))
        anatomy = float(coverage * (1 - np.mean(deviations)))

    # The unsigned projected angle can detect extreme folding, not bend direction.
    angles = np.full((len(points), len(_ANGLES)), np.nan)
    for column, (first, joint, last) in enumerate(_ANGLES):
        a = xy[:, first] - xy[:, joint]
        b = xy[:, last] - xy[:, joint]
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid = (visible[:, first] & visible[:, joint] & visible[:, last]
                 & np.isfinite(denominator) & (denominator > 1e-8))
        cosine = np.sum(a[valid] * b[valid], axis=1) / denominator[valid]
        angles[valid, column] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    contiguous = np.diff(indices) == stride
    kinematics = None
    if len(points) >= 3:
        valid_triples = (np.isfinite(angles[:-2]) & np.isfinite(angles[1:-1])
                         & np.isfinite(angles[2:])
                         & contiguous[:-1, None] & contiguous[1:, None])
        if valid_triples.any():
            angle_penalties = np.clip((min_joint_angle - angles[np.isfinite(angles)])
                                      / min_joint_angle, 0, 1)
            acceleration = np.abs(angles[2:] - 2 * angles[1:-1] + angles[:-2])
            acceleration *= (fps / stride) ** 2
            smoothness_penalty = np.clip(
                (acceleration[valid_triples] - acceleration_limit) / acceleration_limit, 0, 1
            )
            kinematics = float((1 - np.mean(angle_penalties))
                               * (1 - np.mean(smoothness_penalty)))

    # Approximate the floor by the lower envelope of visible feet in the clip.
    kinetics = None
    feet_y = xy[:, _FEET, 1]
    feet_visible = visible[:, _FEET]
    if len(points) >= 2 and feet_visible.any():
        floor = np.quantile(feet_y[feet_visible], 0.9)
        penalties = []
        for foot in _FEET:
            valid = (visible[:-1, foot] & visible[1:, foot] & torso_visible[:-1]
                     & torso_visible[1:] & contiguous)
            near_floor = ((xy[:-1, foot, 1] >= floor - floor_tolerance * scale[:-1])
                          & (xy[1:, foot, 1] >= floor - floor_tolerance * scale[1:]))
            velocity = (xy[1:, foot] - xy[:-1, foot]) * (fps / stride)
            pair_scale = (scale[:-1] + scale[1:]) / 2
            vertical = np.abs(velocity[:, 1]) / np.where(pair_scale > 1e-8, pair_scale, 1)
            horizontal = np.abs(velocity[:, 0]) / np.where(pair_scale > 1e-8, pair_scale, 1)
            stance = valid & near_floor & (vertical <= vertical_limit)
            if stance.any():
                penalties.extend(np.clip((horizontal[stance] - skate_limit) / skate_limit, 0, 1))
        if penalties:
            kinetics = float(1 - np.mean(penalties))
    return anatomy, kinematics, kinetics


class HumanScoreBiomechanicsModule(PipelineModule):
    name = "humanscore_biomechanics"
    description = "Human pose anatomy, joint continuity and foot-skating proxies"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = (
        "Heuristic image-space MediaPipe adaptation; no force, ground plane, camera motion "
        "or signed joint direction is reconstructed. Scores are not the published metrics."
    )
    provenance = {"*": "adapted"}
    sources = {"*": "HumanScore https://arxiv.org/abs/2604.20157; "
                    "HuM-Eval https://arxiv.org/abs/2604.25361"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses torso-normalized 2D MediaPipe pose heuristics instead of "
                        "the papers' full 3D motion and learned visual/pose models."}
    default_config = {
        "pose_fps": 24.0,
        "max_pose_frames": 1800,
        "pose_visibility": 0.5,
        "min_joint_angle": 20.0,
        "acceleration_limit": 7200.0,
        "floor_tolerance": 0.15,
        "vertical_limit": 0.2,
        "skate_limit": 0.2,
    }
    models = [{"id": "pose_landmarker_full.task", "type": "other", "auto_download": True,
               "task": "MediaPipe BlazePose body landmarks (legacy solutions or task model)"}]
    metric_info = {
        "humanscore_anatomy": "Visible-body coverage and torso-normalized limb length consistency (0-1)",
        "humanscore_kinematics": "Projected elbow/knee angle plausibility and continuity (0-1)",
        "humanscore_kinetics": "Image-space stance foot-skating proxy, not measured force (0-1)",
        "humanscore_overall": "Mean of all three available biomechanics proxies (0-1)",
    }
    metric_groups = {
        "humanscore_anatomy": "pose", "humanscore_kinematics": "pose",
        "humanscore_kinetics": "pose", "humanscore_overall": "pose",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = None
        self._pose_model = None

    def setup(self):
        if self.test_mode:
            return
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._backend = "solutions"
            else:
                from ayase.config import download_model_file, resolve_assets_url
                from ayase.modules.tmd_bench import _POSE_URL

                self._pose_model = download_model_file(
                    "mediapipe/pose_landmarker_full.task", resolve_assets_url(_POSE_URL, self.config),
                    self.config.get("models_dir", "models"),
                )
                self._backend = "tasks"
        except Exception as exc:
            logger.warning("HumanScore pose setup failed: %s", exc)

    def _pose_sequence(self, path, fps, stride, limit):
        if self._backend == "tasks":
            from ayase.modules.tmd_bench import _task_pose_sequence

            return _task_pose_sequence(path, fps, stride, limit, self._pose_model)
        if self._backend == "solutions":
            from ayase.modules._mp_seq import body_pose_seq

            return body_pose_seq(path, fps=float(self.config["pose_fps"]), max_frames=limit)
        return None

    def process(self, sample):
        if self.test_mode or self._backend is None or not sample.is_video:
            return sample
        try:
            import cv2

            capture = cv2.VideoCapture(str(sample.path))
            try:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                capture.release()
            if not np.isfinite(fps) or fps <= 0:
                return sample
            target_fps = float(self.config["pose_fps"])
            limit = int(self.config["max_pose_frames"])
            if not np.isfinite(target_fps) or target_fps < 0 or limit <= 0:
                return sample
            stride = max(1, round(fps / target_fps)) if target_fps > 0 else 1
            pose = self._pose_sequence(sample.path, fps, stride, limit)
            if pose is None:
                return sample
            expected_frames = min(limit, (frame_count + stride - 1) // stride) if frame_count > 0 else None
            aspect_ratio = width / height if np.isfinite(width) and np.isfinite(height) and width > 0 and height > 0 else 1.0
            anatomy, kinematics, kinetics = _biomechanics_scores(
                *pose, fps, stride, float(self.config["pose_visibility"]), expected_frames,
                aspect_ratio, float(self.config["min_joint_angle"]),
                float(self.config["acceleration_limit"]), float(self.config["floor_tolerance"]),
                float(self.config["vertical_limit"]), float(self.config["skate_limit"]),
            )
            scores = (anatomy, kinematics, kinetics)
            if any(value is not None for value in scores):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.humanscore_anatomy = anatomy
                sample.quality_metrics.humanscore_kinematics = kinematics
                sample.quality_metrics.humanscore_kinetics = kinetics
                sample.quality_metrics.humanscore_overall = (
                    float(np.mean(scores)) if all(value is not None for value in scores) else None
                )
        except Exception as exc:
            logger.warning("HumanScore biomechanics failed for %s: %s", sample.path, exc)
        return sample
