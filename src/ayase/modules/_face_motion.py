"""Reference comparisons on timestamped MediaPipe face and body trajectories."""

import logging

import cv2
import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule
from ._blendshape_utils import BlendshapeExtractor, MODEL_URL, categories_to_vector
from ._mp_seq import _iter_frames
from .tmd_bench import _POSE_URL, _task_pose_sequence

logger = logging.getLogger(__name__)
FACE = {"id": "face_landmarker.task", "type": "local", "url": MODEL_URL,
        "task": "MediaPipe face landmarks, blendshapes and head pose"}
POSE = {"id": "pose_landmarker_full.task", "type": "local", "url": _POSE_URL,
        "task": "MediaPipe shoulder and wrist trajectories"}
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269,
        267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318,
        324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
         300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


def video_fps(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Missing frame rate for {path}")
    return fps


def pose_asset(config):
    from ayase.config import download_model_file, resolve_assets_url

    return download_model_file("mediapipe/pose_landmarker_full.task",
                               resolve_assets_url(_POSE_URL, config),
                               config.get("models_dir", "models"))


def face_coordinates(landmarks, width, height):
    """Eye-centered coordinates in eye-width units, with a face-local basis."""
    pts = np.asarray([(p.x * width, p.y * height, p.z * width) for p in landmarks])
    horizontal = pts[263] - pts[33]
    scale = np.linalg.norm(horizontal)
    if scale < 1e-6:
        return None
    horizontal /= scale
    normal = np.cross(horizontal, pts[152] - pts[10])
    length = np.linalg.norm(normal)
    if length < 1e-6:
        return None
    normal /= length
    basis = np.stack([horizontal, np.cross(normal, horizontal), normal], axis=1)
    return (pts - (pts[263] + pts[33]) / 2) @ basis / scale


def aligned(left, right):
    """Pair observations by nearest time within half a frame of the faster clip."""
    lt, lv, lf = left
    rt, rv, rf = right
    if lf > rf:
        b, a = aligned(right, left)
        return a, b
    pos = np.searchsorted(rt, lt)
    prev = np.maximum(pos - 1, 0)
    pos = np.minimum(pos, len(rt) - 1)
    best = np.where(abs(rt[prev] - lt) <= abs(rt[pos] - lt), prev, pos)
    keep = abs(rt[best] - lt) <= 0.50001 / rf
    return lv[keep], rv[best[keep]]


def correlations(values):
    if len(values) < 4:
        raise ValueError("At least four observations needed for correlations")
    centered = values - values.mean(axis=0)
    lengths = np.linalg.norm(centered, axis=0)
    normalized = np.divide(centered, lengths, out=np.zeros_like(centered),
                           where=lengths > 1e-8)
    matrix = normalized.T @ normalized
    return matrix[np.triu_indices_from(matrix, 1)]


def similarity(left, right):
    length = np.linalg.norm(left) * np.linalg.norm(right)
    if length > 1e-12:
        return float(np.clip(np.dot(left, right) / length, -1, 1))
    return None


class FaceMotionModule(PipelineModule):
    requires_reference = True
    input_type = "video"
    models = [FACE]
    default_config = {"max_frames": 1800}
    use_gestures = False
    geometry = False

    def setup(self):
        if self.test_mode:
            return
        self.extractor = BlendshapeExtractor(
            self.config.get("models_dir", "models"), config=self.config, num_faces=1,
            output_facial_transformation_matrixes=not self.geometry,
        )
        self.extractor.setup(self.name)
        if self.use_gestures:
            self.pose_path = pose_asset(self.config)

    def trajectory(self, path):
        fps = video_fps(path)
        limit = int(self.config["max_frames"])
        mp = self.extractor.mediapipe
        wrists = {}
        if self.use_gestures:
            sequence = _task_pose_sequence(path, fps, 1, limit, self.pose_path)
            if sequence is None:
                return None
            for points, index in zip(*sequence):
                joints = points[[11, 12, 15, 16]]
                scale = np.linalg.norm(joints[0, :2] - joints[1, :2])
                if joints[:, 3].min() >= 0.5 and scale > 1e-5:
                    wrists[index] = ((joints[2:, :3] - joints[:2, :3]) / scale).ravel()
        times, values = [], []
        with self.extractor.create_landmarker() as detector:
            for index, rgb in _iter_frames(path, 1, limit):
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, round(1000 * index / fps))
                if not result.face_landmarks:
                    continue
                if self.geometry:
                    xyz = face_coordinates(result.face_landmarks[0], rgb.shape[1], rgb.shape[0])
                    value = self.geometry_features(xyz) if xyz is not None else None
                else:
                    shapes = categories_to_vector(result.face_blendshapes[0])
                    if shapes is None or not result.facial_transformation_matrixes:
                        continue
                    pose = result.facial_transformation_matrixes[0][:3, :3].ravel()
                    value = np.r_[shapes, pose]
                    if self.use_gestures:
                        if index not in wrists:
                            continue
                        value = np.r_[value, wrists[index]]
                if value is not None and np.isfinite(value).all():
                    times.append(index / fps)
                    values.append(value)
        return (np.asarray(times), np.asarray(values), fps) if values else None

    def process(self, sample):
        if not sample.is_video or not sample.reference_path or not getattr(self, "extractor", None):
            return sample
        try:
            left = self.trajectory(sample.path)
            right = self.trajectory(sample.reference_path)
            if left is not None and right is not None:
                for field, value in self.compare(left, right).items():
                    if value is not None and np.isfinite(value):
                        if sample.quality_metrics is None:
                            sample.quality_metrics = QualityMetrics()
                        setattr(sample.quality_metrics, field, float(value))
        except Exception as exc:
            logger.warning("%s failed on %s: %s", self.name, sample.path, exc)
        return sample
