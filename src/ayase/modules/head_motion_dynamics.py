"""Talking-head motion complexity using the THEval dynamics equation.

The published backend uses FaceXFormer poses and the RetinaFace box centers
used by THEval. MediaPipe provides a separately identified approximation.
"""

import hashlib
import importlib
import logging
import math
import sys
from threading import Lock
from types import ModuleType
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from ayase._internvl_regression import _atomic_write
from ayase.config import download_model_file
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

from ._blendshape_utils import (
    MODEL_FILENAME,
    MODEL_REPO_ID,
    MODEL_REVISION,
    MODEL_URL,
    BlendshapeExtractor,
    select_face_index,
)

logger = logging.getLogger(__name__)


_FX_REPO = "kartiknarayan/facexformer"
_FX_REV = "fd12148d0b1949bb98602544d4b257f42eef774d"
_FX_SOURCE = "10fe8291f8a64e2ca1daf938e3e0007bd860303b"
_FX_URL = f"https://huggingface.co/{_FX_REPO}/resolve/{_FX_REV}/ckpts/model.pt"
_FX_SHA = "327a755849ba64d336fb96589ff87b27e84a12be1ecf8bcfaa503d66f803286d"
_FX_FILES = {
    "facexformer.py": "007076ec43c718858d75c755f940776c9f17bac07173b65316b38388db9f8d90",
    "transformer.py": "df8ac36e5bd9d367837efc3012b9c2e675b75ab6983a2ea25e2a85dba6d0b237",
}


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"FaceXFormer artifact checksum mismatch: {path}")


def _facexformer_class(models_dir):
    base = f"https://raw.githubusercontent.com/Kartik-3004/facexformer/{_FX_SOURCE}/network/models"
    stem = f"facexformer/{_FX_SOURCE}"
    target = Path(models_dir).expanduser().resolve() / stem / "source"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in _FX_FILES.items():
        path = download_model_file(f"{stem}/upstream/{name}", f"{base}/{name}", models_dir)
        _verify(path, digest)
        data = path.read_bytes().replace(b"swin_b(weights='IMAGENET1K_V1')", b"swin_b(weights=None)")
        _atomic_write(target / name, data)
    key = hashlib.sha256(str(target).encode()).hexdigest()[:16]
    package_name = f"_ayase_facexformer_{key}"
    package = ModuleType(package_name)
    package.__path__ = [str(target)]
    sys.modules.setdefault(package_name, package)
    return importlib.import_module(f"{package_name}.facexformer").FaceXFormer


def _load_facexformer(models_dir, device):
    import torch

    model_type = _facexformer_class(models_dir)
    path = download_model_file(f"facexformer/{_FX_REV}/model.pt", _FX_URL, models_dir)
    _verify(path, _FX_SHA)
    model = model_type()
    with torch.serialization.safe_globals([Counter]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict_backbone"], strict=True)
    return model.to(device).eval()


def head_motion_dynamics(
    pitch: Sequence[float],
    yaw: Sequence[float],
    roll: Sequence[float],
    trans_x: Sequence[float],
    trans_y: Sequence[float],
) -> Optional[float]:
    """Apply THEval's head-motion complexity equation exactly."""
    axes = [np.asarray(values, dtype=np.float64) for values in (pitch, yaw, roll)]
    translations = [np.asarray(values, dtype=np.float64) for values in (trans_x, trans_y)]
    if not axes[0].size or any(values.size != axes[0].size for values in axes + translations):
        return None
    if not all(np.isfinite(values).all() for values in axes + translations):
        return None
    average_std = float(np.mean([np.std(values) for values in axes]))
    derivative_variances = [
        float(np.var(np.diff(values))) if values.size > 2 else 0.0 for values in axes
    ]
    average_derivative_variance = float(np.mean(derivative_variances))
    average_translation_variance = (
        float(np.mean([np.var(values) for values in translations]))
        if axes[0].size > 1
        else 0.0
    )
    score = math.sqrt(
        max(0.0, average_std * average_derivative_variance + average_translation_variance)
    )
    return score if math.isfinite(score) else None


def pose_and_center(
    matrix: np.ndarray, landmarks: Sequence[object], width: int, height: int
) -> Optional[Tuple[float, float, float, float, float]]:
    """Convert a MediaPipe facial transform and landmarks to THEval inputs."""
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all() or not landmarks:
        return None
    angles = cv2.RQDecomp3x3(transform[:3, :3])[0]
    xs = np.asarray([float(getattr(point, "x")) for point in landmarks]) * width
    ys = np.asarray([float(getattr(point, "y")) for point in landmarks]) * height
    values = (float(angles[0]), float(angles[1]), float(angles[2]), float(np.mean(xs)), float(np.mean(ys)))
    return values if all(math.isfinite(value) for value in values) else None


class HeadMotionDynamicsModule(PipelineModule):
    name = "head_motion_dynamics"
    implementation_status = "implemented"
    provenance = {
        "head_motion_dynamics_score": "published",
        "head_motion_dynamics_mediapipe_score": "adapted",
    }
    sources = {"*": "THEval Eq.26 - https://github.com/Newbyl/THEval"}
    deviations = {
        "head_motion_dynamics_mediapipe_score": "MediaPipe estimates angles and landmark-center translation.",
    }
    description = "THEval pose/derivative/translation head-motion complexity"
    implementation_notes = 'THEval pose/derivative/translation head-motion complexity.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {"num_faces": 1, "face_index": None, "batch_size": 8, "device": "auto"}
    models = [
        {"id": _FX_REPO, "type": "huggingface", "url": _FX_URL, "revision": _FX_REV,
         "task": "FaceXFormer head pose regression for THEval"},
        {"id": "retina-face", "type": "pip_package", "task": "THEval RetinaFace detector"},
        {"id": MODEL_REPO_ID, "type": "huggingface", "url": MODEL_URL, "revision": MODEL_REVISION,
         "task": f"Fallback pose and landmarks ({MODEL_FILENAME})"},
    ]
    metric_info = {
        "head_motion_dynamics_score": "Published THEval complexity from FaceXFormer poses and RetinaFace centers",
        "head_motion_dynamics_mediapipe_score": "Approximate THEval complexity from MediaPipe",
    }
    metric_groups = {name: "motion" for name in metric_info}

    def __init__(self, config=None):
        super().__init__(config)
        self._extractor = BlendshapeExtractor(
            self.config.get("models_dir", "models"),
            config=self.config,
            num_faces=int(self.config.get("num_faces", 1)),
            face_index=self.config.get("face_index"),
            output_facial_transformation_matrixes=True,
        )
        self._ml_available = False
        self._backend = "unavailable"
        self._facexformer = self._retinaface = None
        self._device = "cpu"
        self._inference_lock = Lock()

    def on_mount(self) -> None:
        try:
            super().on_mount()
        except Exception as exc:
            logger.info("HeadMotionDynamics managed backend unavailable: %s", exc)
            self._enable_fallback()
            self._mounted = self._ml_available

    def setup(self) -> None:
        if self.test_mode:
            return
        try:
            from retinaface import RetinaFace
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config["device"])
            self._facexformer = _load_facexformer(self.config.get("models_dir", "models"), self._device)
            self._retinaface = RetinaFace
            self._backend = "facexformer"
            self._ml_available = True
        except Exception as exc:
            logger.info("HeadMotionDynamics FaceXFormer unavailable: %s", exc)
            self._enable_fallback()

    def _enable_fallback(self):
        self._ml_available = self._extractor.setup("HeadMotionDynamics")
        self._backend = self._extractor.backend

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video:
            return sample
        try:
            with self._inference_lock:
                if self._backend == "facexformer":
                    try:
                        score = self._score_facexformer(sample.path)
                        field = "head_motion_dynamics_score"
                    except Exception as exc:
                        logger.warning("FaceXFormer path failed; trying MediaPipe: %s", exc)
                        self._enable_fallback()
                        if not self._ml_available:
                            return sample
                        score = self._score_video(sample.path)
                        field = "head_motion_dynamics_mediapipe_score"
                else:
                    score = self._score_video(sample.path)
                    field = "head_motion_dynamics_mediapipe_score"
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                setattr(sample.quality_metrics, field, score)
        except Exception as exc:
            logger.warning("HeadMotionDynamics failed for %s: %s", sample.path, exc)
        return sample

    def _facexformer_batch(self, images):
        import torch

        if not images:
            return []
        pixels = torch.stack(images).to(self._device)
        task = torch.full((len(images),), 2, dtype=torch.long, device=self._device)
        labels = {"headpose": torch.zeros((len(images), 3), device=self._device)}
        with torch.inference_mode():
            output = self._facexformer(pixels, labels, task)[1]
        return torch.rad2deg(output).float().cpu().numpy()

    def _score_facexformer(self, video_path):
        from PIL import Image
        from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

        transform = Compose([
            Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        batch_size = max(1, int(self.config["batch_size"]))
        crops, centers, rows = [], [], []

        def flush():
            poses = self._facexformer_batch(crops)
            rows.extend([*pose, *center] for pose, center in zip(poses, centers))
            crops.clear()
            centers.clear()

        cap = cv2.VideoCapture(str(video_path))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = self._retinaface.detect_faces(rgb)
                index = int(self.config["face_index"] or 0)
                if not isinstance(faces, dict) or not 0 <= index < len(faces):
                    continue
                x1, y1, x2, y2 = list(faces.values())[index]["facial_area"]
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = Image.fromarray(rgb).crop((int(x1), int(y1), int(x2), int(y2)))
                crops.append(transform(crop))
                centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
                if len(crops) == batch_size:
                    flush()
            flush()
        finally:
            cap.release()
        return head_motion_dynamics(*zip(*rows)) if rows else None

    def _score_video(self, video_path: Path) -> Optional[float]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            return None
        trajectories = [[] for _ in range(5)]
        previous_ms = -1
        frame_index = 0
        try:
            with self._extractor.create_landmarker() as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    timestamp_ms = max(int(round(frame_index / fps * 1000.0)), previous_ms + 1)
                    previous_ms = timestamp_ms
                    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    image = self._extractor.mediapipe.Image(
                        image_format=self._extractor.mediapipe.ImageFormat.SRGB, data=rgb
                    )
                    result = landmarker.detect_for_video(image, timestamp_ms)
                    selected = select_face_index(result, self._extractor.face_index)
                    matrices = result.facial_transformation_matrixes or []
                    if selected is not None and selected < len(matrices):
                        values = pose_and_center(
                            matrices[selected], result.face_landmarks[selected], frame.shape[1], frame.shape[0]
                        )
                        if values is not None:
                            for trajectory, value in zip(trajectories, values):
                                trajectory.append(value)
                    frame_index += 1
        finally:
            cap.release()
        return head_motion_dynamics(*trajectories)
