"""Fréchet distance between generated and reference upper-body gesture trajectories."""

import logging

import numpy as np

from ayase.base_modules import BatchMetricModule
from ayase.config import download_model_file, resolve_assets_url

logger = logging.getLogger(__name__)
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/fgd/pose_landmarker_lite.task"
_DIGEST = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"


_ENCODER = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/fgd/gesture_encoder.pt"


def _pose_vector(person):
    indices = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24)
    if len(person) < 25 or min(person[i].visibility for i in indices) < 0.5:
        return None
    pts = np.array([(p.x, p.y, -p.z) for p in person])
    pelvis = (pts[23] + pts[24]) / 2
    neck = (pts[11] + pts[12]) / 2
    ears = (pts[7] + pts[8]) / 2
    # The TED topology includes a head tip above the face.
    tip = ears + (ears - neck) * 0.5
    joints = np.stack((pelvis, neck, pts[0], tip, *pts[[12, 14, 16, 11, 13, 15]]))
    bones = joints[1:] - joints[[0, 1, 2, 1, 4, 5, 1, 7, 8]]
    norms = np.linalg.norm(bones, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or norms.min() < 1e-6:
        return None
    return (bones / norms).astype(np.float32).ravel()


class FGDModule(BatchMetricModule):
    name = "fgd"
    implementation_status = "approximate"
    implementation_notes = "Compares distributions of 32-dimensional embeddings from the released 34-frame TED gesture encoder."
    implementation_review = "Released encoder trace verified against its PyTorch checkpoint on Colab."
    description = "Gesture distribution distance in the pretrained TED embedding space"
    provenance = "adapted"
    sources = {"fgd": "Yoon et al., TOG 2020, https://github.com/ai4r/Gesture-Generation-from-Trimodal-Context"}
    deviations = {"fgd": "Maps single-person MediaPipe world landmarks onto nine TED bone directions, including an estimated head tip. Uses consecutive 34-frame windows at 15 Hz."}
    requires_reference = True
    default_config = {}
    models = [{"id": "pose_landmarker_lite.task", "type": "local", "url": _MODEL},
              {"id": "gesture_encoder.pt", "type": "local", "url": _ENCODER}]
    metric_info = {"fgd": "Dataset Fréchet distance in learned gesture space (lower is closer)."}
    metric_groups = {"fgd": "motion"}
    stage_accumulator_safe = True

    def setup(self):
        if self.test_mode:
            return
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        import torch
        from ayase.classical_vqa import checked_asset

        path = checked_asset(self, _ENCODER, "b59000e358b3f973b78c562ca617a6c6b7f8aa183ac65b9daafdcb214e165475")
        self._encoder = torch.jit.load(str(path), map_location="cpu").eval()
        model = download_model_file("fgd/pose_landmarker_lite.task", resolve_assets_url(_MODEL, self.config),
                                    self.config.get("models_dir", "models"), sha256=_DIGEST)
        self._landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model)), num_poses=2)
        )

    def extract_features(self, sample):
        if not sample.is_video or getattr(self, "_landmarker", None) is None:
            return None
        import imageio_ffmpeg
        import mediapipe as mp
        import torch
        from contextlib import closing

        windows, buffer = [], []
        try:
            with closing(imageio_ffmpeg.read_frames(str(sample.path), output_params=["-vf", "fps=15"])) as frames:
                width, height = next(frames)["size"]
                for raw in frames:
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    people = self._landmarker.detect(image).pose_world_landmarks
                    current = _pose_vector(people[0]) if len(people) == 1 else None
                    if current is None:
                        buffer.clear()
                        continue
                    buffer.append(current)
                    if len(buffer) == 34:
                        with torch.inference_mode():
                            embedding = self._encoder(torch.from_numpy(np.stack(buffer))[None])
                        windows.append(embedding[0].numpy())
                        del buffer[:10]
            return np.stack(windows) if windows else None
        except Exception as exc:
            logger.warning("Gesture extraction failed for %s: %s", sample.path, exc)
            return None

    def compute_distribution_metric(self, features, reference_features=None):
        if not features or not reference_features:
            return None
        x, y = np.concatenate(features), np.concatenate(reference_features)
        if min(len(x), len(y)) < 2:
            return None
        cx, cy = np.cov(x.T), np.cov(y.T)
        eigenvalues, vectors = np.linalg.eigh(cx)
        root = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
        cross_trace = np.sqrt(np.maximum(np.linalg.eigvalsh(root @ cy @ root), 0)).sum()
        return float(max(0, np.sum((x.mean(0) - y.mean(0))**2) + np.trace(cx + cy) - 2*cross_trace))

    def teardown(self):
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None
