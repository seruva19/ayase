"""Estimate six kinds of diversity within a collection of videos.

This DiVid-inspired approximation combines CLIP and DINOv2 embeddings, compact
image Gram statistics, and affine-compensated optical flow. Each result is a
dataset-level score in [0, 1], where higher means more diversity. It is not a
reproduction of the published DiVid protocol.
"""

import logging
from itertools import combinations

import numpy as np

from ayase.base_modules import BatchMetricModule
from ayase.image import arrays_to_pil, sample_frames
from ayase.models import Sample

logger = logging.getLogger(__name__)

_AXES = ("semantic", "style", "subject", "scene", "motion", "camera")
_VISUAL_AXES = frozenset(("semantic", "style", "subject", "scene"))


class DiVidModule(BatchMetricModule):
    name = "divid"
    description = "Six-axis video dataset diversity using visual features and optical flow"
    input_type = "vid"
    implementation_status = "approximate"
    provenance = "adapted"
    implementation_notes = (
        "Independent CLIP, compact RGB/gradient Gram, DINOv2, and optical-flow "
        "representations with center/corner crop approximations; bounded pairwise "
        "distances replace the original DiVid protocol."
    )
    implementation_review = "Pretrained inference not validated."
    sources = {"*": "DiVid, https://arxiv.org/abs/2610.01661"}
    deviations = {
        "*": (
            "Ayase adaptation: CLIP image features, foreground center and background "
            "corner crops, compact RGB/gradient Gram features, affine-compensated "
            "Farneback flow, and bounded pairwise distances; not source-comparable."
        )
    }
    default_config = {
        "subsample": 8,
        "device": "auto",
        "models_dir": "models",
        "clip_model": "openai/clip-vit-base-patch32",
        "dino_model": "facebook/dinov2-base",
        "motion_scale": 0.02,
        "camera_scale": 0.02,
    }
    models = [
        {
            "id": "openai/clip-vit-base-patch32",
            "type": "huggingface",
            "task": "Semantic and background image embeddings",
        },
        {
            "id": "facebook/dinov2-base",
            "type": "huggingface",
            "task": "Foreground crop embeddings",
        },
    ]
    metric_info = {
        "divid_semantic": "CLIP whole-frame pairwise cosine diversity (0–1, higher=more diverse)",
        "divid_style": "RGB/gradient Gram pairwise cosine diversity (0–1, higher=more diverse)",
        "divid_subject": "DINOv2 center-crop pairwise cosine diversity (0–1, higher=more diverse)",
        "divid_scene": "CLIP corner-crop pairwise cosine diversity (0–1, higher=more diverse)",
        "divid_motion": "Residual-flow pairwise RBF diversity (0–1, higher=more diverse)",
        "divid_camera": "Affine camera-motion pairwise RBF diversity (0–1, higher=more diverse)",
        "divid_overall": "Mean of all six axis diversities, defined only when all are available",
    }
    metric_groups = {f"divid_{axis}": "dataset" for axis in (*_AXES, "overall")}

    def __init__(self, config=None):
        super().__init__(config)
        self._device = "cpu"
        self._clip_model = None
        self._clip_processor = None
        self._dino_model = None
        self._dino_processor = None
        self._published = False
        self.last_scores = {}

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config.get("device", "auto"))
        except Exception as exc:
            logger.warning("DiVid: device setup failed: %s", exc)
            return
        self._setup_clip()
        self._setup_dino()

    def _setup_clip(self):
        try:
            from transformers import CLIPModel, CLIPProcessor

            from ayase.config import resolve_model_path
            from ayase.runtime import from_pretrained_with_attention, shared_runtime_resource

            model_id = resolve_model_path(self.config["clip_model"], self.config["models_dir"])

            def load():
                model = from_pretrained_with_attention(
                    CLIPModel, model_id, self.config, device=self._device, use_safetensors=True
                ).to(self._device).eval()
                return model, CLIPProcessor.from_pretrained(model_id)

            self._clip_model, self._clip_processor = shared_runtime_resource(
                self,
                ("hf_clip", model_id, self._device,
                 str(self.config.get("attention_backend", "auto")), "safetensors"),
                load,
            )
        except Exception as exc:
            logger.warning("DiVid: CLIP unavailable; semantic and scene skipped: %s", exc)

    def _setup_dino(self):
        try:
            from transformers import AutoImageProcessor, AutoModel

            from ayase.config import resolve_model_path
            from ayase.runtime import from_pretrained_with_attention, shared_runtime_resource

            model_id = resolve_model_path(self.config["dino_model"], self.config["models_dir"])

            def load():
                model = from_pretrained_with_attention(
                    AutoModel, model_id, self.config, device=self._device, use_safetensors=True
                ).to(self._device).eval()
                return model, AutoImageProcessor.from_pretrained(model_id)

            self._dino_model, self._dino_processor = shared_runtime_resource(
                self,
                ("hf_vision", model_id, self._device,
                 str(self.config.get("attention_backend", "auto")), "safetensors"),
                load,
            )
        except Exception as exc:
            logger.warning("DiVid: DINOv2 unavailable; subject skipped: %s", exc)

    def on_execute(self):
        self.reset_cohort()

    def reset_cohort(self) -> None:
        super().reset_cohort()
        self._published = False
        self.last_scores = {}

    def process(self, sample: Sample) -> Sample:
        try:
            return super().process(sample)
        except Exception as exc:
            logger.warning("DiVid: processing failed for %s: %s", sample.path, exc)
            return sample

    def extract_reference_features(self, sample):
        # This is within-dataset diversity, not a reference distribution metric.
        return None

    def extract_features(self, sample: Sample):
        if not sample.is_video:
            return None
        frames = sample_frames(sample.path, max_frames=max(1, int(self.config["subsample"])),
                               color="rgb")
        if not frames:
            return None
        features = {}
        if self._clip_model is not None:
            for axis, view in (("semantic", "whole"), ("scene", "corners")):
                try:
                    views = frames if view == "whole" else [_corner_view(f) for f in frames]
                    features[axis] = _mean_embedding(self._encode_clip(views, sample, view))
                except Exception as exc:
                    logger.warning("DiVid: %s extraction failed for %s: %s", axis, sample.path, exc)
        if self._dino_model is not None:
            try:
                crops = [_center_view(frame) for frame in frames]
                features["subject"] = _mean_embedding(self._encode_subject(crops))
            except Exception as exc:
                logger.warning("DiVid: subject extraction failed for %s: %s", sample.path, exc)
        try:
            features["style"] = np.mean([_style_gram(frame) for frame in frames], axis=0)
        except Exception as exc:
            logger.warning("DiVid: style extraction failed for %s: %s", sample.path, exc)
        try:
            motion, camera = _flow_descriptors(frames)
            features["motion"], features["camera"] = motion, camera
        except Exception as exc:
            logger.warning("DiVid: flow extraction failed for %s: %s", sample.path, exc)
        features = {key: value for key, value in features.items() if value is not None}
        return features or None

    def _encode_clip(self, frames, sample, view):
        from ayase.runtime import cached_clip_image_features, media_state_key

        embeddings = cached_clip_image_features(
            self, self._clip_model, self._clip_processor, arrays_to_pil(frames),
            model_key=self.config["clip_model"], device=self._device,
            cache_key=("divid", view, int(self.config["subsample"]), media_state_key(sample.path)),
        )
        return embeddings.detach().float().cpu().numpy()

    def _encode_subject(self, frames):
        import torch

        inputs = self._dino_processor(images=arrays_to_pil(frames), return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.inference_mode():
            result = self._dino_model(**inputs)
        return result.last_hidden_state[:, 0, :].float().cpu().numpy()

    def _axis_scores(self, features):
        scores = {}
        for axis in _AXES:
            vectors = []
            for item in features:
                vector = item.get(axis)
                if vector is None:
                    continue
                try:
                    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
                except (TypeError, ValueError):
                    continue
                if not vector.size or not np.isfinite(vector).all():
                    continue
                if axis in _VISUAL_AXES:
                    norm = np.linalg.norm(vector)
                    if not np.isfinite(norm) or norm <= 1e-12:
                        continue
                    vector = vector / norm
                vectors.append(vector)
            total = 0.0
            count = 0
            scale = max(float(self.config.get(f"{axis}_scale", 0.02)), 1e-12)
            for left, right in combinations(vectors, 2):
                if left.shape != right.shape:
                    continue
                if axis in _VISUAL_AXES:
                    distance = (1.0 - np.clip(np.dot(left, right), -1.0, 1.0)) / 2.0
                else:
                    distance = -np.expm1(-0.5 * (np.linalg.norm(left - right) / scale) ** 2)
                total += float(distance)
                count += 1
            if count:
                scores[f"divid_{axis}"] = float(np.clip(total / count, 0.0, 1.0))
        if len(scores) == len(_AXES):
            scores["divid_overall"] = float(np.mean(list(scores.values())))
        return scores

    def compute_distribution_metric(self, features, reference_features=None):
        return self._axis_scores(features).get("divid_overall")

    def post_process(self, all_samples):
        if self._published:
            return
        self.last_scores = self._axis_scores(self._feature_cache)
        if self.pipeline is not None and hasattr(self.pipeline, "add_dataset_metric"):
            for name, value in self.last_scores.items():
                self.pipeline.add_dataset_metric(name, value)
        self._published = True

    def on_dispose(self):
        # BatchMetricModule would otherwise compute and emit an extra "divid" score.
        self._feature_cache.clear()
        self._reference_cache.clear()
        self._clip_model = self._clip_processor = None
        self._dino_model = self._dino_processor = None
        super().on_dispose()


def _mean_embedding(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or not embeddings.shape[0]:
        return None
    norms = np.linalg.norm(embeddings, axis=1)
    valid = np.isfinite(embeddings).all(axis=1) & np.isfinite(norms) & (norms > 1e-12)
    if not valid.any():
        return None
    return np.mean(embeddings[valid] / norms[valid, None], axis=0)


def _center_view(frame):
    height, width = frame.shape[:2]
    return frame[height // 4:max(height // 4 + 1, 3 * height // 4),
                 width // 4:max(width // 4 + 1, 3 * width // 4)]


def _corner_view(frame):
    # The four outer quadrants avoid the central subject but are not segmentation.
    height, width = frame.shape[:2]
    quarter_h, quarter_w = max(1, height // 4), max(1, width // 4)
    return np.concatenate((
        np.concatenate((frame[:quarter_h, :quarter_w], frame[:quarter_h, -quarter_w:]), axis=1),
        np.concatenate((frame[-quarter_h:, :quarter_w], frame[-quarter_h:, -quarter_w:]), axis=1),
    ), axis=0)


def _style_gram(frame):
    import cv2

    rgb = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    channels = np.dstack((rgb, dx, dy, np.ones_like(gray))).reshape(-1, 6)
    gram = channels.T @ channels / len(channels)
    return gram[np.triu_indices(6)].astype(np.float64)


def _flow_descriptors(frames):
    """Mean residual flow and affine motion per sampled interval, in frame units."""
    import cv2

    if len(frames) < 2:
        return None, None
    gray = [cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_RGB2GRAY)
            for frame in frames]
    grid_y, grid_x = np.mgrid[4:128:8, 4:128:8]
    points = np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float32)
    motion_rows, camera_rows = [], []
    for first, second in zip(gray, gray[1:]):
        if np.array_equal(first, second):
            motion_rows.append(np.zeros(5))
            camera_rows.append(np.zeros(4))
            continue
        flow = cv2.calcOpticalFlowFarneback(first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        displacements = flow[grid_y, grid_x].reshape(-1, 2)
        valid = np.isfinite(displacements).all(axis=1)
        if valid.sum() < 3:
            continue
        src, delta = points[valid], displacements[valid]
        affine, _ = cv2.estimateAffinePartial2D(
            src, src + delta, method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if affine is None or not np.isfinite(affine).all():
            continue
        predicted = src @ affine[:, :2].T + affine[:, 2] - src
        residual = (delta - predicted) / 128.0
        magnitudes = np.linalg.norm(residual, axis=1)
        motion_rows.append(np.array([
            residual[:, 0].mean(), residual[:, 1].mean(), magnitudes.mean(),
            np.sqrt(np.mean(magnitudes ** 2)), np.percentile(magnitudes, 90),
        ]))
        scale = np.hypot(affine[0, 0], affine[1, 0])
        if not np.isfinite(scale) or scale <= 0:
            motion_rows.pop()
            continue
        camera_rows.append(np.array([
            affine[0, 2] / 128.0, affine[1, 2] / 128.0,
            np.arctan2(affine[1, 0], affine[0, 0]), np.log(scale),
        ]))
    if not motion_rows:
        return None, None
    motion = np.mean(motion_rows, axis=0)
    cameras = np.stack(camera_rows)
    camera = np.concatenate((cameras.mean(axis=0), np.sqrt(np.mean(cameras ** 2, axis=0))))
    return motion, camera
