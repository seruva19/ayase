"""Measure sharpness retention, path tolerance, and visual recall on camera loops.

This iWorld-Bench adaptation uses Laplacian sharpness and DINOv2 CLS tokens.
Path and loop tests assume caller-supplied camera centers in a shared scale.
"""

import logging
import math

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _centers(raw):
    if raw is None:
        return None
    centers = np.asarray(raw, dtype=float)
    if centers.ndim == 3 and centers.shape[1:] == (4, 4):
        centers = centers[:, :3, 3]
    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) < 2:
        raise ValueError("iWorld expects N×3 camera centers or N×4×4 camera-to-world poses")
    if not np.isfinite(centers).all():
        raise ValueError("iWorld trajectory contains non-finite values")
    return centers


class IWorldBenchModule(PipelineModule):
    name = "iworld_bench"
    description = "Video sharpness retention, trajectory tolerance, and loop recall"
    input_type = "video"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {"*": "iWorld-Bench, https://arxiv.org/abs/2605.03941"}
    implementation_notes = 'Video sharpness retention, trajectory tolerance, and loop recall.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "*": "Laplacian and endpoint DINO similarity; caller supplies aligned camera paths and loop status."
    }
    default_config = {
        "subsample": 12,
        "endpoint_fraction": 0.25,
        "trajectory_tolerance": 0.1,
        "target_trajectory": None,
        "observed_trajectory": None,
        "loop_closed": None,
        "model_id": "facebook/dinov2-base",
        "device": "auto",
    }
    models = [{"id": "facebook/dinov2-base", "type": "huggingface", "task": "Loop memory embeddings"}]
    metric_info = {
        "iworld_trajectory_tolerance": "Fraction of aligned camera centers within the configured tolerance",
        "iworld_memory_recall": "Cosine similarity of loop endpoints, clipped to 0–1",
        "iworld_sharpness_retention": "End-to-start Laplacian sharpness ratio, clipped to 0–1",
    }
    metric_groups = dict.fromkeys(metric_info, "temporal")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from transformers import AutoImageProcessor, Dinov2Model

            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device, shared_model_weights

            model_id = resolve_model_path(
                self.config["model_id"], self.config.get("models_dir", "models")
            )
            self._device = resolve_torch_device(self.config["device"])

            def load():
                return (
                    Dinov2Model.from_pretrained(model_id).to(self._device).eval(),
                    AutoImageProcessor.from_pretrained(model_id),
                )

            self._model, self._processor = shared_model_weights(
                self, ("iworld", model_id, str(self._device)), load
            )
        except Exception as exc:
            logger.warning("iWorld loop model unavailable: %s", exc)

    @staticmethod
    def _sharpness(frame):
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_32F).var())

    def _memory(self, first, last):
        import torch

        inputs = self._processor(images=[first, last], return_tensors="pt").to(self._device)
        with torch.inference_mode():
            features = self._model(**inputs).last_hidden_state[:, 0].float()
            return float(torch.nn.functional.cosine_similarity(features[0], features[1], dim=0))

    def _geometry(self, sample):
        tolerance = float(self.config["trajectory_tolerance"])
        if tolerance <= 0 or not math.isfinite(tolerance):
            raise ValueError("iWorld trajectory_tolerance must be finite and positive")
        target_raw = self.config["target_trajectory"]
        observed_raw = self.config["observed_trajectory"]
        target = _centers(sample.metadata.get("camera_trajectory") if target_raw is None else target_raw)
        observed = _centers(
            sample.metadata.get("observed_trajectory") if observed_raw is None else observed_raw
        )
        score = None
        if target is not None and observed is not None:
            if len(target) != len(observed):
                raise ValueError("iWorld target and observed paths require matching timestamps")
            score = float(np.mean(np.linalg.norm(target - observed, axis=1) <= tolerance))

        closed = self.config["loop_closed"]
        if closed is None:
            closed = sample.metadata.get("loop_closed")
        if closed is not None and type(closed) is not bool:
            raise ValueError("iWorld loop_closed must be a boolean")
        if closed is None and target is not None and observed is not None:
            def returns(path):
                offsets = np.linalg.norm(path - path[0], axis=1)
                return offsets[-1] <= tolerance < offsets.max()

            closed = returns(target) and returns(observed)
        return score, closed is True

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        values = {}
        closed = False
        try:
            path_score, closed = self._geometry(sample)
            if path_score is not None:
                values["iworld_trajectory_tolerance"] = path_score
        except Exception as exc:
            logger.warning("iWorld trajectory unavailable for %s: %s", sample.path, exc)
        try:
            from ayase.image import sample_frames

            frames = sample_frames(sample.path, max_frames=max(2, int(self.config["subsample"])))
            if len(frames) >= 2:
                fraction = float(self.config["endpoint_fraction"])
                if not 0 < fraction <= 0.5:
                    raise ValueError("iWorld endpoint_fraction must be in (0, 0.5]")
                count = max(1, int(len(frames) * fraction))
                start = np.mean([self._sharpness(frame) for frame in frames[:count]])
                end = np.mean([self._sharpness(frame) for frame in frames[-count:]])
                if np.isfinite(start) and np.isfinite(end) and start > 0:
                    values["iworld_sharpness_retention"] = float(np.clip(end / start, 0.0, 1.0))
                if closed and self._model is not None:
                    score = self._memory(frames[0], frames[-1])
                    if math.isfinite(score):
                        values["iworld_memory_recall"] = min(1.0, max(0.0, score))
        except Exception as exc:
            logger.warning("iWorld visual measurements unavailable for %s: %s", sample.path, exc)
        if values:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            for field, score in values.items():
                setattr(sample.quality_metrics, field, score)
        return sample

    def teardown(self):
        self._model = self._processor = None
