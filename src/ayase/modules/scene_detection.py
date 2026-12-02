"""Scene stability metric via scene change detection.

Measures how temporally stable a video is — single continuous scenes
score high (1.0), rapid-cut montages score low (→0).

Uses the real TransNetV2 shot-boundary model. When TransNetV2 is not
installed the scene fields are left unset (no threshold-guess fallback).
"""

import logging
from typing import Optional

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class SceneDetectionModule(PipelineModule):
    name = "scene_detection"
    implementation_status = "implemented"
    input_type = "vid"
    deprecated = True
    provenance = {
        "avg_scene_duration": "utility",
        "scene_stability": "own",
        "scene_detection_count": "utility",
    }
    sources = {
        "avg_scene_duration": "TransNetV2 — https://github.com/soCzech/TransNetV2",
    }
    description = "Scene stability metric — penalises rapid cuts (0-1, higher=more stable)"
    implementation_notes = 'Scene stability metric — penalises rapid cuts (0-1, higher=more stable).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {"threshold": 0.5, "device": "auto"}
    models = [
        {"id": "transnetv2-pytorch==1.0.5", "type": "pip_package", "task": "Shot boundaries"},
    ]
    metric_info = {"scene_detection_count": "Number of TransNetV2 scenes in the video"}
    metric_groups = {
        "avg_scene_duration": "scene",
        "scene_stability": "temporal",
        "scene_detection_count": "scene",
    }

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._ml_available = False
        self._model = None
        self._backend = None

    def setup(self) -> None:
        if self.test_mode:
            self._backend = "unavailable"
            return

        try:
            from transnetv2_pytorch import TransNetV2
            from ayase.runtime import resolve_torch_device

            self._model = TransNetV2(device=resolve_torch_device(self.config["device"]))
            self._ml_available = True
            self._backend = "transnetv2"
            logger.info("TransNetV2 model loaded")
        except Exception as exc:
            self._ml_available = False
            self._backend = "unavailable"
            logger.warning(
                "scene_detection: TransNetV2 unavailable: %s", exc
            )

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or not self._ml_available:
            return sample

        try:
            scenes, duration = self._detect_transnet(sample)
            if scenes == 0 or duration <= 0:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.scene_stability = 1.0 / (1.0 + 5.0 * (scenes - 1) / duration)
            metrics.avg_scene_duration = duration / scenes
            metrics.scene_detection_count = float(scenes)
        except Exception as e:
            logger.warning("Scene stability scoring failed: %s", e)
        return sample

    def _detect_transnet(self, sample: Sample) -> tuple:
        """Return the number of scenes and the decoded duration in seconds."""
        import cv2

        cap = cv2.VideoCapture(str(sample.path))
        predict_frames = getattr(self._model, "predict_frames", None)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                return 0, 0.0

            if callable(predict_frames):
                frames = []
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    resized = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                if not frames:
                    return 0, 0.0
                predictions, _ = self._predict_decoded(frames, predict_frames)
            else:
                _, predictions, _ = self._model.predict_video(str(sample.path))
        finally:
            cap.release()

        if hasattr(predictions, "detach"):
            predictions = predictions.detach().cpu().numpy()
        predictions = np.asarray(predictions).reshape(-1)
        if not len(predictions) or not np.isfinite(predictions).all():
            return 0, 0.0
        scenes = self._model.predictions_to_scenes(predictions, self.config["threshold"])
        return len(scenes), len(predictions) / fps

    def _predict_decoded(self, frames, predict_frames):
        import torch

        video = torch.from_numpy(np.stack(frames)).to(self._model.device)
        return predict_frames(video, quiet=True)
