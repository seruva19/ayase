"""Measure full-reference image distortion with the DeepWSD distance.

``sample.path`` is compared as the distorted image with the corresponding
``sample.reference_path``; no prompt is used. For videos, this wrapper samples
up to ``subsample`` frames independently from each file, pairs them by sampled
order, resizes each pair to their minimum common dimensions, and averages the
frame scores. Inputs are converted to RGB float tensors in [0, 1].
``deepwsd_score`` is a distance (lower is better; no fixed range is enforced).
The official RGB and five VGG16 layer distances use L2 pooling and patch transport.

Primary source: https://github.com/Buka-Xing/DeepWSD
"""

import logging
from typing import Optional

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class DeepWSDModule(PipelineModule):
    name = "deepwsd"
    implementation_status = "implemented"
    implementation_notes = "Official six-level DeepWSD transport, L2 pooling and inference logarithm with pretrained VGG16."
    implementation_review = (
        "CPU synthetic image and video identity distances 0; distorted distances 8.554 and 8.515."
    )
    provenance = "published"
    models = [{"id": "vgg16", "type": "torchvision", "task": "ImageNet VGG16 feature pyramid"}]
    deviations = {"deepwsd_score": "Videos average sampled frame-pair scores."}
    sources = {
        "deepwsd_score": "DeepWSD (Liao et al., ACM MM 2022) — per the paper's design — https://github.com/Buka-Xing/DeepWSD",
    }
    description = "DeepWSD Wasserstein distance FR image quality"
    default_config = {"subsample": 4}
    metric_groups = {
        "deepwsd_score": "fr_quality",
    }

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._ml_available = False
        self._model = None
        self._device = None
        self._backend = "unavailable"

    def setup(self) -> None:
        if self.test_mode:
            return
        from ayase.runtime import resolve_torch_device
        from ayase.third_party.deepwsd.model import DeepWSD

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        self._model = DeepWSD().eval().to(self._device)
        self._ml_available = True
        self._backend = "deepwsd"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        if not self._ml_available:
            return sample
        # FR metric — needs reference
        reference = getattr(sample, "reference_path", None)
        if reference is None:
            return sample
        try:
            import cv2
            import torch

            ref_frames = self._load_frames(str(reference), sample.is_video)
            dist_frames = self._load_frames(str(sample.path), sample.is_video)
            if not ref_frames or not dist_frames:
                return sample

            n = min(len(ref_frames), len(dist_frames))
            scores = []
            device = self._device
            for i in range(n):
                ref_rgb = cv2.cvtColor(ref_frames[i], cv2.COLOR_BGR2RGB)
                dist_rgb = cv2.cvtColor(dist_frames[i], cv2.COLOR_BGR2RGB)
                h = min(ref_rgb.shape[0], dist_rgb.shape[0])
                w = min(ref_rgb.shape[1], dist_rgb.shape[1])
                ref_rgb = cv2.resize(ref_rgb, (w, h))
                dist_rgb = cv2.resize(dist_rgb, (w, h))
                from PIL import Image
                from ayase.third_party.deepwsd.utils import prepare_image

                ref_t = prepare_image(Image.fromarray(ref_rgb)).to(device)
                dist_t = prepare_image(Image.fromarray(dist_rgb)).to(device)
                with torch.inference_mode():
                    score = self._model(dist_t, ref_t, as_loss=False).item()
                scores.append(score)

            if scores and np.isfinite(scores).all():
                sample.quality_metrics.deepwsd_score = float(np.mean(scores))
        except Exception as e:
            logger.warning("DeepWSD processing failed: %s", e)
        return sample

    def _load_frames(self, path: str, is_video: bool) -> list:
        import cv2

        subsample = self.config.get("subsample", 4)
        frames = []
        if is_video:
            from ayase.image import sample_frames

            return sample_frames(path, max_frames=subsample, color="bgr", floor_stride=True)
        else:
            frame = cv2.imread(path)
            if frame is not None:
                frames.append(frame)
        return frames
