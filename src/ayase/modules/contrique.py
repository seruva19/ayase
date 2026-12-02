"""Estimate no-reference image quality with CONTRIQUE and its KonIQ Ridge regressor.

Video scores average frame predictions. Higher scores indicate higher quality.
"""

import logging

import numpy as np

from ayase._contrastive_quality import (
    ENCODER_URL,
    frame_features,
    ridge_parameters,
    spatial_encoder,
)
from ayase.config import download_model_file, resolve_assets_url
from ayase.image import load_representative_frame, sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_RIDGE = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/contrique/Koniq.save"


class CONTRIQUEModule(PipelineModule):
    name = "contrique"
    implementation_status = "implemented"
    implementation_notes = (
        "Released ResNet-50 encoder and KonIQ Ridge applied to full- and half-resolution features."
    )
    implementation_review = (
        "Strict encoder load and CPU inference: synthetic image 55.398, synthetic video 45.774."
    )
    provenance = "published"
    sources = {
        "contrique_score": "Madhusudana et al., CONTRIQUE — https://github.com/pavancm/CONTRIQUE"
    }
    deviations = {"contrique_score": "Videos average uniformly sampled image scores."}
    description = "CONTRIQUE image quality on the KonIQ scale"
    default_config = {"subsample": 5}
    metric_groups = {"contrique_score": "nr_quality"}
    models = [
        {"id": "CONTRIQUE_checkpoint25.tar", "type": "other", "url": ENCODER_URL},
        {"id": "Koniq.save", "type": "other", "url": _RIDGE},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._encoder = self._ridge = None

    def setup(self):
        if self.test_mode:
            return
        self._device = resolve_torch_device(self.config.get("device", "auto"))
        path = download_model_file(
            "contrique/Koniq.save",
            resolve_assets_url(_RIDGE, self.config),
            self.config.get("models_dir", "models"),
            sha256="ab9595ba7af8784636b881bd3dc8db3335d8476648fd6362c1ad60df6ea6a44d",
        )
        self._ridge = ridge_parameters(path, 4096)
        self._encoder = spatial_encoder(self.config, self._device)
        self._backend = "contrique"

    def process(self, sample: Sample) -> Sample:
        if self._encoder is None:
            return sample
        try:
            import torch

            if sample.is_video:
                frames = sample_frames(
                    sample.path, max_frames=self.config["subsample"], color="rgb"
                )
            else:
                frames = [load_representative_frame(sample.path, color="rgb")]
            weights, intercept = self._ridge
            scores = []
            for frame in frames:
                if frame is not None:
                    features = frame_features(self._encoder, frame, self._device)
                    vector = torch.cat(features, dim=1).flatten().cpu().numpy()
                    scores.append(float(vector @ weights + intercept))
            if scores and np.isfinite(scores).all():
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.contrique_score = float(np.mean(scores))
        except Exception as exc:
            logger.warning("CONTRIQUE failed for %s: %s", sample.path, exc)
        return sample
