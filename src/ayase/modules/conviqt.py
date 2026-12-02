"""Estimate video quality using contrastive spatial and temporal representations.

Scores the first complete 16-frame clip using the authors' YouTube-UGC head
and the two-scale feature extraction protocol in their inference demo.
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
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_TEMPORAL = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/conviqt/CONVIQT_checkpoint10.tar"
)
_RIDGE = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/conviqt/YouTube_UGC.save"


class CONVIQTModule(PipelineModule):
    name = "conviqt"
    implementation_status = "implemented"
    implementation_notes = (
        "Two-scale CONTRIQUE features, official temporal GRU and YouTube-UGC Ridge head."
    )
    implementation_review = (
        "Strict encoder and GRU loading; CPU synthetic 16-frame video prediction 2.7112."
    )
    provenance = "published"
    description = "CONVIQT video quality on the YouTube-UGC scale"
    sources = {"conviqt_score": "Madhusudana et al., CONVIQT — https://github.com/pavancm/CONVIQT"}
    metric_groups = {"conviqt_score": "nr_quality"}
    metric_info = {
        "conviqt_score": "YouTube-UGC Ridge prediction on the first 16 frames (higher is better)"
    }
    models = [
        {"id": url.rsplit("/", 1)[1], "type": "other", "url": url}
        for url in (ENCODER_URL, _TEMPORAL, _RIDGE)
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._encoder = self._gru = self._ridge = None

    def setup(self):
        if self.test_mode:
            return
        import torch
        from torch import nn

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        directory = self.config.get("models_dir", "models")
        temporal = download_model_file(
            "conviqt/CONVIQT_checkpoint10.tar",
            resolve_assets_url(_TEMPORAL, self.config),
            directory,
            sha256="5ffe67acdb67a3347f874db19235585b401b30501f0ec87a71967ca7e790d550",
        )
        ridge = download_model_file(
            "conviqt/YouTube_UGC.save",
            resolve_assets_url(_RIDGE, self.config),
            directory,
            sha256="41eca5f39a578b939efbb9c5630d9b72d5317cff2ac3587e82605ac48a7cdf8e",
        )
        network = nn.Module()
        network.gru = nn.GRU(2048, 1024, batch_first=True)
        network.projector = nn.Sequential(
            nn.Linear(1024, 1024, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 128, bias=False),
            nn.BatchNorm1d(128),
        )
        network.load_state_dict(
            torch.load(temporal, map_location="cpu", weights_only=True), strict=True
        )
        self._gru = network.gru.eval().to(self._device)
        self._ridge = ridge_parameters(ridge, 2048)
        self._encoder = spatial_encoder(self.config, self._device)
        self._backend = "conviqt"

    def process(self, sample: Sample) -> Sample:
        if self._encoder is None or not sample.is_video:
            return sample
        try:
            import cv2
            import torch
            from torch.nn.functional import normalize

            cap = cv2.VideoCapture(str(sample.path))
            features = []
            try:
                for _ in range(16):
                    ok, frame = cap.read()
                    if not ok:
                        return sample
                    features.append(
                        frame_features(
                            self._encoder,
                            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                            self._device,
                            video=True,
                        )
                    )
            finally:
                cap.release()
            with torch.inference_mode():
                pooled = []
                for scale in zip(*features):
                    sequence = torch.cat(scale).unsqueeze(0)
                    hidden, _ = self._gru(sequence)
                    pooled.append(normalize(hidden.mean(dim=1), dim=1))
                clip = torch.cat(pooled, dim=1).flatten().cpu().numpy()
            weights, intercept = self._ridge
            score = float(clip @ weights + intercept)
            if np.isfinite(score):
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.conviqt_score = score
        except Exception as exc:
            logger.warning("CONVIQT failed for %s: %s", sample.path, exc)
        return sample
