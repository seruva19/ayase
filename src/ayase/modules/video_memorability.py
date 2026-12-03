"""Predict frame-level image memorability with ResMem and average across a clip."""

import logging
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from ayase.image import load_pil_image, sample_frames
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class VideoMemorabilityModule(PipelineModule):
    name = "video_memorability"
    implementation_status = "approximate"
    implementation_notes = "ResMem predicts memorability for individual images. Uniform frame averaging omits temporal context and video-specific training."
    description = "Mean ResMem image memorability over uniform video frames"
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    sources = {"video_memorability": "Needell and Bainbridge, ResMem https://github.com/Brain-Bridge-Lab/resmem"}
    deviations = {"video_memorability": implementation_notes}
    default_config = {"subsample": 5, "device": "auto"}
    url = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/1fe504931775625c31c2d59ea14ea0e45f50c6b0/video_memorability/model.pt"
    models = [{"id": "model.pt", "type": "local", "url": url, "task": "ResMem image memorability"}]
    metric_info = {"video_memorability": "Mean frame memorability predicted by ResMem (0–1)."}
    metric_groups = {"video_memorability": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._ml_available = False
        self._backend = None

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from ayase.classical_vqa import checked_asset
            from ayase.config import resolve_assets_url
            from ayase.runtime import resolve_torch_device
            from .morpheus import _ensure_source

            rev = "1e413adbc96fed14097bda809bd527d7e99e2686"
            source = "https://codeload.github.com/Brain-Bridge-Lab/resmem/zip/" + rev
            cache = Path(self.config.get("models_dir", "models")).resolve()
            root = _ensure_source(resolve_assets_url(source, self.config), rev,
                                  cache / ".ayase" / "sources" / ("resmem-" + rev), ("resmem/model.py",))
            sys.path.insert(0, str(root))
            try:
                from resmem import model
                if not Path(model.__file__).resolve().is_relative_to(root):
                    raise ImportError("ResMem resolved outside its pinned source tree")
                network = model.ResMem(pretrained=False)
            finally:
                sys.path.remove(str(root))
            weights = checked_asset(self, self.url,
                                    "8e4b8ab0ac338909add68a674e9bd4c1602350731abe7f97bc060dc159706a53")
            network.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
            self._device = resolve_torch_device(self.config["device"])
            self._model = network.to(self._device).eval()
            self._transform = model.transformer
            self._backend = "resmem"
            self._ml_available = True
        except Exception as exc:
            logger.warning("ResMem setup failed: %s", exc)

    def _compute_memorability(self, frames):
        import torch
        with torch.inference_mode():
            values = [self._model(self._transform(frame).unsqueeze(0).to(self._device)).item()
                      for frame in frames]
        return float(np.mean(values)) if values and np.isfinite(values).all() else None

    def process(self, sample):
        if not self._ml_available:
            return sample
        try:
            if sample.is_video:
                frames = [Image.fromarray(f) for f in sample_frames(
                    sample.path, int(self.config["subsample"]), color="rgb")]
            else:
                image = load_pil_image(sample.path)
                frames = [image.convert("RGB")] if image is not None else []
            value = self._compute_memorability(frames)
            if value is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.video_memorability = value
        except Exception as exc:
            logger.warning("ResMem failed on %s: %s", sample.path, exc)
        return sample
