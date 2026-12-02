"""Estimate compressed-video quality with Swin-B features and SigLIP2 prompts.

Both branches are training-free adaptations. The public challenge repository
does not provide its fitted quality heads.
"""

import logging

import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_SIGLIP = "google/siglip2-base-patch16-224"


class CompressedVQAAEVModule(PipelineModule):
    name = "compressedvqa_aev"
    description = "Multi-stage Swin compression fidelity and no-reference prompted video quality"
    input_type = "video"
    implementation_status = "approximate"
    provenance = {"*": "adapted"}
    sources = {"*": "CompressedVQA-AEV https://arxiv.org/abs/2607.04606"}
    implementation_notes = 'Multi-stage Swin compression fidelity and no-reference prompted video quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses public frozen backbones with feature similarity and prompted "
                       "quality pooling in place of the unavailable challenge regression heads."}
    default_config = {"num_frames": 8, "siglip_model": _SIGLIP, "device": "auto",
                      "nr_scale_weight": 0.25}
    models = [
        {"id": "swin_b", "type": "torchvision", "task": "Multi-stage visual similarity"},
        {"id": _SIGLIP, "type": "huggingface", "task": "Prompt-based perceptual quality"},
    ]
    metric_info = {
        "compressedvqa_aev_fr": "Reference-matched Swin-B feature similarity, optionally in ROI (0–1)",
        "compressedvqa_aev_nr": "Mean SigLIP2 quality preference and Swin-B scale agreement (0–1)",
    }
    metric_groups = {"compressedvqa_aev_fr": "fr_quality", "compressedvqa_aev_nr": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._swin = self._swin_transform = self._siglip = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        from ayase.runtime import resolve_torch_device, shared_model_weights

        self._device = resolve_torch_device(self.config["device"])
        try:
            from torchvision.models import Swin_B_Weights, swin_b

            weights = Swin_B_Weights.DEFAULT
            self._swin = shared_model_weights(
                self, ("aev-swin-b", str(self._device)),
                lambda: swin_b(weights=weights).features.to(self._device).eval(),
            )
            self._swin_transform = weights.transforms()
        except Exception as exc:
            logger.warning("CompressedVQA Swin-B unavailable: %s", exc)
        try:
            from transformers import AutoModel, AutoProcessor

            from ayase.config import resolve_model_path

            identifier = resolve_model_path(
                self.config["siglip_model"], self.config.get("models_dir", "models"),
            )

            def load():
                return (AutoModel.from_pretrained(identifier).to(self._device).eval(),
                        AutoProcessor.from_pretrained(identifier))

            self._siglip, self._processor = shared_model_weights(
                self, ("aev-siglip2", identifier, str(self._device)), load,
            )
        except Exception as exc:
            logger.warning("CompressedVQA SigLIP2 unavailable: %s", exc)

    def _swin_features(self, frames):
        import torch
        from PIL import Image

        values = torch.stack([self._swin_transform(Image.fromarray(frame)) for frame in frames])
        values = values.to(self._device)
        stages = []
        with torch.inference_mode():
            for index, layer in enumerate(self._swin):
                values = layer(values)
                if index % 2:
                    stages.append(values)
        return stages

    @staticmethod
    def _similarity(left, right, spatial=False):
        import torch
        from torch.nn import functional as functional

        scores = []
        for a, b in zip(left, right):
            if not spatial:
                a, b = a.mean(dim=(1, 2)), b.mean(dim=(1, 2))
            scores.append(functional.cosine_similarity(a, b, dim=-1).clamp(0, 1).mean())
        return float(torch.stack(scores).mean().item())

    def _score_fr(self, sample):
        if self._swin is None:
            return None
        import cv2

        from ayase.modules.ivebench import _pairs

        frames = max(1, int(self.config["num_frames"]))
        mask_path = sample.metadata.get("compressedvqa_roi_path")
        roi = None
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or not np.any(mask):
                return None
            roi = cv2.boundingRect(cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST))
        scores = []
        for _, edited, source, selected in _pairs(
            sample.path, sample.reference_path, frames, (256, 256), frames,
        ):
            if not selected:
                continue
            if roi:
                x, y, width, height = roi
                if width == 0 or height == 0:
                    continue
                edited = edited[y:y + height, x:x + width]
                source = source[y:y + height, x:x + width]
            rgb = [cv2.cvtColor(item, cv2.COLOR_BGR2RGB) for item in (edited, source)]
            stages = self._swin_features(rgb)
            scores.append(self._similarity([item[:1] for item in stages],
                                           [item[1:] for item in stages], spatial=True))
        return float(np.mean(scores)) if scores else None

    def _score_nr(self, sample):
        if self._swin is None or self._siglip is None:
            return None
        import cv2
        import torch

        from ayase.image import sample_frames

        frames = sample_frames(sample.path, max_frames=max(1, int(self.config["num_frames"])),
                               color="rgb")
        if not len(frames):
            return None
        scale_weight = float(self.config["nr_scale_weight"])
        if not np.isfinite(scale_weight) or not 0 <= scale_weight <= 1:
            raise ValueError("nr_scale_weight must be in [0, 1]")
        prompts = [
            "a clear, natural, high quality video frame without visible compression artifacts",
            "a low quality video frame with blur, blocking and visible compression artifacts",
        ]
        scores = []
        for frame in frames:
            inputs = self._processor(text=prompts, images=[frame], padding="max_length",
                                     return_tensors="pt").to(self._device)
            with torch.inference_mode():
                logits = self._siglip(**inputs).logits_per_image
                quality = float(logits.softmax(dim=-1)[0, 0].item())
            height, width = frame.shape[:2]
            reduced = cv2.resize(frame, (max(1, width // 2), max(1, height // 2)),
                                 interpolation=cv2.INTER_AREA)
            stages = self._swin_features([frame, reduced])
            agreement = self._similarity([item[:1] for item in stages],
                                          [item[1:] for item in stages])
            scores.append((1 - scale_weight) * quality + scale_weight * agreement)
        return float(np.mean(scores))

    def process(self, sample):
        if not sample.is_video:
            return sample
        fr = nr = None
        if sample.reference_path is not None:
            try:
                fr = self._score_fr(sample)
            except Exception as exc:
                logger.warning("CompressedVQA full-reference failed for %s: %s", sample.path, exc)
        try:
            nr = self._score_nr(sample)
        except Exception as exc:
            logger.warning("CompressedVQA no-reference failed for %s: %s", sample.path, exc)
        fr = fr if fr is not None and np.isfinite(fr) else None
        nr = nr if nr is not None and np.isfinite(nr) else None
        if fr is not None or nr is not None:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.compressedvqa_aev_fr = fr
            sample.quality_metrics.compressedvqa_aev_nr = nr
        return sample

    def on_dispose(self) -> None:
        self._swin = self._swin_transform = self._siglip = self._processor = None
        super().on_dispose()
