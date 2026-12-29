"""Aesthetic quality estimation using Aesthetic Predictor V2.5 (SigLIP-based).

Scores images/video frames on the model's native 1-10 scale. Higher scores
indicate better perceptual aesthetic quality. Processes up to 5 uniformly
sampled frames for video input."""

import logging
import numpy as np
from PIL import Image
from typing import Optional

from ayase.image import sample_frames
from ayase.models import Sample, ValidationIssue, ValidationSeverity, QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class AestheticModule(PipelineModule):
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    name = "aesthetic"
    implementation_status = "implemented"
    implementation_notes = "Loads aesthetic-predictor-v2-5 real SigLIP regression head and averages logits across selected frames; duplicate is explicitly the identical compatibility output."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    provenance = {
        "aesthetic_v25_score": "adapted",
        "aesthetic_v25_dup": "adapted",
    }
    sources = {
        "*": "Aesthetic Predictor V2.5 (discus0434, SigLIP) — https://github.com/discus0434/aesthetic-predictor-v2-5",
    }
    deviations = {
        "*": "The source is an image metric; Ayase averages video frames selected by num_frames (default 5). aesthetic_v25_dup stores the identical value as a compatibility output, not an independent text-alignment metric.",
    }
    description = "Estimates aesthetic quality using Aesthetic Predictor V2.5"
    default_config = {
        "num_frames": 5,
        "trust_remote_code": True,
        "model_revision": None,
    }
    metric_groups = {
        "aesthetic_v25_score": "aesthetic",
        "aesthetic_v25_dup": "aesthetic",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._preprocessor = None
        self._device = "cpu"
        self._ml_available = False

    def _inference_dtype(self):
        import torch

        return torch.float32 if self.config.get("dtype") == "float32" else torch.bfloat16

    def setup(self) -> None:
        try:
            import torch
            from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading Aesthetic Predictor V2.5 on {self._device}...")

            self._model, self._preprocessor = convert_v2_5_from_siglip(
                low_cpu_mem_usage=True,
                trust_remote_code=self.config.get("trust_remote_code", True),
            )
            self._model = self._model.to(self._inference_dtype()).to(self._device)
            self._model.eval()
            self._ml_available = True

        except ImportError:
            logger.warning("aesthetic-predictor-v2-5 not installed. Aesthetic scoring disabled.")
        except Exception as e:
            logger.error(f"Failed to load Aesthetic V2.5 model: {e}")

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available:
            return sample

        frames = self._load_frames(sample)
        if not frames:
            return sample

        try:
            import torch
            scores = []
            for frame in frames:
                # sample_frames returns RGB read-only views; copy for PIL.
                pil_image = Image.fromarray(np.ascontiguousarray(frame))

                pixel_values = self._preprocessor(
                    images=pil_image, return_tensors="pt"
                ).pixel_values

                pixel_values = pixel_values.to(self._inference_dtype()).to(self._device)

                with torch.inference_mode():
                    logits = self._model(pixel_values).logits.squeeze()
                    score = logits.float().cpu().item()

                scores.append(score)

            avg_score = float(np.mean(scores))

            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()

            sample.quality_metrics.aesthetic_v25_score = avg_score
            sample.quality_metrics.aesthetic_v25_dup = avg_score

            if avg_score < 5.0:
                sample.validation_issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        message=f"Low Aesthetic Score: {avg_score:.1f}",
                        details={"score": avg_score, "frame_scores": scores},
                    )
                )

        except Exception as e:
            logger.warning(f"Aesthetic inference failed: {e}")

        return sample

    def _load_frames(self, sample: Sample) -> list:
        num_frames = self.config.get("num_frames", 5)
        try:
            return sample_frames(sample.path, max_frames=num_frames, color="rgb")
        except Exception as e:
            logger.debug(f"Failed to load frames for aesthetic check: {e}")
            return []
