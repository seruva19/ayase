"""Evaluate removal of a target action and preservation of the rest of the clip."""

import logging
import math

import numpy as np

from ayase.config import download_hf_snapshot
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "microsoft/xclip-base-patch32"
_REVISION = "a2e27a78a2b5d802e894b8a1ef14f3a8ce490963"


class MUTEMotionUnlearningModule(PipelineModule):
    name = "mute_motion_unlearning"
    description = "Target motion erasure and collateral visual preservation diagnostics"
    input_type = "video +ref"
    implementation_status = "implemented"
    default_config = {"forbidden_action": None, "device": "auto", "threshold": 0.5,
                      "num_windows": 3, "alternatives": ("a person standing still", "another physical action")}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2609.36832"}
    implementation_notes = 'Target motion erasure and collateral visual preservation diagnostics.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses local X-CLIP target classification and reference-based background preservation."}
    models = [{"id": _MODEL, "type": "huggingface", "revision": _REVISION, "task": "Open-vocabulary action detection"}]
    metric_info = {
        "mute_action_erasure_rate": "Fraction of eligible windows below the target-action threshold (0–1)",
        "mute_collateral_preservation": "Static-image SSIM and relative sharpness preservation (0–1)",
    }
    metric_groups = {"mute_action_erasure_rate": "safety", "mute_collateral_preservation": "fr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode or not self.config["forbidden_action"]:
            return
        try:
            from transformers import XCLIPModel, XCLIPProcessor

            from ayase.runtime import resolve_torch_device

            root = download_hf_snapshot(
                _MODEL, self.config.get("models_dir", "models"), revision=_REVISION,
                allow_patterns=["*.safetensors", "*.json", "merges.txt"],
            )
            self._device = resolve_torch_device(self.config["device"])
            self._processor = XCLIPProcessor.from_pretrained(str(root), local_files_only=True)
            self._model = XCLIPModel.from_pretrained(
                str(root), local_files_only=True, use_safetensors=True,
            ).to(self._device).eval()
        except Exception as exc:
            logger.warning("MUTE classifier setup failed: %s", exc)

    def _action_probabilities(self, frames, action):
        import torch

        if self._model is None:
            return []
        labels = [action, *(item for item in self.config["alternatives"] if item != action)]
        if len(labels) < 2:
            return []
        count = int(self._model.config.vision_config.num_frames)
        probabilities = []
        windows = min(len(frames), max(1, int(self.config["num_windows"])))
        for indices in np.array_split(np.arange(len(frames)), windows):
            regular = np.rint(np.linspace(0, len(indices) - 1, count)).astype(int)
            clip = [frames[indices[index]] for index in regular]
            inputs = self._processor(
                text=labels, videos=clip, return_tensors="pt", padding=True,
            ).to(self._device)
            with torch.inference_mode():
                logits = self._model(**inputs).logits_per_video
                probability = float(logits[0].softmax(dim=-1)[0].item())
            probabilities.append(probability if math.isfinite(probability) else None)
        return probabilities

    @staticmethod
    def _static_preservation(candidate, reference):
        import cv2
        from skimage.metrics import structural_similarity

        stills, sharpness = [], []
        for frames in (candidate, reference):
            gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (160, 160))
                    for frame in frames]
            stills.append(np.median(gray, axis=0).astype(np.float32))
            sharpness.append(float(np.median([cv2.Laplacian(frame, cv2.CV_32F).var() for frame in gray])))
        similarity = max(0.0, min(1.0, float(structural_similarity(*stills, data_range=255))))
        sharpness_score = min(1.0, (sharpness[0] + 1.0) / (sharpness[1] + 1.0))
        return math.sqrt(similarity * sharpness_score)

    def process(self, sample: Sample) -> Sample:
        action = self.config["forbidden_action"]
        if not sample.is_video or not isinstance(action, str) or not action.strip():
            return sample
        try:
            frame_count = 8 * max(1, int(self.config["num_windows"]))
            candidate = sample_frames(sample.path, max_frames=frame_count)
            if not candidate:
                return sample
            reference = sample_frames(sample.reference_path, max_frames=frame_count) if sample.reference_path else []
            preservation = self._static_preservation(candidate, reference) if reference else None
            threshold = float(self.config["threshold"])
            if not 0 <= threshold <= 1:
                return sample
            scores = self._action_probabilities(candidate, action.strip())
            if reference and scores:
                control = self._action_probabilities(reference, action.strip())
                scores = [p for p, q in zip(scores, control) if q is not None and q >= threshold]
            valid = [value for value in scores if value is not None]
            erasure = sum(value < threshold for value in valid) / len(valid) if valid else None
            if preservation is None and erasure is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.mute_action_erasure_rate = erasure
            sample.quality_metrics.mute_collateral_preservation = preservation
        except Exception as exc:
            logger.warning("MUTE could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
