"""Prompt-guided no-reference image quality with the official PromptIQA model.

The default prompts are the authors' ten LIVE Challenge image/score pairs.
Scores use their 0–1 MOS scale (higher is better). Video scores are the mean
of sampled frame scores; temporal quality is not assessed.
"""

import logging

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)

_MODEL_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/promptiqa/best_model.pth.tar"
_MODEL_SHA = "19afad6303c9c71ba34ba0c01c8e2040e3785570fd90200c4b8b4405a4fe0c5a"
_PROMPTS_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/promptiqa/livec_prompts.npz"
_PROMPTS_SHA = "59801fb6eca831e9195ff03e42b7ef9ab795b0cf25d9a95d7ff865ceb51d49a0"


def _image_tensor(frame, device):
    import cv2
    import torch

    frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_CUBIC)
    pixels = np.ascontiguousarray(frame, dtype=np.float32) / 255.0
    pixels = (pixels - 0.5) / 0.5
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)


class PromptIQAModule(PipelineModule):
    name = "promptiqa"
    implementation_status = "implemented"
    implementation_notes = "Official PromptIQA checkpoint with the ten LIVE Challenge example image/score pairs."
    implementation_review = "Strict checkpoint load and ten-prompt inference on a Colab T4 produced 0.566540 on a synthetic RGB gradient."
    provenance = "adapted"
    sources = {
        "promptiqa_score": "Chen et al., PromptIQA (ECCV 2024) — https://github.com/chencn2020/PromptIQA",
    }
    deviations = {
        "promptiqa_score": "Video scores average sampled frames; the default prompt pairs are the authors' LIVE Challenge examples."
    }
    description = "Prompt-guided NR-IQA on the LIVE Challenge MOS scale"
    default_config = {"subsample": 4}
    metric_groups = {"promptiqa_score": "nr_quality"}
    models = [
        {"id": "best_model.pth.tar", "type": "local", "url": _MODEL_URL, "task": "PromptIQA quality regressor"},
        {"id": "livec_prompts.npz", "type": "other", "url": _PROMPTS_URL},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._metric = None
        self._ml_available = False
        self._backend = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch

            from ayase.third_party.promptiqa.model import PromptIQA

            models_dir = self.config.get("models_dir", "models")
            model_path = download_model_file(
                "promptiqa/best_model.pth.tar", resolve_assets_url(_MODEL_URL, self.config),
                models_dir, sha256=_MODEL_SHA
            )
            prompt_path = download_model_file(
                "promptiqa/livec_prompts.npz",
                resolve_assets_url(_PROMPTS_URL, self.config),
                models_dir,
                sha256=_PROMPTS_SHA,
            )
            self._device = resolve_torch_device(self.config.get("device", "auto"))
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            state = checkpoint["state_dict"]
            state = {key.removeprefix("module."): value for key, value in state.items()}
            model = PromptIQA()
            model.load_state_dict(state, strict=True)
            model = model.to(self._device).eval()
            with np.load(prompt_path, allow_pickle=False) as prompts:
                images, scores = prompts["images"], prompts["scores"]
            if images.shape != (10, 500, 500, 3) or scores.shape != (10,):
                raise ValueError("Invalid PromptIQA prompt archive")
            features = []
            with torch.inference_mode():
                for image, score in zip(images, scores):
                    model.forward_prompt(
                        _image_tensor(image, self._device),
                        torch.tensor([[float(score)]], device=self._device),
                        "livec",
                    )
                    features.append(model.prompt_feature["livec"])
                model.prompt_feature["livec"] = torch.cat(features, dim=1)
            self._metric = model
            self._ml_available = True
            self._backend = "promptiqa"
        except Exception as exc:
            self._metric = None
            self._ml_available = False
            logger.warning("PromptIQA setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or self._metric is None:
            return sample
        try:
            import torch

            frames = sample_frames(sample.path, max_frames=self.config["subsample"], color="rgb")
            with torch.inference_mode():
                scores = [
                    float(self._metric.inference(_image_tensor(frame, self._device), "livec").item())
                    for frame in frames
                ]
            if scores and np.isfinite(scores).all():
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.promptiqa_score = float(np.mean(scores))
        except Exception as exc:
            logger.warning("PromptIQA failed for %s: %s", sample.path, exc)
        return sample
