"""Score prompt-conditioned images with near-clean DiT representations.

The configured reward head must match the backbone, block indices, feature
pooling and latent-noise settings. No score is emitted without trained weights.
"""

import logging
import math
from pathlib import Path

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "stabilityai/stable-diffusion-3.5-large"


class DiTRewardModule(PipelineModule):
    name = "dit_reward"
    description = "SD3-family DiT feature reward with a trained pointwise head"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "DiT-Reward https://arxiv.org/abs/2606.23626"}
    implementation_notes = 'SD3-family DiT feature reward with a trained pointwise head.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Supports SD3-family diffusers backbones and compatible linear or MLP heads."}
    default_config = {"dit_model_id": _MODEL, "head_checkpoint": None, "instruction": None,
                      "device": "auto", "layers": None, "image_size": 512, "noise_fraction": 0.02}
    models = [{"id": _MODEL, "type": "huggingface", "task": "Text-conditioned DiT features"}]
    metric_info = {"dit_reward_score": "Raw scalar from a trained DiT feature reward head"}
    metric_groups = {"dit_reward_score": "alignment"}

    def __init__(self, config=None):
        super().__init__(config)
        self._pipe = self._head = None
        self._device = "cpu"

    def _load_head(self, path):
        from safetensors.torch import load_file
        from torch import nn

        state = load_file(str(path), device="cpu")
        if set(state) == {"weight", "bias"}:
            [outputs, inputs] = state["weight"].shape
            if outputs != 1:
                raise ValueError("Reward head must output one scalar")
            head = nn.Linear(inputs, 1)
        elif set(state) == {"0.weight", "0.bias", "2.weight", "2.bias"}:
            [hidden, inputs] = state["0.weight"].shape
            head = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, 1))
        else:
            raise ValueError("Expected a linear or Linear–GELU–Linear safetensors reward head")
        head.load_state_dict(state, strict=True)
        return head.to(self._device).eval()

    def setup(self):
        checkpoint = self.config["head_checkpoint"]
        if self.test_mode or not checkpoint:
            return
        try:
            import torch
            from diffusers import StableDiffusion3Pipeline

            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device

            path = Path(checkpoint)
            if not path.is_file():
                raise FileNotFoundError(path)
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            head = self._load_head(path)
            model = resolve_model_path(self.config["dit_model_id"], self.config.get("models_dir", "models"))
            pipeline = StableDiffusion3Pipeline.from_pretrained(model, torch_dtype=dtype).to(self._device)
            pipeline.transformer.eval()
            pipeline.vae.eval()
            self._pipe, self._head = pipeline, head
        except Exception as exc:
            logger.warning("DiT-Reward setup failed: %s", exc)

    def _features(self, image, prompt):
        import torch
        from PIL import Image, ImageOps

        pipe = self._pipe
        transformer = pipe.transformer
        blocks = transformer.transformer_blocks
        indices = self.config["layers"]
        if indices is None:
            indices = sorted({len(blocks) // 2, 3 * len(blocks) // 4, len(blocks) - 1})
        if (not indices or len(set(indices)) != len(indices)
                or any(type(index) is not int or not 0 <= index < len(blocks) for index in indices)):
            raise ValueError("DiT layer indices must be unique and in range")
        sigma = float(self.config["noise_fraction"])
        size = int(self.config["image_size"])
        if not math.isfinite(sigma) or not 0 <= sigma <= 0.1 or size < 64 or size % 16:
            raise ValueError("Invalid near-clean noise or image size")
        image = ImageOps.fit(image, (size, size), method=Image.Resampling.BICUBIC)
        pixels = pipe.image_processor.preprocess(image).to(device=self._device, dtype=pipe.vae.dtype)
        pooled = {}

        def capture(index):
            def hook(_module, _inputs, output):
                pooled[index] = output[1].float().mean(dim=1)
            return hook

        with torch.inference_mode():
            encoded = pipe.vae.encode(pixels).latent_dist.mode()
            shift = getattr(pipe.vae.config, "shift_factor", 0.0) or 0.0
            clean = (encoded - shift) * pipe.vae.config.scaling_factor
            generator = torch.Generator(device="cpu").manual_seed(0)
            noise = torch.randn(clean.shape, generator=generator).to(clean)
            latent = (1 - sigma) * clean + sigma * noise
            text, _, text_pooled, _ = pipe.encode_prompt(
                prompt=prompt, do_classifier_free_guidance=False, device=self._device,
            )
            handles = [blocks[index].register_forward_hook(capture(index)) for index in indices]
            try:
                transformer(
                    hidden_states=latent.to(transformer.dtype),
                    timestep=torch.full((latent.shape[0],), sigma * 1000, device=self._device),
                    encoder_hidden_states=text, pooled_projections=text_pooled,
                )
            finally:
                for handle in handles:
                    handle.remove()
        return torch.cat([pooled[index] for index in indices], dim=-1)

    def _score_head(self, features):
        import torch

        with torch.inference_mode():
            return float(self._head(features).item())

    def process(self, sample):
        if sample.is_video or self._head is None:
            return sample
        try:
            from PIL import Image

            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            if not instruction.strip():
                return sample
            with Image.open(sample.path) as source:
                features = self._features(source.convert("RGB"), instruction)
            score = self._score_head(features)
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.dit_reward_score = score
        except Exception as exc:
            logger.warning("DiT-Reward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._pipe = self._head = None
        super().on_dispose()
