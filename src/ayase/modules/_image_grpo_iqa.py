"""Shared image-level Qwen2.5-VL inference and bounded quality response parsing."""

import json
import logging
import re
from pathlib import Path

from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_ANSWER = re.compile(r"<(answer|score)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_NUMBER = re.compile(r"[1-5](?:\.\d+)?")


def parse_rating(text, key=None):
    if not isinstance(text, str) or len(text) > 32768:
        return None
    # Deliberation may cite numerical values unrelated to the final score.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    tags = _ANSWER.findall(text)
    if len(tags) > 1:
        return None
    value = tags[0][1].strip() if tags else text
    if key is not None and value.startswith("{"):
        try:
            document = json.loads(value)
        except ValueError:
            return None
        value = document.get(key) if isinstance(document, dict) else None
        if type(value) not in (int, float):
            return None
    else:
        if not _NUMBER.fullmatch(value):
            return None
        value = float(value)
    return float(value) if 1 <= value <= 5 else None


class ImageGRPOQualityModule(PipelineModule):
    default_config = {"subsample": 4, "device": "auto", "max_new_tokens": 512}
    model_id = ""
    revision = ""
    subfolder = None
    rating_key = None
    prompt = ""
    system_prompt = None

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            from ayase.config import resolve_model_path
            from ayase.runtime import from_pretrained_with_attention, resolve_torch_device

            model_id = self.config.get("model_id", self.model_id)
            path = resolve_model_path(model_id, self.config.get("models_dir", "models"))
            options = {}
            if path == model_id == self.model_id:
                options["revision"] = self.revision
            if self.subfolder:
                local = Path(path)
                if (local / "config.json").is_file():
                    path = str(local)
                else:
                    options["subfolder"] = self.subfolder

            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            processor = AutoProcessor.from_pretrained(path, **options)
            model = from_pretrained_with_attention(
                Qwen2_5_VLForConditionalGeneration, path, self.config,
                device=self._device, torch_dtype=dtype, **options,
            ).to(self._device).eval()
            self._processor, self._model = processor, model
        except Exception as exc:
            logger.warning("%s backend unavailable: %s", self.name, exc)

    def _generate(self, frame):
        import torch
        from PIL import Image

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": self.prompt},
        ]})
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(
            text=[text], images=[Image.fromarray(frame)], padding=True, return_tensors="pt",
        ).to(self._device)
        length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
            )
        return self._processor.decode(output[0, length:], skip_special_tokens=True)

    def _score_sample(self, sample):
        if self._model is None:
            return None
        from ayase.image import sample_frames

        count = max(1, int(self.config["subsample"])) if sample.is_video else 1
        scores = []
        for frame in sample_frames(sample.path, max_frames=count, color="rgb"):
            value = parse_rating(self._generate(frame), self.rating_key)
            if value is not None:
                scores.append(value)
        return sum(scores) / len(scores) if scores else None

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
