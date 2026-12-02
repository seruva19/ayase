"""Score image quality with Tool-IQA-8B and bounded active inspection.

The judge first reviews visible attributes, then decides whether to inspect
regions or exposure, and finally reports a score on the native 1–5 scale.
"""

import json
import logging
import math
import re

import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODEL_ID = "guanq/Tool-IQA-8B"
_REVISION = "836b1469985ee076d7e56c2b600c626ee1c162aa"
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_ACTION = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

_ATTRIBUTES = (
    "Assess sharpness, noise, artifacts, exposure, color and subject visibility. "
    "Give your visual observations inside <answer>...</answer>."
)
_DECISION = (
    "Use the attribute observations to choose one action. Output a single numeric score "
    "from 1 to 5 in <answer>...</answer>, or request closer inspection with "
    '<tool_call>{"name":"image_zoom_in_tool","arguments":{"bbox_2d":[0,0,1000,1000]}}'
    "</tool_call> using normalized [left, top, right, bottom] coordinates in [0,1000]. "
    'To inspect exposure, request <tool_call>{"name":"image_exposure_tool",'
    '"arguments":{"mode":"brighten"}}</tool_call> with mode brighten or darken.'
)


def magnifier(image, bbox, zoom=1.0):
    """Crop a box in pixels after clipping its edges, then optionally enlarge it."""
    from PIL import Image

    if len(bbox) != 4 or any(not math.isfinite(number) for number in bbox):
        raise ValueError("Magnifier needs four finite coordinates")
    if not math.isfinite(zoom) or not 1 <= zoom <= 4:
        raise ValueError("Magnifier zoom must be in [1, 4]")
    width, height = image.size
    left, top, right, bottom = (
        round(min(limit, max(0, number)))
        for number, limit in zip(bbox, (width, height, width, height))
    )
    if left >= right or top >= bottom:
        raise ValueError("Magnifier crop is empty")
    crop = image.crop((left, top, right, bottom))
    if zoom == 1:
        return crop
    size = (round(crop.width * zoom), round(crop.height * zoom))
    return crop.resize(size, Image.Resampling.BICUBIC)


def gamma_correct(image, gamma):
    """Map normalized intensity through the requested positive gamma exponent."""
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be finite and positive")
    table = np.clip((np.arange(256) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
    return image.point(table.tolist() * len(image.getbands()))


def _inspect(image, action):
    document = json.loads(action)
    name = document["name"]
    arguments = document["arguments"]
    if name == "image_zoom_in_tool":
        bbox = arguments["bbox_2d"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("Tool-IQA magnifier expects four coordinates")
        width, height = image.size
        pixels = [value * limit / 1000 for value, limit in zip(bbox, (width, height, width, height))]
        return magnifier(image, pixels)
    if name == "image_exposure_tool":
        return gamma_correct(image, {"brighten": 0.5, "darken": 1.8}[arguments["mode"]])
    raise ValueError("Tool-IQA requested an unknown tool")


def _score(text):
    value = text.strip()
    if not re.fullmatch(r"[1-5](?:\.\d+)?", value):
        return None
    score = float(value)
    return score if 1 <= score <= 5 else None


class ToolIQAModule(PipelineModule):
    name = "tool_iqa"
    description = "Tool-IQA-8B active quality inspection with magnifier and exposure tools"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "Tool-IQA https://github.com/narthchin/Tool-IQA"}
    implementation_notes = 'Tool-IQA-8B active quality inspection with magnifier and exposure tools.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Runs the official weights through Transformers with a bounded tool loop."}
    default_config = {"model_id": _MODEL_ID, "device": "auto", "max_tool_calls": 4,
                      "max_new_tokens": 512}
    models = [{"id": _MODEL_ID, "type": "huggingface", "revision": _REVISION,
               "task": "Tool-IQA-8B quality judge"}]
    metric_info = {"tool_iqa_score": "Tool-IQA final image quality score (1–5, higher is better)"}
    metric_groups = {"tool_iqa_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            from ayase.config import resolve_model_path
            from ayase.runtime import from_pretrained_with_attention, resolve_torch_device

            model_id = self.config["model_id"]
            path = resolve_model_path(model_id, self.config.get("models_dir", "models"))
            options = {"revision": _REVISION} if path == model_id == _MODEL_ID else {}
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            self._processor = AutoProcessor.from_pretrained(path, **options)
            self._model = from_pretrained_with_attention(
                Qwen3VLForConditionalGeneration, path, self.config,
                device=self._device, torch_dtype=dtype, **options,
            ).to(self._device).eval()
        except Exception as exc:
            logger.warning("Tool-IQA setup failed: %s", exc)

    @staticmethod
    def _user(text, include_image=False):
        content = [{"type": "image"}] if include_image else []
        return {"role": "user", "content": content + [{"type": "text", "text": text}]}

    def _generate(self, messages, images):
        import torch

        prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(
            text=[prompt], images=images, padding=True, return_tensors="pt",
        ).to(self._device)
        length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
            )
        return self._processor.decode(output[0, length:], skip_special_tokens=True)

    def _inspect_and_score(self, image):
        images = [image]
        messages = [self._user(_ATTRIBUTES, include_image=True)]
        attributes = self._generate(messages, images)
        if not _ANSWER.search(attributes):
            return None
        messages.append({"role": "assistant", "content": attributes})
        messages.append(self._user(_DECISION))
        limit = min(4, max(0, int(self.config["max_tool_calls"])))
        for turn in range(limit + 1):
            if turn == limit:
                messages.append(self._user("Tool budget exhausted. Return only <answer>score</answer>."))
            response = self._generate(messages, images)
            answers = _ANSWER.findall(response)
            actions = _ACTION.findall(response)
            if len(answers) == 1 and not actions:
                return _score(answers[0])
            if answers or len(actions) != 1 or turn == limit:
                return None
            images.append(_inspect(image, actions[0]))
            messages.append({"role": "assistant", "content": response})
            messages.append(self._user(
                "<tool_response>Use this evidence to assess the original image.</tool_response>",
                include_image=True,
            ))
        return None

    def process(self, sample):
        if sample.is_video or self._model is None or self._processor is None:
            return sample
        try:
            from PIL import Image

            with Image.open(sample.path) as source:
                image = source.convert("RGB")
            score = self._inspect_and_score(image)
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.tool_iqa_score = score
        except Exception as exc:
            logger.warning("Tool-IQA failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
