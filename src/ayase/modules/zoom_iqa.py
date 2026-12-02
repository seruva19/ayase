"""Score image quality with the official Zoom-IQA region-aware checkpoint."""

import json
import logging
import math
import re

from ayase.models import QualityMetrics
from ayase.modules._image_grpo_iqa import ImageGRPOQualityModule

logger = logging.getLogger(__name__)

_RESPONSE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_QUESTION = "Rate the overall image quality between 1 (very poor) and 5 (excellent)."
_STAGE_ONE = (
    _QUESTION + ' If needed, request a crop with an ordered bounding box normalized to [0,1]. '
    'Return one answer with bbox_2d, rating, and tool. Use tool "crop" or "final", and use '
    'bbox_2d [0,0,0,0] for a final answer. Enclose the JSON in <answer>...</answer>.'
)


def _answer(response):
    if not isinstance(response, str) or len(response) > 32768:
        return None
    matches = _RESPONSE.findall(response)
    if len(matches) != 1:
        return None
    try:
        value = json.loads(matches[0])
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    tool = value.get("tool")
    rating = value.get("rating")
    if tool == "final" and type(rating) in (int, float) and 1 <= rating <= 5:
        return "final", float(rating)
    bbox = value.get("bbox_2d")
    if (tool == "crop" and isinstance(bbox, list) and len(bbox) == 4
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in bbox)
            and bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        return "crop", bbox
    return None


def _crop(image, box):
    width, height = image.size
    left, top = math.floor(box[0] * width), math.floor(box[1] * height)
    right, bottom = math.ceil(box[2] * width), math.ceil(box[3] * height)
    return image.crop((left, top, right, bottom))


class ZoomIQAModule(ImageGRPOQualityModule):
    name = "zoom_iqa"
    description = "Zoom-IQA region-aware no-reference image quality"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "Zoom-IQA https://arxiv.org/abs/2601.02918"}
    implementation_notes = 'Zoom-IQA region-aware no-reference image quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Runs the published checkpoint with direct normalized bounding-box crops."}
    model_id = "Ethanliang99/Zoom-IQA-7B"
    revision = "ad0dc2d2889190f0fb04c766f8d18ad708dfd5c4"
    default_config = {**ImageGRPOQualityModule.default_config, "model_id": model_id}
    models = [{"id": model_id, "type": "huggingface", "revision": revision,
               "task": "Region-aware quality rating"}]
    metric_info = {"zoom_iqa_score": "Zoom-IQA final perceptual score (0–100, higher is better)"}
    metric_groups = {"zoom_iqa_score": "nr_quality"}

    def _stage(self, messages, images):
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

    def _rate_image(self, image):
        first = self._stage([{"role": "user", "content": [
            {"type": "text", "text": _STAGE_ONE}, {"type": "image"},
        ]}], [image])
        result = _answer(first)
        if result is None or result[0] == "final":
            return result[1] if result else None
        crop = _crop(image, result[1])
        refined = self._stage([
            {"role": "user", "content": _QUESTION},
            {"role": "assistant", "content": first},
            {"role": "user", "content": [
                {"type": "text", "text": "Compare the original and crop, then output a final answer "
                 'as <answer>{"bbox_2d":[0,0,0,0],"rating":3.0,"tool":"final"}</answer>.'},
                {"type": "image"},
                {"type": "image"},
            ]},
        ], [image, crop])
        result = _answer(refined)
        return result[1] if result is not None and result[0] == "final" else None

    def process(self, sample):
        if sample.is_video or self._model is None:
            return sample
        try:
            from PIL import Image

            with Image.open(sample.path) as source:
                rating = self._rate_image(source.convert("RGB"))
            if rating is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.zoom_iqa_score = (rating - 1) * 25
        except Exception as exc:
            logger.warning("Zoom-IQA failed for %s: %s", sample.path, exc)
        return sample
