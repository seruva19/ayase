"""Blind image quality scoring with the published MR-IQA-2 Actor-3."""

import json
import logging
import re
from pathlib import Path

from ayase.config import download_hf_snapshot
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_REPO = "RobinY99/MR-IQA-2"
_REVISION = "f33cf8aff13edb17fbf48cdb76a390e5524cd352"
_PREFIX = "<think>\n\n</think>\n\n"


def _parse(raw):
    text = raw.strip()
    if text.startswith(_PREFIX):
        text = text[len(_PREFIX):].strip()
    payload = json.loads(text)
    if not isinstance(payload, dict) or list(payload) != ["reasoning", "rating"]:
        raise ValueError("Expected Actor-3 reasoning and rating")
    reasoning, rating = payload["reasoning"], payload["rating"]
    if not isinstance(reasoning, dict) or list(reasoning) != ["evidence", "solution"]:
        raise ValueError("Expected Actor-3 evidence and solution")
    if any(not isinstance(text, str) or not text.strip() for text in reasoning.values()):
        raise ValueError("Empty Actor-3 reasoning")
    if not isinstance(rating, str) or re.fullmatch(r"[1-5]\.\d{2}", rating) is None:
        raise ValueError("Expected two-decimal Actor-3 rating")
    score = float(rating)
    if not 1 <= score <= 5:
        raise ValueError("Actor-3 rating outside [1, 5]")
    return score, reasoning


class MRIQA2Module(PipelineModule):
    name = "mr_iqa2"
    description = "MR-IQA-2 Actor-3 perceptual quality and image-specific reflection"
    input_type = "image"
    implementation_status = "implemented"
    provenance = "published"
    sources = {"*": "https://arxiv.org/abs/2608.18579"}
    implementation_notes = 'MR-IQA-2 Actor-3 perceptual quality and image-specific reflection.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {"device": "auto"}
    models = [{"id": _REPO, "type": "huggingface", "revision": _REVISION,
               "task": "Actor-3 Qwen3.5 image quality with faithful reflection"}]
    metric_info = {
        "mr_iqa2_score": "Actor-3 perceptual quality from 1 to 5",
        "mr_iqa2_reflection": "Actor-3 image-specific evidence and proposed correction",
    }
    metric_groups = {field: "nr_quality" for field in metric_info}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = self._prompt = None
        self._device = "cpu"

    @property
    def _ml_available(self):
        return self._model is not None

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            from ayase.runtime import resolve_torch_device

            root = Path(download_hf_snapshot(
                _REPO, self.config.get("models_dir", "models"), revision=_REVISION,
                allow_patterns=["actor-3/*.safetensors", "actor-3/*.json", "actor-3/*.jinja",
                                "actor-3/prompts/test_prompt.json"],
            )) / "actor-3"
            prompt = json.loads((root / "prompts" / "test_prompt.json").read_text(encoding="utf-8"))
            generation = prompt["generation"]
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.float32 if self._device == "cpu" else torch.bfloat16
            processor = AutoProcessor.from_pretrained(
                root, local_files_only=True, max_pixels=generation["max_pixels"],
                min_pixels=generation["min_pixels"],
            )
            model, loading = AutoModelForImageTextToText.from_pretrained(
                root, local_files_only=True, use_safetensors=True,
                dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
            )
            if loading["missing_keys"] or loading["mismatched_keys"] or loading.get("error_msgs"):
                raise ValueError("Actor-3 checkpoint did not load completely")
            self._model, self._processor, self._prompt = model.to(self._device).eval(), processor, prompt
        except Exception as exc:
            logger.warning("MR-IQA-2 setup failed: %s", exc)

    def _generate(self, path):
        import torch
        from PIL import Image
        from transformers import LogitsProcessor, LogitsProcessorList

        prompt = self._prompt
        config = prompt["generation"]
        messages = [
            {"role": "system", "content": prompt["system_prompt"]},
            {"role": "user", "content": [
                {"type": "image", "image": str(path)},
                {"type": "text", "text": prompt["user_prompt"]},
            ]},
        ]
        rendered = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ).removesuffix(_PREFIX)
        with Image.open(path) as image:
            inputs = self._processor(text=[rendered], images=[image.convert("RGB")], padding=True,
                                     return_tensors="pt").to(self._device)
        length = inputs["input_ids"].shape[1]
        tokens = min(config["max_new_tokens"], config["max_model_len"] - length)
        if tokens <= 0:
            raise ValueError("Actor-3 prompt exceeds its context window")

        class GeneratedPresencePenalty(LogitsProcessor):
            def __call__(self, input_ids, scores):
                for row, tokens in enumerate(input_ids[:, length:]):
                    scores[row, tokens.unique()] -= config["presence_penalty"]
                return scores

        with torch.inference_mode():
            result = self._model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=tokens,
                repetition_penalty=config["repetition_penalty"],
                logits_processor=LogitsProcessorList([GeneratedPresencePenalty()]),
            )
        return self._processor.batch_decode(
            result[:, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]

    def process(self, sample: Sample) -> Sample:
        if sample.is_video or self._model is None:
            return sample
        try:
            score, reflection = _parse(self._generate(sample.path))
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.mr_iqa2_score = score
            sample.quality_metrics.mr_iqa2_reflection = reflection
        except Exception as exc:
            logger.warning("MR-IQA-2 inference failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self):
        self._model = self._processor = self._prompt = None
        super().on_dispose()
