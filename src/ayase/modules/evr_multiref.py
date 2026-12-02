"""Evaluate and verify edit criteria against all supplied image references."""

import json
import logging
from pathlib import Path

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
_AXES = ("consistency", "harmony")


def _parse_criteria(response):
    payload = json.loads(response)
    if not isinstance(payload, dict) or set(payload) != set(_AXES):
        raise ValueError("Expected consistency and harmony criteria")
    for conditions in payload.values():
        if (not isinstance(conditions, list) or not 1 <= len(conditions) <= 6
                or any(not isinstance(item, str) or not 1 <= len(item.strip()) <= 500
                       for item in conditions)):
            raise ValueError("Expected one to six concise conditions per criterion")
    return payload


class EVRMultiRefModule(PipelineModule):
    name = "evr_multiref"
    description = "Multi-reference editing consistency and harmony with verified criteria"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "EVR https://arxiv.org/abs/2607.29025"}
    implementation_notes = 'Multi-reference editing consistency and harmony with verified criteria.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses local frozen Qwen2.5-VL for both roles and averages binary checks."}
    default_config = {"reference_paths": None, "instruction": None, "device": "auto",
                      "max_new_tokens": 512}
    models = [{"id": _MODEL, "type": "huggingface", "task": "Criteria evaluator and verifier"}]
    metric_info = {
        "evr_consistency_score": "Fraction of verified consistency criteria",
        "evr_harmony_score": "Fraction of verified harmony criteria",
        "evr_overall": "Mean of the consistency and harmony scores",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")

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
            from ayase.runtime import resolve_torch_device

            path = resolve_model_path(_MODEL, self.config.get("models_dir", "models"))
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            processor = AutoProcessor.from_pretrained(path)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype=dtype,
            ).to(self._device).eval()
            self._processor, self._model = processor, model
        except Exception as exc:
            logger.warning("EVR setup failed: %s", exc)

    def _ask(self, images, prompt, tokens):
        import torch

        content = []
        for number in range(len(images) - 1):
            content.extend([{"type": "text", "text": f"Reference {number + 1}."}, {"type": "image"}])
        content.extend([{"type": "text", "text": "Edited result."}, {"type": "image"},
                        {"type": "text", "text": prompt}])
        messages = [{"role": "user", "content": content}]
        rendered = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[rendered], images=images, return_tensors="pt").to(self._device)
        length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, max_new_tokens=tokens)
        return self._processor.decode(output[0, length:], skip_special_tokens=True).strip()

    def _evaluate(self, images, instruction):
        response = self._ask(images, (
            "Propose visual conditions to check for this multi-reference edit. "
            "Consistency conditions check preserved reference identities, attributes and relations. "
            "Harmony conditions check that lighting, layout, scale and blending look coherent. "
            "Each condition must be independently answerable yes or no, with yes meaning success. "
            "Return only JSON with keys consistency and harmony, each a list of 1–6 conditions. "
            f"Edit instruction: {json.dumps(instruction)}"
        ), int(self.config["max_new_tokens"]))
        return _parse_criteria(response)

    def _verify(self, images, instruction, condition):
        response = self._ask(images, (
            "Check the condition against all reference images and the edited result. "
            f"Edit instruction: {json.dumps(instruction)}. Condition: {json.dumps(condition)}. "
            "Answer only yes if supported by the images, or no otherwise."
        ), 12)
        response = response.lower().strip().rstrip(".")
        return {"yes": True, "no": False}.get(response)

    def process(self, sample):
        if sample.is_video or self._model is None:
            return sample
        try:
            from PIL import Image

            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            paths = self.config["reference_paths"]
            if paths is None:
                paths = [sample.reference_path] if sample.reference_path else []
            elif isinstance(paths, (str, Path)):
                paths = [paths]
            if not paths or not instruction.strip():
                return sample
            images = []
            for path in [*paths, sample.path]:
                with Image.open(path) as opened:
                    images.append(opened.convert("RGB"))
            criteria = self._evaluate(images, instruction)
            scores = []
            for axis in _AXES:
                verdicts = [self._verify(images, instruction, condition) for condition in criteria[axis]]
                if not verdicts or any(type(verdict) is not bool for verdict in verdicts):
                    return sample
                scores.append(sum(verdicts) / len(verdicts))
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.evr_consistency_score = scores[0]
            sample.quality_metrics.evr_harmony_score = scores[1]
            sample.quality_metrics.evr_overall = sum(scores) / len(scores)
        except Exception as exc:
            logger.warning("EVR failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
