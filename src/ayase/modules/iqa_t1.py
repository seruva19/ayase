"""Estimate image quality with the official IQA-T1 model and local visual tools.

Uses three deterministic tools from the published protocol. Video scores are
means of sampled frame MOS values on the original 1–5 scale, higher is better.
"""

import json
import logging
import math
import re

import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODEL_ID = "zibuyu-02/IQA-T1"
_MODEL_REVISION = "084747af27917ba0ed95c3a7a1b0a2d56f615926"
_TOOLS = ("NoiseResidualMap", "GradientMagnitudeMap", "FourierMagnitudeSpectrum")
_TOOL_PATTERN = re.compile(r"<(" + "|".join(_TOOLS) + r")>")
_ANSWER_PATTERN = re.compile(r"<answer_start>(.*?)<answer_end>", re.DOTALL)
_IMAGE_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"


def _tool_map(rgb, tool):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if tool == "FourierMagnitudeSpectrum":
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
        return cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if tool not in _TOOLS:
        raise ValueError(f"Unknown IQA-T1 vision tool: {tool}")
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.hypot(x, y)
    if tool == "GradientMagnitudeMap":
        return np.clip(gradient, 0, 255).astype(np.uint8)
    residual = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0))
    structure = cv2.GaussianBlur(gradient, (5, 5), 1.0)
    structure = (structure / (structure.max() + 1e-6)) ** 0.6
    return cv2.normalize(
        residual * (1 - structure), None, 0, 255, cv2.NORM_MINMAX,
    ).astype(np.uint8)


def _mos(text):
    answers = _ANSWER_PATTERN.findall(text)
    if len(answers) != 1:
        return None
    try:
        answer = json.loads(answers[0])
    except ValueError:
        return None
    score = answer.get("score") if isinstance(answer, dict) else None
    if type(score) not in (int, float) or not 1 <= score <= 5 or not math.isfinite(score):
        return None
    return float(score)


class IQAT1Module(PipelineModule):
    name = "iqa_t1"
    description = "IQA-T1 mean opinion score with deterministic visual evidence tools"
    input_type = "both"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "IQA-T1 https://arxiv.org/abs/2607.12375"}
    implementation_notes = 'IQA-T1 mean opinion score with deterministic visual evidence tools.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses three of the source toolbox's tools and averages image scores on video."}
    default_config = {"model_id": _MODEL_ID, "device": "auto", "subsample": 4,
                      "max_new_tokens": 512, "max_tool_calls": 3}
    models = [{"id": _MODEL_ID, "type": "huggingface", "revision": _MODEL_REVISION,
               "task": "IQA-T1 Qwen3-VL quality judge"}]
    metric_info = {"iqa_t1_score": "Final IQA-T1 mean opinion score (1–5, higher is better)"}
    metric_groups = {"iqa_t1_score": "nr_quality"}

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
            options = {"revision": _MODEL_REVISION} if path == model_id == _MODEL_ID else {}
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            self._processor = AutoProcessor.from_pretrained(path, **options)
            self._model = from_pretrained_with_attention(
                Qwen3VLForConditionalGeneration, path, self.config,
                device=self._device, torch_dtype=dtype, **options,
            ).to(self._device).eval()
        except Exception as exc:
            logger.warning("IQA-T1 setup failed: %s", exc)

    def _base_prompt(self):
        tools = ", ".join(f"<{tool}>" for tool in _TOOLS)
        messages = [
            {"role": "system", "content": (
                f"Assess image quality using the available visual tools: {tools}. "
                "To call a tool emit its exact tag. Inspect exposure, sharpness, color, "
                "noise and artifacts. Return a 1 to 5 mean opinion score as "
                '<answer_start>{"score": 3.00}<answer_end>.'
            )},
            {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": "Rate the quality of this picture."},
            ]},
        ]
        return self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _generate(self, prompt, images, allow_tools):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        inputs = self._processor(
            text=[prompt], images=images, padding=True, return_tensors="pt",
        ).to(self._device)
        length = inputs.input_ids.shape[1]
        tokenizer = self._processor.tokenizer

        class StopOnTool(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[0, length:]
                if generated.shape[0] % 3:
                    return False
                return bool(_TOOL_PATTERN.search(tokenizer.decode(generated, skip_special_tokens=False)))

        stop = StoppingCriteriaList([StopOnTool()]) if allow_tools else None
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
                stopping_criteria=stop,
            )
        return self._processor.decode(output[0, length:], skip_special_tokens=False)

    def _score_frame(self, frame):
        import cv2
        from PIL import Image

        images = [Image.fromarray(frame)]
        prompt = self._base_prompt()
        cache = {}
        limit = min(8, max(0, int(self.config["max_tool_calls"])))
        for round_index in range(limit + 1):
            response = self._generate(prompt, images, allow_tools=round_index < limit)
            tool = _TOOL_PATTERN.search(response)
            answer = _ANSWER_PATTERN.search(response)
            if answer is not None and (tool is None or answer.start() < tool.start()):
                return _mos(response[:answer.end()])
            if tool is None or round_index == limit:
                return None
            name = tool[1]
            if name not in cache:
                evidence = _tool_map(frame, name)
                if name == "GradientMagnitudeMap":
                    evidence = cv2.cvtColor(cv2.applyColorMap(evidence, cv2.COLORMAP_HOT),
                                            cv2.COLOR_BGR2RGB)
                cache[name] = Image.fromarray(evidence).convert("RGB")
            images.append(cache[name])
            prompt += response[:tool.end()] + _IMAGE_TOKEN
        return None

    def process(self, sample):
        if self._model is None or self._processor is None:
            return sample
        try:
            from ayase.image import sample_frames

            count = max(1, int(self.config["subsample"])) if sample.is_video else 1
            frames = sample_frames(sample.path, max_frames=count, color="rgb")
            scores = [self._score_frame(frame) for frame in frames]
            valid = [score for score in scores if score is not None]
            if valid:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.iqa_t1_score = float(np.mean(valid))
        except Exception as exc:
            logger.warning("IQA-T1 failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
