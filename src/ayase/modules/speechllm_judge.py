"""Evaluate speech quality, authenticity, and improvements with SpeechLLM-as-Judges."""

import json
import logging
import math
import re

from ayase.audio import load_audio
from ayase.config import download_hf_snapshot
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "Hui519/speechllm-as-judge-qwen25omni"
_REVISION = "622e6db3b85e2ec460bd1fef98b3b0df03fe8397"
_QUALITY = "Please evaluate the overall quality of this speech."
_AUTHENTICITY = "Determine if this speech is real or a deepfake."
_SUGGEST = "Please suggest specific aspects for improvement to enhance the overall quality of this speech."
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
_SCORE = re.compile(
    r"\b(?:overall\s+(?:speech\s+)?quality|quality\s+score)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*5",
    re.I,
)


def _answer(text):
    matches = _ANSWER.findall(text)
    return matches[-1].strip() if matches else re.sub(
        r"<think>.*?</think>", "", text, flags=re.I | re.S
    ).strip()


def _json_object(text):
    response = _answer(text)
    response = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", response, flags=re.I)
    try:
        value = json.loads(response)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _bounded(value, minimum, maximum):
    if type(value) in (float, int, str):
        try:
            result = float(value)
        except ValueError:
            return None
        if math.isfinite(result) and minimum <= result <= maximum:
            return result
    return None


def _quality_score(text):
    value = _bounded(_json_object(text).get("quality_score"), 1, 5)
    if value is not None:
        return value
    matches = _SCORE.findall(text)
    return _bounded(matches[-1], 1, 5) if matches else None


class SpeechLLMJudgeModule(PipelineModule):
    name = "speechllm_judge"
    description = "SpeechLLM-as-Judges quality, deepfake probability, and improvement feedback"
    input_type = "audio"
    implementation_status = "implemented"
    default_config = {"device_map": "auto", "max_new_tokens": 768, "max_seconds": None,
                      "suggest_improvements": True}
    provenance = "adapted"
    sources = {"*": "https://github.com/NKU-HLT/SpeechLLM-as-Judges"}
    implementation_notes = 'SpeechLLM-as-Judges quality, deepfake probability, and improvement feedback.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Evaluates speech quality and deepfake probability with local/managed SpeechLLM judge prompts.'}
    models = [{"id": _MODEL, "type": "huggingface", "revision": _REVISION,
               "task": "Multilingual Qwen2.5-Omni speech quality and authenticity judging"}]
    metric_info = {
        "speechllm_quality_score": "Overall speech quality rating (1–5)",
        "speechllm_deepfake_prob": "Probability of fake among the two authenticity labels (0–1)",
    }
    metric_groups = {"speechllm_quality_score": "audio", "speechllm_deepfake_prob": "safety"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._processor = None

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import (
                Qwen2_5OmniConfig,
                Qwen2_5OmniProcessor,
                Qwen2_5OmniThinkerForConditionalGeneration,
            )

            root = download_hf_snapshot(
                _MODEL, str(self.config.get("models_dir", "models")), revision=_REVISION,
                allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt"],
            )
            config = Qwen2_5OmniConfig.from_pretrained(str(root), local_files_only=True)
            processor = Qwen2_5OmniProcessor.from_pretrained(str(root), local_files_only=True)
            model, diagnostics = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                str(root), config=config.thinker_config, local_files_only=True,
                device_map=self.config["device_map"],
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa", use_safetensors=True, output_loading_info=True,
            )
            if diagnostics["missing_keys"] or diagnostics["mismatched_keys"]:
                raise ValueError("SpeechLLM checkpoint did not load the complete thinker")
            self._model = model.eval()
            self._processor = processor
        except Exception as exc:
            logger.warning("SpeechLLM-as-Judges setup failed: %s", exc)

    def _generate(self, audio, prompt, *, logits=False):
        import torch

        model, processor = self._model, self._processor
        messages = [{"role": "user", "content": [
            {"type": "audio"}, {"type": "text", "text": prompt}
        ]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(
            text=text, audio=[audio], sampling_rate=16000, padding=True, return_tensors="pt",
        ).to(model.get_input_embeddings().weight.device)
        features = inputs.get("input_features")
        if features is not None:
            inputs["input_features"] = features.to(dtype=next(model.audio_tower.parameters()).dtype)
        with torch.inference_mode():
            result = model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
                return_dict_in_generate=True, output_scores=logits,
            )
        tokens = result.sequences[0, inputs["input_ids"].shape[1]:]
        response = processor.decode(tokens, skip_special_tokens=True)
        return response, self._auth_probability(response, tokens, result.scores) if logits else None

    def _auth_probability(self, response, tokens, scores):
        import torch

        label = _answer(response).casefold().rstrip(".")
        if label not in ("real", "fake", "deepfake") or not scores:
            return _bounded(_json_object(response).get("deepfake_prob"), 0, 1)
        tokenizer = self._processor.tokenizer
        for index in range(len(tokens) - 1, -1, -1):
            piece = tokenizer.decode([int(tokens[index])]).lower()
            if piece.strip() != label:
                continue
            prefix = piece[:len(piece) - len(piece.lstrip())]
            ids = [tokenizer.encode(prefix + name, add_special_tokens=False) for name in ("real", label if label == "deepfake" else "fake")]
            if all(len(candidate) == 1 for candidate in ids):
                scores_at_label = scores[index][0, [candidate[0] for candidate in ids]]
                return float(torch.softmax(scores_at_label.float(), dim=0)[1].item())
        return None

    def process(self, sample: Sample) -> Sample:
        if self._model is None:
            return sample
        try:
            audio = load_audio(
                sample.path, target_sr=16000, mono=True, duration=self.config["max_seconds"],
            )
            if audio is None or not len(audio):
                return sample
            quality_text, _ = self._generate(audio, _QUALITY)
            quality = _quality_score(quality_text)
            auth_text, probability = self._generate(audio, _AUTHENTICITY, logits=True)
            if probability is None:
                probability = _json_object(auth_text).get("deepfake_prob")
            probability = _bounded(probability, 0, 1)
            if quality is not None or probability is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.speechllm_quality_score = quality
                sample.quality_metrics.speechllm_deepfake_prob = probability
            if self.config["suggest_improvements"]:
                advice_text, _ = self._generate(audio, _SUGGEST)
                advice = _json_object(advice_text).get("advice") or _answer(advice_text)
                if isinstance(advice, str) and advice.strip():
                    sample.validation_issues.append(ValidationIssue(
                        severity=ValidationSeverity.INFO,
                        issue_type="speechllm_improvement",
                        message="SpeechLLM speech improvement suggestions",
                        recommendation=advice.strip(),
                    ))
        except Exception as exc:
            logger.warning("SpeechLLM-as-Judges could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
