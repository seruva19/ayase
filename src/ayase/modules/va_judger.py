"""Score generated audiovisual clips with the published VA-Judger checkpoint."""

import json
import logging
from pathlib import Path
import re

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "ShareLab-SII/VA-Judger"
_REVISION = "1a428bfab7c4635fc074abb101ee8f538bee954e"
_AXES = ("visual", "audio", "text_align", "semantic", "av_sync")


def _ratings(response):
    match = re.search(r"<answer>\s*(\{.*?\})\s*</answer>", response, re.DOTALL)
    payload = json.loads(match[1] if match else response)
    if not isinstance(payload, dict) or set(payload) != set(_AXES):
        raise ValueError("VA-Judger response must supply all five axes")
    scores = tuple(payload[axis] for axis in _AXES)
    if any(type(score) not in (int, float) or not 1 <= score <= 10 for score in scores):
        raise ValueError("VA-Judger ratings must be numbers from 1 to 10")
    return tuple(float(score) / 10 for score in scores)


class VAJudgerModule(PipelineModule):
    name = "va_judger"
    description = "VA-Judger visual, audio, semantic, prompt and sync quality"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "VA-Judger https://github.com/ShareLab-SII/VA-Judger; https://arxiv.org/abs/2608.18607"}
    implementation_notes = 'VA-Judger visual, audio, semantic, prompt and sync quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses published checkpoint and dimensions with a single-clip rubric instead of pairwise ranking."}
    models = [{"id": _MODEL, "type": "huggingface", "revision": _REVISION, "task": "Omni-modal reward model"}]
    default_config = {"instruction": None, "device": "auto", "num_frames": 16, "max_new_tokens": 1024}
    metric_info = {
        "va_judger_visual": "Video quality rating (0.1–1)",
        "va_judger_audio": "Audio quality rating (0.1–1)",
        "va_judger_text_align": "Prompt alignment rating (0.1–1)",
        "va_judger_semantic": "Content completeness and coherence (0.1–1)",
        "va_judger_av_sync": "Audiovisual consistency (0.1–1)",
        "va_judger_overall": "Mean of the five VA-Judger ratings (0.1–1)",
    }
    metric_groups = {**dict.fromkeys(metric_info, "alignment"),
                     "va_judger_audio": "audio", "va_judger_av_sync": "audio"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

            from ayase.config import download_hf_snapshot
            from ayase.runtime import from_pretrained_with_attention, resolve_torch_device

            root = download_hf_snapshot(
                _MODEL, self.config.get("models_dir", "models"), revision=_REVISION,
                allow_patterns=["VA-Judger/*.json", "VA-Judger/*.jinja",
                                "VA-Judger/*.txt", "VA-Judger/*.safetensors"],
            )
            path = str(Path(root) / "VA-Judger")
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            processor = Qwen3OmniMoeProcessor.from_pretrained(path)
            model = from_pretrained_with_attention(
                Qwen3OmniMoeForConditionalGeneration, path, self.config,
                device=self._device, torch_dtype=dtype, enable_audio_output=False,
            ).to(self._device).eval()
            self._processor, self._model = processor, model
        except Exception as exc:
            logger.warning("VA-Judger setup failed: %s", exc)

    def _audio(self, path):
        from ayase.audio import load_audio

        return load_audio(path, target_sr=16000, mono=True)

    def _generate(self, path, audio, instruction):
        import numpy as np
        import torch

        from ayase.image import sample_frames

        frames = sample_frames(path, max_frames=max(2, int(self.config["num_frames"])), color="rgb")
        if len(frames) < 2:
            return None
        if len(frames) % 2:
            frames = frames[:-1]
        prompt = (
            "Rate this generated clip from 1 to 10 on each dimension. "
            "Use visual for video quality, audio for sound quality, text_align for "
            "caption match, semantic for completeness and coherence, and av_sync "
            "for synchronization and sound-to-image correspondence. "
            "Provide concise evidence, then a JSON object with exactly those five keys "
            f"inside <answer>...</answer>. Caption: {json.dumps(instruction)}"
        )
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "audio"}, {"type": "text", "text": prompt},
        ]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        wave = np.pad(audio, (0, (-len(audio)) % 160))
        inputs = self._processor(text=[text], audio=[wave], videos=[np.stack(frames)],
                                 return_tensors="pt", padding=True, use_audio_in_video=False,
                                 fps=(len(frames) - 1) * 16000 / len(audio))
        dtype = next(self._model.parameters()).dtype
        audio_dtype = next(self._model.thinker.audio_tower.parameters()).dtype
        prepared = {}
        for key, value in inputs.items():
            if key in {"input_features", "pixel_values_videos"}:
                target_dtype = audio_dtype if key == "input_features" else dtype
                value = value.to(device=self._device, dtype=target_dtype)
            elif hasattr(value, "to"):
                value = value.to(self._device)
            prepared[key] = value
        with torch.inference_mode():
            output = self._model.generate(
                **prepared, return_audio=False, use_audio_in_video=False, do_sample=False,
                thinker_return_dict_in_generate=True,
                thinker_max_new_tokens=int(self.config["max_new_tokens"]),
            )
        thinker = output[0] if isinstance(output, tuple) else output
        suffix = thinker.sequences[:, prepared["input_ids"].shape[1]:]
        return self._processor.batch_decode(suffix, skip_special_tokens=True)[0]

    def process(self, sample):
        if not sample.is_video or self._model is None:
            return sample
        try:
            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            if not instruction.strip():
                return sample
            audio = self._audio(sample.path)
            if audio is None or not len(audio):
                return sample
            response = self._generate(sample.path, audio, instruction)
            if response is None:
                return sample
            visual, audio_score, text, semantic, sync = _ratings(response)
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.va_judger_visual = visual
            sample.quality_metrics.va_judger_audio = audio_score
            sample.quality_metrics.va_judger_text_align = text
            sample.quality_metrics.va_judger_semantic = semantic
            sample.quality_metrics.va_judger_av_sync = sync
            sample.quality_metrics.va_judger_overall = (visual + audio_score + text + semantic + sync) / 5
        except Exception as exc:
            logger.warning("VA-Judger failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
