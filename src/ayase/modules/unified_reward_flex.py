"""Run local UnifiedReward-Flex and Think on images and sampled videos."""

import json
import logging
import re

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODELS = {
    "flex": ("CodeGoat24/UnifiedReward-Flex-qwen3vl-4b",
             "f67d54ab30ad7f4460d9a0e0f7efe8b291efc3a5"),
    "think": ("CodeGoat24/UnifiedReward-Think-qwen3vl-4b",
              "e7a38e529bd1bd63a05387cacfd7d2aec87cc857"),
}


def _reward(response):
    matches = re.findall(r"<score>\s*([0-9]+(?:\.[0-9]+)?)\s*</score>", response)
    if len(matches) != 1:
        return None
    score = float(matches[0])
    return score / 100 if 0 <= score <= 100 else None


class UnifiedRewardFlexModule(PipelineModule):
    name = "unified_reward_flex"
    description = "Local UnifiedReward-Flex and Think for prompt-guided images and videos"
    input_type = "both"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "UnifiedReward https://github.com/CodeGoat24/UnifiedReward"}
    implementation_notes = 'Local UnifiedReward-Flex and Think for prompt-guided images and videos.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses pointwise prompts and reports the final rating on a normalized scale."}
    default_config = {"mode": "flex", "instruction": None, "device": "auto",
                      "subsample": 12, "max_new_tokens": 1024}
    models = [
        {"id": identifier, "type": "huggingface", "revision": revision, "task": f"UnifiedReward {mode}"}
        for mode, (identifier, revision) in _MODELS.items()
    ]
    metric_info = {
        "unified_reward_flex_score": "Pointwise reward from dynamically chosen criteria (0–1)",
        "unified_reward_think_score": "Pointwise reward from the local Think checkpoint (0–1)",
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
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            from ayase.config import resolve_model_path
            from ayase.runtime import from_pretrained_with_attention, resolve_torch_device

            identifier, revision = _MODELS[self.config["mode"]]
            path = resolve_model_path(identifier, self.config.get("models_dir", "models"))
            options = {"revision": revision} if path == identifier else {}
            self._device = resolve_torch_device(self.config["device"])
            dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            processor = AutoProcessor.from_pretrained(path, **options)
            model = from_pretrained_with_attention(
                Qwen3VLForConditionalGeneration, path, self.config,
                device=self._device, torch_dtype=dtype, **options,
            ).to(self._device).eval()
            self._processor, self._model = processor, model
        except Exception as exc:
            logger.warning("UnifiedReward setup failed: %s", exc)

    def _infer(self, frames, is_video, prompt, sampled_fps):
        import numpy as np
        import torch
        from PIL import Image

        if is_video:
            content = [{"type": "video"}]
            media = {"videos": [np.stack(frames)],
                     "video_metadata": [{"fps": sampled_fps, "total_num_frames": len(frames)}],
                     "do_sample_frames": False}
        else:
            content = [{"type": "image"}]
            media = {"images": [Image.fromarray(frames[0])]}
        messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], return_tensors="pt", **media).to(self._device)
        length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
            )
        return self._processor.decode(output[0, length:], skip_special_tokens=True)

    def process(self, sample):
        if self._model is None:
            return sample
        try:
            from ayase.image import sample_frames

            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            if not instruction.strip():
                return sample
            mode = self.config["mode"]
            if mode not in _MODELS:
                return sample
            count = max(2, int(self.config["subsample"])) if sample.is_video else 1
            frames = sample_frames(sample.path, max_frames=count, color="rgb")
            if len(frames) < (2 if sample.is_video else 1):
                return sample
            method = (
                "Derive a hierarchy of applicable criteria from the instruction, then judge "
                "each using evidence and combine them into an overall rating."
                if mode == "flex" else
                "Assess semantic alignment, aesthetic quality, and coherence step by step, "
                "then give an overall rating."
            )
            prompt = (f"Evaluate the generated {'video' if sample.is_video else 'image'}. "
                      f"Instruction: {json.dumps(instruction)}. {method} "
                      "End with one number from 0 to 100 inside <score>...</score>.")
            sampled_fps = 2.0
            info = sample.video_metadata
            if sample.is_video and info and info.fps > 0 and info.frame_count > 1:
                sampled_fps = (len(frames) - 1) * info.fps / (info.frame_count - 1)
            score = _reward(self._infer(frames, sample.is_video, prompt, sampled_fps))
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                if mode == "flex":
                    sample.quality_metrics.unified_reward_flex_score = score
                else:
                    sample.quality_metrics.unified_reward_think_score = score
        except Exception as exc:
            logger.warning("UnifiedReward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
