"""Score prompt-guided image edits with EditReward or published Harness rubrics."""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess

from ayase.base_modules import ReferenceBasedModule
from ayase.models import QualityMetrics

logger = logging.getLogger(__name__)
_MODEL = "TIGER-Lab/EditReward-Qwen2.5-VL-7B"
_REVISION = "51b92ab5246295637c4ab3bd71e54a26f0a5189d"
_SOURCE = "https://github.com/TIGER-AI-Lab/EditReward"
_SOURCE_REVISION = "d9d21103f0e5763481fe12acfe517ef53c91c120"
_BASE = "Qwen/Qwen2.5-VL-7B-Instruct"
_HARNESS_URL = (
    "https://raw.githubusercontent.com/TIGER-AI-Lab/RewardHarness/"
    "0c1e7051ab4fbc39614c7bae3bd928de0e695297/rewardharness/resources/score_guidelines"
)
_RUBRICS = {
    "template1_instruction_following.md": "a072bd0e00121fa96e7b0b3bc24ebedb1c369e0ff7f4560ff56424dcf40778c2",
    "template2_visual_quality.md": "11986731a6edc360fdae82e3c6d21874bb367f256c909b24cfc7ec67ba533d53",
}
_PACKAGE = f"editreward @ {_SOURCE}/archive/{_SOURCE_REVISION}.zip"
_REQUIREMENTS = (
    "torch", "torchvision", "transformers==4.57.0", "accelerate", "datasets",
    "pillow", "numpy", "scipy", "tqdm", "pyyaml", "omegaconf", "safetensors",
    "requests", "packaging", "pandas", "opencv-python", "einops", "timm",
    "huggingface-hub<1", "qwen-vl-utils", "megfile", "sentencepiece", "fire",
    "matplotlib", "peft==0.17.1", "trl==0.23.1", "tensorboard", "openai", "av", "regex",
)
_WORKER = """
import json
import sys
import torch

payload = json.load(sys.stdin)
from EditReward.inference_vl_edit import EditRewardVLInferencer
model = EditRewardVLInferencer(
    checkpoint_path=payload["checkpoint"], device=payload["device"],
    reward_dim="overall_detail", rm_head_type="ranknet_multi_head",
)
with torch.inference_mode():
    rewards = model.reward([payload["instruction"]], [payload["source"]], [payload["edited"]])
    score = float(rewards[0][0].item())
print("AYASE_EDIT_REWARD:" + json.dumps(score, allow_nan=False))
"""


def _rubric_rating(response):
    match = re.fullmatch(r"\s*(?:<score>\s*([1-4])\s*</score>|([1-4]))\s*", response)
    return int(match[1] or match[2]) if match else None


class EditRewardModule(ReferenceBasedModule):
    name = "edit_reward"
    description = "EditReward image-pair scoring with optional RewardHarness rubrics"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"edit_reward_score": "published", "edit_reward_harness_score": "adapted"}
    sources = {"edit_reward_score": _SOURCE,
               "edit_reward_harness_score": "https://github.com/TIGER-AI-Lab/RewardHarness"}
    implementation_notes = 'EditReward image-pair scoring with optional RewardHarness rubrics.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"edit_reward_harness_score": "Uses the two official rubric templates with "
                  "a frozen local judge and equal weights for both ratings."}
    default_config = {"use_harness": False, "instruction": None, "device": "auto",
                      "backend_timeout": 600}
    models = [
        {"id": _MODEL, "type": "huggingface", "revision": _REVISION, "task": "EditReward scorer"},
        {"id": _BASE, "type": "huggingface", "task": "Base and frozen rubric judge"},
    ]
    metric_info = {
        "edit_reward_score": "Native overall EditReward scalar (higher is better)",
        "edit_reward_harness_score": "Mean of RewardHarness rubric ratings mapped to 0–1",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")

    def __init__(self, config=None):
        super().__init__(config)
        self._native = self._harness = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.config import download_hf_snapshot, download_model_file, resolve_model_path
            from ayase.runtime import resolve_torch_device

            directory = self.config.get("models_dir", "models")
            self._device = resolve_torch_device(self.config["device"])
            if self.config["use_harness"]:
                import torch
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

                rubrics = []
                for name, digest in _RUBRICS.items():
                    path = download_model_file(f"rewardharness/{name}", f"{_HARNESS_URL}/{name}", directory)
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"RewardHarness rubric integrity mismatch for {name}")
                    rubrics.append(data.decode("utf-8").replace("[IMAGE]", "").strip())
                base = resolve_model_path(_BASE, directory)
                processor = AutoProcessor.from_pretrained(base)
                dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    base, torch_dtype=dtype,
                ).to(self._device).eval()
                self._harness = processor, model, rubrics
            else:
                from ayase.managed_runtime import ensure_managed_environment

                runtime = ensure_managed_environment(
                    "editreward-qwen25", _REQUIREMENTS, python_version="3.11",
                    models_dir=directory, no_deps_requirements=(_PACKAGE,),
                )
                path = download_hf_snapshot(_MODEL, directory, revision=_REVISION,
                                            allow_patterns=["model.safetensors", "config.json"])
                self._native = runtime, path, Path(directory).resolve()
        except Exception as exc:
            logger.warning("EditReward setup failed: %s", exc)

    def _native_score(self, edited, source, instruction):
        if self._native is None:
            return None
        runtime, checkpoint, directory = self._native
        payload = {"checkpoint": str(checkpoint), "device": str(self._device),
                   "edited": str(edited.resolve()), "source": str(source.resolve()),
                   "instruction": instruction}
        env = dict(os.environ, HF_HOME=str(directory / ".ayase" / "cache" / "huggingface"))
        result = subprocess.run(
            [str(runtime), "-c", _WORKER], input=json.dumps(payload), encoding="utf-8",
            capture_output=True, check=True, env=env, timeout=float(self.config["backend_timeout"]),
        )
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("AYASE_EDIT_REWARD:"):
                return json.loads(line.removeprefix("AYASE_EDIT_REWARD:"))
        return None

    def _harness_score(self, edited, source, instruction):
        if self._harness is None:
            return None
        import torch
        from PIL import Image

        processor, model, rubrics = self._harness
        with Image.open(source) as source_file, Image.open(edited) as edited_file:
            images = [source_file.convert("RGB"), edited_file.convert("RGB")]
        ratings = []
        for rubric in rubrics:
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "Source image"}, {"type": "image"},
                {"type": "text", "text": "Edited image"}, {"type": "image"},
                {"type": "text", "text": (
                    f"{rubric}\nEdit instruction: {json.dumps(instruction)}\n"
                    "Return only the final rating in <score>...</score>."
                )},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                out = model.generate(**inputs, do_sample=False, max_new_tokens=24)
            response = processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            score = _rubric_rating(response)
            if score is None:
                return None
            ratings.append(score)
        return (sum(ratings) / len(ratings) - 1) / 3

    def _score(self, edited, source, instruction):
        scorer = self._harness_score if self.config["use_harness"] else self._native_score
        return scorer(edited, source, instruction)

    def compute_reference_score(self, sample_path, reference_path):
        instruction = self.config["instruction"]
        return self._score(sample_path, reference_path, instruction) if instruction else None

    def process(self, sample):
        if sample.is_video or sample.reference_path is None:
            return sample
        try:
            instruction = self.config["instruction"] or (sample.caption.text if sample.caption else "")
            if not instruction.strip() or not sample.reference_path.is_file():
                return sample
            score = self._score(sample.path, sample.reference_path, instruction.strip())
            if type(score) in (int, float) and math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                if self.config["use_harness"]:
                    sample.quality_metrics.edit_reward_harness_score = float(score)
                else:
                    sample.quality_metrics.edit_reward_score = float(score)
        except Exception as exc:
            logger.warning("EditReward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._native = self._harness = None
        super().on_dispose()
