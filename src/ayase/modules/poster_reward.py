"""Score designed posters with the official PosterReward checkpoints.

Lite produces a raw scalar reward. Analyser mode adds five optional
normalized diagnostics when the generated analysis includes numeric ratings.
"""

import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODEL = "MeiGen-AI/PosterReward_v1"
_REVISION = "50965f0e6dc951b975f049ecbbb5717ab3d753d9"
_SOURCE_REVISION = "33a9ef798c74277fafffba557c7c820aff3178fc"
_SWIFT = (
    "ms-swift @ https://github.com/MeiGen-AI/PosterReward/archive/"
    f"{_SOURCE_REVISION}.zip#subdirectory=swift"
)
_FOLDERS = {
    "lite": ("PosterReward-Lite",),
    "analyser": ("PosterReward_analyser", "PosterReward_scorer"),
}
_AXES = ("visual_quality", "ai_artifacts", "text_accuracy", "prompt_fidelity", "aesthetics")
_AXIS_BLOCK = re.compile(r"<ratings>\s*(\{.*?\})\s*</ratings>", re.DOTALL)
_WORKER = """
import gc
import json
import sys

import torch
from swift.llm import PtEngine, InferRequest, RequestConfig

payload = json.load(sys.stdin)
prompt = payload["prompt"]
image = payload["image"]
models = payload["models"]
analysis = None
if len(models) == 2:
    engine = PtEngine(models[0], max_batch_size=1)
    request = InferRequest(
        messages=[{"role": "user", "content": "<image>" + payload["analysis_prompt"]}],
        images=[image],
    )
    config = RequestConfig(max_tokens=payload["max_tokens"], temperature=0.0)
    analysis = engine.infer([request], config)[0].choices[0].message.content
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

engine = PtEngine(models[-1], max_batch_size=1, task_type="seq_cls", num_labels=1)
request = InferRequest(
    messages=[{"role": "user", "content": "<image>" + prompt},
              {"role": "assistant", "content": analysis or ""}],
    images=[image],
)
score = engine.infer([request])[0].choices[0].message.content
print("AYASE_POSTER:" + json.dumps({"score": score, "analysis": analysis}))
"""


def _axes(text):
    if not isinstance(text, str) or len(text) > 65536:
        return {}
    match = _AXIS_BLOCK.search(text)
    data = match[1] if match else text.strip()
    try:
        document = json.loads(data)
    except ValueError:
        return {}
    if not isinstance(document, dict):
        return {}
    return {
        key: (float(document[key]) - 1) / 4
        for key in _AXES
        if type(document.get(key)) in (int, float) and 1 <= document[key] <= 5
    }


class PosterRewardModule(PipelineModule):
    name = "poster_reward"
    description = "PosterReward-Lite and two-stage poster quality assessment"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted", "poster_overall": "published"}
    sources = {"*": "PosterReward https://arxiv.org/abs/2603.29855"}
    implementation_notes = 'PosterReward-Lite and two-stage poster quality assessment.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Five analyser diagnostics are prompted ratings; the native reward is scalar."}
    default_config = {"mode": "lite", "prompt": None, "device": "auto", "backend_python": None,
                      "backend_timeout": 600, "max_tokens": 1024}
    models = [
        {"id": _MODEL, "type": "huggingface", "revision": _REVISION,
         "task": "Qwen3-VL PosterReward Lite, Analyser and Scorer"},
    ]
    metric_info = {
        "poster_visual_quality": "Analyser visual integrity rating (0–1)",
        "poster_ai_artifacts": "Analyser freedom from generated artifacts (0–1)",
        "poster_text_accuracy": "Analyser textual accuracy rating (0–1)",
        "poster_prompt_fidelity": "Analyser fidelity to the prompt (0–1)",
        "poster_aesthetics": "Analyser aesthetic quality rating (0–1)",
        "poster_overall": "Raw scalar reward from the selected PosterReward scorer",
    }
    metric_groups = dict.fromkeys(metric_info, "aesthetic")
    metric_groups["poster_text_accuracy"] = "text"

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.config import download_hf_snapshot
            from ayase.managed_runtime import ensure_managed_environment

            folders = _FOLDERS[self.config["mode"]]
            directory = self.config.get("models_dir", "models")
            override = self.config["backend_python"]
            python = Path(override).resolve() if override else ensure_managed_environment(
                "posterreward-v1", (_SWIFT, "msgspec", "qwen-vl-utils>=0.0.14", "torchvision",
                                    "diffusers", "pillow"),
                models_dir=directory, python_version="3.11",
            )
            root = download_hf_snapshot(
                _MODEL, directory, revision=_REVISION,
                allow_patterns=[f"{folder}/*" for folder in folders],
            )
            self._backend = python, [str(root / folder) for folder in folders]
        except Exception as exc:
            logger.warning("PosterReward setup failed: %s", exc)

    def _evaluate(self, path, prompt):
        if self._backend is None:
            return None
        python, models = self._backend
        analysis_prompt = (
            f"Assess the poster against this design prompt: {json.dumps(prompt)}. "
            "Explain foundational visual integrity, realism and AI artifacts, typography accuracy, "
            "prompt fidelity, and standalone aesthetics. Then append a <ratings> JSON object "
            f"inside </ratings> with keys {', '.join(_AXES)}. Use 1 to 5 for each rating, "
            "where 5 is best, including freedom from artifacts."
        )
        payload = {"image": str(path.resolve()), "prompt": prompt, "models": models,
                   "analysis_prompt": analysis_prompt, "max_tokens": int(self.config["max_tokens"])}
        env = os.environ.copy()
        if self.config["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        result = subprocess.run(
            [str(python), "-c", _WORKER], input=json.dumps(payload), encoding="utf-8",
            capture_output=True, check=True, timeout=float(self.config["backend_timeout"]), env=env,
        )
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("AYASE_POSTER:"):
                return json.loads(line.removeprefix("AYASE_POSTER:"))
        return None

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            prompt = self.config["prompt"] or (sample.caption.text if sample.caption else "")
            if not prompt.strip():
                return sample
            result = self._evaluate(sample.path, prompt)
            if not result:
                return sample
            value = result.get("score")
            score = float(value) if type(value) in (int, float, str) else None
            if score is None or not math.isfinite(score):
                return sample
            axes = _axes(result.get("analysis")) if self.config["mode"] == "analyser" else {}
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.poster_visual_quality = axes.get("visual_quality")
            metrics.poster_ai_artifacts = axes.get("ai_artifacts")
            metrics.poster_text_accuracy = axes.get("text_accuracy")
            metrics.poster_prompt_fidelity = axes.get("prompt_fidelity")
            metrics.poster_aesthetics = axes.get("aesthetics")
            metrics.poster_overall = score
        except Exception as exc:
            logger.warning("PosterReward failed for %s: %s", sample.path, exc)
        return sample
