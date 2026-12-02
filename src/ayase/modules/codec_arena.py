"""Score codec reconstructions with CodecArena's source-conditioned facets."""

import ast
import hashlib
import logging
import re
from pathlib import Path

import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.config import download_model_file
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)
_REVISION = "494fcdc5bf47717f42e15afc6fe1b23fa1a42b0b"
_PROMPT_URL = (
    f"https://raw.githubusercontent.com/jyfu-vcl/CodecArena_public/{_REVISION}/"
    "codecarena/prompts/pairwise_aspect_think.py"
)
_PROMPT_SHA256 = "a96cfe51fa785dae6fef69a49c1cb2a7d63768d8803043e48a9d435136452441"
_FACETS = ("identity", "objects", "text", "texture", "temporal")


def _author_prompts(models_dir):
    path = download_model_file(f"codecarena/{_REVISION}/prompts.py", _PROMPT_URL, models_dir)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != _PROMPT_SHA256:
        raise ValueError("CodecArena prompt source checksum mismatch")
    values = {}
    wanted = {"SYSTEM_PROMPT", "_RUBRIC", "_TEMPORAL_CLIP", "SINGLE_ASPECT_THINK_PROMPT"}
    for assignment in ast.parse(content).body:
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
            continue
        target = assignment.targets[0]
        if not isinstance(target, ast.Name) or target.id not in wanted:
            continue
        value = assignment.value
        if isinstance(value, ast.JoinedStr):
            values[target.id] = "".join(
                fragment.value if isinstance(fragment, ast.Constant) else values[fragment.value.id]
                for fragment in value.values
            )
        else:
            values[target.id] = ast.literal_eval(value)
    return values["SYSTEM_PROMPT"], values["SINGLE_ASPECT_THINK_PROMPT"]


def _facets(text):
    if not isinstance(text, str):
        return None
    answer = re.findall(r"<answer>(.*?)</answer>", text, flags=re.I | re.S)
    section = answer[-1] if answer else re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    scores = []
    for facet in _FACETS:
        matches = re.findall(
            rf"(?<![A-Za-z_]){facet}\s*:\s*[<*\"' ]*(NA\b|[0-9]*\.?[0-9]+)",
            section, flags=re.I,
        )
        if not matches or matches[-1].upper() == "NA":
            scores.append(None)
        else:
            value = float(matches[-1])
            scores.append(value if 0 <= value <= 1 else None)
    if not any(score is not None for score in scores):
        return None
    return tuple(scores)


class CodecArenaModule(ReferenceBasedModule):
    name = "codec_arena"
    description = "CodecArena full-reference identity, object, text, texture and temporal fidelity"
    input_type = "video +ref"
    implementation_status = "unimplemented"
    default_config = {"model_path": None, "processor_path": None, "device_map": "auto",
                      "num_frames": 7, "max_new_tokens": 1024}
    requires_external_backend = True
    implementation_notes = "Native single-reconstruction protocol implemented for the pending author checkpoint."
    provenance = "published"
    sources = {"*": "https://github.com/jyfu-vcl/CodecArena_public"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    models = [{"id": "CodecArena", "type": "local", "task": "Facet-GRPO reconstruction judge",
               "url": "https://github.com/jyfu-vcl/CodecArena_public", "auto_download": False}]
    metric_info = {
        "codec_arena_identity": "Identity preservation (0–1)",
        "codec_arena_objects": "Object and layout preservation (0–1)",
        "codec_arena_text": "Readable text preservation (0–1)",
        "codec_arena_texture": "Reference-matching texture (0–1)",
        "codec_arena_temporal": "Cross-frame consistency (0–1)",
        "codec_arena_overall": "Mean of applicable fidelity facets (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "fr_quality")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = self._prompts = None

    def setup(self):
        if self.test_mode:
            return
        try:
            directory = str(self.config.get("models_dir", "models"))
            checkpoint = Path(self.config["model_path"] or Path(directory) / "CodecArena")
            if not checkpoint.is_dir():
                logger.info("CodecArena checkpoint unavailable at %s", checkpoint)
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            processor_path = self.config["processor_path"] or checkpoint
            processor = AutoProcessor.from_pretrained(str(processor_path), local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(
                str(checkpoint), device_map=self.config["device_map"],
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                use_safetensors=True, local_files_only=True,
            ).eval()
            self._prompts = _author_prompts(directory)
            self._model, self._processor = model, processor
        except Exception as exc:
            logger.warning("CodecArena setup failed: %s", exc)

    def _infer(self, edited, reference):
        import torch

        if self._model is None:
            return None
        count = int(self.config["num_frames"])
        if count < 2:
            return None
        images = []
        for path in (reference, edited):
            frames = sample_frames(path, max_frames=count)
            if not frames:
                return None
            indices = np.rint(np.linspace(0, len(frames) - 1, count)).astype(int)
            images.extend(frames[index] for index in indices)
        system, rubric = self._prompts
        body = (
            [{"type": "text", "text": f"REFERENCE ({count} frames):"}]
            + [{"type": "image"}] * count
            + [{"type": "text", "text": f"RECONSTRUCTION ({count} frames):"}]
            + [{"type": "image"}] * count
            + [{"type": "text", "text": rubric}]
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": body},
        ]
        processor, model = self._processor, self._model
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=images, return_tensors="pt").to(
            model.get_input_embeddings().weight.device
        )
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
            )
        return processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def compute_reference_score(self, sample_path, reference_path):
        scores = _facets(self._infer(sample_path, reference_path))
        present = [value for value in (scores or ()) if value is not None]
        return sum(present) / len(present) if present else None

    def process(self, sample: Sample) -> Sample:
        reference = sample.reference_path
        if not sample.is_video or reference is None or not reference.is_file():
            return sample
        try:
            scores = _facets(self._infer(sample.path, reference))
            if scores is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            (metrics.codec_arena_identity, metrics.codec_arena_objects, metrics.codec_arena_text,
             metrics.codec_arena_texture, metrics.codec_arena_temporal) = scores
            present = [value for value in scores if value is not None]
            metrics.codec_arena_overall = sum(present) / len(present)
        except Exception as exc:
            logger.warning("CodecArena could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
