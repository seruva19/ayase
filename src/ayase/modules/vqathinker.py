"""Video quality rating using the published InternVL3 VQAThinker checkpoint.

The authors' video protocol samples twelve 560-pixel frames, evaluates them
jointly with a SlowFast motion feature and generates a rating from 1 to 5.
Higher ratings mean better quality. Invalid answers are left unset rather than
replaced by the authors' fallback rating of 3.
"""

import hashlib
import importlib
import logging
import math
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

MODEL_ID = "kkkkkklinhan/InternVL3-VQAThinker-8B"
MODEL_REVISION = "442a774c8ce6a5bed86f3573afd71bc62e43a47d"
SOURCE_URL = "https://github.com/clh124/VQAThinker"
WEIGHT_SHA256 = {
    "model-00001-of-00004.safetensors": "0b58bb25529b53c31a407ec3a83014432ac1de717aa4f34ce272610a416aa0f5",
    "model-00002-of-00004.safetensors": "1e3420bfe471527b7c44ec74eec27219e051f8ea8dc01803efbd04b010bdd755",
    "model-00003-of-00004.safetensors": "e65a287f24729bc5ccb100c6f416abbcd3ce6c7a63a8a239293b08f3f5ba3134",
    "model-00004-of-00004.safetensors": "e49ac7e7e612ddf1d3f94e2e4db2de44ea00d0034dc6d8b95480cd08ff0f9831",
}
SOURCE_SHA256 = {
    "configuration_intern_vit.py": "22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8",
    "configuration_internvl_chat.py": "6524e6deae6c318543d1022a599f011120f5a970eaa25f1118e7f5d0e346710c",
    "conversation.py": "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee",
    "modeling_intern_vit.py": "d3e0f68f29e86be1f3e6e101dc45303ec24e5115e0034de101665972576eb348",
    "modeling_internvl_chat.py": "a4c66992968ca3207d951e80d588ee3551bf4a119451d77f249c91f646116fc1",
}
PROMPT = (
    "You are doing the video quality assessment task. Here is the question: "
    "What is your overall rating on the quality of this video? The rating should "
    "be a float between 1 and 5, rounded to two decimal places, with 1 representing "
    "very poor quality and 5 representing excellent quality."
    "First output the thinking process in <think> </think> tags and then output "
    "the final answer in <answer> </answer> tags."
)


def _parse_rating(response):
    if not isinstance(response, str):
        return None
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", response, flags=re.DOTALL)
    if len(matches) != 1:
        return None
    try:
        score = float(matches[0].replace(",", ""))
    except ValueError:
        return None
    return score if math.isfinite(score) and 1 <= score <= 5 else None


def _frame_indices(frame_count, count=12):
    if frame_count <= 0 or count < 4:
        raise ValueError("VQAThinker needs a non-empty video and at least four frames")
    segment = (frame_count - 1) / count
    return [int(segment / 2 + np.round(segment * idx)) for idx in range(count)]


def _source_class(snapshot, models_dir):
    """Load the pinned checkpoint's verified Python code with two local fixes."""
    from ayase._internvl_regression import _atomic_write, _ensure_pytorchvideo_torchvision_compat

    destination = Path(models_dir).resolve() / "vqathinker" / MODEL_REVISION
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCE_SHA256.items():
        data = (snapshot / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"VQAThinker source checksum mismatch: {name}")
        if name == "modeling_internvl_chat.py":
            # All SlowFast weights are in the trained VQAThinker checkpoint.
            before = b"slowfast_r50(pretrained=True)"
            if data.count(before) != 1:
                raise ValueError("Unexpected VQAThinker SlowFast loader")
            data = data.replace(before, b"slowfast_r50(pretrained=False)")
            # Torch SDPA implements the same attention without flash-attn's
            # separately compiled dependency and avoids quadratic eager memory.
            before = b"'flash_attention_2' if use_flash_attn else 'eager'"
            if data.count(before) != 1:
                raise ValueError("Unexpected VQAThinker attention configuration")
            data = data.replace(before, b"'flash_attention_2' if use_flash_attn else 'sdpa'")
        _atomic_write(destination / name, data)

    _ensure_pytorchvideo_torchvision_compat()
    key = hashlib.sha256(str(destination).encode()).hexdigest()[:16]
    package_name = f"_ayase_vqathinker_{key}"
    package = ModuleType(package_name)
    package.__path__ = [str(destination)]
    sys.modules.setdefault(package_name, package)
    return importlib.import_module(f"{package_name}.modeling_internvl_chat").InternVLChatModel


def _verify_weights(snapshot):
    for name, expected in WEIGHT_SHA256.items():
        digest = hashlib.sha256()
        with (snapshot / name).open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"VQAThinker weight checksum mismatch: {name}")


class VQAThinkerModule(PipelineModule):
    name = "vqathinker"
    description = "VQAThinker explainable video quality rating"
    input_type = "video"
    implementation_status = "implemented"
    implementation_notes = "Pinned author checkpoint, video preprocessing, motion branch and rating prompt."
    implementation_review = "Verified all checkpoint tensors and live GPU inference on synthetic video."
    provenance = "published"
    sources = {"vqathinker_score": f"VQAThinker, AAAI 2026 — {SOURCE_URL}"}
    deviations = {"vqathinker_score": "Uses PyTorch SDPA and leaves invalid answers unset instead of assigning 3."}
    default_config = {
        "subsample": 12,
        "device": "auto",
        "models_dir": "models",
        "max_new_tokens": 1024,
        "max_gpu_memory": None,
    }
    models = [{
        "id": MODEL_ID,
        "type": "huggingface",
        "revision": MODEL_REVISION,
        "task": "VQAThinker video quality and motion assessment",
        "size": "16 GB",
        "auto_download": True,
        "notes": "Official checkpoint; model license not declared by its publisher.",
    }]
    metric_info = {"vqathinker_score": "Video quality rating from 1 to 5 (higher is better)"}
    metric_groups = {"vqathinker_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._tokenizer = None
        self._device = None

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
            from ayase.runtime import resolve_torch_device

            device = resolve_torch_device(self.config["device"])
            if not str(device).startswith("cuda"):
                raise RuntimeError("VQAThinker requires a CUDA device")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("VQAThinker requires CUDA bfloat16 support")
            models_dir = Path(self.config["models_dir"])
            snapshot = Path(snapshot_download(
                MODEL_ID, revision=MODEL_REVISION, cache_dir=str(models_dir / "hf" / "hub"),
                allow_patterns=["*.py", "*.json", "*.txt", "*.safetensors"],
                ignore_patterns=["zero_to_fp32.py"],
            ))
            _verify_weights(snapshot)
            model_type = _source_class(snapshot, models_dir)
            config = model_type.config_class.from_pretrained(str(snapshot), local_files_only=True)
            options = {}
            if self.config.get("max_gpu_memory"):
                import psutil

                index = torch.device(device).index
                if index is None:
                    index = torch.cuda.current_device()
                cpu_gib = max(1, int(psutil.virtual_memory().available * 0.8 / (1024 ** 3)))
                options = {"device_map": "auto", "max_memory": {
                    index: self.config["max_gpu_memory"], "cpu": f"{cpu_gib}GiB",
                }}
            model, report = model_type.from_pretrained(
                str(snapshot), config=config, local_files_only=True, use_safetensors=True,
                use_flash_attn=False, torch_dtype=torch.bfloat16, output_loading_info=True,
                **options,
            )
            if (report["missing_keys"] or report["unexpected_keys"]
                    or report["mismatched_keys"] or report.get("error_msgs")):
                raise ValueError(f"Incomplete VQAThinker checkpoint: {report}")
            if not options:
                model.to(device)
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, use_fast=False)
            image_token = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            if image_token in (None, tokenizer.unk_token_id):
                raise ValueError("VQAThinker image context token is missing")
            self._model, self._tokenizer, self._device = model.eval(), tokenizer, device
        except Exception as exc:
            logger.warning("VQAThinker setup failed: %s", exc)

    def _load_video(self, path):
        import torch
        import torchvision.transforms as transforms
        from decord import VideoReader, cpu
        from PIL import Image
        from torchvision.transforms.functional import InterpolationMode

        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        indices = _frame_indices(len(reader), int(self.config["subsample"]))
        frames = reader.get_batch(indices).asnumpy()
        transform = transforms.Compose([
            transforms.Resize((560, 560), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        return torch.stack([
            transform(Image.fromarray(frame).convert("RGB").resize((560, 560)))
            for frame in frames
        ])

    def _predict(self, path):
        import torch

        pixels = self._load_video(path).to(device=self._device, dtype=torch.bfloat16)
        count = len(pixels)
        prefix = "".join(f"Frame{i + 1}: <image>" for i in range(count))
        question = "Now you will receive a video:" + prefix + "Motion Feature: <image>" + PROMPT
        with torch.inference_mode():
            response = self._model.chat(
                self._tokenizer, pixels, question,
                {"max_new_tokens": int(self.config["max_new_tokens"]), "do_sample": False},
                num_patches_list=[1] * count + [1 / 400], history=None, return_history=False,
            )
        return _parse_rating(response)

    def process(self, sample: Sample) -> Sample:
        if self._model is None or not sample.is_video:
            return sample
        try:
            score = self._predict(sample.path)
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.vqathinker_score = score
        except Exception as exc:
            logger.warning("VQAThinker failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self):
        self._model = self._tokenizer = None
        super().on_dispose()
