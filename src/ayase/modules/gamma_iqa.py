"""Score images with the published Gamma mixture of assessment experts."""

import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import sys

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_REPOSITORY = "https://github.com/zht8506/Assess-Any-Image"
_REVISION = "cc2d68dbbdbf29439ed858ca048c2e55e9d45136"
_RAW = f"https://raw.githubusercontent.com/zht8506/Assess-Any-Image/{_REVISION}/infer_demo"
_WEIGHT = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/gamma_iqa/gamma_weight.pth"
_SOURCES = {
    "gamma_arch.py": "dbf0bdf9d213bfec5164dc86d96ef82732ae59a151ed00cb29c9fd740b1fe142",
    "clip_model.py": "e488a5708f3f33339c4c8da3cbaf194aec1218f28bbfef8b1fee3c2dd4131a0f",
    "MoE.py": "93af96848630f4b14f098956e2447c4ec5c593b35f16c1ef5d93d73f39183fdd",
}

_WORKER = """
import json
import sys
from types import SimpleNamespace

import open_clip
from PIL import Image
import torch
from torchvision.transforms import Compose, Resize, ToTensor

source_dir, checkpoint, image_path, device = sys.argv[1:]
sys.path.insert(0, source_dir)
# The official inference architecture uses OpenAI CLIP only for tokenization.
sys.modules["clip"] = SimpleNamespace(tokenize=open_clip.tokenize)
import gamma_arch

weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["params"]
# The trained checkpoint includes the backbone and frozen shared MLP experts.
# Recover the single-expert topology before the constructor installs MoE layers.
backbone = {}
for name, tensor in weights.items():
    if not name.startswith("clip_model."):
        continue
    name = name.removeprefix("clip_model.")
    if ".mlp.experts." in name or ".mlp.gating." in name or name.endswith(".mlp.scale"):
        continue
    backbone[name.replace(".mlp.useful_experts.", ".mlp.")] = tensor

def load_backbone(*args, build_clip_type, **kwargs):
    return build_clip_type(backbone).float()

gamma_arch.load_clip_by_name = load_backbone
net = gamma_arch.Gamma_MoAE(backbone=checkpoint, pretrained=False, num_experts=3, num_ft_layer=6)
net.load_state_dict(weights, strict=True)
net = net.to(device).eval()
with Image.open(image_path) as source:
    image = Compose([Resize(224), ToTensor()])(source.convert("RGB")).unsqueeze(0).to(device)
torch.manual_seed(0)
with torch.inference_mode():
    value = float(net(image).item())
print(json.dumps(value, allow_nan=False))
"""


class GammaIQAModule(PipelineModule):
    name = "gamma_iqa"
    description = "Gamma mixture of assessment experts for generic image quality"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": f"Gamma {_REPOSITORY} at {_REVISION}"}
    implementation_notes = 'Gamma mixture of assessment experts for generic image quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Deterministic crop sampling and minimum 224-pixel short edge."}
    default_config = {"device": "auto", "timeout": 180}
    models = [{"id": "gamma_weight.pth", "type": "huggingface", "url": _WEIGHT,
               "task": "Gamma MoAE image quality", "auto_download": True}]
    metric_info = {"gamma_iqa_score": "Gamma mixture-of-experts score, higher is better"}
    metric_groups = {"gamma_iqa_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._assets = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.config import download_model_file, resolve_assets_url
            from ayase.modules._iqa_checkpoint import cached_checkpoint
            from ayase.runtime import resolve_torch_device

            directory = self.config.get("models_dir", "models")
            source = None
            for name, expected in _SOURCES.items():
                source = download_model_file(
                    f"gamma/source-{_REVISION}/{name}", f"{_RAW}/{name}", directory,
                )
                if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Gamma source integrity check failed for {name}")
            checkpoint = cached_checkpoint(
                directory,
                "gamma/gamma_weight.pth",
                resolve_assets_url(_WEIGHT, self.config),
                1091012343,
            )
            self._device = resolve_torch_device(self.config["device"])
            self._assets = source.parent, checkpoint
        except Exception as exc:
            logger.warning("Gamma IQA setup failed: %s", exc)

    def _score_image(self, path):
        source, checkpoint = self._assets
        result = subprocess.run(
            [sys.executable, "-c", _WORKER, str(source), str(checkpoint),
             str(Path(path).resolve()), str(self._device)],
            capture_output=True, encoding="utf-8", check=True,
            timeout=float(self.config["timeout"]),
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def process(self, sample):
        if sample.is_video or self._assets is None:
            return sample
        try:
            score = self._score_image(sample.path)
            if type(score) in (int, float) and math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.gamma_iqa_score = float(score)
        except Exception as exc:
            logger.warning("Gamma IQA failed for %s: %s", sample.path, exc)
        return sample
