"""Score document images with DeQA-Doc's five ordinal quality levels.

Uses the author's 1024-pixel overall model and square-padded preprocessing.
CUDA inference is isolated in a private environment.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import numpy as np

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_SOURCE = "https://github.com/Junjie-Gao19/DeQA-Doc"
_REVISION = "8659aa53221aec1a81775d80cb31be66b72fde36"
_RAW = f"https://raw.githubusercontent.com/Junjie-Gao19/DeQA-Doc/{_REVISION}/DeQA-Score"
_MODEL = "zhalala/DeQA-Doc"
_FOLDER = "deqa_0618_overall_norm_pair_1024"
_SOURCE_BLOBS = {
    "preprocessor/preprocessor_config.json": "b458fd1cccc41db7ed6d6d83030bb24d2e44c0eb",
    "preprocessor/special_tokens_map.json": "14761dcf1466dc232bd41de9c21d4c617b15755e",
    "preprocessor/tokenizer.model": "22bccbcb41ec929cf0c9dbe8f41036db82e5e773",
    "preprocessor/tokenizer_config.json": "740756b4bef305e27d0bb4d2e1a40dd8847797f7",
    "src/__init__.py": "c59e0881c4da886bf6ec3bfadd601212d7960f6f",
    "src/constants.py": "b632a10f2c053c72fae8d61a1fa10fa52aa0f4e8",
    "src/conversation.py": "4a15c5f7891c8c592e2c26482575713c836d5553",
    "src/mm_utils.py": "53f0f0d39cc4a4e4fa2a522104d5275d52597211",
    "src/model/__init__.py": "6d6f0775a0abb2c3e220343a4feb05c70c2c7779",
    "src/model/configuration_mplug_owl2.py": "32b3a74798e951b5d03b406a952408b56fdf6ba9",
    "src/model/modeling_attn_mask_utils.py": "5477b475b13cf95427502251f8990026769cdd46",
    "src/model/modeling_llama2.py": "a507e991aa99c57fbaca048483a2b2345b6de9a2",
    "src/model/modeling_mplug_owl2.py": "bbdeabb7595be257117e5949367e59bc25279220",
    "src/model/utils.py": "d15bd3752aaef497a137606b9b20bb42f96ec894",
    "src/model/visual_encoder.py": "8192a4c7ed4887c89799becb4008f1237e9056bd",
}
_MODEL_FILES = {
    "config.json": "368081f6cab4c7816e9083b309107f5ef474fca5b7689034fe0e9750585dcebb",
    "pytorch_model.bin.index.json": "a37993d7f4435c740b04cddd680cd56cf086cd38356ad6fd4101d30f10245fc0",
    "pytorch_model-00001-of-00004.bin": "8cd4eb0cfdb8283ee07c3d5978076db3503372845e3841b13e6c5fa7c4b8fc9a",
    "pytorch_model-00002-of-00004.bin": "f8bb6bf7c99155841a4670de8be235607ae50ad3e2cc7e77070d59538a0b9084",
    "pytorch_model-00003-of-00004.bin": "3545ccd4fe0df4d7632540113f5679fab58b428547ea3f4800580d85e60339ab",
    "pytorch_model-00004-of-00004.bin": "9fde51c8c240eb6794f9facb96a54ca4f6acd46575b3628fd7bcb2d928a852c1",
}
_REQUIREMENTS = (
    "torch==2.7.1+cu128", "torchvision==0.22.1+cu128", "numpy<2", "transformers==4.36.1",
    "accelerate==0.25.0", "huggingface-hub<1", "sentencepiece", "protobuf<4", "pillow",
    "icecream", "ftfy",
)
_WORKER = r"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor

src, weights, image_path, device = sys.argv[1:]
sys.path.insert(0, src)
from src.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from src.conversation import conv_templates
from src.mm_utils import tokenizer_image_token
from src.model.modeling_mplug_owl2 import MPLUGOwl2LlamaForCausalLM

preprocessor = str(Path(src) / "preprocessor")
tokenizer = AutoTokenizer.from_pretrained(preprocessor, use_fast=False, local_files_only=True)
processor = CLIPImageProcessor.from_pretrained(preprocessor, local_files_only=True)
model = MPLUGOwl2LlamaForCausalLM.from_pretrained(
    weights, torch_dtype=torch.float16, device_map={"": device},
    low_cpu_mem_usage=True, local_files_only=True,
).eval()
conversation = conv_templates["mplug_owl2"].copy()
conversation.append_message(conversation.roles[0],
                            "How would you rate the quality of this image?\n" + DEFAULT_IMAGE_TOKEN)
conversation.append_message(conversation.roles[1], None)
prompt = conversation.get_prompt() + " The quality of the image is"
ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
level_words = ["excellent", "good", "fair", "poor", "bad"]
level_ids = [ids[1] for ids in tokenizer(level_words).input_ids]
if level_ids != list(model.config.level_ids):
    raise ValueError("DeQA-Doc tokenizer and model quality levels differ")
with Image.open(image_path) as source:
    image = source.convert("RGB")
width, height = image.size
edge = max(width, height)
square = Image.new("RGB", (edge, edge), tuple(int(v * 255) for v in processor.image_mean))
square.paste(image, ((edge - width) // 2, (edge - height) // 2))
pixels = processor.preprocess(square, return_tensors="pt")["pixel_values"].half().to(device)
with torch.inference_mode():
    output = model(input_ids=ids.unsqueeze(0).to(device), images=pixels)
    logits = output.logits[0, -1, level_ids].float()
    probabilities = torch.softmax(logits, dim=-1).tolist()
print("AYASE_DEQA_DOC:" + json.dumps(probabilities, allow_nan=False))
"""


def _mos(probabilities):
    scores = np.asarray(probabilities, dtype=np.float64)
    if (scores.shape != (5,) or not np.isfinite(scores).all() or np.any(scores < 0)
            or not np.isclose(scores.sum(), 1, atol=1e-5, rtol=0)):
        raise ValueError("Expected five normalized DeQA-Doc quality probabilities")
    return float(scores @ np.arange(5, 0, -1) / scores.sum())


def _asset_url(name):
    query = urlencode({"Revision": "master", "FilePath": f"{_FOLDER}/{name}"})
    return f"https://modelscope.cn/api/v1/models/{_MODEL}/repo?{query}"


class DeQADocModule(PipelineModule):
    name = "deqa_doc"
    description = "DeQA-Doc high-resolution document image quality"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": f"DeQA-Doc {_SOURCE} at {_REVISION}"}
    implementation_notes = 'DeQA-Doc high-resolution document image quality.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses one upstream scoring prompt with the official overall checkpoint."}
    default_config = {"device": "auto", "backend_timeout": 600}
    models = [{"id": _MODEL, "type": "other", "url": f"https://modelscope.cn/models/{_MODEL}",
               "task": "DeQA-Doc overall 1024-pixel image quality", "auto_download": True}]
    metric_info = {"deqa_doc_score": "Expected document quality MOS (1–5, higher is better)"}
    metric_groups = {"deqa_doc_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.config import download_model_file
            from ayase.managed_runtime import ensure_managed_environment
            from ayase.runtime import resolve_torch_device

            device = str(resolve_torch_device(self.config["device"]))
            if not device.startswith("cuda"):
                return
            directory = self.config.get("models_dir", "models")
            runtime = ensure_managed_environment(
                "deqa-doc-1024", _REQUIREMENTS, models_dir=directory, python_version="3.11",
                pip_options=("--extra-index-url", "https://download.pytorch.org/whl/cu128"),
            )
            root = Path(directory).resolve() / "deqa-doc"
            source = root / _REVISION
            for name, expected in _SOURCE_BLOBS.items():
                path = download_model_file(name, f"{_RAW}/{name}", source)
                data = path.read_bytes()
                blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if blob != expected:
                    raise ValueError(f"DeQA-Doc source integrity mismatch for {name}")
            weights = root / _FOLDER
            for name, expected in _MODEL_FILES.items():
                path = download_model_file(name, _asset_url(name), weights)
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for part in iter(lambda: stream.read(1024**2), b""):
                        digest.update(part)
                if digest.hexdigest() != expected:
                    raise ValueError(f"DeQA-Doc model checksum mismatch for {name}")
            self._backend = runtime, source, weights, device
        except Exception as exc:
            logger.warning("DeQA-Doc setup failed: %s", exc)

    def _predict_levels(self, path):
        if self._backend is None:
            return None
        runtime, source, weights, device = self._backend
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
        result = subprocess.run(
            [str(runtime), "-c", _WORKER, str(source), str(weights), str(path.resolve()), device],
            capture_output=True, encoding="utf-8", check=True, env=env,
            timeout=float(self.config["backend_timeout"]),
        )
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("AYASE_DEQA_DOC:"):
                return json.loads(line.removeprefix("AYASE_DEQA_DOC:"))
        return None

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            probabilities = self._predict_levels(sample.path)
            if probabilities is not None:
                score = _mos(probabilities)
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.deqa_doc_score = score
        except Exception as exc:
            logger.warning("DeQA-Doc failed for %s: %s", sample.path, exc)
        return sample
