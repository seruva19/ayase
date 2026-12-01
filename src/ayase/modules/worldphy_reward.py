"""Score robotic video physics and instruction following with WorldPhyReward.

The seven native binary scores require a video, its initial conditioning image
(``sample.reference_path``), and a caption. Their arithmetic mean is also
reported. The published vLLM protocol requires Linux and CUDA; Windows and
other platforms skip the module. Model inference has not been GPU-validated.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import logging
import os
import sys
import urllib.request
from pathlib import Path

from ayase.config import download_hf_snapshot
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

SOURCE_REVISION = "379d5db90b48ec952ae1c967561d8d57b56b0376"
SOURCE_SHA256 = "d386fb3f2d568270fe70316bdd3bf08e6fa9f5c787c49da0f931f2175666566b"
SOURCE_URL = (
    "https://raw.githubusercontent.com/chuziyuan139/WorldPhy/"
    f"{SOURCE_REVISION}/worldphyreward/inference/score.py"
)
MODEL_ID = "pandabear139/WorldPhyReward"
MODEL_REVISION = "62358e7ff67bda7e265d9732f81854c873faf50a"
SOURCE_MODULE = f"_ayase_worldphy_{SOURCE_REVISION}"
RUBRIC_FIELDS = {
    "R1": "worldphy_eic",
    "R2": "worldphy_gmp",
    "R3": "worldphy_cjc",
    "R4": "worldphy_penetration",
    "R5": "worldphy_cic",
    "R6": "worldphy_smd",
    "R7": "worldphy_if",
}


def _ensure_protocol(models_dir: Path, auto_download: bool):
    """Resolve and verify the exact executable protocol used by the authors."""
    path = models_dir / ".ayase" / "sources" / "worldphy_reward" / f"{SOURCE_MODULE}.py"
    if not path.is_file():
        if not auto_download:
            raise FileNotFoundError("WorldPhyReward protocol is not cached and downloads are disabled")
        with urllib.request.urlopen(SOURCE_URL, timeout=30) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
            raise ValueError("WorldPhyReward protocol checksum mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("WorldPhyReward protocol checksum mismatch")

    # vLLM spawns worker processes which must be able to import the custom
    # rubric-bias processor by the dynamically loaded module's name.
    directory = str(path.parent.resolve())
    if directory not in sys.path:
        sys.path.insert(0, directory)
    pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if directory not in pythonpath:
        os.environ["PYTHONPATH"] = os.pathsep.join([directory, *filter(None, pythonpath)])
    existing = sys.modules.get(SOURCE_MODULE)
    existing_path = Path(str(getattr(existing, "__file__", ""))) if existing else None
    if existing_path and existing_path.is_file():
        if hashlib.sha256(existing_path.read_bytes()).hexdigest() == SOURCE_SHA256:
            return existing
    spec = importlib.util.spec_from_file_location(SOURCE_MODULE, path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the WorldPhyReward protocol")
    protocol = importlib.util.module_from_spec(spec)
    sys.modules[SOURCE_MODULE] = protocol
    try:
        spec.loader.exec_module(protocol)
    except Exception:
        sys.modules.pop(SOURCE_MODULE, None)
        raise
    return protocol


class WorldPhyRewardModule(PipelineModule):
    """Evaluate seven dimensions with the published WorldPhyReward checkpoint."""

    name = "worldphy_reward"
    description = "WorldPhyReward robot-video physics and instruction-following scores"
    input_type = "video"
    implementation_status = "implemented"
    implementation_notes = (
        "Pinned official vLLM protocol, checkpoint, preprocessing, decoding bias, and parser; "
        "requires caption and conditioning image, Linux CUDA with BF16. "
        "The overall field is the mean of seven binary rubric scores."
    )
    implementation_review = "Source inspection and offline tests; pretrained inference not validated."
    provenance = {"*": "published", "worldphy_overall": "adapted"}
    sources = {"*": f"WorldPhyReward https://github.com/chuziyuan139/WorldPhy at {SOURCE_REVISION}"}
    deviations = {
        "worldphy_overall": (
            "Mean of the seven binary scores, rather than the benchmark's all-seven-pass indicator."
        )
    }
    models = [
        {
            "id": MODEL_ID,
            "type": "huggingface",
            "revision": MODEL_REVISION,
            "task": "Seven-dimension robotic video physics and instruction judging",
            "auto_download": True,
            "notes": "Linux CUDA/BF16; official Qwen3.5-9B protocol, Apache-2.0 model license",
        }
    ]
    metric_info = {
        "worldphy_eic": "Entity and identity consistency (binary, higher=better)",
        "worldphy_gmp": "Geometric and material plausibility (binary, higher=better)",
        "worldphy_cjc": "Connection and joint constraints (binary, higher=better)",
        "worldphy_penetration": "Absence of object interpenetration (binary, higher=better)",
        "worldphy_cic": "Contact and interaction causality (binary, higher=better)",
        "worldphy_smd": "Support and motion dynamics (binary, higher=better)",
        "worldphy_if": "Caption and instruction following (binary, higher=better)",
        "worldphy_overall": "Mean of seven WorldPhyReward scores (0-1, higher=better)",
    }
    metric_groups = {field: "motion" for field in metric_info}
    default_config = {
        "model_path": None,
        "models_dir": "models",
        "auto_download": True,
        "tensor_parallel_size": None,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._protocol = None
        self._llm = None
        self._params = None
        self._backend = None
        self._ml_available = False
        self._tensor_parallel_size = None

    def on_mount(self):
        if not sys.platform.startswith("linux"):
            logger.warning("WorldPhyReward requires Linux and CUDA; skipping this platform")
            self._mounted = True
            return
        super().on_mount()

    def setup(self):
        if self.test_mode:
            return
        self._protocol = self._llm = self._params = None
        self._backend = None
        self._ml_available = False
        if not sys.platform.startswith("linux"):
            logger.warning("WorldPhyReward requires Linux and CUDA; skipping this platform")
            return
        try:
            for key, value in {
                "NCCL_CUMEM_HOST_ENABLE": "0",
                "NCCL_P2P_DISABLE": "1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }.items():
                os.environ.setdefault(key, value)
            import torch

            gpu_count = torch.cuda.device_count()
            if not torch.cuda.is_available() or gpu_count < 1:
                raise RuntimeError("WorldPhyReward requires at least one visible CUDA GPU")
            tp = self.config.get("tensor_parallel_size")
            tp = gpu_count if tp is None else int(tp)
            if tp != gpu_count:
                raise ValueError("tensor_parallel_size must equal the number of visible CUDA GPUs")
            from vllm import LLM, SamplingParams

            models_dir = Path(self.config.get("models_dir", "models")).expanduser().resolve()
            auto_download = bool(self.config.get("auto_download", True))
            protocol = _ensure_protocol(models_dir, auto_download)
            override = self.config.get("model_path")
            if override:
                model_path = Path(override).expanduser().resolve()
                if not model_path.is_dir():
                    raise FileNotFoundError(f"WorldPhyReward model_path is not a directory: {model_path}")
            elif auto_download:
                model_path = download_hf_snapshot(MODEL_ID, str(models_dir), revision=MODEL_REVISION)
            else:
                raise FileNotFoundError("WorldPhyReward model_path is required when downloads are disabled")

            settings = protocol.PROTOCOL
            llm = LLM(
                model=str(model_path), tensor_parallel_size=tp, dtype="bfloat16",
                trust_remote_code=False, max_model_len=settings["context_length"],
                max_num_batched_tokens=settings["context_length"], max_num_seqs=16,
                gpu_memory_utilization=0.85, enforce_eager=True, enable_prefix_caching=False,
                disable_custom_all_reduce=True, gdn_prefill_backend="triton",
                attention_config={
                    "backend": settings["attention_backend"],
                    "flash_attn_version": settings["flash_attn_version"],
                },
                limit_mm_per_prompt={
                    "image": {"count": 1, "width": 640, "height": 480},
                    "video": {"count": 1, "num_frames": settings["max_frames"],
                              "width": 640, "height": 480},
                },
                mm_processor_cache_gb=0, seed=settings["seed"],
                logits_processors=[protocol.RubricOpeningBiasProcessor],
            )
            params = SamplingParams(
                temperature=settings["temperature"], top_p=settings["top_p"],
                max_tokens=settings["max_new_tokens"], seed=settings["seed"],
                stop=["<|im_end|>"], logprobs=20,
                extra_args={protocol.EXTRA_KEY: protocol.OPENING_BIAS["cons_bias"]},
            )
            self._protocol, self._llm, self._params = protocol, llm, params
            self._tensor_parallel_size = tp
            self._backend = (
                f"worldphy_reward:override:{model_path}"
                if override else f"worldphy_reward:{MODEL_ID}@{MODEL_REVISION}"
            )
            self._ml_available = True
        except Exception as exc:
            self._backend = "unavailable"
            logger.warning("WorldPhyReward unavailable: %s", exc)

    @staticmethod
    def _caption(sample):
        if sample.caption is not None and sample.caption.text.strip():
            return sample.caption.text.strip()
        sidecar = sample.path.with_suffix(".txt")
        try:
            return sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else None
        except (OSError, UnicodeError):
            return None

    def process(self, sample):
        if not sample.is_video or not self._ml_available or sample.reference_path is None:
            return sample
        try:
            caption = self._caption(sample)
            if not caption or not sample.path.is_file() or not sample.reference_path.is_file():
                return sample
            protocol = self._protocol
            settings = protocol.PROTOCOL
            image, frames, metadata = protocol.load_media(
                sample.reference_path, sample.path, fps=settings["video_fps"],
                max_frames=settings["max_frames"], video_pixels=settings["video_pixels"],
                image_pixels=settings["image_pixels"],
            )
            request = {
                "prompt": settings["chat_template"].replace("{caption}", caption),
                "multi_modal_data": {"image": image, "video": [(frames, metadata)]},
                "mm_processor_kwargs": {"do_sample_frames": False, "fps": settings["video_fps"]},
            }
            outputs = self._llm.generate([request], self._params, use_tqdm=False)
            if len(outputs) != 1 or len(outputs[0].outputs) != 1:
                raise ValueError("WorldPhyReward returned an unexpected number of predictions")
            prediction = protocol.parse_prediction(outputs[0].outputs[0].text)
            scores = {field: prediction[rubric]["score"] for rubric, field in RUBRIC_FIELDS.items()}
            if any(type(value) is not int or value not in (0, 1) for value in scores.values()):
                raise ValueError("WorldPhyReward returned a non-binary rubric score")
            trace = {
                "source_revision": SOURCE_REVISION,
                "model_revision": None if self.config.get("model_path") else MODEL_REVISION,
                "model": str(self.config.get("model_path") or MODEL_ID),
                "expert_override": bool(self.config.get("model_path")),
                "backend": self._backend,
                "tensor_parallel_size": self._tensor_parallel_size,
                "video_fps": settings["video_fps"],
                "sampled_frames": int(len(frames)),
                "video_duration_seconds": metadata["duration"],
                "reasons": {rubric: prediction[rubric]["reason"] for rubric in RUBRIC_FIELDS},
            }
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            for field, score in scores.items():
                setattr(sample.quality_metrics, field, float(score))
            sample.quality_metrics.worldphy_overall = sum(scores.values()) / len(scores)
            sample.quality_metrics.metric_backends[self.name] = self._backend
            sample.metadata[self.name] = trace
        except Exception as exc:
            logger.warning("WorldPhyReward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self):
        self._llm = None
        self._params = None
        self._protocol = None
        self._backend = None
        self._ml_available = False
        gc.collect()
        super().on_dispose()


__all__ = ["WorldPhyRewardModule"]
