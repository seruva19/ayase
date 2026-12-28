"""BVQI zero-shot video quality index using dataset-level normalization.

This is an approximation of the authors' released Python variant: it combines
OpenAI CLIP-RN50 semantic affinity, NIQE, and V1 Gabor curvature. The released
code omits the paper's LGN curvature and calls the V1 curvature function with
an unsupported argument. The implementation invokes the released function
without that argument and normalizes all three indices across the input set.

At least two videos with nonzero variance in every index are needed; otherwise
the score remains unset. Scores depend on the other videos in the same run.
The upstream MIT license is in ``ayase/third_party/bvqi/LICENSE``.
Source: https://github.com/VQAssessment/BVQI/tree/346f750cde6227ed075e9a7d075730762b8f0ea0
"""

import logging
import math
from pathlib import Path

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_CLIP_REPO = "timm/resnet50_clip.openai"
_CLIP_REVISION = "ec3d92cf63a5f9d591f0d611b736895966c73076"
_NIQE_REPO = "chaofengc/IQA-PyTorch-Weights"
_NIQE_REVISION = "f480f1d8f73dfa374670097cb4098d4a13704165"


class BVQIModule(PipelineModule):
    name = "bvqi"
    cohort_policy = "rows"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = "V1-only BVQI Python variant with CLIP, NIQE, and dataset-normalized temporal naturalness. At least two valid videos with nonzero component variance are required."
    implementation_review = "Pretrained GPU inference validated on three synthetic videos; Gabor bank and temporal curvature compared against upstream."
    provenance = "adapted"
    sources = {
        "bvqi_score": "BVQI (Wu et al., ICME 2023) — https://github.com/VQAssessment/BVQI/tree/346f750cde6227ed075e9a7d075730762b8f0ea0",
    }
    deviations = {
        "bvqi_score": "The Python release omits LGN curvature. Its V1 call passes an unsupported fsize argument; this adapter calls the published curvature function without it, including transitions between sampled fragments. NIQE uses the installed pyiqa release rather than the authors' bundled fork; its default eight spatial frames may differ from upstream dataset-specific choices. All three raw indices are z-normalized across the current sample set, including temporal curvature, whereas the released combination notebook uses unnormalized temporal values. Results depend on the videos in the set and cannot reproduce the original paper's MATLAB values.",
    }
    description = "BVQI V1-only zero-shot blind video quality index (dataset-relative)"
    default_config = {
        "spatial_frames": 8,
        "clip_weights_path": None,
        "niqe_weights_path": None,
    }
    models = [
        {"id": "timm/resnet50_clip.openai", "type": "huggingface", "task": "OpenAI CLIP RN50 semantic affinity", "notes": "Pinned revision ec3d92cf63a5f9d591f0d611b736895966c73076"},
        {"id": "chaofengc/IQA-PyTorch-Weights", "type": "huggingface", "task": "NIQE natural-image statistics", "notes": "niqe_modelparameters.mat, pinned revision f480f1d8f73dfa374670097cb4098d4a13704165"},
    ]
    metric_info = {"bvqi_score": "Dataset-normalized sum of semantic affinity, spatial naturalness and V1 temporal naturalness (0-3, higher=better)"}
    metric_groups = {"bvqi_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._ml_available = False
        self._device = "cpu"
        self._clip = None
        self._niqe = None
        self._text = None
        self._gabor = None

    def setup(self):
        if self.test_mode:
            return
        try:
            self._setup_models()
            self._ml_available = True
        except Exception as exc:
            self._clip = self._niqe = self._text = self._gabor = None
            logger.warning("BVQI setup failed: %s", exc)

    def _setup_models(self):
        import open_clip
        import pyiqa
        import torch
        from huggingface_hub import hf_hub_download

        from ayase._bvqi_runtime import gabor_bank
        from ayase.runtime import resolve_torch_device

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        cache = str(Path(self.config.get("models_dir", "models")) / "huggingface")
        clip_path = self.config.get("clip_weights_path") or hf_hub_download(
            _CLIP_REPO, "open_clip_model.safetensors", revision=_CLIP_REVISION, cache_dir=cache,
        )
        niqe_path = self.config.get("niqe_weights_path") or hf_hub_download(
            _NIQE_REPO, "niqe_modelparameters.mat", revision=_NIQE_REVISION, cache_dir=cache,
        )
        self._clip = open_clip.create_model(
            "RN50", pretrained=str(clip_path), force_quick_gelu=True, device=self._device,
        ).eval()
        self._niqe = pyiqa.create_metric(
            "niqe", device=self._device, pretrained_model_path=str(niqe_path), check_input_range=False,
        ).net.eval()
        tokens = open_clip.get_tokenizer("RN50")([
            "a high quality photo", "a low quality photo", "a good photo", "a bad photo",
        ]).to(self._device)
        with torch.inference_mode():
            self._text = self._clip.encode_text(tokens).float()
            self._gabor = gabor_bank(self._device)

    def _predict_components(self, path):
        import torch
        from torch.nn import functional as F

        from ayase._bvqi_runtime import temporal_index
        from ayase.third_party.dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition

        count = max(1, int(self.config.get("spatial_frames", 8)))
        options = {
            "aesthetic": {"size_h": 224, "size_w": 224, "clip_len": 64, "frame_interval": 2, "t_frag": 64, "num_clips": 1},
            "original": {"clip_len": count, "frame_interval": 2, "t_frag": count, "num_clips": 1},
            "original_tn": {"clip_len": 64, "frame_interval": 1, "t_frag": 8, "num_clips": 1},
        }
        samplers = {
            "aesthetic": UnifiedFrameSampler(1, 64, 2),
            "original": UnifiedFrameSampler(1, count, 2),
            "original_tn": UnifiedFrameSampler(8, 8, 1),
        }
        views, _ = spatial_temporal_view_decomposition(str(path), options, samplers)
        mean = torch.tensor([123.675, 116.28, 103.53]).reshape(3, 1, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).reshape(3, 1, 1, 1)
        views = {key: (value - mean) / std for key, value in views.items()}
        with torch.inference_mode():
            image = views["aesthetic"].transpose(0, 1).to(self._device)
            logits = self._clip.encode_image(image).float() @ self._text.T
            semantic = (logits[:, 0] - logits[:, 1] + logits[:, 2] - logits[:, 3]).mean().item()
            original = views["original"].transpose(0, 1)
            if min(original.shape[2:]) < 224:
                original = F.interpolate(original, scale_factor=224 / min(original.shape[2:]))
            spatial = self._niqe(original.to(self._device)).mean().item()
            temporal = temporal_index(views["original_tn"], self._gabor, self._device)
        values = (float(semantic), float(spatial), float(temporal))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("BVQI indices are not finite")
        return values

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video:
            return sample
        sample.metadata.pop("bvqi_components", None)
        try:
            semantic, spatial, temporal = self._predict_components(sample.path)
            sample.metadata["bvqi_components"] = {
                "method": "bvqi_v1_python",
                "semantic": semantic,
                "spatial": spatial,
                "temporal": temporal,
            }
        except Exception as exc:
            logger.warning("BVQI failed for %s: %s", sample.path, exc)
        return sample

    def post_process(self, all_samples):
        from ayase._bvqi_runtime import aggregate_indices

        selected = []
        for sample in all_samples:
            if not sample.is_video:
                continue
            if sample.quality_metrics is not None:
                sample.quality_metrics.bvqi_score = None
            components = sample.metadata.get("bvqi_components")
            if not isinstance(components, dict) or components.get("method") != "bvqi_v1_python":
                continue
            try:
                values = tuple(float(components[key]) for key in ("semantic", "spatial", "temporal"))
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in values):
                selected.append((sample, values))
        scores = aggregate_indices([entry[1] for entry in selected])
        if scores is None:
            logger.warning("BVQI requires at least two valid videos and nonzero variance in all indices")
        else:
            for (sample, values), score in zip(selected, scores):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.bvqi_score = float(score)

    def teardown(self):
        self._text = self._gabor = None
        self._ml_available = False
