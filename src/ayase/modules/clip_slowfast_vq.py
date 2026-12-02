"""Predict blind video quality with the single-scale ModularBVQA LSVQ model.

Eight one-second segments provide CLIP ViT-B/16 keyframes, five-level
Laplacian ResNet-18 statistics and 32-frame SlowFast fast-path descriptors.
The learned spatial and temporal affine corrections yield the raw joint score.
"""

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.modules.rqvqa import _build_slowfast
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_WEIGHTS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/modular_bvqa/ViTbCLIP_SpatialTemporal_modular_LSVQ.pth"
_SLOWFAST = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/rqvqa/SLOWFAST_8x8_R50.pyth"
)


def _laplacian_levels(rgb):
    """Five positive Laplacian residuals from the upstream cubic resize pyramid."""
    import cv2

    h, w = rgb.shape[:2]
    target = (int(w * 224 / min(h, w)), int(h * 224 / min(h, w)))
    if min(h, w) > 230:
        dw, dh = (w - target[0]) // 5, (h - target[1]) // 5
        sizes = [(w - i * dw, h - i * dh) for i in range(6)]
        current = rgb
    else:
        sizes = [target] * 6
        current = cv2.resize(rgb, target, interpolation=cv2.INTER_CUBIC)
    for size in sizes[1:]:
        blurred = cv2.GaussianBlur(current, (5, 5), 5)
        residual = cv2.subtract(current, blurred)
        yield cv2.resize(residual, (w, h), interpolation=cv2.INTER_CUBIC)
        current = cv2.resize(blurred, size, interpolation=cv2.INTER_CUBIC)


def _quality_head():
    from torch import nn
    from ayase._vendor.clip.model import VisionTransformer

    model = nn.Module()
    model.feature_extraction = VisionTransformer(224, 16, 768, 12, 12, 512)
    model.base_quality = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))
    model.spatial_rec = nn.Sequential(
        nn.Linear(8 * 5 * 256, 128), nn.ReLU(), nn.Linear(128, 2), nn.Dropout(0.2)
    )
    model.temporal_rec = nn.Sequential(
        nn.Linear(8 * 256, 128), nn.ReLU(), nn.Linear(128, 2), nn.Dropout(0.2)
    )
    return model


def _joint_quality(base, spatial, temporal):
    scale = ((1 + spatial[0]) * (1 + temporal[0])).abs().sqrt()
    return base * scale + (spatial[1] + temporal[1]) / 2


class ModularBVQAModule(PipelineModule):
    name = "clip_slowfast_vq"
    implementation_status = "implemented"
    implementation_notes = "Single-scale LSVQ joint prediction with strict ViT-B/16 and rectifier loading, Laplacian ResNet-18 and Kinetics SlowFast."
    implementation_review = (
        "Strict LSVQ head and SlowFast loading; CPU synthetic video joint score -0.03832."
    )
    provenance = "published"
    sources = {
        "clip_slowfast_vq_score": "ModularBVQA, CVPR 2024 — https://github.com/winwinwenwen77/ModularBVQA"
    }
    deviations = {
        "clip_slowfast_vq_score": "For short clips the final segment is repeated to fill the eight trained rectifier positions."
    }
    description = "ModularBVQA single-scale joint video quality"
    default_config = {"weights_path": ""}
    metric_groups = {"clip_slowfast_vq_score": "nr_quality"}
    metric_info = {
        "clip_slowfast_vq_score": "Raw LSVQ-trained joint quality prediction (higher is better)"
    }
    models = [
        {"id": "ViTbCLIP_SpatialTemporal_modular_LSVQ.pth", "type": "other", "url": _WEIGHTS},
        {"id": "SLOWFAST_8x8_R50.pyth", "type": "other", "url": _SLOWFAST},
        {"id": "resnet18", "type": "torchvision", "task": "ImageNet V1 Laplacian features"},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._lp = self._motion = None

    def setup(self):
        if self.test_mode:
            return
        import torch
        from torchvision import transforms as T
        from torchvision.models import ResNet18_Weights, resnet18

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        directory = self.config.get("models_dir", "models")
        override = self.config.get("weights_path")
        path = (
            Path(override)
            if override
            else download_model_file(
                "modular_bvqa/ViTbCLIP_SpatialTemporal_modular_LSVQ.pth",
                resolve_assets_url(_WEIGHTS, self.config),
                directory,
                sha256="561e0f28fe252fe17aa19ab0b447c5b786128eb95394c2ea68ef02ce3226b792",
            )
        )
        head = _quality_head()
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        motion = download_model_file(
            "rqvqa/SLOWFAST_8x8_R50.pyth",
            resolve_assets_url(_SLOWFAST, self.config),
            directory,
            sha256="454f39e1c1f985df2bee2aa27887ed53ff56e74ed8b8cca11203a1a1264d7cc2",
        )
        self._motion = _build_slowfast(motion, self._device, torch.float32)
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self._lp = torch.nn.Sequential(*list(backbone.children())[:-4]).eval().to(self._device)
        self._norm = T.Compose(
            [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        self._keyframe = T.Compose([T.Resize(224), T.CenterCrop(224), self._norm])
        self._motion_frame = T.Compose(
            [T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.45] * 3, [0.225] * 3)]
        )
        self._model = head.eval().to(self._device)
        self._backend = "modularbvqa"

    def _segment(self, frames, key):
        import torch

        still = self._keyframe(Image.fromarray(key)).unsqueeze(0).to(self._device)
        quality = self._model.base_quality(self._model.feature_extraction(still)).flatten()
        stats = []
        for residual in _laplacian_levels(key):
            feat = self._lp(self._norm(residual).unsqueeze(0).to(self._device)).flatten(2)
            stats.extend([feat.mean(2), feat.std(2)])
        fast = [self._motion_frame(Image.fromarray(frame)) for frame in frames]
        fast.extend([fast[-1]] * (32 - len(fast)))
        fast = torch.stack(fast, dim=1).unsqueeze(0).to(self._device)
        slow = fast.index_select(2, torch.linspace(0, 31, 8, device=self._device).long())
        return quality, torch.cat(stats, dim=1), self._motion([slow, fast]).reshape(1, 256)

    def _score(self, path):
        import cv2
        import torch

        cap = cv2.VideoCapture(str(path))
        try:
            fps = round(cap.get(cv2.CAP_PROP_FPS))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or count <= 0:
                return None
            segments = []
            for i in range(min(8, max(1, count // fps))):
                start = i * fps
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                frames = []
                for _ in range(min(32, count - start)):
                    ok, bgr = cap.read()
                    if not ok:
                        return None
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                middle = min(fps // 2, count - start - 1)
                if middle < len(frames):
                    key = frames[middle]
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start + middle)
                    ok, bgr = cap.read()
                    if not ok:
                        return None
                    key = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                segments.append(self._segment(frames, key))
        finally:
            cap.release()
        segments.extend([segments[-1]] * (8 - len(segments)))
        quality, spatial, motion = zip(*segments)
        base = torch.cat(quality).mean()
        sp = self._model.spatial_rec(torch.cat(spatial).reshape(1, -1))[0]
        tp = self._model.temporal_rec(torch.cat(motion).reshape(1, -1))[0]
        return _joint_quality(base, sp, tp).item()

    def process(self, sample: Sample) -> Sample:
        if self._model is None or not sample.is_video:
            return sample
        try:
            import torch

            with torch.inference_mode():
                score = self._score(sample.path)
            if score is not None and np.isfinite(score):
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.clip_slowfast_vq_score = score
        except Exception as exc:
            logger.warning("ModularBVQA failed for %s: %s", sample.path, exc)
        return sample
