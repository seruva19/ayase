"""Predict perceptual video quality with MDTVSFA's mixed-dataset temporal model.

The score is the mapped perceptual quality returned by the authors' demo.
Every decoded frame contributes a native-resolution ResNet-50 descriptor.
"""

import logging

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.modules.vsfa import _tp_pool
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/mdtvsfa/MDTVSFA.pt"


def _build_head():
    from torch import nn

    head = nn.Module()
    # This spelling is part of the original checkpoint.
    head.dimemsion_reduction = nn.Linear(4096, 128)
    head.feature_aggregation = nn.GRU(128, 32, batch_first=True)
    head.regression = nn.Linear(32, 1)
    head.nlm = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid(), nn.Linear(1, 1))
    head.lm = nn.ModuleDict({key: nn.Linear(1, 1) for key in "KCLN"})
    return head


class MDTVSFAModule(PipelineModule):
    name = "mdtvsfa"
    implementation_status = "implemented"
    implementation_notes = "ImageNet V1 res5c mean/std, trained recurrent head, temporal pooling and learned nonlinear mapping."
    implementation_review = (
        "Strict head loading; CPU synthetic 16-frame video mapped score 0.37376."
    )
    provenance = "published"
    sources = {"mdtvsfa_score": "Li et al., IJCV — https://github.com/lidq92/MDTVSFA"}
    description = "MDTVSFA mixed-dataset video quality"
    default_config = {"frame_batch_size": 8}
    metric_groups = {"mdtvsfa_score": "nr_quality"}
    models = [
        {"id": "MDTVSFA.pt", "type": "other", "url": _URL},
        {"id": "resnet50", "type": "torchvision", "task": "ImageNet V1 spatial features"},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._head = self._backbone = None

    def setup(self):
        if self.test_mode:
            return
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        path = download_model_file(
            "mdtvsfa/MDTVSFA.pt",
            resolve_assets_url(_URL, self.config),
            self.config.get("models_dir", "models"),
            sha256="d5dd4fdf69ad4ee0e7f15caca1b5346d30e4d24a67fbbfd2e3fe434cbf5458c7",
        )
        head = _build_head()
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self._backbone = (
            torch.nn.Sequential(*list(backbone.children())[:-2]).eval().to(self._device)
        )
        self._head = head.eval().to(self._device)
        self._backend = "mdtvsfa"

    def _features(self, frames):
        import torch
        from torchvision.transforms.functional import normalize

        rgb = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(self._device).float() / 255
        features = self._backbone(
            normalize(rgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ).flatten(2)
        return torch.cat([features.mean(2), features.std(2)], dim=1)

    def _score(self, path):
        import cv2
        import torch
        import torch.nn.functional as F

        cap = cv2.VideoCapture(str(path))
        chunks, frames = [], []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(frames) >= max(1, self.config["frame_batch_size"]):
                    chunks.append(self._features(frames))
                    frames.clear()
            if frames:
                chunks.append(self._features(frames))
        finally:
            cap.release()
        if not chunks:
            return None
        reduced = self._head.dimemsion_reduction(torch.cat(chunks).unsqueeze(0))
        hidden, _ = self._head.feature_aggregation(reduced)
        relative = _tp_pool(self._head.regression(hidden), torch, F).mean().sigmoid()
        return self._head.nlm(relative.reshape(1, 1)).item()

    def process(self, sample: Sample) -> Sample:
        if self._head is None or not sample.is_video:
            return sample
        try:
            import torch

            with torch.inference_mode():
                score = self._score(sample.path)
            if score is not None and np.isfinite(score):
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.mdtvsfa_score = score
        except Exception as exc:
            logger.warning("MDTVSFA failed for %s: %s", sample.path, exc)
        return sample
