"""Predict image utility for machine vision with published MIQA regressors."""

import logging
import math

from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODELS = {
    "detection": (
        "resnet50",
        "det",
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/miqa/miqa_resnet50_det_composite_metric.pth.tar",
        282584701,
    ),
    "segmentation": (
        "resnet18",
        "ins",
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/miqa/miqa_resnet18_ins_composite_metric.pth.tar",
        134260178,
    ),
    "classification": (
        "resnet50",
        "cls",
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/miqa/miqa_resnet50_cls_composite_metric.pth.tar",
        282584701,
    ),
}


class MIQAModule(PipelineModule):
    name = "miqa"
    description = "MIQA image utility for classification, detection, or segmentation"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "published"}
    sources = {"*": "MIQA https://github.com/XiaoqiWang/MIQA"}
    implementation_notes = 'MIQA image utility for classification, detection, or segmentation.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {"task": "detection", "device": "auto"}
    models = [
        {"id": f"miqa_{arch}_{key}_composite_metric.pth.tar", "type": "huggingface",
         "url": url, "task": f"MIQA {task} utility", "auto_download": True}
        for task, (arch, key, url, _) in _MODELS.items()
    ]
    metric_info = {"miqa_machine_score": "Native task-conditioned MIQA utility, higher is better"}
    metric_groups = {"miqa_machine_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._transform = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from torchvision import models, transforms

            from ayase.config import resolve_assets_url
            from ayase.modules._iqa_checkpoint import cached_checkpoint
            from ayase.runtime import resolve_torch_device

            arch, key, url, size = _MODELS[self.config["task"]]
            path = cached_checkpoint(
                self.config.get("models_dir", "models"),
                f"miqa/miqa_{arch}_{key}_composite_metric.pth.tar",
                resolve_assets_url(url, self.config), size,
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            weights = {name.removeprefix("module."): value for name, value in state.items()}
            network = getattr(models, arch)(weights=None, num_classes=1)
            network.load_state_dict(weights, strict=True)
            self._device = resolve_torch_device(self.config["device"])
            self._transform = transforms.Compose([
                transforms.Resize(288),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
            self._model = network.to(self._device).eval()
        except Exception as exc:
            logger.warning("MIQA setup failed: %s", exc)

    def _score_image(self, image):
        import torch

        tensor = self._transform(image).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            return float(self._model(tensor).item())

    def process(self, sample):
        if sample.is_video or self._model is None:
            return sample
        try:
            from PIL import Image

            with Image.open(sample.path) as source:
                score = self._score_image(source.convert("RGB"))
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.miqa_machine_score = score
        except Exception as exc:
            logger.warning("MIQA failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._transform = None
        super().on_dispose()
