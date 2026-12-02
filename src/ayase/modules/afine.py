"""Score image quality with PyIQA's A-FINE models.

A-FINE combines fidelity and naturalness. PyIQA's FR and NR variants report
lower-is-better scores, averaged across sampled video frames.
"""

import logging
from typing import List, Optional

import numpy as np

from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class AFINEModule(PipelineModule):
    name = "afine"
    implementation_status = "implemented"
    input_type = "img/vid"
    provenance = "published"
    sources = {
        "afine_score": "A-FINE (Chen et al., CVPR 2025), PyIQA FR and NR models — https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/default_model_configs.py",
    }
    description = "A-FINE adaptive fidelity-naturalness IQA (CVPR 2025)"
    implementation_notes = 'A-FINE adaptive fidelity-naturalness IQA (CVPR 2025).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {"subsample": 4, "mode": "auto", "device": "auto"}
    models = [
        {"id": "afine_fr", "type": "pyiqa", "task": "Full-reference A-FINE"},
        {"id": "afine_nr", "type": "pyiqa", "task": "No-reference A-FINE"},
    ]
    metric_info = {"afine_score": "A-FINE quality, using a reference when present (lower=better)"}
    metric_groups = {
        "afine_score": "nr_quality",
    }

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self.mode = self.config["mode"]
        self._models = {}
        self._create_metric = None
        self._device = "cpu"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            import pyiqa
            from ayase.runtime import resolve_torch_device

            if self.mode not in {"auto", "fr", "nr"}:
                raise ValueError(f"Unknown A-FINE mode: {self.mode}")
            self._device = resolve_torch_device(self.config["device"])
            self._create_metric = pyiqa.create_metric
        except Exception as exc:
            logger.warning("A-FINE setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if self._create_metric is None:
            return sample

        reference = sample.reference_path
        mode = self.mode if self.mode != "auto" else ("fr" if reference else "nr")
        if mode == "fr" and reference is None:
            return sample

        try:
            import torch
            from ayase.image import load_representative_frame

            ref_tensor = None
            if mode == "fr":
                ref = load_representative_frame(reference, color="rgb")
                if ref is None:
                    return sample
                ref_tensor = self._as_tensor(ref)

            frames = self._load_frames(sample)
            if not frames:
                return sample

            if mode not in self._models:
                self._models[mode] = self._create_metric(f"afine_{mode}", device=self._device)
            model = self._models[mode]

            scores = []
            for frame in frames:
                tensor = self._as_tensor(frame)
                with torch.inference_mode():
                    if ref_tensor is None:
                        score = model(tensor)
                    else:
                        if tensor.shape[-2:] != ref_tensor.shape[-2:]:
                            tensor = torch.nn.functional.interpolate(
                                tensor, size=ref_tensor.shape[-2:], mode="area"
                            )
                        score = model(tensor, ref_tensor)
                scores.append(score.item())

            if np.isfinite(scores).all():
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.afine_score = float(np.mean(scores))
        except Exception as e:
            logger.warning("A-FINE processing failed: %s", e)
        return sample

    def on_dispose(self) -> None:
        self._models.clear()
        self._create_metric = None
        super().on_dispose()

    def _as_tensor(self, frame: np.ndarray):
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
        return tensor.unsqueeze(0).to(device=self._device, dtype=torch.float32) / 255.0

    def _load_frames(self, sample: Sample) -> List[np.ndarray]:
        subsample = self.config.get("subsample", 4)
        try:
            return sample_frames(sample.path, max_frames=subsample, color="rgb")
        except Exception as e:
            logger.debug("A-FINE frame load failed for %s: %s", sample.path, e)
            return []
