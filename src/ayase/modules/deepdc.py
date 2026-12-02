"""Measure full-reference image quality with PyIQA DeepDC.

Lower is better. Video inputs average distances over sampled frames.
"""

import logging
from typing import List, Optional

import numpy as np

from ayase.image import load_representative_frame, sample_frames
from ayase.models import Sample, QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class DeepDCModule(PipelineModule):
    name = "deepdc"
    implementation_status = "implemented"
    input_type = "img/vid +ref"
    provenance = 'adapted'
    deviations = {'*': 'The cited score is defined per image. Ayase also writes this field for video by selecting decoded frames and aggregating their image scores; frame selection and pooling follow this module, not a published native video protocol. Image inputs use the image backend.'}
    sources = {
        "deepdc_score": "DeepDC (Zhu et al. 2024) via pyiqa — https://github.com/chaofengc/IQA-PyTorch",
    }
    description = "DeepDC distribution conformance FR-IQA via pyiqa (2024, lower=better)"
    implementation_notes = 'DeepDC distribution conformance FR-IQA via pyiqa (2024, lower=better).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {
        "subsample": 8,
        "device": "auto",
    }
    metric_groups = {
        "deepdc_score": "fr_quality",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.subsample = self.config.get("subsample", 8)
        self._model = None
        self._ml_available = False
        self._device = "cpu"
        self._backend = "unavailable"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            import pyiqa
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config.get("device", "auto"))
            self._model = pyiqa.create_metric("deepdc", device=self._device)
            self._backend = "pyiqa"
            self._ml_available = True
            logger.info("DeepDC (pyiqa) initialised on %s", self._device)
            return
        except Exception as exc:
            logger.warning("DeepDC setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or sample.reference_path is None:
            return sample

        try:
            score = self._process_pyiqa(sample)

            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.deepdc_score = score

        except Exception as e:
            logger.warning(f"DeepDC failed for {sample.path}: {e}")

        return sample

    def _process_pyiqa(self, sample: Sample) -> Optional[float]:
        """Process via pyiqa DeepDC metric (direct tensor path)."""
        import torch

        reference_frame = load_representative_frame(sample.reference_path, color="rgb")
        if reference_frame is None:
            return None
        reference_tensor = self._as_tensor(reference_frame)

        if sample.is_video:
            frames = sample_frames(sample.path, max_frames=self.subsample, color="rgb")
        else:
            frame = load_representative_frame(sample.path, color="rgb")
            frames = [frame] if frame is not None else []

        scores: List[float] = []
        for frame in frames:
            if frame is None:
                continue
            tensor = self._as_tensor(frame)
            with torch.no_grad():
                if tensor.shape[-2:] != reference_tensor.shape[-2:]:
                    tensor = torch.nn.functional.interpolate(
                        tensor, size=reference_tensor.shape[-2:], mode="area"
                    )
                result = self._model(tensor, reference_tensor)
            val = float(result.item()) if hasattr(result, "item") else float(result)
            scores.append(val)
        return float(np.mean(scores)) if scores and np.isfinite(scores).all() else None

    def _as_tensor(self, frame: np.ndarray):
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
        return tensor.unsqueeze(0).to(device=self._device, dtype=torch.float32) / 255.0

    def on_dispose(self) -> None:
        self._model = None
        self._ml_available = False
        super().on_dispose()
