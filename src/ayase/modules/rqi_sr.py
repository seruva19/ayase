"""Score relative SR quality while constraining reference distortion.

Higher is better. A gain in no-reference image quality over the imperfect
reference is reduced by the full-reference distance beyond a tolerance.
"""

import logging
import math
from pathlib import Path
from typing import Optional

from ayase.base_modules import ReferenceBasedModule
from ayase.models import Sample

logger = logging.getLogger(__name__)

_NR_DIRECTIONS = {"musiq": 1.0, "maniqa": 1.0, "niqe": -1.0}
_NR_SCALES = {"musiq": 100.0, "maniqa": 1.0, "niqe": 10.0}
_FR_METRICS = {"dists", "lpips"}


class RQISRModule(ReferenceBasedModule):
    name = "rqi_sr"
    description = "Relative super-resolution quality with a fidelity tolerance"
    input_type = "img +ref"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {
        "rqi_sr_score": (
            "Su et al., CVPR 2026, https://openaccess.thecvf.com/content/CVPR2026/html/"
            "Su_Bridging_the_Perception_Gap_in_Image_Super-Resolution_Evaluation_CVPR_2026_paper.html"
        ),
    }
    implementation_notes = 'Relative super-resolution quality with a fidelity tolerance.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "rqi_sr_score": "Standalone normalized NR gain and FR excess-distance penalty.",
    }
    default_config = {
        "nr_metric": "musiq",
        "fr_metric": "dists",
        "device": "auto",
        "quality_scale": None,
        "fidelity_tolerance": 0.1,
        "fidelity_weight": 1.0,
        "max_aspect_mismatch": 0.02,
    }
    models = [
        {"id": "musiq", "type": "pyiqa", "task": "Default no-reference quality"},
        {"id": "maniqa", "type": "pyiqa", "task": "Optional no-reference quality"},
        {"id": "niqe", "type": "pyiqa", "task": "Optional no-reference quality"},
        {"id": "dists", "type": "pyiqa", "task": "Default full-reference distance"},
        {"id": "lpips", "type": "pyiqa", "task": "Optional full-reference distance"},
    ]
    metric_field = "rqi_sr_score"
    metric_groups = {"rqi_sr_score": "fr_quality"}
    metric_info = {"rqi_sr_score": "Normalized no-reference quality gain minus excess FR distance"}

    def __init__(self, config=None):
        super().__init__(config)
        self._nr_model = self._fr_model = None
        self._device = "cpu"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            import pyiqa
            from ayase.runtime import resolve_torch_device, shared_model_weights

            nr_name, fr_name = self.config["nr_metric"], self.config["fr_metric"]
            if nr_name not in _NR_DIRECTIONS or fr_name not in _FR_METRICS:
                raise ValueError(f"Unsupported RQI-SR backend pair: {nr_name}, {fr_name}")
            self._device = resolve_torch_device(self.config["device"])

            def load(metric):
                return shared_model_weights(
                    self, ("pyiqa", metric, str(self._device)),
                    lambda: pyiqa.create_metric(metric, device=self._device),
                )

            self._nr_model, self._fr_model = load(nr_name), load(fr_name)
        except Exception as exc:
            logger.warning("RQI-SR setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if sample.is_video:
            return sample
        try:
            return super().process(sample)
        except Exception as exc:
            logger.warning("RQI-SR could not access the reference for %s: %s", sample.path, exc)
            return sample

    def compute_reference_score(self, sample_path: Path, reference_path: Path) -> Optional[float]:
        if self._nr_model is None or self._fr_model is None:
            return None

        try:
            import torch
            import torch.nn.functional as functional
            from ayase.image import load_representative_frame

            frames = [
                load_representative_frame(path, color="rgb") for path in (sample_path, reference_path)
            ]
            if any(frame is None for frame in frames):
                return None

            output, reference = [
                torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0)
                .to(device=self._device, dtype=torch.float32) / 255.0
                for frame in frames
            ]
            h, w = output.shape[-2:]
            ref_h, ref_w = reference.shape[-2:]
            aspect_mismatch = abs(math.log((w * ref_h) / (h * ref_w)))
            if aspect_mismatch > float(self.config["max_aspect_mismatch"]):
                return None

            with torch.inference_mode():
                quality_output = float(self._nr_model(output))
                quality_reference = float(self._nr_model(reference))
                target_size = (min(h, ref_h), min(w, ref_w))
                aligned = [
                    functional.interpolate(tensor, size=target_size, mode="area")
                    if tensor.shape[-2:] != target_size else tensor
                    for tensor in (output, reference)
                ]
                distance = float(self._fr_model(*aligned))

            return self._combine(quality_output, quality_reference, distance)
        except Exception as exc:
            logger.warning("RQI-SR failed for %s: %s", sample_path, exc)
            return None

    def _combine(self, quality_output: float, quality_reference: float, distance: float):
        if not all(map(math.isfinite, (quality_output, quality_reference, distance))) or distance < 0:
            return None
        model_name = self.config["nr_metric"]
        scale = self.config["quality_scale"]
        scale = _NR_SCALES[model_name] if scale is None else float(scale)
        tolerance = float(self.config["fidelity_tolerance"])
        weight = float(self.config["fidelity_weight"])
        if not all(map(math.isfinite, (scale, tolerance, weight))) or min(tolerance, weight) < 0 or scale <= 0:
            return None
        gain = _NR_DIRECTIONS[model_name] * (quality_output - quality_reference) / scale
        score = gain - weight * max(0.0, distance - tolerance)
        return score if math.isfinite(score) else None

    def teardown(self) -> None:
        self._nr_model = self._fr_model = None
