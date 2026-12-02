"""Measure dataset distance using spatial Inception features.

Lower is better. The first seven Mixed_6e channels form a 2023-dimensional
descriptor per image. This variant uses torchvision ImageNet weights.
"""

import logging
from typing import List, Optional

import numpy as np

from ayase.image import load_representative_frame
from ayase.models import Sample
from ayase.base_modules import BatchMetricModule

logger = logging.getLogger(__name__)


class SFIDModule(BatchMetricModule):
    name = "sfid"
    implementation_status = "implemented"
    input_type = "batch"
    provenance = "adapted"
    sources = {
        "sfid": "OpenAI guided-diffusion sFID evaluator, https://github.com/openai/guided-diffusion/tree/main/evaluations",
    }
    deviations = {
        "sfid": "Torchvision ImageNet Inception Mixed_6e; one representative frame per video",
    }
    description = "sFID spatial Fréchet Inception Distance (InceptionV3 spatial features, lower=better)"
    implementation_notes = 'sFID spatial Fréchet Inception Distance (InceptionV3 spatial features, lower=better).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {
        "device": "auto",
        "resize": 299,
    }
    models = [
        {
            "id": "inception_v3",
            "type": "torchvision",
            "task": "ImageNet InceptionV3 Mixed_6e spatial features",
        },
    ]
    metric_info = {
        "sfid": "Spatial Fréchet Inception Distance on InceptionV3 Mixed_6e features (lower=better)",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.device_config = self.config.get("device", "auto")
        self.resize = self.config.get("resize", 299)
        self._model = None
        self._transform = None
        self._device = "cpu"
        self._backend = "unavailable"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            from torchvision import transforms
            from torchvision.models import Inception_V3_Weights, inception_v3
            from torchvision.models.feature_extraction import create_feature_extractor
            from ayase.runtime import resolve_torch_device, shared_runtime_resource

            self._device = resolve_torch_device(self.device_config)

            weights = Inception_V3_Weights.DEFAULT

            def load_inception():
                model = inception_v3(weights=weights).eval()
                return create_feature_extractor(
                    model, return_nodes={"Mixed_6e": "spatial"}
                ).to(self._device).eval()

            self._model = shared_runtime_resource(
                self, ("sfid_mixed_6e", str(self._device)), load_inception
            )
            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(
                    (self.resize, self.resize),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
            ])
            self._backend = "inception_mixed_6e"
            logger.info("sFID initialised with FID-Inception spatial features on %s", self._device)
        except ImportError:
            logger.warning("sFID unavailable: requires torch and torchvision; sfid left unset.")
        except Exception as e:
            logger.warning("sFID Inception setup failed (%s); metric disabled", e)

    def extract_features(self, sample: Sample) -> Optional[np.ndarray]:
        if self._model is None:
            return None
        try:
            frame = load_representative_frame(sample.path, color="rgb")
            return self._extract_spatial(frame) if frame is not None else None
        except Exception as exc:
            logger.warning("sFID frame extraction failed: %s", exc)
            return None

    def _extract_spatial(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Flatten the first seven spatial channels into one descriptor."""
        try:
            import torch

            tensor = self._transform(np.ascontiguousarray(frame, dtype=np.uint8))
            tensor = tensor.unsqueeze(0).to(self._device)
            with torch.inference_mode():
                spatial = self._model(tensor)["spatial"][0, :7].flatten()
            return spatial.detach().cpu().numpy().astype(np.float64)
        except Exception as e:
            logger.debug("sFID spatial extraction failed: %s", e)
            return None

    def compute_distribution_metric(
        self, features: List, reference_features: Optional[List] = None
    ) -> Optional[float]:
        if len(features) < 2 or reference_features is None or len(reference_features) < 2:
            return None
        try:
            gen = np.stack(features).astype(np.float64)
            ref = np.stack(reference_features).astype(np.float64)
            if gen.ndim != 2 or ref.ndim != 2 or gen.shape[1] != ref.shape[1]:
                return None
            if not np.isfinite(gen).all() or not np.isfinite(ref).all():
                return None
            return self._frechet_distance(gen, ref)
        except (ValueError, TypeError) as exc:
            logger.warning("sFID invalid features: %s", exc)
            return None

    def on_dispose(self) -> None:
        try:
            super().on_dispose()
        finally:
            self._model = None
            self._transform = None
            self._backend = "unavailable"

    def _frechet_distance(self, x: np.ndarray, y: np.ndarray) -> Optional[float]:
        mu_x = np.mean(x, axis=0)
        mu_y = np.mean(y, axis=0)
        diff = mu_x - mu_y

        if len(x) < 2 or len(y) < 2:
            return float(diff @ diff)

        cov_x = np.atleast_2d(np.cov(x, rowvar=False))
        cov_y = np.atleast_2d(np.cov(y, rowvar=False))
        try:
            from scipy import linalg

            covmean, _ = linalg.sqrtm(cov_x @ cov_y, disp=False)
            if not np.isfinite(covmean).all():
                eps = 1e-6
                offset = np.eye(cov_x.shape[0]) * eps
                covmean, _ = linalg.sqrtm((cov_x + offset) @ (cov_y + offset), disp=False)
            if not np.isfinite(covmean).all():
                logger.warning("sFID covariance square root is non-finite; metric left unset")
                return None
            if np.iscomplexobj(covmean):
                max_imag = float(np.max(np.abs(np.diag(covmean).imag)))
                if max_imag > 1e-3:
                    logger.warning(
                        "sFID covariance square root has significant imaginary residue "
                        "(%.6g); metric left unset",
                        max_imag,
                    )
                    return None
                covmean = covmean.real
            score = diff @ diff + np.trace(cov_x + cov_y - 2.0 * covmean)
        except Exception as e:
            logger.warning("sFID covariance square root failed; metric left unset: %s", e)
            return None
        if not np.isfinite(score):
            logger.warning("sFID score is non-finite; metric left unset")
            return None
        return float(max(score, 0.0))
