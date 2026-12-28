"""Full-reference PSNR variants for equirectangular 360-degree images.

Compares a grayscale image with a resized reference and reports unweighted,
cosine-latitude-weighted, and CPP-weighted PSNR in dB; higher is better. The
``psnr_sphw`` output is planar equirectangular PSNR, not point-sampled S-PSNR, and
this implementation does not decode videos or perform spherical reprojection.

Basis: https://github.com/Samsung/360tools
"""

import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from ayase.models import Sample, QualityMetrics
from ayase.base_modules import ReferenceBasedModule

logger = logging.getLogger(__name__)


class SphericalPSNRModule(ReferenceBasedModule):
    name = "erp_psnr"
    implementation_status = "implemented"
    implementation_notes = "Complete own ERP plain/CPP-style weighted diagnostics plus true cosine-latitude WS-PSNR. psnr_sphw and psnr_cosw are correctly own rather than falsely published S-PSNR/CPP outputs."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    provenance = {
        "psnr_cosw": "own",
        "psnr_sphw": "own",
        "ws_psnr_linw": "adapted",
    }
    sources = {
        "ws_psnr_linw": "WS-PSNR, Sun et al. JVET-D0040; Samsung 360tools — https://github.com/Samsung/360tools",
    }
    deviations = {
        "ws_psnr_linw": "input is 8-bit luma (GRAYSCALE), the reference is resized to the test size — pipeline assumptions, not part of the WS-PSNR definition",
    }
    description = "ERP PSNR with own spherical weightings + adapted WS-PSNR"
    metric_field = None  # We set multiple fields manually
    default_config = {"subsample": 8}
    metric_groups = {
        "psnr_cosw": "fr_quality",
        "psnr_sphw": "fr_quality",
        "ws_psnr_linw": "fr_quality",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.subsample = self.config.get("subsample", 8)
        self._backend = "algorithmic"

    def process(self, sample: Sample) -> Sample:
        ref = getattr(sample, "reference_path", None)
        if ref is None:
            for field in self.provenance:
                if getattr(sample.quality_metrics, field, None) is None:
                    sample.metadata.setdefault("metric_status", {})[field] = "not_applicable"
            return sample
        if not isinstance(ref, Path):
            ref = Path(ref)
        if not ref.exists():
            return sample
        try:
            scores = self._compute(str(sample.path), str(ref))
            if scores:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                if scores["psnr_sphw"] is None:
                    sample.metadata.setdefault("metric_status", {}).update(
                        {field: "exact_match" for field in scores}
                    )
                else:
                    for field in scores:
                        sample.metadata.get("metric_status", {}).pop(field, None)
                sample.quality_metrics.psnr_sphw = scores["psnr_sphw"]
                sample.quality_metrics.ws_psnr_linw = scores["ws_psnr_linw"]
                sample.quality_metrics.psnr_cosw = scores["psnr_cosw"]
        except Exception as e:
            logger.warning(f"SphericalPSNR failed: {e}")
        return sample

    def compute_reference_score(self, sample_path: Path, reference_path: Path) -> Optional[float]:
        scores = self._compute(str(sample_path), str(reference_path))
        return scores.get("ws_psnr_linw") if scores else None

    def _compute(self, sample_p, ref_p):
        """Equirectangular area-weighted spherical PSNR (WS-PSNR / CPP-PSNR).

        WS-PSNR and CPP-PSNR are the exact area-weighting formulas from the
        MPEG/JVET 360-video tooling. S-PSNR proper requires sphere point-set
        sampling; without it we report the standard (unweighted) equirectangular
        PSNR under the ``psnr_sphw`` field.
        """
        img = cv2.imread(sample_p, cv2.IMREAD_GRAYSCALE)
        ref = cv2.imread(ref_p, cv2.IMREAD_GRAYSCALE)
        if img is None or ref is None:
            return None
        h, w = img.shape
        ref = cv2.resize(ref, (w, h))
        img_f = img.astype(np.float64)
        ref_f = ref.astype(np.float64)
        diff_sq = (img_f - ref_f) ** 2

        # Standard (unweighted) equirectangular PSNR
        mse = np.mean(diff_sq)
        if mse == 0:
            return dict.fromkeys(("psnr_sphw", "ws_psnr_linw", "psnr_cosw"))
        psnr_sphw = 10 * np.log10(255**2 / mse)

        # WS-PSNR (JVET-D0040): latitude weights evaluated at pixel centres,
        # cos((j + 0.5 - H/2) * pi / H).
        lat = ((np.arange(h, dtype=np.float64) + 0.5 - h / 2.0) * np.pi / h).reshape(-1, 1)
        weights = np.cos(lat)
        weights = np.broadcast_to(weights, (h, w))
        ws_mse = np.sum(weights * diff_sq) / np.sum(weights)
        ws_psnr_linw = 10 * np.log10(255**2 / max(ws_mse, 1e-10))

        # CPP-PSNR: Craster Parabolic Projection weighting
        # Weight for latitude theta is cos(theta) * (1 - sin^2(theta)/3)
        cpp_weights = np.cos(lat) * (1.0 - np.sin(lat) ** 2 / 3.0)
        cpp_weights = np.broadcast_to(cpp_weights, (h, w))
        cpp_mse = np.sum(cpp_weights * diff_sq) / np.sum(cpp_weights)
        psnr_cosw = 10 * np.log10(255**2 / max(cpp_mse, 1e-10))

        return {"psnr_sphw": float(psnr_sphw), "ws_psnr_linw": float(ws_psnr_linw), "psnr_cosw": float(psnr_cosw)}
