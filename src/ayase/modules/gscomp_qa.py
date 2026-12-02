"""Measure compression fidelity of Gaussian splats and matched rendered views."""

import logging
import math
from pathlib import Path
from threading import Lock

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.modules.aes3d_gs import _GS_EXTENSIONS, _read_gaussians
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _parameter_fidelity(edited, reference, limit):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    def sampled(path):
        scene = _read_gaussians(path)
        count = len(scene[0])
        indices = np.random.default_rng(42).choice(count, min(limit, count), replace=False)
        xyz, rgb, scales, opacity, rotations = (values[indices] for values in scene)
        basis = Rotation.from_quat(np.roll(rotations, -1, axis=1)).as_matrix()
        variances = (scales.astype(np.float64) / scales.max(axis=1, keepdims=True)) ** 2
        covariance = (basis * variances[:, None, :]) @ basis.transpose(0, 2, 1)
        return xyz, rgb, scales, opacity, covariance

    candidate, source = sampled(edited), sampled(reference)
    center = source[0].mean(axis=0)
    radius = max(1e-6, float(np.quantile(np.linalg.norm(source[0] - center, axis=1), 0.95)))
    errors = []
    for first, second in ((candidate, source), (source, candidate)):
        distance, indices = cKDTree(second[0]).query(first[0])
        color = np.mean(np.abs(first[1] - second[1][indices]), axis=1)
        scale = np.mean(np.abs(np.log(first[2]) - np.log(second[2][indices])), axis=1)
        opacity = np.abs(first[3] - second[3][indices])
        shape = np.linalg.norm(first[4] - second[4][indices], axis=(1, 2))
        error = 8 * distance / radius + color + 0.25 * (scale + shape) + opacity
        errors.append(float(np.average(error, weights=first[3] + 1e-4)))
    return math.exp(-sum(errors) / 2)


class GSCompQAModule(PipelineModule):
    name = "gscomp_qa"
    description = "Full-reference Gaussian compression quality from matched renders or scene parameters"
    input_type = "3d +ref"
    implementation_status = "approximate"
    default_config = {"max_gaussians": 50000, "subsample": 16}
    provenance = "adapted"
    sources = {"*": "https://github.com/pedrogcmartin/GScomp-QA"}
    implementation_notes = 'Full-reference Gaussian compression quality from matched renders or scene parameters.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses the published benchmark's NLPD render baseline or a Gaussian parameter proxy."}
    metric_info = {"gscomp_quality_score": "Relative quality of a compressed 3DGS scene against its source (0–1)"}
    metric_groups = {"gscomp_quality_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._nlpd = None
        self._mount_lock = Lock()

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.nlpd_metric import NLPDModule

        self._nlpd = NLPDModule(self.config)

    def on_dispose(self):
        if self._nlpd is not None:
            self._nlpd.on_dispose()
            self._nlpd = None
        super().on_dispose()

    def _render_fidelity(self, rendered, reference):
        if self._nlpd is None:
            return None
        with self._mount_lock:
            if not self._nlpd._mounted:
                self._nlpd.on_mount()
        probe = Sample(path=rendered, reference_path=reference, is_video=True)
        metrics = self._nlpd.process(probe).quality_metrics
        value = metrics.nlpd if metrics else None
        return 1 / (1 + value) if value is not None and math.isfinite(value) and value >= 0 else None

    def process(self, sample: Sample) -> Sample:
        if sample.path.suffix.lower() not in _GS_EXTENSIONS:
            return sample
        try:
            score = None
            metric_backend = "gaussian_parameters"
            rendered = sample.metadata.get("gscomp_render")
            original = sample.metadata.get("gscomp_reference_render")
            if rendered and original:
                score = self._render_fidelity(Path(rendered), Path(original))
                if score is not None:
                    metric_backend = "matched_render_nlpd"
            if score is None and sample.reference_path is not None:
                if sample.reference_path.suffix.lower() in _GS_EXTENSIONS:
                    score = _parameter_fidelity(
                        sample.path, sample.reference_path, max(1, int(self.config["max_gaussians"])),
                    )
            if score is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.gscomp_quality_score = score
            sample.quality_metrics.metric_backends["gscomp_quality_score"] = metric_backend
        except Exception as exc:
            logger.warning("GScomp-QA could not score %s: %s", sample.path, exc)
        return sample
