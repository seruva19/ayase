"""Expression and pose L2 distances on time-matched TDDFA observations."""

import logging

import numpy as np

from ayase.models import QualityMetrics
from .aed_apd import AedApdModule
from ._tddfa_coeffs import EXPR_SLICE, POSE_SLICE

logger = logging.getLogger(__name__)


class AedApdDeep3DModule(AedApdModule):
    name = "aed_apd_deep3d"
    description = "TDDFA expression and pose L2 distance to the driver video"
    implementation_status = "approximate"
    implementation_notes = "Uses TDDFA 3DMM expression and raw pose coefficients instead of Deep3DFaceRecon/BFM09."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {"*": "PIRender talking-head evaluation https://github.com/RenYurui/PIRender"}
    metric_info = {"tddfa_expression_l2": "Mean per-frame L2 distance of ten expression coefficients.",
                   "tddfa_pose_l2": "Mean per-frame L2 distance of twelve pose coefficients."}
    metric_groups = {"tddfa_expression_l2": "face", "tddfa_pose_l2": "face"}

    def process(self, sample):
        if self._extractor is None or not sample.is_video or not sample.reference_path:
            return sample
        try:
            generated = self._extractor.extract(sample.path)
            reference = self._extractor.extract(sample.reference_path)
            if generated is None or reference is None:
                return sample
            indices, a, b = np.intersect1d(generated[1], reference[1], return_indices=True)
            if len(indices):
                delta = generated[0][a] - reference[0][b]
                expr = np.linalg.norm(delta[:, EXPR_SLICE], axis=1).mean()
                pose = np.linalg.norm(delta[:, POSE_SLICE], axis=1).mean()
                if np.isfinite([expr, pose]).all():
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    sample.quality_metrics.tddfa_expression_l2 = float(expr)
                    sample.quality_metrics.tddfa_pose_l2 = float(pose)
        except Exception as exc:
            logger.warning("TDDFA comparison failed for %s: %s", sample.path, exc)
        return sample
