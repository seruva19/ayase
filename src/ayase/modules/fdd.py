"""Upper-face motion variance relative to the driver."""

import numpy as np

from ._face_motion import FaceMotionModule, BROWS, aligned


class FDDModule(FaceMotionModule):
    name = "fdd"
    description = "Upper-face motion variance relative to the driver"
    implementation_status = "approximate"
    implementation_notes = "Uses eye-normalized MediaPipe brow landmarks and an absolute log variance ratio in place of CodeTalker FLAME vertex dynamics."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "fdd": "FDD, CodeTalker (Xing et al., CVPR 2023, arXiv:2301.02379) — https://github.com/Doubiiu/CodeTalker",
    }
    metric_info = {"fdd": "Upper-face motion variance relative to the driver (lower is closer)."}
    metric_groups = {"fdd": "face"}

    geometry = True

    @staticmethod
    def geometry_features(points):
        return points[BROWS]

    def compare(self, left, right):
        a, b = aligned(left, right)
        if len(a) < 2:
            return {}
        variances = [points.var(axis=0).sum(axis=1).mean() for points in (a, b)]
        return {"fdd": abs(np.log((variances[0] + 1e-8) / (variances[1] + 1e-8)))}
