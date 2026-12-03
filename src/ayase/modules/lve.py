"""Maximum lip-landmark error in interocular units."""

import numpy as np

from ._face_motion import FaceMotionModule, LIPS, aligned


class LVEModule(FaceMotionModule):
    name = "lve"
    description = "Maximum lip-landmark error in interocular units"
    implementation_status = "approximate"
    implementation_notes = "Uses 40 MediaPipe inner and outer lip landmarks in an eye-aligned coordinate frame in place of MeshTalk FLAME vertices."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "lve": "LVE, MeshTalk (Richard et al., arXiv:2104.08223) — https://github.com/facebookresearch/meshtalk",
    }
    metric_info = {"lve": "Maximum lip-landmark error in interocular units (lower is closer)."}
    metric_groups = {"lve": "face"}

    geometry = True

    @staticmethod
    def geometry_features(points):
        return points[LIPS]

    def compare(self, left, right):
        a, b = aligned(left, right)
        return {"lve": np.linalg.norm(a - b, axis=-1).max(axis=1).mean()} if len(a) else {}
