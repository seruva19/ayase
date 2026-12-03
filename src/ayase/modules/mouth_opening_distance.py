"""Mean absolute error of the inner-lip aperture profile."""

import numpy as np

from ._face_motion import FaceMotionModule, aligned


class MouthOpeningDistanceModule(FaceMotionModule):
    name = "mouth_opening_distance"
    description = "Mean absolute error of the inner-lip aperture profile"
    implementation_status = "approximate"
    implementation_notes = "Uses the vertical separation of MediaPipe inner-lip landmarks in interocular units in place of FLAME mouth vertices."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "*": "MOD, DiffPoseTalk (Sun et al., arXiv:2310.00434) — https://github.com/DiffPoseTalk/DiffPoseTalk",
    }
    metric_info = {"mod": "Mean absolute error of the inner-lip aperture profile (lower is closer).",
                   "mouth_aperture_correlation": "Pearson correlation between aperture profiles."}
    metric_groups = {"mod": "face", "mouth_aperture_correlation": "face"}

    geometry = True

    @staticmethod
    def geometry_features(points):
        return abs(points[14, 1] - points[13, 1])

    def compare(self, left, right):
        a, b = aligned(left, right)
        if not len(a):
            return {}
        values = {"mod": np.abs(a - b).mean()}
        if len(a) > 1 and a.std() > 1e-8 and b.std() > 1e-8:
            values["mouth_aperture_correlation"] = np.corrcoef(a, b)[0, 1]
        return values
