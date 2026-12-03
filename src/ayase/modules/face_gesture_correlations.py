"""Reference similarity of facial, head and wrist motion correlations."""

from ._blendshape_utils import CANONICAL_BLENDSHAPES
from ._face_motion import FaceMotionModule, FACE, POSE, correlations, similarity


class FaceGestureCorrelationsModule(FaceMotionModule):
    name = "face_gesture_correlations"
    description = "Reference similarity of facial, head and wrist motion correlations"
    implementation_status = "approximate"
    implementation_notes = "Uses MediaPipe blendshapes, head rotation and shoulder-relative wrist positions with cosine similarity in place of the published behavioral classifier."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "face_gesture_correlation": "496-dim face+gesture correlations, Bohacek & Farid, PNAS 2022 (https://arxiv.org/abs/2206.12043)",
    }
    metric_info = {"face_gesture_correlation": "Reference similarity of facial, head and wrist motion correlations (higher is closer)."}
    metric_groups = {"face_gesture_correlation": "face"}

    models = [FACE, POSE]
    use_gestures = True

    # Seventeen expressive channels, nine head rotation entries and two 3-D wrists.
    expressions = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
                   "browOuterUpRight", "cheekPuff", "eyeBlinkLeft", "eyeBlinkRight",
                   "jawOpen", "mouthFunnel", "mouthPucker", "mouthSmileLeft",
                   "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
                   "noseSneerLeft", "noseSneerRight")
    channels = [CANONICAL_BLENDSHAPES.index(name) for name in expressions] + list(range(52, 67))

    def compare(self, left, right):
        a = correlations(left[1][:, self.channels])
        b = correlations(right[1][:, self.channels])
        return {"face_gesture_correlation": similarity(a, b)}
