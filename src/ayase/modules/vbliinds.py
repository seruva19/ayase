"""V-BLIINDS quality from the released natural scene statistics, motion features and DMOS model."""

import numpy as np

from ayase.classical_vqa import OctaveVideoQualityModule

_FEATURES = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/vbliinds/vbliinds_features.zip"
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/vbliinds/vbliinds_parameters.npz"


class VBLIINDSModule(OctaveVideoQualityModule):
    name = "vbliinds"
    description = "V-BLIINDS blind quality from DCT statistics and motion coherence"
    implementation_status = "approximate"
    implementation_notes = "Uses the published 46 features and the released kernlab DMOS regressor."
    implementation_review = "Portable predictor verified with R kernlab on Colab Linux."
    provenance = {"vbliinds_score": "adapted"}
    sources = {"vbliinds_score": "https://github.com/utlive/VideoBLIINDS"}
    deviations = {"vbliinds_score": "Uses Octave image operators and a normalized inverse DMOS scale."}
    metric_field = "vbliinds_score"
    metric_groups = {"vbliinds_score": "nr_quality"}
    metric_info = {"vbliinds_score": "Predicted quality, 1 minus clipped DMOS divided by 100."}
    models = [{"id": "vbliinds_parameters.npz", "type": "local", "url": _MODEL}]
    feature_archive = (_FEATURES, "4aae493e1d28cf7b5419f1886beb75d9f50be05fcb31e5b7d88589113e5ddaaf")
    parameters = (_MODEL, "284e5c1889e2f95ca82d763b780c63e5443da06edcb5687bb4731ce4b432df27")
    expression = "v=video_features(p,w,h,fps)"

    def score_features(self, features, path):
        if features.shape != (1, 46) or not np.isfinite(features).all():
            raise ValueError("V-BLIINDS requires 46 finite features")
        model = self._parameters
        scaled = (features[0] - model["center"]) / model["scale"]
        dmos = (scaled @ model["w"] - model["b"]) * model["sy"] + model["my"]
        return np.clip(1 - dmos / 100, 0, 1)
