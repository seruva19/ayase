"""VIDEVAL blind video quality with the official 60 features and trained SVR."""

import numpy as np

from ayase.classical_vqa import OctaveVideoQualityModule, predict_rbf

_FEATURES = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/videval/videval_features.zip"
_PARAMETERS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/videval/videval_parameters.npz"


class VIDEVALModule(OctaveVideoQualityModule):
    name = "svr60_vq"
    implementation_status = "approximate"
    implementation_notes = "Octave runs the published feature selection and pooling. The release scaler, support vectors and four-parameter logistic calibration are preserved in a portable array format."
    implementation_review = "Pretrained components and the upstream feature dimensions checked on Colab Linux."
    description = "VIDEVAL blind video quality with the official 60 features and trained SVR"
    provenance = "adapted"
    sources = {"svr60_score": "https://github.com/vztu/VIDEVAL"}
    deviations = {"svr60_score": "Octave uses its image operators and encoded Lab conversion. The raw published 1–5 scale is mapped to 0–1."}
    metric_field = "svr60_score"
    metric_info = {"svr60_score": "Normalized predicted VIDEVAL MOS (0–1, higher is better)"}
    metric_groups = {"svr60_score": "nr_quality"}
    feature_archive = (_FEATURES, "c0975bd8cc579a028f6fbc02554d76fabf80f80ed442d9b1d0f4041df3cc0058")
    parameters = (_PARAMETERS, "a35940f224ff868415df93a13e61aa31be4163903b89969df6932b7c38c9e47a")
    expression = "v=calc_VIDEVAL_feats(p,w,h,fps)"
    models = [{"id": "videval_parameters.npz", "type": "local", "url": _PARAMETERS}]

    def score_features(self, features, path):
        from scipy.special import expit

        if features.shape != (1, 60):
            raise ValueError("Published VIDEVAL extractor must return 60 ordered features")
        pred = predict_rbf(self._parameters, features)
        upper, lower, center, width = self._parameters["logistic"]
        mos = lower + (upper - lower) * expit((pred-center)/abs(width))
        return np.clip((mos-1)/4, 0, 1)
