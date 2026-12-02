"""FAVER spatial and Haar temporal natural-scene statistics with LIVE-HFR calibration."""

import numpy as np

from ayase.classical_vqa import OctaveVideoQualityModule, predict_rbf

_FEATURES = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/faver/faver_features.zip"
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/faver/faver_haar.npz"


class FAVERModule(OctaveVideoQualityModule):
    name = "faver"
    description = "Spatial and temporal bandpass video quality calibrated on LIVE-HFR"
    implementation_status = "approximate"
    implementation_notes = "Runs the published 272 spatial and 476 Haar temporal NSS features with a LIVE-HFR-trained RBF-SVR."
    implementation_review = "Validated on 120 held-out clips from four source contents with SRCC 0.718. Scored decoded media on Colab Linux."
    provenance = {"faver_score": "adapted"}
    sources = {"faver_score": "Zheng et al., FAVER. https://github.com/uniqzheng/HFR-BVQA"}
    deviations = {"faver_score": "Uses 8-bit decoding, Octave operators and a single LIVE-HFR regressor. Omits the deep SlowFast motion branch and ensemble."}
    metric_field = "faver_score"
    metric_groups = {"faver_score": "nr_quality"}
    metric_info = {"faver_score": "Predicted LIVE-HFR MOS (higher is better)."}
    models = [{"id": "faver_haar.npz", "type": "local", "url": _MODEL}]
    feature_archive = (_FEATURES, "aedb13259fb7ee4cd95e0eb65a612d7e6512cf75875a18ff58282bc26f3e6c5d")
    parameters = (_MODEL, "06105a02791394ce3a02130f57e8597c73cdffa7a6f7546568fd46db3d178ed3")
    expression = "v=calc_FAVER_features(p,w,h,fps,'yuv420p',512,0)"

    def score_features(self, features, path):
        if features.ndim != 2 or features.shape[1] != 748 or not len(features):
            raise ValueError("FAVER requires 748 ordered spatial and temporal statistics")
        return predict_rbf(self._parameters, np.nanmean(features, axis=0))
