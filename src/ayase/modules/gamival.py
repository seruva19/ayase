"""Gaming video quality with NDNetGaming and spatiotemporal natural-scene statistics."""

import numpy as np

from ayase.classical_vqa import OctaveVideoQualityModule, predict_rbf

_FEATURES = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/gamival/gamival_features.zip"
_PARAMETERS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/gamival/gamival_gaming.npz"
_CNN = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/gamival/ndnetgaming.safetensors"
_CNN_SHA = "e96a00988e1c34869eb8ca000dbdcc27519e4089f9bf72d55800e7a0c7797816"


class GAMIVALModule(OctaveVideoQualityModule):
    name = "gamival"
    implementation_status = "approximate"
    implementation_notes = "Combines 1156 gaming NSS features with 1024 DenseNet features from the released NDNetGaming model. The RBF-SVR was fitted on public LIVE-Meta Gaming descriptors."
    implementation_review = "Pretrained components and the upstream feature dimensions checked on Colab Linux."
    description = "Gaming video quality with NDNetGaming and spatiotemporal natural-scene statistics"
    provenance = "adapted"
    sources = {"gamival_score": "https://github.com/utlive/GAMIVAL"}
    deviations = {"gamival_score": "Uses decoded display-size video, seeded unit-amplitude NSS noise, Octave image operators, and a content-disjoint refit on 480 of 600 gaming clips. Input should be supplied at viewed resolution."}
    metric_field = "gamival_score"
    metric_info = {"gamival_score": "Predicted LIVE-Meta Gaming MOS (higher is better)"}
    metric_groups = {"gamival_score": "nr_quality"}
    feature_archive = (_FEATURES, "08ddf8c2f7dae9de8935366c6df8a9dfb1e7dee126c634a06f82b71dabad060e")
    parameters = (_PARAMETERS, "cef0094f85a47e381181a542444e6b399699264f548eda772f938d5e3faae034")
    expression = "v=calc_GAMIVAL_features(p,w,h,fps,0)"
    models = [{"id": "gamival_gaming.npz", "type": "local", "url": _PARAMETERS},
              {"id": "ndnetgaming.safetensors", "type": "local", "url": _CNN}]

    def setup(self):
        if self.test_mode:
            return
        from torch import nn
        from torchvision.models import densenet121
        from safetensors.torch import load_file
        from ayase.classical_vqa import checked_asset
        from ayase.runtime import resolve_torch_device

        super().setup()
        self._device = resolve_torch_device(self.config.get("device", "auto"))
        features = densenet121(weights=None).features
        features.load_state_dict(load_file(str(checked_asset(self, _CNN, _CNN_SHA))))
        self._encoder = nn.Sequential(features, nn.ReLU(), nn.AdaptiveAvgPool2d(1)).eval().to(self._device)

    def score_features(self, features, path):
        from ayase.classical_vqa import frame_embeddings

        if features.ndim != 2 or features.shape[1] != 1156 or not len(features):
            raise ValueError("Missing GAMIVAL NSS blocks")
        cnn = frame_embeddings(path, 0, self._encoder, self._device, tiled=True)
        return predict_rbf(self._parameters, np.r_[np.nanmean(features, axis=0), cnn])
