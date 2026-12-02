"""RAPIQUE natural-scene statistics and ResNet-50 video quality prediction."""

import numpy as np

from ayase.classical_vqa import OctaveVideoQualityModule, predict_rbf

_FEATURES = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/rapique/rapique_features.zip"
_PARAMETERS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/rapique/rapique_konvid.npz"
_CNN = "https://huggingface.co/timm/resnet50.tv_in1k/resolve/78f3ecfdb38e06d9b8397f662e7ab8fee96026fa/model.safetensors"
_CNN_SHA = "5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888"


class RAPIQUEModule(OctaveVideoQualityModule):
    name = "rapique"
    implementation_status = "approximate"
    implementation_notes = "Combines 1360 spatial NSS, 2048 semantic and 476 temporal features with an RBF-SVR trained on KoNViD-1k."
    implementation_review = "Pretrained components and the upstream feature dimensions checked on Colab Linux."
    description = "RAPIQUE natural-scene statistics and ResNet-50 video quality prediction"
    provenance = "adapted"
    sources = {"rapique_score": "https://github.com/vztu/RAPIQUE"}
    deviations = {"rapique_score": "Uses Octave image operators and torchvision ImageNet preprocessing in place of MATLAB ResNet-50. The regressor was refit on 960 public KoNViD-1k feature rows."}
    metric_field = "rapique_score"
    metric_info = {"rapique_score": "Predicted KoNViD MOS (higher is better)"}
    metric_groups = {"rapique_score": "nr_quality"}
    feature_archive = (_FEATURES, "a7bada98f98e63917a117b31138a3f3ed9ebeddb04f4a6bd2da0c6b7c0e3a8a2")
    parameters = (_PARAMETERS, "ea42e8bfc1f3c4175701643294f51e7a63290a40db8f013bc18c4b59cc33905e")
    expression = "n=ceil(dir(p).bytes/(w*h*1.5*fps));v=calc_RAPIQUE_features(p,w,h,fps,512,zeros(n,2048),'',0)"
    models = [{"id": "rapique_konvid.npz", "type": "local", "url": _PARAMETERS},
              {"id": "timm/resnet50.tv_in1k", "type": "huggingface", "url": _CNN}]

    def setup(self):
        if self.test_mode:
            return
        import torch
        from torchvision.models import resnet50
        from safetensors.torch import load_file
        from ayase.classical_vqa import checked_asset
        from ayase.runtime import resolve_torch_device

        super().setup()
        self._device = resolve_torch_device(self.config.get("device", "auto"))
        model = resnet50(weights=None)
        model.load_state_dict(load_file(str(checked_asset(self, _CNN, _CNN_SHA))))
        model.fc = torch.nn.Identity()
        self._encoder = model.eval().to(self._device)

    def score_features(self, features, path):
        from ayase.classical_vqa import frame_embeddings

        if features.ndim != 2 or features.shape[1] != 3884 or not len(features):
            raise ValueError("Missing RAPIQUE feature blocks")
        x = np.nanmean(features, axis=0)
        x[1360:3408] = frame_embeddings(path, .5, self._encoder, self._device)
        return predict_rbf(self._parameters, x)
