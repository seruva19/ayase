"""Blind image quality using QCN's KonIQ-10k split 1 comparison network.

The model locates an image between adjacent learned quality pivots on the
KonIQ MOS scale. A fixed set of 17 reference features makes scoring repeatable.
Videos receive the mean score of their sampled frames.
"""

import logging
from types import SimpleNamespace

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)

_WEIGHT_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/qcn/koniq_split1.pth"
_WEIGHT_SHA = "924f0c206940c73054f88bd25e0bfecbd5f695c54d130747f4cbcc38572ff562"
_CALIBRATION_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/qcn/koniq_calibration.npz"
_CALIBRATION_SHA = "3697732f6a873ba2c73ac07243516c35a0e6bf10f5363908ccaa1583115e7f4a"


def _project_score(feature, pivots, scores):
    """Interpolate along the adjacent pivot pair with smallest total distance."""
    import torch

    distances = torch.cdist(feature[None], pivots)[0]
    index = (distances[:-1] + distances[1:]).argmin()
    left, right = pivots[index], pivots[index + 1]
    length = torch.nn.functional.pairwise_distance(right[None], left[None]).square()
    fraction = ((feature - left) * (right - left)).sum() / length
    return (scores[index] + fraction * (scores[index + 1] - scores[index])).item()


class QCNModule(PipelineModule):
    name = "qcn"
    description = "Blind image quality from QCN on the KonIQ MOS scale"
    implementation_status = "implemented"
    implementation_notes = "Official CTV29 network, KonIQ split 1 weights and calibrated reference features."
    implementation_review = "Validated against upstream compute_score_v1 on a synthetic RGB gradient. Both returned 54.732235 on a Colab T4."
    provenance = "adapted"
    sources = {"qcn_score": "Shin et al., CVPR 2024 — https://github.com/nhshin-mcl/QCN/tree/13c08436a51bfbe5e2aecfced5aec7f977d3af28"}
    deviations = {"qcn_score": "The upstream stratified auxiliary-image draw is fixed at seed 0. Video scores average sampled image scores."}
    default_config = {"device": "auto", "subsample": 4}
    metric_groups = {"qcn_score": "nr_quality"}
    models = [
        {"id": "koniq_split1.pth", "type": "local", "url": _WEIGHT_URL, "task": "KonIQ QCN network"},
        {"id": "koniq_calibration.npz", "type": "local", "url": _CALIBRATION_URL, "task": "KonIQ auxiliary features and pivot scores"},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._metric = None
        self._backend = None

    def setup(self):
        if self.test_mode:
            return
        import torch
        from torchvision import transforms

        from ayase.third_party.qcn.model_ct_v29 import CTV29

        models_dir = self.config.get("models_dir", "models")
        weights = download_model_file(
            "qcn/koniq_split1.pth", resolve_assets_url(_WEIGHT_URL, self.config),
            models_dir, sha256=_WEIGHT_SHA,
        )
        calibration = download_model_file(
            "qcn/koniq_calibration.npz", resolve_assets_url(_CALIBRATION_URL, self.config),
            models_dir, sha256=_CALIBRATION_SHA,
        )
        self._device = torch.device(resolve_torch_device(self.config.get("device", "auto")))
        with np.load(calibration, allow_pickle=False) as data:
            self._aux = torch.from_numpy(data["features"]).to(self._device)
            self._pivots = torch.from_numpy(data["pivot_scores"]).to(self._device)
        cfg = SimpleNamespace(backbone="resnet50", reduced_dim=256, dec_layers=[1, 1, 1],
                              reference_point_num=len(self._pivots))
        model = CTV29(cfg)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"], strict=True)
        self._transform = transforms.Compose([
            transforms.ToTensor(), transforms.Resize(384, antialias=True),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self._metric = model.eval().to(self._device)
        self._backend = "qcn"

    def _score(self, frame):
        import torch

        image = self._transform(frame.copy()).unsqueeze(0).to(self._device)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self._device.type == "cuda"):
            original = self._metric("extraction", {"img": image})
            flipped = self._metric("extraction", {"img": image.flip([-1])})
            query = ((original + flipped) / 2).reshape(-1, 1)
            context = torch.cat((self._aux.to(query.dtype), query), dim=1)
            features, pivots = self._metric("get_cluster", {"f": context.unsqueeze(0)})
            return _project_score(features[0, :, -1], pivots[0].T, self._pivots)

    def process(self, sample: Sample) -> Sample:
        if self._metric is None:
            return sample
        try:
            frames = sample_frames(sample.path, max_frames=self.config["subsample"], color="rgb")
            scores = [self._score(frame) for frame in frames]
            if scores and np.isfinite(scores).all():
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.qcn_score = float(np.mean(scores))
        except Exception as exc:
            logger.warning("QCN failed for %s: %s", sample.path, exc)
        return sample

    def teardown(self):
        self._metric = self._aux = self._pivots = None
        self._backend = None
