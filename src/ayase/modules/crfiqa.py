"""Estimate aligned face quality using the CR-FIQA(S) iResNet-50 head.

Detect the largest face and align its five landmarks to the 112-pixel ArcFace
template. Average raw quality predictions across detected video frames.
"""

import logging
from zipfile import ZipFile

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.image import load_representative_frame, sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_WEIGHTS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crfiqa/32572backbone.pth"
_BUFFALO = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/avgen_bench/buffalo_l.zip"


class CRFIQAModule(PipelineModule):
    name = "crfiqa"
    implementation_status = "implemented"
    implementation_notes = (
        "Strictly loaded CR-FIQA(S) quality head on normalized, five-point aligned RGB faces."
    )
    implementation_review = "Verified pretrained CPU inference on the astronaut test face (2.1483) and a no-face control."
    provenance = "published"
    sources = {"crfiqa_score": "Boutros et al., CVPR 2023 — https://github.com/fdbtrs/CR-FIQA"}
    deviations = {
        "crfiqa_score": "InsightFace detects and aligns the largest face. Videos average detected-frame scores."
    }
    description = "CR-FIQA face quality using relative classifiability"
    default_config = {"subsample": 5}
    metric_groups = {"crfiqa_score": "face"}
    metric_info = {"crfiqa_score": "Raw CR-FIQA(S) quality-head output (higher is better)"}
    models = [
        {"id": "32572backbone.pth", "type": "other", "url": _WEIGHTS},
        {"id": "buffalo_l.zip", "type": "other", "url": _BUFFALO},
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._detector = None

    def setup(self):
        if self.test_mode:
            return
        import onnxruntime
        import torch
        from ayase.vendor.insightface.model_zoo.retinaface import RetinaFace
        from ayase.third_party.crfiqa.iresnet import IBasicBlock, IResNet

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        directory = self.config.get("models_dir", "models")
        path = download_model_file(
            "crfiqa/32572backbone.pth",
            resolve_assets_url(_WEIGHTS, self.config),
            directory,
            sha256="b9f457a6f00e0363a0cfb47ba4075e866d29e4e03c7989afe84faa61054dc8d4",
        )
        network = IResNet(IBasicBlock, [3, 4, 14, 3])
        network.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        archive = download_model_file(
            "avgen_bench/buffalo_l.zip",
            resolve_assets_url(_BUFFALO, self.config),
            directory,
            sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        )
        with ZipFile(archive) as zf:
            name = next(n for n in zf.namelist() if n.rsplit("/", 1)[-1] == "det_10g.onnx")
            session = onnxruntime.InferenceSession(
                zf.read(name), providers=["CPUExecutionProvider"]
            )
        self._detector = RetinaFace(session=session)
        self._detector.prepare(ctx_id=-1, input_size=(640, 640))
        self._model = network.eval().to(self._device)
        self._backend = "crfiqa"

    def _predict(self, bgr):
        import torch
        from ayase.vendor.insightface.utils.face_align import norm_crop

        boxes, landmarks = self._detector.detect(bgr)
        if len(boxes) == 0 or landmarks is None:
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        aligned = norm_crop(bgr, landmark=landmarks[int(areas.argmax())], image_size=112)
        rgb = torch.from_numpy(aligned[:, :, ::-1].copy()).permute(2, 0, 1)
        with torch.inference_mode():
            _, quality = self._model(rgb.to(self._device).float().unsqueeze(0) / 127.5 - 1)
        return quality.item()

    def process(self, sample: Sample) -> Sample:
        if self._model is None:
            return sample
        try:
            if sample.is_video:
                frames = sample_frames(
                    sample.path, max_frames=self.config["subsample"], color="bgr"
                )
            else:
                frames = [load_representative_frame(sample.path, color="bgr")]
            scores = [self._predict(frame) for frame in frames if frame is not None]
            scores = [value for value in scores if value is not None and np.isfinite(value)]
            if scores:
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.crfiqa_score = float(np.mean(scores))
        except Exception as exc:
            logger.warning("CR-FIQA failed for %s: %s", sample.path, exc)
        return sample
