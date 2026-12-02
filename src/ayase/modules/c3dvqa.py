"""Full-reference video quality using Tencent's trained C3DVQA network.

The model evaluates registered luminance frames in overlapping 112-pixel
patches. Its VIDEoSet checkpoint was trained on compressed professional video.
"""

import logging
from contextlib import closing

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)

_WEIGHT_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/c3dvqa/model_videoset_v3.pt"
_SHA256 = "776435b6826ab814495eb62e02b450f0ee103e3ee5d9db8d4fa4e3a84bfffb71"


def _sample_luma(path):
    """Decode the Y plane at the cadence used by the authors' evaluation loader."""
    import imageio_ffmpeg

    with closing(imageio_ffmpeg.read_frames(
        str(path), pix_fmt="yuv420p", bits_per_pixel=12, output_params=["-fps_mode", "passthrough"]
    )) as reader:
        meta = next(reader)
        width, height = meta["size"]
        fps = meta["fps"]
        if not 0 < fps <= 60 or min(width, height) < 112 or width % 2 or height % 2:
            raise ValueError("C3DVQA requires even dimensions of at least 112 and up to 60 fps")
        step = 2 if fps <= 30 else 4
        frames = []
        count = 0
        for count, frame in enumerate(reader, 1):
            if (count - 1) % step == 0:
                frames.append(np.frombuffer(frame, np.uint8, width * height).reshape(height, width))
        return np.stack(frames), count, fps


class C3DVQAModule(PipelineModule):
    name = "c3dvqa"
    implementation_status = "implemented"
    implementation_notes = "Tencent C3DVQANet with the released VIDEoSet checkpoint and the authors' spatial patch mean."
    implementation_review = (
        "Pretrained CPU inference on synthetic identity and noisy video pairs matched "
        "Tencent's batched patch evaluation within 0.00001."
    )
    provenance = "published"
    sources = {"c3dvqa_score": "Xu et al., ICASSP 2020; official inference and weights: https://github.com/Tencent/DVQA"}
    description = "C3DVQA full-reference spatiotemporal video quality"
    models = [{"id": "model_videoset_v3.pt", "type": "local", "url": _WEIGHT_URL,
               "task": "C3DVQA VIDEoSet quality regression"}]
    default_config = {"device": "auto"}
    metric_groups = {"c3dvqa_score": "fr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._backend = "unavailable"

    def setup(self):
        if self.test_mode:
            return
        import torch
        from ayase.third_party.c3dvqa.network import C3DVQANet

        path = download_model_file(
            "c3dvqa/model_videoset_v3.pt", resolve_assets_url(_WEIGHT_URL, self.config),
            self.config.get("models_dir", "models"), sha256=_SHA256,
        )
        model = C3DVQANet()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
        self._device = resolve_torch_device(self.config.get("device", "auto"))
        self._model = model.eval().to(self._device)
        self._backend = "c3dvqa"

    def _score(self, path, reference):
        import torch

        ref, ref_count, ref_fps = _sample_luma(reference)
        dis, count, fps = _sample_luma(path)
        if dis.shape != ref.shape or count != ref_count or not np.isclose(fps, ref_fps):
            raise ValueError("Reference and distorted videos must have matching frames and cadence")
        height, width = dis.shape[1:]
        size, stride = 112, 80
        top = ((height - size) % stride) // 2
        left = ((width - size) % stride) // 2
        scores = []
        with torch.inference_mode():
            for y in range(top, height - size + 1, stride):
                for x in range(left, width - size + 1, stride):
                    patches = (
                        torch.from_numpy(v[:, y:y+size, x:x+size]).to(self._device).float()[None, None] / 255
                        for v in (ref, dis)
                    )
                    scores.append(self._model(*patches).item())
        return float(np.mean(scores))

    def process(self, sample: Sample) -> Sample:
        if self._model is None or not sample.is_video or sample.reference_path is None:
            return sample
        try:
            score = self._score(sample.path, sample.reference_path)
            if np.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.c3dvqa_score = score
        except Exception as exc:
            logger.warning("C3DVQA failed for %s: %s", sample.path, exc)
        return sample

    def teardown(self):
        self._model = None
        self._backend = "unavailable"
