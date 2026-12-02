"""Saliency-weighted video quality using the published KVQ architecture."""

import hashlib
import importlib.util
import logging
import math
from pathlib import Path

from ayase.config import download_model_file
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_REV = "356ea3956b3be3f81e4addef18a605e6488d85cb"
_SOURCE_REV = "8e8ca35716ba6e7d5dfbf37c0e3b1c4b95800139"
_SOURCE = f"https://raw.githubusercontent.com/qyp2000/KVQ/{_SOURCE_REV}/vqa/models/kvq.py"
_SOURCE_SHA = "a225437ce37306e5fcc4c405a80af0932da2a247d8bb0c8881d9bbb34b3559a1"
_WEIGHTS = f"https://huggingface.co/lero233/KVQ/resolve/{_REV}/KVQ.pth"
_WEIGHTS_SHA = "8577677deffec7c538072eed9bd5b65f35372b01eafc2b97982efa0f68fddebf"


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"KVQ SHA-256 mismatch: {path}")


def _load_model(models_dir, device):
    import numpy as np
    import torch
    from numpy.core.multiarray import scalar

    source = download_model_file(f"kvq/{_SOURCE_REV}/kvq.py", _SOURCE, models_dir)
    _verify(source, _SOURCE_SHA)
    weights = download_model_file(f"kvq/{_REV}/KVQ.pth", _WEIGHTS, models_dir)
    _verify(weights, _WEIGHTS_SHA)
    spec = importlib.util.spec_from_file_location("_ayase_native_kvq", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import KVQ source at {source}")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    model = upstream.KVQ(
        backbone={"fragments": {"act_mag_flag": True, "cross_layer": [0, 0, 1, 1]}},
        vqa_head={"in_channels": 768, "hidden_channels": 64},
    )
    # The checkpoint's training metadata contains NumPy float64 scalars.
    # Restrict unpickling to tensor types and these verified metadata types.
    scalar_type = scalar if scalar.__module__ == "numpy.core.multiarray" else (
        scalar, "numpy.core.multiarray.scalar",
    )
    with torch.serialization.safe_globals([scalar_type, np.dtype, type(np.dtype("float64"))]):
        state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    report = model.load_state_dict(state, strict=False)
    missing = set(report.missing_keys).intersection(dict(model.named_parameters()))
    if missing:
        raise ValueError(f"KVQ checkpoint is missing parameters: {sorted(missing)[:8]}")
    return model.to(device).eval()


def _predict(model, frames, frame_count, device):
    import numpy as np
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import resize

    if len(frames) < frame_count:
        frames = [frames[i * len(frames) // frame_count] for i in range(frame_count)]
    pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    pixels = resize(pixels, [448, 448], InterpolationMode.BICUBIC, antialias=True).float()
    mean = pixels.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = pixels.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    clip = ((pixels - mean) / std).permute(1, 0, 2, 3).unsqueeze(0).to(device)
    with torch.inference_mode():
        weighted, _, _, local, _ = model({"fragments": clip})
    return float(weighted.mean().item()), float(local.mean().item())


class KVQModule(PipelineModule):
    name = "kvq"
    description = "Saliency-guided video quality using KVQ fusion-window attention"
    input_type = "image+video"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/qyp2000/KVQ"}
    implementation_notes = 'Saliency-guided video quality using KVQ fusion-window attention.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Deterministic uniform clip sampling and native checkpoint score scale."}
    default_config = {"subsample": 32, "device": "auto"}
    models = [{"id": "lero233/KVQ", "type": "huggingface", "revision": _REV,
               "url": _WEIGHTS, "task": "KVQ saliency-weighted quality checkpoint"}]
    metric_groups = {"kvq_score": "nr_quality", "kvq_unweighted_score": "nr_quality"}
    metric_info = {
        "kvq_score": "Mean local quality weighted by native KVQ saliency",
        "kvq_unweighted_score": "Mean local quality before weighting by native KVQ saliency",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config["device"])
            self._model = _load_model(self.config.get("models_dir", "models"), self._device)
        except Exception as exc:
            logger.warning("KVQ setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if self._model is None:
            return sample
        try:
            count = max(8, int(self.config["subsample"]))
            frames = sample_frames(sample.path, max_frames=count)
            if frames:
                weighted, local = _predict(self._model, frames, count, self._device)
                if math.isfinite(weighted) and math.isfinite(local):
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    sample.quality_metrics.kvq_score = weighted
                    sample.quality_metrics.kvq_unweighted_score = local
        except Exception as exc:
            logger.warning("KVQ inference failed: %s", exc)
        return sample

    def on_dispose(self):
        self._model = None
        super().on_dispose()
