"""Run the author-released Visual Chronometer demo on contiguous video clips."""

import hashlib
import importlib
import logging
import math
import re
import sys
from pathlib import Path
from types import ModuleType

from ayase._internvl_regression import _atomic_write
from ayase.config import download_model_file
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SOURCE = "0dc1fd68641f476f18e76c9d1d0931278c02a386"
_REV = "73ecbe22d377a43dba663fc6856dd75c5cd84f87"
_REPO = "xiangbog/Visual_Chronometer"
_FILENAME = "vc_common_10_60fps.ckpt"
_WEIGHTS = f"https://huggingface.co/{_REPO}/resolve/{_REV}/{_FILENAME}"
_WEIGHTS_SHA = "dc7c00bfe9439e0efc6c57b3e1e542c477f54aba946e4b5495cad1f574e7a6a5"
_SOURCE_FILES = {
    "configs/config_fps.yaml": "a6a99bea490646567a92e800ae84032804221feff3ee225bc30f92cd126ede50",
    "src/distributions.py": "89fed0a074700c1814acd9708218f728cb48e1dabe35f300a20600a0b92f541a",
    "src/models/autoencoder.py": "99e8c97c5da33806872ffcf21b7c44fdf9da4c927634966069c7e5395d49802a",
    "src/models/autoencoder2plus1d_1dcnn.py": "3938b89e3b7ac639bc3011bf1af08899ae07d1682c6afa27618e8d6c1c7cdd2d",
    "src/models/autoencoder_temporal.py": "191261a6ce8b7a622334b2b12be52eaed50131bcfb7befa5fa4a5a5d8c5b576b",
    "src/models/fps_predictor.py": "45d5c8574a92cb26477c87ac45b48f31e29119434129c12576a8604abafc6eb6",
    "src/modules/ae_modules.py": "19fdc50c61b2190394ff8172e851c6dc349416370c9422e14b519432dd2cc2f8",
    "src/modules/attention_temporal_videoae.py": "c8d59c9fd2cebe755cc2d2440d85bc7e3051b2d99d48254b94d19f255d9562df",
    "src/modules/utils.py": "08b40856ac80116221211bf39ac3e93b067909af6a9ead4c41f083cf9d6b22ab",
    "utils/common_utils.py": "6aa15117ba8500837ee0fe727a0c7559d5c43ebe4b361806135fd317fdc8d65c",
}


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Visual Chronometer checksum mismatch: {path}")


def _source_tree(models_dir):
    base = f"https://raw.githubusercontent.com/taco-group/Pulse-of-Motion/{_SOURCE}/inference"
    stem = f"visual_chronometer/{_SOURCE}"
    target = Path(models_dir).expanduser().resolve() / stem / "inference"
    key = hashlib.sha256(str(target).encode()).hexdigest()[:16]
    package_name = f"_ayase_vc_{key}"
    for name, digest in _SOURCE_FILES.items():
        path = download_model_file(f"{stem}/upstream/{name}", f"{base}/{name}", models_dir)
        _verify(path, digest)
        data = path.read_bytes()
        if name.endswith(".py"):
            data = re.sub(rb"\bfrom (src|utils)\.", rb"from " + package_name.encode() + rb".\1.", data)
            data = data.replace(b"import pytorch_lightning as pl\n", b"")
            data = data.replace(b"pl.LightningModule", b"torch.nn.Module")
            data = data.replace(b"        self.save_hyperparameters()\n", b"")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(destination, data)
    package = ModuleType(package_name)
    package.__path__ = [str(target)]
    sys.modules.setdefault(package_name, package)
    source = importlib.import_module(f"{package_name}.src.models.fps_predictor")
    return source.FPSPredictor, target / "configs" / "config_fps.yaml"


def _load_native(models_dir, device):
    import torch
    from omegaconf import OmegaConf

    model_type, config = _source_tree(models_dir)
    weight_path = download_model_file(f"visual_chronometer/{_REV}/{_FILENAME}", _WEIGHTS, models_dir)
    _verify(weight_path, _WEIGHTS_SHA)
    params = OmegaConf.to_container(OmegaConf.load(config).model.params, resolve=True)
    params.update(ckpt_path=None, freeze_encoder=False)
    model = model_type(**params)
    # The verified, immutable author checkpoint stores OmegaConf training
    # metadata alongside its tensors, which the tensor-only loader rejects.
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    model.load_state_dict({key: state[key] for key in model.state_dict()}, strict=True)
    return model.to(device).eval()


def _clips(path, stride, max_clips):
    import cv2
    import numpy as np

    length = 30
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        starts = range(0, max(1, count - length + 1), stride)
        if max_clips and len(starts) > max_clips:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_clips, dtype=int)]
        for start in starts:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, start) and start:
                break
            frames = []
            for _ in range(length):
                success, frame = capture.read()
                if not success:
                    return
                frames.append(cv2.resize(frame, (216, 216))[..., ::-1])
            yield np.stack(frames)
    finally:
        capture.release()


class VisualChronometerModule(PipelineModule):
    name = "visual_chronometer"
    description = "Visual Chronometer physical FPS from contiguous video motion"
    input_type = "video"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/taco-group/Pulse-of-Motion"}
    implementation_notes = 'Visual Chronometer physical FPS from contiguous video motion.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses the author's 10-60 FPS demo checkpoint and up to eight sampled contiguous windows by default."}
    metric_info = {
        "visual_chronometer_phyfps": "Mean predicted physical frame rate across contiguous windows",
        "visual_chronometer_phyfps_std": "Standard deviation of window-level physical FPS",
    }
    metric_groups = {field: "motion" for field in metric_info}
    default_config = {"stride": 4, "max_clips": 8, "device": "auto"}
    models = [{"id": _REPO, "type": "huggingface", "revision": _REV, "url": _WEIGHTS,
               "task": "VC-Common physical frame rate demo for 10-60 FPS",
               "notes": "Authors permit demo and leaderboard reproduction only."}]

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
            self._model = _load_native(self.config.get("models_dir", "models"), self._device)
        except Exception as exc:
            logger.warning("Visual Chronometer setup failed: %s", exc)

    def _score_clip(self, clip):
        import torch

        pixels = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).to(
            device=self._device, dtype=torch.float32,
        )
        with torch.inference_mode():
            return float(self._model(pixels / 127.5 - 1).exp().item())

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self._model is None:
            return sample
        try:
            import numpy as np

            stride = max(1, int(self.config["stride"]))
            limit = max(0, int(self.config["max_clips"]))
            values = [self._score_clip(clip) for clip in _clips(sample.path, stride, limit)]
            if values and all(value > 0 and math.isfinite(value) for value in values):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.visual_chronometer_phyfps = float(np.mean(values))
                sample.quality_metrics.visual_chronometer_phyfps_std = float(np.std(values))
        except Exception as exc:
            logger.warning("Visual Chronometer inference failed: %s", exc)
        return sample

    def on_dispose(self):
        self._model = None
        super().on_dispose()
