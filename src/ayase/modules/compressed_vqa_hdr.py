"""CompressedVQA-HDR full-reference score with native-depth RGB decoding."""

import hashlib
import importlib.util
import logging
import math

import numpy as np

from ayase._hdr_frames import HDRFrameReader, paired_times
from ayase.base_modules import ReferenceBasedModule
from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)
_SOURCE_REV = "76bff6d5c078d51be06eddf1ed11591f3678145a"
_SOURCE_URL = f"https://raw.githubusercontent.com/sunwei925/CompressedVQA-HDR/{_SOURCE_REV}/FR/FR_model.py"
_SOURCE_SHA = "96bf6652bf7a38db3f58670b22e068a89cd1cb74966b5e52b088a4b1d281ef30"
_MODEL_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/compressed_vqa_hdr/FR_HDR_VQA.pth"
_PROFILE_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/compressed_vqa_hdr/FR_HDR_VQA.npy"
_PROFILE_SHA = "3e79d72a78c80903b17ae390fcdf85c30f9e8dcbe00ce02a278e306ec7c6ce3b"


def _verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"CompressedVQA-HDR checksum mismatch: {path}")


def _load_native(models_dir, device, config=None):
    import torch

    name = f"compressed_vqa_hdr/{_SOURCE_REV}"
    source = download_model_file(f"{name}/FR_model.py", _SOURCE_URL, models_dir)
    profile = download_model_file(
        f"{name}/FR_HDR_VQA.npy", resolve_assets_url(_PROFILE_URL, config), models_dir
    )
    weights = download_model_file(
        f"{name}/FR_HDR_VQA.pth", resolve_assets_url(_MODEL_URL, config), models_dir
    )
    _verify(source, _SOURCE_SHA)
    _verify(profile, _PROFILE_SHA)
    if weights.stat().st_size != 349570825:
        raise ValueError("Incomplete CompressedVQA-HDR checkpoint")
    spec = importlib.util.spec_from_file_location("_ayase_compressed_vqa_hdr", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import CompressedVQA-HDR at {source}")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    model = upstream.Swin_b_FR_multi_stage(pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    calibration = np.load(profile, allow_pickle=False)
    if calibration.shape != (4,) or not np.isfinite(calibration).all() or calibration[3] == 0:
        raise ValueError("Invalid CompressedVQA-HDR calibration parameters")
    return model.to(device).eval(), calibration


def _frame_tensor(reader, path, stream, seconds):
    import torch

    scale = 384 / min(stream.width, stream.height)
    width, height = round(stream.width * scale), round(stream.height * scale)
    frame = reader.frame(path, seconds, width, height)
    top, left = (height - 384) // 2, (width - 384) // 2
    crop = frame[top:top + 384, left:left + 384].astype(np.float32)
    tensor = torch.from_numpy(crop).permute(2, 0, 1) / 65535
    mean = tensor.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = tensor.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def _calibrate(raw, profile):
    high, low, midpoint, scale = profile
    z = float(np.clip((raw - midpoint) / abs(scale), -709, 709))
    return float(low + (high - low) / (1 + math.exp(-z)))


class CompressedVQAHDRModule(ReferenceBasedModule):
    name = "compressed_vqa_hdr"
    description = "CompressedVQA-HDR full-reference video quality (ICME 2025)"
    input_type = "video +ref"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/sunwei925/CompressedVQA-HDR"}
    implementation_notes = 'CompressedVQA-HDR full-reference video quality (ICME 2025).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "RGB48 decoding and timestamp-aligned input instead of the author's 8-bit decoder."}
    metric_field = "compressed_vqa_hdr"
    default_config = {"subsample": 8, "device": "auto"}
    models = [
        {"id": "FR_HDR_VQA.pth", "type": "huggingface", "url": _MODEL_URL, "task": "Swin-B FR quality regressor"},
        {"id": "FR_HDR_VQA.npy", "type": "huggingface", "url": _PROFILE_URL, "task": "FR logistic score profile"},
    ]
    metric_groups = {"compressed_vqa_hdr": "fr_quality", "compressed_vqa_hdr_raw": "fr_quality"}
    metric_info = {
        "compressed_vqa_hdr": "Native FR regression calibrated with the published logistic profile",
        "compressed_vqa_hdr_raw": "CompressedVQA-HDR native regression before calibration",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._reader = self._profile = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device

            models_dir = self.config.get("models_dir", "models")
            self._device = resolve_torch_device(self.config["device"])
            reader = HDRFrameReader(models_dir)
            self._model, self._profile = _load_native(models_dir, self._device, self.config)
            self._reader = reader
        except Exception as exc:
            logger.warning("CompressedVQA-HDR setup failed: %s", exc)

    def _raw_score(self, sample_path, reference_path):
        import torch

        if self._model is None:
            return None
        distorted, reference = self._reader.probe(sample_path), self._reader.probe(reference_path)
        if distorted.transfer != reference.transfer or distorted.primaries != reference.primaries:
            raise ValueError("CompressedVQA-HDR inputs must share transfer and primaries")
        if distorted.transfer == "arib-std-b67":
            raise ValueError("CompressedVQA-HDR supports HDR10 and SDR")
        count = int(self.config["subsample"])
        times = paired_times(distorted, reference, count, cadence=True)
        predictions = []
        # The published network averages independent frame predictions.
        with torch.inference_mode():
            for seconds in times:
                ref = _frame_tensor(self._reader, reference_path, reference, seconds)
                dist = _frame_tensor(self._reader, sample_path, distorted, seconds)
                predictions.append(float(self._model(
                    ref[None, None].to(self._device), dist[None, None].to(self._device),
                ).item()))
        predictions.extend([predictions[-1]] * (count - len(predictions)))
        raw = float(np.mean(predictions))
        return raw if math.isfinite(raw) else None

    def compute_reference_score(self, sample_path, reference_path):
        raw = self._raw_score(sample_path, reference_path)
        return _calibrate(raw, self._profile) if raw is not None else None

    def process(self, sample: Sample) -> Sample:
        reference = sample.reference_path
        if self._model is None or not sample.is_video or reference is None or not reference.is_file():
            return sample
        try:
            raw = self._raw_score(sample.path, reference)
            if raw is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.compressed_vqa_hdr = _calibrate(raw, self._profile)
                sample.quality_metrics.compressed_vqa_hdr_raw = raw
        except Exception as exc:
            logger.warning("CompressedVQA-HDR inference failed: %s", exc)
        return sample

    def on_dispose(self):
        self._model = self._reader = self._profile = None
        super().on_dispose()
