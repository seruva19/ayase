"""Measure frame-by-frame survival of the LoT-Pass image-to-video watermark."""

import json
import logging
from pathlib import Path

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.image import load_image_array
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_PARAMS_URL = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "lot_pass/train_param.json"
)
_CHECKPOINT_URL = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "lot_pass/model-99.pth"
)
_MODEL_SIZE = 777068046
_REPOSITORY = (
    "https://github.com/MrCrims/"
    "LoT-Pass-Long-term-robust-Image-Watermarking-for-Image-to-Video-Generation"
)


def _decoder(torch, message_length):
    from torchvision.models import convnext_small

    nn = torch.nn

    class LoTPassDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_extract = nn.Sequential(convnext_small(weights=None).features)
            self.pooling = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Sequential(nn.Linear(768, 256), nn.Linear(256, message_length))

        def forward(self, image):
            return self.fc(self.pooling(self.feature_extract(image)).flatten(1))

    return LoTPassDecoder()


class LoTPassWatermarkModule(PipelineModule):
    name = "lot_pass_i2v_watermark"
    description = "LoT-Pass payload recovery across an image-to-video clip"
    input_type = "video +ref"
    implementation_status = "implemented"
    default_config = {"expected_bits": None, "checkpoint": None, "device": "auto",
                      "threshold": 0.9, "batch_size": 8, "max_frames": None}
    provenance = "adapted"
    sources = {"*": _REPOSITORY}
    implementation_notes = 'LoT-Pass payload recovery across an image-to-video clip.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses the published frame decoder and adds first-failure survival length."}
    models = [{"id": "LoT-Pass model-99.pth", "type": "other", "url": _CHECKPOINT_URL,
               "task": "Official 32-bit ConvNeXt watermark decoder", "auto_download": True}]
    metric_info = {
        "lot_pass_bit_accuracy": "Mean recovered-bit agreement across decoded frames (0–1)",
        "lot_pass_survival_frames": "Consecutive initial frames above the bit accuracy threshold",
    }
    metric_groups = {"lot_pass_bit_accuracy": "safety", "lot_pass_survival_frames": "i2v"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._bit_count = 32
        self._resolution = 256
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch

            from ayase.managed_runtime import _SetupLock
            from ayase.runtime import resolve_torch_device

            configured = self.config["checkpoint"]
            directory = str(self.config.get("models_dir", "models"))
            if configured:
                checkpoint = Path(configured)
            else:
                root = Path(directory).resolve() / "lot_pass"
                root.mkdir(parents=True, exist_ok=True)
                with _SetupLock(root / ".download.lock"):
                    params_file = download_model_file(
                        "lot_pass/train_param.json", resolve_assets_url(_PARAMS_URL, self.config), directory
                    )
                    params = json.loads(params_file.read_text(encoding="utf-8"))
                    self._bit_count = int(params["message_length"])
                    self._resolution = int(params["resolution"])
                    checkpoint = download_model_file(
                        "lot_pass/model-99.pth", resolve_assets_url(_CHECKPOINT_URL, self.config), directory
                    )
                if checkpoint.stat().st_size != _MODEL_SIZE:
                    raise ValueError("Unexpected LoT-Pass checkpoint size")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = _decoder(torch, self._bit_count)
            model.load_state_dict(state["decoder"])
            self._device = resolve_torch_device(self.config["device"])
            self._model = model.to(self._device).eval()
        except Exception as exc:
            logger.warning("LoT-Pass decoder setup failed: %s", exc)

    def _decode(self, frames):
        import torch
        from torch.nn.functional import interpolate

        inputs = []
        for frame in frames:
            pixels = torch.from_numpy(np.array(frame, copy=True)).to(device=self._device, dtype=torch.float32)
            pixels = pixels.permute(2, 0, 1).unsqueeze(0)
            pixels = interpolate(
                pixels, size=(self._resolution, self._resolution), mode="bilinear",
                align_corners=False, antialias=True,
            )
            inputs.append(pixels / 127.5 - 1)
        with torch.inference_mode():
            result = self._model(torch.cat(inputs, dim=0)).float().cpu().numpy()
        if result.shape != (len(frames), self._bit_count) or not np.isfinite(result).all():
            raise ValueError("Invalid LoT-Pass decoder predictions")
        return result > 0.5

    @staticmethod
    def _iter_frames(path, limit):
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            index = 0
            while limit is None or index < limit:
                success, frame = capture.read()
                if not success:
                    break
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                index += 1
        finally:
            capture.release()

    def _expected(self, sample):
        configured = sample.metadata.get("lot_pass_bits", self.config["expected_bits"])
        if configured is not None:
            values = list(configured.strip()) if isinstance(configured, str) else configured
            bits = np.asarray(values)
            if bits.shape != (self._bit_count,) or any(str(value) not in ("0", "1") for value in bits):
                raise ValueError(f"LoT-Pass expects exactly {self._bit_count} binary payload digits")
            return bits.astype(np.uint8), "known_payload"
        reference = load_image_array(sample.reference_path)
        if reference is None:
            return None, None
        return self._decode([reference])[0], "reference_payload_agreement"

    def process(self, sample: Sample) -> Sample:
        if self._model is None or not sample.is_video or sample.reference_path is None:
            return sample
        try:
            if not sample.reference_path.is_file():
                return sample
            expected, provenance = self._expected(sample)
            if expected is None:
                return sample
            batch_size = max(1, int(self.config["batch_size"]))
            limit = self.config["max_frames"]
            threshold = float(self.config["threshold"])
            if not 0 <= threshold < 1:
                return sample
            values = []
            batch = []
            for frame in self._iter_frames(sample.path, limit):
                batch.append(frame)
                if len(batch) == batch_size:
                    values.extend(np.mean(self._decode(batch) == expected, axis=1))
                    batch.clear()
            if batch:
                values.extend(np.mean(self._decode(batch) == expected, axis=1))
            if not values:
                return sample
            horizon = next((index for index, value in enumerate(values) if value <= threshold), len(values))
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.lot_pass_bit_accuracy = float(np.mean(values))
            metrics.lot_pass_survival_frames = float(horizon)
            for field in self.metric_info:
                metrics.metric_backends[field] = f"lot_pass_decoder:{provenance}"
        except Exception as exc:
            logger.warning("LoT-Pass could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = None
        super().on_dispose()
