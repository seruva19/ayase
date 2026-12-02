"""Analyze PQ/HLG video without quantizing HDR frames to 8 bits.

The author HDR-Q checkpoint and HDR-specific inference code are unavailable.
Clipping and crush diagnostics use the native-depth luma plane. A compatible local
TorchScript score adapter may optionally consume the normalized native frames.
"""

import json
import logging
import math
import re
import subprocess
from dataclasses import dataclass

import numpy as np

from ayase._ffprobe_cache import ffprobe_stdout
from ayase.managed_ffmpeg import resolve_media_tool
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_TRANSFERS = {"smpte2084": "pq", "arib-std-b67": "hlg"}


@dataclass(frozen=True)
class _HDRStream:
    width: int
    height: int
    duration: float
    depth: int
    transfer: str
    limited: bool
    coefficients: tuple


def _positive_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (ValueError, TypeError):
        return None


def _stream_info(stream, container):
    transfer = _TRANSFERS.get(stream.get("color_transfer"))
    pixel_format = str(stream.get("pix_fmt", ""))
    suffix = re.search(r"(9|10|12|14|16)(?:le|be)$", pixel_format)
    packed_depth = 10 if pixel_format.startswith(("p010", "p210", "x2rgb10")) else None
    depth = _positive_number(stream.get("bits_per_raw_sample")) or packed_depth
    depth = int(depth or (suffix[1] if suffix else 8))
    if transfer is None or depth < 10:
        return None
    width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
    if width <= 0 or height <= 0:
        return None
    duration = _positive_number(stream.get("duration")) or _positive_number(container.get("duration"))
    coefficients = ((0.2126, 0.7152, 0.0722) if stream.get("color_space") == "bt709"
                    else (0.2627, 0.6780, 0.0593))
    return _HDRStream(width, height, duration or 0, depth, transfer,
                      stream.get("color_range") not in {"pc", "jpeg"}, coefficients)


def _levels(stream):
    shift = stream.depth - 8
    return (16 << shift, 235 << shift) if stream.limited else (0, (1 << stream.depth) - 1)


def _diagnostics(planes, stream, threshold_codes):
    low, high = _levels(stream)
    luma = planes[0]
    return float(np.mean(luma >= high - threshold_codes)), float(np.mean(luma <= low + threshold_codes))


def _rgb_codes(planes, stream):
    low, high = _levels(stream)
    shift = stream.depth - 8
    y, u, v = planes.astype(np.float32)
    y = (y - low) / (high - low)
    midpoint = 128 << shift
    chroma_range = (224 << shift) if stream.limited else high
    cb, cr = (u - midpoint) / chroma_range, (v - midpoint) / chroma_range
    kr, kg, kb = stream.coefficients
    red, blue = y + 2 * (1 - kr) * cr, y + 2 * (1 - kb) * cb
    green = (y - kr * red - kb * blue) / kg
    return np.clip(np.stack((red, green, blue), axis=-1), 0.0, 1.0)


class HDRQModule(PipelineModule):
    name = "hdr_q_beyond8bits"
    description = "HDR-Q score adapter and native high-bit-depth clipping diagnostics"
    input_type = "video"
    implementation_status = "approximate"
    metric_status = {"hdr_q_score": "unimplemented"}
    default_config = {"num_frames": 8, "threshold_codes": 2, "model_path": None,
                      "device": "auto", "model_side": 384}
    provenance = "adapted"
    sources = {"*": "https://github.com/shreshthsaini/Beyond8Bits"}
    implementation_notes = (
        "Native-depth luma diagnostics shipped. The original HDR-Q model is unavailable; "
        "the quality score requires a compatible local scalar score adapter."
    )
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Reports native-depth PQ/HLG luma diagnostics (clipping, shadow crush) alongside optional HDR-Q scoring when weights are provided.'}
    models = [{"id": "HDR-Q", "type": "local", "auto_download": False,
               "task": "HDR perceptual quality scalar", "url": "https://github.com/shreshthsaini/Beyond8Bits"}]
    metric_info = {
        "hdr_q_score": "HDR quality MOS from a compatible configured predictor (0–100)",
        "hdr_q_highlight_clipping": "Fraction of sampled pixels near maximum HDR luma (0–1)",
        "hdr_q_shadow_crush": "Fraction of sampled pixels near minimum HDR luma (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "hdr")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode or not self.config["model_path"]:
            return
        try:
            import torch

            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config["device"])
            self._model = torch.jit.load(self.config["model_path"], map_location=self._device).eval()
        except Exception as exc:
            logger.warning("HDR-Q local score adapter failed to load: %s", exc)

    def _probe(self, path):
        tool = resolve_media_tool("ffprobe", models_dir=self.config.get("models_dir", "models"))
        command = [str(tool), "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=width,height,duration,pix_fmt,bits_per_raw_sample,color_range,color_space,color_transfer:format=duration",
                   "-of", "json", str(path)]
        data = json.loads(ffprobe_stdout(command, text=True, timeout=30))
        streams = data.get("streams", [])
        return _stream_info(streams[0], data.get("format", {})) if streams else None

    def _frames(self, path, stream):
        tool = resolve_media_tool("ffmpeg", models_dir=self.config.get("models_dir", "models"))
        count = max(1, int(self.config["num_frames"])) if stream.duration else 1
        for position in (np.arange(count) + 0.5) * stream.duration / count:
            matrix = "bt709" if stream.coefficients[0] == 0.2126 else "bt2020"
            levels = "tv" if stream.limited else "pc"
            pixel_format = f"yuv444p{stream.depth}le"
            output = subprocess.run(
                [str(tool), "-nostdin", "-v", "error", "-ss", str(float(position)),
                 "-noautorotate", "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
                 "-vf", f"scale=out_color_matrix={matrix}:in_range={levels}:out_range={levels},format={pixel_format}",
                 "-pix_fmt", pixel_format, "-f", "rawvideo", "-"],
                capture_output=True, check=True, timeout=60,
            ).stdout
            if len(output) == stream.width * stream.height * 6:
                yield np.frombuffer(output, dtype="<u2").reshape(3, stream.height, stream.width)

    def _score(self, frames, stream):
        """Pass [1,T,3,H,W] native code values and PQ/HLG ID to an adapter."""
        import torch

        model_input = torch.from_numpy(np.stack(frames)).to(self._device, dtype=torch.float32)
        model_input = model_input.permute(0, 3, 1, 2).unsqueeze(0)
        transfer_id = torch.tensor([0 if stream.transfer == "pq" else 1], device=self._device)
        with torch.inference_mode():
            score = float(self._model(model_input, transfer_id).item())
        return score if math.isfinite(score) and 0 <= score <= 100 else None

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        try:
            stream = self._probe(sample.path)
            if stream is None:
                return sample
            threshold = float(self.config["threshold_codes"])
            if not math.isfinite(threshold) or not 0 <= threshold < (1 << stream.depth) / 2:
                return sample
            values, model_frames = [], []
            for frame in self._frames(sample.path, stream):
                values.append(_diagnostics(frame, stream, threshold))
                if self._model is not None:
                    import cv2

                    side = int(self.config["model_side"])
                    model_frames.append(cv2.resize(_rgb_codes(frame, stream), (side, side), interpolation=cv2.INTER_AREA))
            if not values:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.hdr_q_highlight_clipping, metrics.hdr_q_shadow_crush = map(float, np.mean(values, axis=0))
            if model_frames:
                metrics.hdr_q_score = self._score(model_frames, stream)
        except Exception as exc:
            logger.warning("HDR-Q could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = None
        super().on_dispose()
