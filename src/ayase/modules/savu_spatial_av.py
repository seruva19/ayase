"""Provide explicit spatial audio and visual cues to a local audiovisual judge."""

import json
import logging
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from ayase.audio import get_audio_metadata, load_audio
from ayase.config import download_hf_snapshot
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SR = 16000
_MODEL = "Qwen/Qwen2.5-Omni-7B"
_REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
_AXES = ("perception", "alignment", "reasoning")


def _load_channels(path, duration=None):
    """Preserve the native channel order when decoding multichannel media."""
    path = Path(path)
    metadata = get_audio_metadata(path)
    if metadata is None or metadata.channels <= 2:
        return load_audio(path, target_sr=_SR, mono=False, duration=duration)
    from ayase.managed_ffmpeg import resolve_media_tool

    cmd = [str(resolve_media_tool("ffmpeg")), "-nostdin", "-v", "error", "-i", str(path),
           "-map", "0:a:0", "-ar", str(_SR)]
    if duration is not None:
        cmd.extend(["-t", str(duration)])
    cmd.extend(["-f", "f32le", "-acodec", "pcm_f32le", "-"])
    result = subprocess.run(cmd, capture_output=True, check=True, timeout=120)
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, metadata.channels)


def _delay_ms(left, right, max_delay_ms=1.5):
    """GCC-PHAT peak offset of right relative to left in milliseconds."""
    n_fft = 1 << (len(left) + len(right) - 1).bit_length()
    cross = np.fft.rfft(right, n_fft) * np.fft.rfft(left, n_fft).conj()
    corr = np.fft.irfft(cross / np.maximum(np.abs(cross), 1e-12), n_fft)
    limit = min(round(max_delay_ms * _SR / 1000), len(left) - 1)
    if limit <= 0 or np.max(np.abs(corr)) == 0:
        return 0.0
    values = np.concatenate((corr[-limit:], corr[:limit + 1]))
    return float((np.argmax(np.abs(values)) - limit) * 1000 / _SR)


def _stereo_cues(left, right):
    power = np.mean(np.square(np.stack((left, right)), dtype=np.float64), axis=1)
    ild = 10 * np.log10((power[1] + 1e-10) / (power[0] + 1e-10))
    return float(ild), _delay_ms(left, right)


def _spatial_audio_evidence(waveform, layout, windows):
    evidence = []
    for index, window in enumerate(np.array_split(waveform, windows)):
        if len(window) < 32 or np.mean(np.square(window, dtype=np.float64)) < 1e-8:
            continue
        row = {"t": round((index + 0.5) * len(waveform) / (windows * _SR), 2)}
        if layout == "foa_acn" and window.shape[1] == 4:
            w, y, z, x = window.T
            front, left, up = (float(np.mean(w * axis)) for axis in (x, y, z))
            if abs(front) + abs(left) + abs(up) > 1e-9:
                row["azimuth_deg_left_positive"] = round(math.degrees(math.atan2(left, front)), 1)
                row["elevation_deg"] = round(math.degrees(math.atan2(up, math.hypot(front, left))), 1)
        elif window.shape[1] >= 2:
            ild, delay = _stereo_cues(window[:, 0], window[:, 1])
            row["right_minus_left_db"] = round(ild, 2)
            row["right_relative_delay_ms"] = round(delay, 3)
        if len(row) > 1:
            evidence.append(row)
    return evidence


def _visual_evidence(frames, duration):
    import cv2

    values = []
    previous = None
    for at, frame in zip(np.linspace(0, duration, len(frames)), frames):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (96, 54)).astype(np.float32)
        if previous is not None:
            cols = np.abs(gray - previous).mean(axis=0)
            if cols.mean() > 2:
                x = float(cols @ np.linspace(0, 1, len(cols)) / cols.sum())
                values.append({"t": round(float(at), 2), "visual_motion_x": round(x, 2)})
        previous = gray
    return values


def _parse(text):
    for block in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        try:
            result = json.loads(block)
        except ValueError:
            continue
        if set(result) == set(_AXES) and all(
            type(result[key]) in (int, float) and 1 <= result[key] <= 5 for key in _AXES
        ):
            return tuple(float(result[key]) / 5 for key in _AXES)
    return None


class SAVUSpatialAVModule(PipelineModule):
    name = "savu_spatial_av"
    description = "SAVU-inspired spatial perception, cross-modal alignment, and reasoning"
    input_type = "video"
    implementation_status = "approximate"
    default_config = {"device_map": "auto", "audio_layout": "stereo", "cue_windows": 8,
                      "num_frames": 16, "max_seconds": None, "max_new_tokens": 384}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2610.10624"}
    implementation_notes = 'SAVU-inspired spatial perception, cross-modal alignment, and reasoning.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Stereo/FOA acoustic and visual motion evidence with a local clip-level Omni rubric."}
    models = [{"id": _MODEL, "type": "huggingface", "revision": _REVISION,
               "task": "Multimodal spatial reasoning"}]
    metric_info = {
        "savu_perception_score": "Clarity of auditory and visual spatial cues (0.2–1)",
        "savu_alignment_score": "Agreement of audible events and visible locations (0.2–1)",
        "savu_reasoning_score": "Coherence of spatial relations among audiovisual events (0.2–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration

            root = download_hf_snapshot(
                _MODEL, self.config.get("models_dir", "models"), revision=_REVISION,
                allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt"],
            )
            config = Qwen2_5OmniConfig.from_pretrained(str(root), local_files_only=True)
            processor = Qwen2_5OmniProcessor.from_pretrained(str(root), local_files_only=True)
            model, diagnostics = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                str(root), config=config.thinker_config, device_map=self.config["device_map"],
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa", output_loading_info=True,
                local_files_only=True, use_safetensors=True,
            )
            if diagnostics["missing_keys"] or diagnostics["mismatched_keys"]:
                raise ValueError("SAVU checkpoint did not load the complete Omni thinker")
            self._processor, self._model = processor, model.eval()
        except Exception as exc:
            logger.warning("SAVU judge setup failed: %s", exc)

    def _infer(self, frames, mono, duration, cues, question):
        import torch

        model, processor = self._model, self._processor
        prompt = (
            "Assess this clip's spatial audio-video signals. Rate each axis from 1 to 5. "
            "Perception concerns whether sources and directions are clear. "
            "Alignment concerns whether the audible events are consistent with visible sources. "
            "Reasoning concerns whether the cue relations support a coherent spatial explanation. "
            "Treat cues as noisy evidence. Visual positions range from 0 at left to 1 at right. "
            f"Evidence: {json.dumps(cues)}. Question or caption: {json.dumps(question)}. "
            "Return JSON with exactly perception, alignment, reasoning."
        )
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "audio"}, {"type": "text", "text": prompt}
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=text, audio=[mono], videos=[np.stack(frames)], fps=(len(frames) - 1) / duration,
            padding=True, return_tensors="pt",
        ).to(model.get_input_embeddings().weight.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(next(model.audio_tower.parameters()).dtype)
        if "pixel_values_videos" in inputs:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(next(model.visual.parameters()).dtype)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=self.config["max_new_tokens"], do_sample=False)
        return _parse(processor.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self._model is None:
            return sample
        try:
            path = sample.metadata.get("savu_audio_path", sample.path)
            limit = self.config["max_seconds"]
            waveform = _load_channels(path, duration=limit)
            if waveform is None or waveform.ndim != 2 or waveform.shape[1] < 2 or not len(waveform):
                return sample
            if not np.isfinite(waveform).all():
                return sample
            audio_duration = len(waveform) / _SR
            duration = sample.video_metadata.duration if sample.video_metadata else audio_duration
            frames = sample_frames(sample.path, max_frames=self.config["num_frames"])
            times = np.linspace(0, duration, len(frames))
            if limit is not None:
                frames = frames[:np.searchsorted(times, float(limit), side="right")]
            count = len(frames) - len(frames) % 2
            if count < 2 or times[count - 1] <= 0:
                return sample
            frames = frames[:count]
            duration = float(times[count - 1])
            layout = self.config["audio_layout"]
            if layout == "foa_acn" and waveform.shape[1] != 4:
                return sample
            cues = {
                "audio": _spatial_audio_evidence(waveform, layout, max(1, int(self.config["cue_windows"]))),
                "visual": _visual_evidence(frames, duration),
            }
            mono = waveform[:, 0] if layout == "foa_acn" else waveform.mean(axis=1)
            question = sample.metadata.get("savu_question", sample.caption.text if sample.caption else "")
            scores = self._infer(frames, mono, duration, cues, question)
            if scores is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.savu_perception_score, metrics.savu_alignment_score, metrics.savu_reasoning_score = scores
        except Exception as exc:
            logger.warning("SAVU could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
