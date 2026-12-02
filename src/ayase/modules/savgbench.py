"""Estimate horizontal audiovisual alignment with stereo panning and visual saliency.

This adapts SAVGBench's temporal matching and horizontal tolerance to
single clips. The lightweight localization estimates use stereo level
differences and foreground saliency or motion.
"""

import logging

import numpy as np

from ayase.audio import get_audio_metadata, load_audio
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class SAVGBenchModule(PipelineModule):
    name = "savgbench"
    description = "Horizontal stereo sound and visual source alignment"
    implementation_status = "approximate"
    default_config = {
        "max_frames": 20,
        "sample_rate": 16000,
        "horizontal_fov_deg": 120.0,
        "tolerance_width_fraction": 0.1,
        "silence_rms": 0.0001,
    }
    provenance = "adapted"
    sources = {"*": "https://github.com/SonyResearch/SAVGBench"}
    implementation_notes = 'Horizontal stereo sound and visual source alignment.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "*": "Estimates horizontal audiovisual alignment from stereo panning and visual saliency on a single clip rather than the full SAVGBench multi-source evaluation protocol."
    }
    metric_info = {
        "savg_spatial_alignment_score": "Fraction of active localized stereo windows within the horizontal tolerance",
        "savg_doa_visual_error_deg": "Mean absolute horizontal angle error for localized windows",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    @staticmethod
    def _visual_position(frame, previous):
        pixels = np.asarray(frame, dtype=np.float32)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        saliency = np.max(np.abs(pixels - np.median(border, axis=0)), axis=-1)
        if previous is not None and previous.shape == pixels.shape:
            motion = np.max(np.abs(pixels - previous), axis=-1)
            if np.any(motion):
                saliency = motion
        peak = np.max(saliency)
        if peak <= 0 or pixels.shape[1] < 2:
            return None
        saliency[saliency < peak * 0.25] = 0
        columns = saliency.sum(axis=0, dtype=np.float64)
        return float(np.dot(columns, np.linspace(-1, 1, len(columns))) / columns.sum())

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        try:
            metadata = sample.audio_metadata or get_audio_metadata(sample.path)
            if metadata is None or metadata.channels < 2:
                return sample
            audio = load_audio(sample.path, target_sr=self.config["sample_rate"], mono=False)
            if audio is None or audio.ndim != 2 or audio.shape[1] < 2 or not len(audio):
                return sample
            frames = sample_frames(sample.path, max_frames=self.config["max_frames"])
            if not frames:
                return sample

            # Audio windows are bounded by midpoints between the sampled frame times.
            edges = np.concatenate(([0.0], (np.arange(len(frames) - 1) + 0.5)
                                    / max(1, len(frames) - 1), [1.0]))
            edges = np.rint(edges * len(audio)).astype(int)
            previous = None
            errors = []
            active = 0
            for index, frame in enumerate(frames):
                visual = self._visual_position(frame, previous)
                previous = np.asarray(frame, dtype=np.float32)
                window = audio[edges[index]:edges[index + 1], :2]
                if not len(window):
                    continue
                left, right = np.sqrt(np.mean(np.square(window, dtype=np.float64), axis=0))
                if not np.isfinite(left + right) or max(left, right) <= self.config["silence_rms"]:
                    continue
                active += 1
                if visual is not None:
                    pan = (right - left) / (right + left)
                    errors.append(abs(pan - visual) * self.config["horizontal_fov_deg"] / 2)
            if not active:
                return sample
            tolerance = self.config["horizontal_fov_deg"] * self.config["tolerance_width_fraction"]
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.savg_spatial_alignment_score = (
                sum(bool(error <= tolerance) for error in errors) / active
            )
            sample.quality_metrics.savg_doa_visual_error_deg = (
                float(np.mean(errors)) if errors else None
            )
        except Exception as exc:
            logger.warning("SAVGBench localization failed for %s: %s", sample.path, exc)
        return sample
