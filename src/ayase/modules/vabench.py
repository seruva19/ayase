"""Score VABench's core audiovisual generation axes on a single clip.

Uses Ayase's CLIP, LAION-CLAP, ImageBind and Synchformer implementations.
For image-conditioned clips, reference-image CLIP similarity supplies the
visual alignment slot. Channel balance is an Ayase stereo diagnostic.
"""

import logging
import math
from threading import Lock

import numpy as np

from ayase.audio import get_audio_metadata, load_audio
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class VABenchModule(PipelineModule):
    name = "vabench"
    description = "Core VABench audiovisual generation axes for text, image, and stereo inputs"
    implementation_status = "approximate"
    default_config = {"stereo_sample_rate": 16000, "stereo_duration": 30.0}
    metric_info = {
        "vabench_t2v": "Prompt-to-video CLIP cosine, or reference-to-video CLIP cosine for I2AV",
        "vabench_t2a": "Prompt-to-audio LAION-CLAP cosine",
        "vabench_v2a": "Video-to-audio ImageBind cosine",
        "vabench_av_sync": "Synchformer sync score, 1 minus absolute offset divided by 2 seconds, clipped",
        "vabench_stereo_spatial": "Stereo RMS balance: quieter channel divided by louder channel",
        "vabench_overall": "Mean of available axes after mapping cosines to 0–1",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")
    provenance = "adapted"
    sources = {"*": "https://github.com/tanABCC/VABench"}
    implementation_notes = 'Core VABench audiovisual generation axes for text, image, and stereo inputs.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "*": "Evaluates core VABench audiovisual generation axes on individual clips using Ayase-bundled extractors rather than the full upstream benchmark suite."
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._scorers = {}
        self._mount_lock = Lock()

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.av_desync import AVDesyncModule
        from ayase.modules.clap_score import LAIONCLAPScoreModule
        from ayase.modules.i2v_similarity import I2VSimilarityModule
        from ayase.modules.imagebind_score import ImageBindScoreModule
        from ayase.modules.semantic_alignment import SemanticAlignmentModule

        types = {
            "text_video": SemanticAlignmentModule,
            "text_audio": LAIONCLAPScoreModule,
            "video_audio": ImageBindScoreModule,
            "sync": AVDesyncModule,
        }
        self._scorers = {key: cls(self.config) for key, cls in types.items()}
        self._scorers["image_video"] = I2VSimilarityModule(
            {**self.config, "enable_dino": False, "enable_lpips": False}
        )

    def on_dispose(self):
        for scorer in self._scorers.values():
            scorer.on_dispose()
        self._scorers.clear()
        super().on_dispose()

    def _score(self, key, field, sample):
        try:
            scorer = self._scorers[key]
            with self._mount_lock:
                if not scorer._mounted:
                    scorer.on_mount()
            probe = sample.model_copy(update={"quality_metrics": None, "validation_issues": []})
            metrics = scorer.process(probe).quality_metrics
            value = getattr(metrics, field, None)
            if value is not None and math.isfinite(value):
                return float(value)
        except Exception as exc:
            logger.debug("VABench %s unavailable for %s: %s", key, sample.path, exc)
        return None

    def _balance(self, sample):
        try:
            metadata = sample.audio_metadata or get_audio_metadata(sample.path)
            if metadata is None or metadata.channels != 2:
                return None
            audio = load_audio(
                sample.path,
                target_sr=self.config["stereo_sample_rate"],
                mono=False,
                duration=self.config["stereo_duration"],
            )
            if audio is None or audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
                return None
            rms = np.sqrt(np.mean(np.square(audio, dtype=np.float64), axis=0))
            if np.all(np.isfinite(rms)) and rms.max() > 0:
                return float(rms.min() / rms.max())
        except Exception as exc:
            logger.debug("VABench stereo analysis failed for %s: %s", sample.path, exc)
        return None

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or not self._scorers:
            return sample

        try:
            if sample.reference_path is not None:
                visual = self._score("image_video", "i2v_clip_winmed", sample)
            else:
                visual = self._score("text_video", "clip_score", sample)
            text_audio = self._score("text_audio", "laion_clap_score", sample)
            video_audio = self._score("video_audio", "imagebind_av_score", sample)
            offset = self._score("sync", "desync_score", sample)
            sync = None if offset is None else max(0.0, 1.0 - abs(offset) / 2.0)
            stereo = self._balance(sample)
            normalized = [
                (max(-1.0, min(1.0, value)) + 1.0) / 2.0
                for value in (visual, text_audio, video_audio)
                if value is not None
            ]
            normalized.extend(value for value in (sync, stereo) if value is not None)
            if not normalized:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.vabench_t2v = visual
            sample.quality_metrics.vabench_t2a = text_audio
            sample.quality_metrics.vabench_v2a = video_audio
            sample.quality_metrics.vabench_av_sync = sync
            sample.quality_metrics.vabench_stereo_spatial = stereo
            sample.quality_metrics.vabench_overall = sum(normalized) / len(normalized)
        except Exception as exc:
            logger.warning("VABench failed for %s: %s", sample.path, exc)
        return sample
