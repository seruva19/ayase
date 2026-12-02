"""Assess local, cross-event, and global video quality with lower-tail pooling."""

import logging

import cv2
import numpy as np

from ayase.models import QualityMetrics
from ayase.modules.ivebench import _judge_score
from ayase.modules.musiq import MUSIQModule
from ayase.modules.vlm_phy import VideoPhyModule
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class LongVQUBenchModule(PipelineModule):
    name = "longvqubench"
    description = "Hierarchical long-video quality with sparse distortion detection"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "LongVQUBench https://arxiv.org/abs/2607.01086"}
    implementation_notes = 'Hierarchical long-video quality with sparse distortion detection.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Assesses local, cross-event, and global video quality with lower-tail pooling on sampled segments.'}
    default_config = {
        "segment_seconds": 4.0,
        "max_segments": 64,
        "frames_per_segment": 4,
        "frame_size": 384,
        "judge_frames": 12,
        "needle_fraction": 0.05,
    }
    models = [
        {"id": "musiq", "type": "pyiqa", "task": "Local perceptual image quality"},
        {"id": "llava-hf/LLaVA-NeXT-Video-7B-hf", "type": "huggingface",
         "task": "Cross-event and global video quality reasoning"},
    ]
    metric_info = {
        "longvqu_local_score": "Mean local perceptual quality across scored segments (0–1)",
        "longvqu_cross_event_score": "Visual quality consistency across events (0–1)",
        "longvqu_global_score": "Holistic video judge score or mean local quality fallback (0–1)",
        "longvqu_needle_distortion_score": "Mean quality of lowest-scoring segment tail (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "nr_quality")

    def __init__(self, config=None):
        super().__init__(config)
        self._iqa = None
        self._judge = None

    def setup(self):
        if self.test_mode:
            return
        self._iqa = MUSIQModule({**self.config, "variant": "musiq"})
        self._iqa.setup()
        self._judge = VideoPhyModule(self.config)
        self._judge.setup()

    def _segments(self, path):
        capture = cv2.VideoCapture(str(path))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if count <= 0 or not np.isfinite(fps) or fps <= 0:
                return
            seconds = float(self.config["segment_seconds"])
            if not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("segment_seconds must be finite and positive")
            limit = max(1, int(self.config["max_segments"]))
            frames_per_segment = max(1, int(self.config["frames_per_segment"]))
            edge = max(32, int(self.config["frame_size"]))
            count_segments = min(count, limit, max(1, int(np.ceil(count / fps / seconds))))
            boundaries = np.linspace(0, count, count_segments + 1, dtype=int)
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                frames = []
                indices = np.linspace(start, stop - 1, min(frames_per_segment, stop - start),
                                      dtype=int)
                for index in indices:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, frame = capture.read()
                    if ok:
                        height, width = frame.shape[:2]
                        ratio = min(1.0, edge / max(height, width))
                        pixels = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                        frame = cv2.resize(frame, pixels, interpolation=cv2.INTER_AREA)
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if frames:
                    yield np.stack(frames)
        finally:
            capture.release()

    def _local_score(self, frames):
        judge_active = self._judge is not None and self._judge.active_backend == "vlm"
        if judge_active:
            try:
                score = _judge_score(self._judge._ask_vlm(
                    frames,
                    "Rate visual quality in this short video event from 1 to 5. "
                    "Consider blur, compression, flicker, and localized artifacts. "
                    "Return one digit.",
                ))
                if score is not None:
                    return score
            except Exception as exc:
                logger.debug("LongVQU local video judge unavailable: %s", exc)
        if self._iqa is None or not self._iqa._ml_available:
            return None
        scores = [self._iqa._score_frame(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) for frame in frames]
        valid = [score for score in scores if score is not None and np.isfinite(score)]
        return float(np.clip(np.mean(valid) / 100, 0, 1)) if valid else None

    def _global_scores(self, segments, scores):
        if self._judge is None or self._judge.active_backend != "vlm":
            return None, None
        limit = min(len(segments), max(1, int(self.config["judge_frames"])))
        indices = np.linspace(0, len(segments) - 1, limit, dtype=int)
        frames = np.stack([segments[i][len(segments[i]) // 2] for i in indices])
        global_score = _judge_score(self._judge._ask_vlm(
            frames,
            "The frames summarize successive events in a long video. Rate overall visual "
            "quality across the timeline from 1 to 5. Return one digit.",
        ))
        cross_event = None
        if limit >= 2:
            weakest = int(np.argmin(scores))
            if weakest not in indices:
                middle = int(np.argmin(np.abs(indices - weakest)))
                indices[middle] = weakest
                indices.sort()
            comparisons = np.stack([segments[i][len(segments[i]) // 2] for i in indices])
            cross_event = _judge_score(self._judge._ask_vlm(
                comparisons,
                "Compare the visual quality of these ordered video events. Rate how consistently "
                "they maintain good sharpness, exposure, and freedom from artifacts across "
                "event boundaries from 1 to 5. Return one digit.",
            ))
        return cross_event, global_score

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            segments, scores = [], []
            for frames in self._segments(sample.path):
                score = self._local_score(frames)
                if score is not None and np.isfinite(score):
                    middle = len(frames) // 2
                    segments.append(frames[middle:middle + 1].copy())
                    scores.append(float(np.clip(score, 0, 1)))
            if not scores:
                return sample
            local = float(np.mean(scores))
            fraction = float(self.config["needle_fraction"])
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("needle_fraction must be in (0, 1]")
            tail = max(1, int(np.ceil(fraction * len(scores))))
            needle = float(np.mean(np.partition(scores, tail - 1)[:tail]))
            try:
                cross_event, global_score = self._global_scores(segments, scores)
            except Exception as exc:
                logger.warning("LongVQU video judge failed for %s: %s", sample.path, exc)
                cross_event, global_score = None, None
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.longvqu_local_score = local
            metrics.longvqu_cross_event_score = cross_event
            metrics.longvqu_global_score = global_score if global_score is not None else local
            metrics.longvqu_needle_distortion_score = needle
        except Exception as exc:
            logger.warning("LongVQUBench failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._iqa is not None:
            self._iqa.on_dispose()
            self._iqa = None
        if self._judge is not None:
            self._judge.on_dispose()
            self._judge = None
        super().on_dispose()
