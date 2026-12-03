"""Fraction of speech accents accompanied by a wrist velocity peak."""

import logging

import numpy as np

from ayase.audio import load_audio
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule
from ._face_motion import POSE, pose_asset, video_fps
from .tmd_bench import _nearest_distances, _pose_metrics, _task_pose_sequence

logger = logging.getLogger(__name__)


class SRGRModule(PipelineModule):
    name = "srgr"
    description = "Recall of speech accents by wrist velocity peaks"
    implementation_status = "approximate"
    implementation_notes = "Compares MediaPipe wrist velocity peaks with librosa audio onsets in place of manual BEAT semantic weights and reference gesture PCK."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"srgr": implementation_notes}
    sources = {"srgr": "Liu et al., BEAT https://github.com/PantoMatrix/BEAT"}
    models = [POSE]
    input_type = "video"
    default_config = {"window_seconds": 0.15, "sample_rate": 22050, "max_frames": 1800}
    metric_info = {"srgr": "Fraction of audio onsets near a wrist accent (higher is closer)."}
    metric_groups = {"srgr": "pose"}

    def setup(self):
        if not self.test_mode:
            self.pose_path = pose_asset(self.config)

    def process(self, sample):
        if not sample.is_video or not getattr(self, "pose_path", None):
            return sample
        try:
            import librosa

            fps = video_fps(sample.path)
            limit = int(self.config["max_frames"])
            pose = _task_pose_sequence(sample.path, fps, 1, limit, self.pose_path)
            sr = int(self.config["sample_rate"])
            audio = load_audio(sample.path, target_sr=sr, duration=limit / fps)
            if pose is None or audio is None:
                return sample
            points, indices = pose
            wrists = points[:, [15, 16]]
            if not np.any((wrists[:-1, :, 3] >= .5) & (wrists[1:, :, 3] >= .5)
                          & (np.diff(indices) == 1)[:, None]):
                return sample
            accents, _ = _pose_metrics(wrists, indices, fps, .5, 1)
            onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time")
            if len(onsets):
                distances = _nearest_distances(onsets, accents)
                score = 0.0 if distances is None else np.mean(distances <= self.config["window_seconds"])
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.srgr = float(score)
        except Exception as exc:
            logger.warning("Wrist accent comparison failed for %s: %s", sample.path, exc)
        return sample
