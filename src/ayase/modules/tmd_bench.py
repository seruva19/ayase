"""Evaluate musical accents and pose motion on a shared audio-video timeline."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ayase.audio import load_audio
from ayase.models import QualityMetrics
from ayase.modules._mp_seq import _iter_frames, body_pose_seq
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_POSE_URL = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "tmd_bench/pose_landmarker_full.task"
)


def _task_pose_sequence(path, fps, stride, limit, model_path):
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    sequence, indices = [], []
    timestamp = -1
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        for index, rgb in _iter_frames(path, stride, limit):
            timestamp = max(timestamp + 1, round(1000 * index / fps))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, timestamp)
            if result.pose_landmarks:
                sequence.append([(point.x, point.y, point.z, point.visibility or 0.0)
                                 for point in result.pose_landmarks[0]])
                indices.append(index)
    return (np.asarray(sequence), np.asarray(indices)) if sequence else None



def _nearest_distances(events, candidates):
    events = np.asarray(events, dtype=float)
    candidates = np.sort(candidates)
    if not len(events) or not len(candidates):
        return None
    insertion = np.searchsorted(candidates, events)
    left = candidates[np.maximum(insertion - 1, 0)]
    right = candidates[np.minimum(insertion, len(candidates) - 1)]
    return np.minimum(np.abs(events - left), np.abs(events - right))


def _beat_alignment(music_times, motion_times, sigma_seconds):
    """Published MDAlign VBCS: Gaussian proximity of each motion accent to a beat."""
    distances = _nearest_distances(motion_times, music_times)
    if distances is None:
        return None
    if not np.isfinite(sigma_seconds) or sigma_seconds <= 0:
        raise ValueError("sigma_seconds must be finite and positive")
    return float(np.mean(np.exp(-0.5 * (distances / sigma_seconds) ** 2)))


def _music_beats(audio, sample_rate):
    import librosa

    strength = librosa.onset.onset_strength(y=audio, sr=sample_rate)
    if not np.any(strength > 0):
        return np.empty(0)
    _, frames = librosa.beat.beat_track(onset_envelope=strength, sr=sample_rate)
    return librosa.frames_to_time(frames, sr=sample_rate)


def _pose_metrics(points, indices, fps, minimum_visibility, expected_stride):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    points = np.asarray(points, dtype=float)
    indices = np.asarray(indices)
    if len(points) < 3 or len(points) != len(indices):
        return np.empty(0), None
    gaps = np.diff(indices)
    contiguous = gaps == expected_stride
    visible = points[..., 3] >= minimum_visibility
    pair_visible = visible[:-1] & visible[1:]
    valid = contiguous & pair_visible.any(axis=1)
    if not valid.any():
        return np.empty(0), None
    differences = np.diff(points[..., :2], axis=0)
    velocity = differences * (fps / np.maximum(gaps, 1))[:, None, None]
    speed = np.linalg.norm(velocity, axis=-1)
    mean_speed = np.sum(np.where(pair_visible, speed, 0), axis=1) / np.maximum(
        pair_visible.sum(axis=1), 1
    )
    timestamps = (indices[1:] + indices[:-1]) / (2 * fps)
    peaks = []
    breaks = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in breaks.reshape(-1, 2):
        smoothed = gaussian_filter1d(mean_speed[start:stop], sigma=max(0.5, fps / expected_stride * 0.045))
        if smoothed.size >= 3 and np.ptp(smoothed) > 1e-8:
            local, _ = find_peaks(smoothed, prominence=0.1 * np.ptp(smoothed))
            peaks.extend(timestamps[start + local])
    shared = pair_visible[:-1] & pair_visible[1:] & (valid[:-1] & valid[1:])[:, None]
    consistency = None
    if shared.any():
        velocity_change = np.linalg.norm(np.diff(velocity, axis=0), axis=-1)[shared].mean()
        baseline = (speed[:-1] + speed[1:])[shared].mean()
        if baseline > 1e-8:
            consistency = float(np.clip(1 - velocity_change / baseline, 0, 1))
    return np.asarray(peaks, dtype=float), consistency


class TMDBenchModule(PipelineModule):
    name = "tmd_bench"
    description = "Music quality, pose continuity and music–dance rhythmic alignment"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "TMD-Bench https://arxiv.org/abs/2605.01809"}
    implementation_notes = 'Music quality, pose continuity and music–dance rhythmic alignment.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Evaluates dance motion consistency, music quality, and beat-accent alignment on a shared audio-video timeline.'}
    default_config = {
        "sample_rate": 22050,
        "max_pose_frames": 1800,
        "pose_fps": 24.0,
        "pose_visibility": 0.5,
        "sigma_seconds": 0.1,
        "hit_window_seconds": 0.1,
    }
    models = [
        {"id": "pose_landmarker_full.task", "type": "other", "url": _POSE_URL,
         "task": "BlazePose body landmarks", "auto_download": True},
        {"id": "audiobox_aesthetics", "type": "pip_package", "task": "Music quality axes"},
    ]
    metric_info = {
        "tmd_music_quality": "Normalized mean of the four Audiobox Aesthetics scores (0–1)",
        "tmd_dance_consistency": "Pose velocity continuity at visible joints (0–1)",
        "tmd_rhythmic_alignment": "Mean of MDAlign motion accent precision and beat coverage (0–1)",
        "tmd_overall": "Mean of the three axes when all are available (0–1)",
    }
    metric_groups = {
        "tmd_music_quality": "audio",
        "tmd_dance_consistency": "motion",
        "tmd_rhythmic_alignment": "motion",
        "tmd_overall": "motion",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._audiobox = None
        self._pose_model = None

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.audiobox_aesthetics import AudioboxAestheticsModule

        self._audiobox = AudioboxAestheticsModule(self.config)
        self._audiobox.setup()

        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                from ayase.config import download_model_file, resolve_assets_url

                self._pose_model = download_model_file(
                    "mediapipe/pose_landmarker_full.task", resolve_assets_url(_POSE_URL, self.config),
                    self.config.get("models_dir", "models"),
                )
        except Exception as exc:
            logger.warning("TMD pose setup failed: %s", exc)

    def _music_quality(self, audio, sample_rate):
        if self._audiobox is None or not self._audiobox._ml_available:
            return None
        import soundfile

        with TemporaryDirectory(prefix="ayase-tmd-") as directory:
            wav = Path(directory) / "music.wav"
            soundfile.write(wav, audio, sample_rate)
            scores = self._audiobox._score_audiobox(wav)
        if scores and all(value is not None and np.isfinite(value) for value in scores.values()):
            return float(np.clip((np.mean(list(scores.values())) - 1) / 9, 0, 1))
        return None

    def _movement(self, path, fps):
        target_fps = float(self.config["pose_fps"])
        stride = max(1, round(fps / target_fps)) if target_fps > 0 else 1
        limit = int(self.config["max_pose_frames"])
        if self._pose_model is not None:
            pose = _task_pose_sequence(path, fps, stride, limit, self._pose_model)
        else:
            import mediapipe as mp

            pose = body_pose_seq(path, fps=target_fps, max_frames=limit) if hasattr(
                mp, "solutions"
            ) else None
        if pose is None:
            return np.empty(0), None
        points, indices = pose
        return _pose_metrics(points, indices, fps, float(self.config["pose_visibility"]), stride)

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            sample_rate = int(self.config["sample_rate"])
            audio = load_audio(sample.path, target_sr=sample_rate)
            if audio is None or not np.size(audio):
                return sample
            quality = consistency = alignment = None
            try:
                quality = self._music_quality(audio, sample_rate)
            except Exception as exc:
                logger.warning("TMD music quality failed for %s: %s", sample.path, exc)
            try:
                capture = cv2.VideoCapture(str(sample.path))
                try:
                    fps = float(capture.get(cv2.CAP_PROP_FPS))
                    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                finally:
                    capture.release()
                if np.isfinite(fps) and fps > 0 and frame_count > 0:
                    motion, consistency = self._movement(sample.path, fps)
                    target_fps = float(self.config["pose_fps"])
                    stride = max(1, round(fps / target_fps)) if target_fps > 0 else 1
                    end_frame = min(frame_count, int(self.config["max_pose_frames"]) * stride)
                    beats = _music_beats(audio[:round(end_frame / fps * sample_rate)], sample_rate)
                    precision = _beat_alignment(beats, motion, float(self.config["sigma_seconds"]))
                    if precision is not None:
                        coverage = _nearest_distances(beats, motion)
                        hit_window = float(self.config["hit_window_seconds"])
                        if np.isfinite(hit_window) and hit_window > 0:
                            alignment = (precision + float(np.mean(coverage < hit_window))) / 2
            except Exception as exc:
                logger.warning("TMD pose or rhythm analysis failed for %s: %s", sample.path, exc)
            scores = quality, consistency, alignment
            if any(score is not None for score in scores):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                metrics = sample.quality_metrics
                metrics.tmd_music_quality = quality
                metrics.tmd_dance_consistency = consistency
                metrics.tmd_rhythmic_alignment = alignment
                metrics.tmd_overall = (
                    float(np.mean(scores)) if all(score is not None for score in scores) else None
                )
        except Exception as exc:
            logger.warning("TMD-Bench failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._audiobox is not None:
            self._audiobox.on_dispose()
            self._audiobox = None
        self._pose_model = None
        super().on_dispose()
