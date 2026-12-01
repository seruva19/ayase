"""Approximate source-to-edit motion retention and motion-collapse penalty.

``sample.reference_path`` is the source video and ``sample.path`` is the edited
video. At uniformly distributed times, pairs one frame apart on the slower
constant-frame-rate timeline are compared. RGB temporal-difference energy,
spatial and temporal activity profiles, and reliable forward/backward Farneback
flow agreement are combined. The retention score is in [0, 1] (higher is
better); the penalty is its complement, so it also penalizes invented motion.
Two static clips score (1, 0); motion added to a static source is penalized.

The inputs must start at the same time, have sufficiently similar durations,
and have usable frame counts and FPS. Different frame rates are matched in
seconds, not by stretching each clip to its own endpoints. Duration mismatch
reduces the score and excessive mismatch, failed decoding, invalid data, or
unsupported non-timestamp alignment leaves both fields unset. Frames are
resized to a common grid; the result is sensitive to reframing, cuts, low
texture, appearance changes, VFR timestamps, and unsampled motion. It is not a
measure of instruction or appearance fidelity.

This is an explicitly adapted, hand-designed approximation inspired by
Motion-Aware Reward Modeling for Instruction-Guided Video Editing,
https://arxiv.org/abs/2611.22495. It is not the paper's learned reward model,
its scores are not comparable to that model, and no model inference is used.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)

_EPS = 1e-12


def _temporal_agreement(source: np.ndarray, edited: np.ndarray) -> float:
    """Compare normalized activity and, when meaningful, its correlation."""
    source = np.asarray(source, dtype=np.float64)
    edited = np.asarray(edited, dtype=np.float64)
    source_sum, edited_sum = float(source.sum()), float(edited.sum())
    if source_sum <= _EPS or edited_sum <= _EPS:
        return 1.0 if source_sum <= _EPS and edited_sum <= _EPS else 0.0

    overlap = 1.0 - 0.5 * float(np.abs(source / source_sum - edited / edited_sum).sum())
    if len(source) >= 3:
        s_centered = source - source.mean()
        e_centered = edited - edited.mean()
        s_norm, e_norm = float(np.linalg.norm(s_centered)), float(np.linalg.norm(e_centered))
        # Correlation is unstable for a constant or nearly constant profile.
        if (
            s_norm > 0.05 * float(np.linalg.norm(source))
            and e_norm > 0.05 * float(np.linalg.norm(edited))
        ):
            correlation = float(np.dot(s_centered, e_centered) / (s_norm * e_norm))
            overlap *= (1.0 + float(np.clip(correlation, -1.0, 1.0))) / 2.0
    return float(np.clip(overlap, 0.0, 1.0))


def _flow_stats(first: np.ndarray, second: np.ndarray, min_flow: float):
    """Forward flow, magnitude and a moving, round-trip-consistent pixel mask."""
    import cv2

    gray_first = cv2.cvtColor(first, cv2.COLOR_RGB2GRAY)
    gray_second = cv2.cvtColor(second, cv2.COLOR_RGB2GRAY)
    forward = cv2.calcOpticalFlowFarneback(
        gray_first, gray_second, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    backward = cv2.calcOpticalFlowFarneback(
        gray_second, gray_first, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    height, width = gray_first.shape
    if forward is None or backward is None:
        return None
    forward, backward = np.asarray(forward), np.asarray(backward)
    if forward.shape != (height, width, 2) or backward.shape != forward.shape:
        return None
    if not np.isfinite(forward).all() or not np.isfinite(backward).all():
        return None
    # Implausible or overflowed flow is invalid, not evidence of motion.
    if max(float(np.max(np.abs(forward))), float(np.max(np.abs(backward)))) > 4 * max(height, width):
        return None
    forward = forward.astype(np.float32, copy=False)
    backward = backward.astype(np.float32, copy=False)
    yy, xx = np.indices((height, width), dtype=np.float32)
    x2, y2 = xx + forward[..., 0], yy + forward[..., 1]
    inside = (x2 >= 0) & (x2 <= width - 1) & (y2 >= 0) & (y2 <= height - 1)
    backward_at_destination = cv2.remap(
        backward, x2, y2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    magnitude = np.linalg.norm(forward, axis=2)
    cycle_error = np.linalg.norm(forward + backward_at_destination, axis=2)
    valid = inside & (magnitude >= min_flow) & (cycle_error <= 0.5 + 0.25 * magnitude)
    return forward, magnitude, valid


def _score_frame_pairs(source_pairs, edited_pairs, static_threshold: float, min_flow: float):
    """Score corresponding RGB frame pairs, or return None for invalid inputs."""
    if not source_pairs or len(source_pairs) != len(edited_pairs):
        return None
    if (
        not math.isfinite(static_threshold)
        or not 0.0 < static_threshold < 1.0
        or not math.isfinite(min_flow)
        or min_flow <= 0.0
    ):
        return None

    source_profile, edited_profile = [], []
    source_flow_profile, edited_flow_profile = [], []
    source_pixels = edited_pixels = intersection = 0.0
    source_flow = edited_flow = shared_flow = directional_sum = 0.0
    usable_flow = False
    expected_shape = None
    try:
        for (s0, s1), (e0, e1) in zip(source_pairs, edited_pairs):
            frames = (s0, s1, e0, e1)
            if any(not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 for frame in frames):
                return None
            shape = s0.shape
            if (
                len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 16
                or any(frame.shape != shape for frame in frames)
                or (expected_shape is not None and shape != expected_shape)
            ):
                return None
            expected_shape = shape

            # Ignore differences of up to two 8-bit levels to limit codec noise.
            sd = np.maximum(np.abs(s1.astype(np.float32) - s0.astype(np.float32)) - 2.0, 0.0)
            ed = np.maximum(np.abs(e1.astype(np.float32) - e0.astype(np.float32)) - 2.0, 0.0)
            smap, emap = sd.mean(axis=2) / 255.0, ed.mean(axis=2) / 255.0
            ss, es = float(smap.sum(dtype=np.float64)), float(emap.sum(dtype=np.float64))
            area = shape[0] * shape[1]
            source_profile.append(ss / area)
            edited_profile.append(es / area)
            source_pixels += ss
            edited_pixels += es
            intersection += float(np.minimum(smap, emap).sum(dtype=np.float64))

            s_stats, e_stats = _flow_stats(s0, s1, min_flow), _flow_stats(e0, e1, min_flow)
            if s_stats is None or e_stats is None:
                return None
            sf, sm, sv = s_stats
            ef, em, ev = e_stats
            # Only compare flow where the source has meaningful support. Missing
            # candidate flow is then disagreement, not a perfect fallback score.
            if np.count_nonzero(sv) < max(16, math.ceil(area * 0.001)):
                source_flow_profile.append(0.0)
                edited_flow_profile.append(0.0)
                continue
            usable_flow = True
            s_weight = float(sm[sv].sum(dtype=np.float64))
            e_weight = float(em[ev].sum(dtype=np.float64))
            source_flow += s_weight
            edited_flow += e_weight
            source_flow_profile.append(s_weight / area)
            edited_flow_profile.append(e_weight / area)
            both = sv & ev
            if np.any(both):
                weights = np.minimum(sm[both], em[both]).astype(np.float64)
                cosine = np.sum(sf[both] * ef[both], axis=1) / (sm[both] * em[both])
                shared_flow += float(weights.sum())
                directional_sum += float(np.dot(weights, np.clip(cosine, -1.0, 1.0)))
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        return None

    source_profile = np.asarray(source_profile, dtype=np.float64)
    edited_profile = np.asarray(edited_profile, dtype=np.float64)
    source_mean, edited_mean = float(source_profile.mean()), float(edited_profile.mean())
    if not all(math.isfinite(value) for value in (
        source_mean, edited_mean, source_pixels, edited_pixels, intersection,
        source_flow, edited_flow, shared_flow, directional_sum,
    )):
        return None

    if source_mean <= static_threshold:
        # No motion to preserve. Small noise is tolerated; substantial new
        # activity is not rewarded merely because a ratio has a zero divisor.
        retention = 1.0 - max(0.0, edited_mean - static_threshold) / (3.0 * static_threshold)
    else:
        energy_ratio = min(source_mean, edited_mean) / max(source_mean, edited_mean)
        spatial = 2.0 * intersection / max(source_pixels + edited_pixels, _EPS)
        temporal = _temporal_agreement(source_profile, edited_profile)
        combined = energy_ratio * spatial * temporal
        if usable_flow:
            flow_ratio = min(source_flow, edited_flow) / max(source_flow, edited_flow, _EPS)
            flow_overlap = 2.0 * shared_flow / max(source_flow + edited_flow, _EPS)
            direction = max(0.0, directional_sum / max(shared_flow, _EPS))
            flow_temporal = _temporal_agreement(
                np.asarray(source_flow_profile), np.asarray(edited_flow_profile)
            )
            combined *= flow_ratio * flow_overlap * direction * flow_temporal
        retention = math.sqrt(max(0.0, combined))

    retention = float(np.clip(retention, 0.0, 1.0))
    return retention, 1.0 - retention


def motion_retention_scores(
    source_frames, edited_frames, *, static_threshold: float = 0.001, min_flow: float = 0.15
) -> Optional[tuple[float, float]]:
    """Score pre-aligned, equally sized ``(T,H,W,3)`` uint8 RGB frame stacks.

    At least two frames of at least 16x16 are required. This helper does not
    resample unequal lengths or accept floating-point/color-range guesses.
    Returns (retention, penalty), or None for invalid frames or flow.
    """
    try:
        source, edited = np.asarray(source_frames), np.asarray(edited_frames)
        if (
            source.ndim != 4 or edited.ndim != 4 or source.shape != edited.shape
            or source.shape[0] < 2 or source.shape[-1] != 3
            or source.dtype != np.uint8 or edited.dtype != np.uint8
        ):
            return None
        source_pairs = list(zip(source[:-1], source[1:]))
        edited_pairs = list(zip(edited[:-1], edited[1:]))
        return _score_frame_pairs(source_pairs, edited_pairs, static_threshold, min_flow)
    except Exception as exc:
        logger.debug("Invalid motion-retention frames or optical flow: %s", exc)
        return None


def _sampling_plan(source_count, source_fps, edited_count, edited_fps, max_pairs, tolerance):
    """Build paired adjacent-time indices and a duration-coverage factor."""
    try:
        counts = (float(source_count), float(edited_count))
        rates = (float(source_fps), float(edited_fps))
        if any(not math.isfinite(n) or n < 2 or n > 10_000_000 or not n.is_integer() for n in counts):
            return None
        if any(not math.isfinite(fps) or fps <= 0 or fps > 1000 for fps in rates):
            return None
        if isinstance(max_pairs, bool) or int(max_pairs) != max_pairs or not 1 <= max_pairs <= 256:
            return None
        if not math.isfinite(tolerance) or not 0.0 <= tolerance <= 1.0:
            return None
        source_count, edited_count = map(int, counts)
        source_fps, edited_fps = rates
        source_duration, edited_duration = source_count / source_fps, edited_count / edited_fps
        slow_fps = min(rates)
        difference = abs(source_duration - edited_duration)
        # Permit at most one frame of quantization even for very short clips.
        if difference > max(tolerance * max(source_duration, edited_duration), 1.0 / slow_fps):
            return None
        common_last_time = min((source_count - 1) / source_fps, (edited_count - 1) / edited_fps)
        intervals = int(math.floor(common_last_time * slow_fps + 1e-8))
        if intervals < 1:
            return None
        starts = np.rint(np.linspace(0, intervals - 1, min(int(max_pairs), intervals))).astype(int)
        source_pairs, edited_pairs = [], []
        for start in starts:
            t0, t1 = int(start) / slow_fps, (int(start) + 1) / slow_fps
            sp = (int(round(t0 * source_fps)), int(round(t1 * source_fps)))
            ep = (int(round(t0 * edited_fps)), int(round(t1 * edited_fps)))
            if not (0 <= sp[0] < sp[1] < source_count and 0 <= ep[0] < ep[1] < edited_count):
                return None
            source_pairs.append(sp)
            edited_pairs.append(ep)
        coverage = min(source_duration, edited_duration) / max(source_duration, edited_duration)
        return source_pairs, edited_pairs, coverage
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None


def _read_selected(capture, pairs, max_size):
    """Read all requested BGR frames, returning resized RGB frames and original shape."""
    import cv2

    indices = sorted({index for pair in pairs for index in pair})
    frames = {}
    original_shape = None
    last_index = None
    for index in indices:
        if last_index is None or index != last_index + 1:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                return None
        ok, frame = capture.read()
        if not ok or not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            return None
        position = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if math.isfinite(position) and position >= 1 and abs(position - (index + 1)) > 0.5:
            return None
        if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 16:
            return None
        if original_shape is None:
            original_shape = frame.shape[:2]
        elif frame.shape[:2] != original_shape:
            return None
        height, width = original_shape
        scale = min(1.0, max_size / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if min(size) < 16:
            return None
        if size != (width, height):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        last_index = index
    return frames, original_shape


class MotionCollapseEditModule(ReferenceBasedModule):
    """Compare motion in a source video with its edited counterpart."""

    name = "motion_collapse_edit"
    description = "Approximate source-to-edit motion retention and collapse penalty"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = (
        "Hand-designed RGB-difference and bidirectionally checked Farneback flow proxy; "
        "no learned reward model or instruction evaluation."
    )
    implementation_review = "Algorithmic approximation; paper-model inference not implemented."
    provenance = "adapted"
    sources = {
        "*": "Motion-Aware Reward Modeling for Instruction-Guided Video Editing, https://arxiv.org/abs/2611.22495"
    }
    deviations = {
        "*": (
            "Own RGB/optical-flow energy, temporal, spatial, and direction agreement "
            "with a complementary penalty; not the paper's trained reward or protocol."
        )
    }
    models = []
    required_packages = ["cv2", "numpy"]
    metric_info = {
        "v2v_motion_retention_score": "Approximate source-to-edit motion retention (0-1, higher=better)",
        "v2v_motion_collapse_penalty": "Motion mismatch, collapse and invented-motion penalty (0-1, lower=better)",
    }
    metric_groups = {
        "v2v_motion_retention_score": "motion",
        "v2v_motion_collapse_penalty": "motion",
    }
    default_config = {
        "max_pairs": 32,
        "max_size": 192,
        "duration_tolerance": 0.1,
        "static_threshold": 0.001,
        "min_flow": 0.15,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "opencv_farneback"

    def compute_reference_score(self, sample_path: Path, reference_path: Path) -> Optional[float]:
        """ReferenceBasedModule's single-score interface, with edited path first."""
        try:
            result = self._score_video_pair(reference_path, sample_path)
            return result[0] if result is not None else None
        except Exception as exc:
            logger.warning("Motion retention failed for %s: %s", sample_path, exc)
            return None

    def process(self, sample: Sample) -> Sample:
        try:
            # Do not retain an earlier score when this particular input is invalid.
            metrics = sample.quality_metrics
            if metrics is not None:
                metrics.v2v_motion_retention_score = None
                metrics.v2v_motion_collapse_penalty = None
            if not sample.is_video or sample.reference_path is None:
                return sample
            if sample.video_alignment is not None and sample.video_alignment.mode != "timestamp":
                logger.debug("Motion retention does not support non-timestamp alignment")
                return sample
            result = self._score_video_pair(sample.reference_path, sample.path)
            if result is None:
                return sample
            if metrics is None:
                metrics = QualityMetrics()
            metrics.v2v_motion_retention_score, metrics.v2v_motion_collapse_penalty = result
            sample.quality_metrics = metrics
        except Exception as exc:
            logger.warning("Motion retention failed for %s: %s", sample.path, exc)
        return sample

    def _score_video_pair(self, source_path: Path, edited_path: Path):
        import cv2

        if not Path(source_path).is_file() or not Path(edited_path).is_file():
            return None
        try:
            max_pairs = self.config.get("max_pairs", 32)
            max_size_value = self.config.get("max_size", 192)
            if isinstance(max_size_value, bool) or int(max_size_value) != max_size_value:
                return None
            max_size = int(max_size_value)
            tolerance = float(self.config.get("duration_tolerance", 0.1))
            static_threshold = float(self.config.get("static_threshold", 0.001))
            min_flow = float(self.config.get("min_flow", 0.15))
            if not 16 <= max_size <= 1024:
                return None
        except (TypeError, ValueError, OverflowError):
            return None

        source = cv2.VideoCapture(str(source_path))
        try:
            edited = cv2.VideoCapture(str(edited_path))
            try:
                if not source.isOpened() or not edited.isOpened():
                    return None
                plan = _sampling_plan(
                    source.get(cv2.CAP_PROP_FRAME_COUNT), source.get(cv2.CAP_PROP_FPS),
                    edited.get(cv2.CAP_PROP_FRAME_COUNT), edited.get(cv2.CAP_PROP_FPS),
                    max_pairs, tolerance,
                )
                if plan is None:
                    return None
                source_pairs, edited_pairs, coverage = plan
                source_data = _read_selected(source, source_pairs, max_size)
                edited_data = _read_selected(edited, edited_pairs, max_size)
                if source_data is None or edited_data is None:
                    return None
            finally:
                edited.release()
        finally:
            source.release()

        source_frames, (source_h, source_w) = source_data
        edited_frames, (edited_h, edited_w) = edited_data
        if abs((source_w / source_h) / (edited_w / edited_h) - 1.0) > 0.02:
            return None
        target_h, target_w = next(iter(source_frames.values())).shape[:2]
        for index, frame in edited_frames.items():
            if frame.shape[:2] != (target_h, target_w):
                interpolation = (
                    cv2.INTER_AREA if target_h * target_w < frame.shape[0] * frame.shape[1]
                    else cv2.INTER_LINEAR
                )
                edited_frames[index] = cv2.resize(frame, (target_w, target_h), interpolation=interpolation)
        result = _score_frame_pairs(
            [(source_frames[a], source_frames[b]) for a, b in source_pairs],
            [(edited_frames[a], edited_frames[b]) for a, b in edited_pairs],
            static_threshold, min_flow,
        )
        if result is None:
            return None
        retention = float(np.clip(result[0] * coverage, 0.0, 1.0))
        return retention, 1.0 - retention
