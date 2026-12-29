"""Reference-free apparent-motion magnitude and duplicate-frame screening for videos.

``motion_score`` is the nonnegative mean Farneback flow magnitude between every
Nth decoded frame; higher means more pixel displacement, not better quality,
and no fixed upper range applies. Values depend on resolution and sampling gap
and include camera motion, cuts, and flow error. A separate middle-window pixel
difference check may emit an effective-FPS issue but does not change the score.

Method basis: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
"""

import logging
import cv2
import numpy as np
from ayase.image import FrameSubscriber, video_stream_result

from ayase.models import Sample, ValidationIssue, ValidationSeverity, QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

class MotionModule(PipelineModule):
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    name = "motion"
    video_decoder = "custom"
    stage_safe = True
    stage_group = "cpu"
    implementation_status = "implemented"
    implementation_notes = "Complete own Farneback magnitude and adjacent-frame duplication/effective-FPS analysis."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    deprecated = True
    provenance = "own"
    description = "Analyzes motion dynamics (optical flow, flickering)"
    default_config = {
        "sample_rate": 5,
        "low_motion_threshold": 0.5,
        "high_motion_threshold": 20.0,
    }
    metric_groups = {
        "motion_score": "motion",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.sample_rate = self.config.get("sample_rate", 5) # Process every Nth frame
        self.low_motion_threshold = self.config.get("low_motion_threshold", 0.5)
        self.high_motion_threshold = self.config.get("high_motion_threshold", 20.0)
        self._backend = "algorithmic"  # Farneback optical flow + duplicate-frame stats

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample

        try:
            self._analyze_motion(sample)
        except Exception as e:
            logger.error(f"Motion analysis failed: {e}")

        return sample

    def _analyze_motion(self, sample: Sample) -> None:
        summary = video_stream_result(self, sample)
        if summary is None:
            return
        avg_motion, fps, window_unique, window_read = summary

        # Store motion score in quality metrics
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = avg_motion

        # Thresholds (tunable)
        if avg_motion < self.low_motion_threshold:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Low motion (static/slideshow): {avg_motion:.2f}",
                    details={"avg_flow": float(avg_motion)},
                    recommendation="Remove static clips or slideshows from the training set as they provide little temporal information."
                )
            )

        if avg_motion > self.high_motion_threshold:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.INFO,
                    message=f"High motion: {avg_motion:.2f}",
                    details={"avg_flow": float(avg_motion)},
                    recommendation="Check for camera shake or fast movement. Consider stabilizing or discarding if motion blur is excessive."
                )
            )

        # Effective FPS: flag videos whose effective FPS is well below container FPS.
        if window_read > 0:
            effective_ratio = window_unique / window_read
            effective_fps = fps * effective_ratio
            if effective_ratio < 0.7:
                sample.validation_issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.INFO,
                        message=f"Low Effective FPS: ~{effective_fps:.1f} (Container: {fps:.1f})",
                        details={
                            "effective_fps": float(effective_fps),
                            "container_fps": float(fps),
                            "fps_ratio": float(effective_ratio),
                        },
                        recommendation="Video contains Duplicate Frames (e.g., upsampled 12fps -> 24fps). Consider downsampling to save compute."
                    )
                )

    def frame_subscriber(self, sample: Sample):
        if not sample.is_video:
            return None

        flows = []
        prev_sampled_gray = prev_window_gray = None
        window_unique = window_read = 0
        fps = 0.0

        seq_idx = 0

        def consume(frame_idx, frame, frame_rate, total_frames):
            nonlocal prev_sampled_gray, prev_window_gray, window_unique, window_read, fps
            nonlocal seq_idx
            fps = frame_rate
            fps_window_start = total_frames // 2
            fps_window_len = int(min(fps, 30)) if fps >= 5 and total_frames >= 2 else 0
            in_window = (
                fps_window_len > 0
                and fps_window_start <= seq_idx < fps_window_start + fps_window_len
            )
            is_sampled = seq_idx % self.sample_rate == 0
            seq_idx += 1

            gray = None
            if is_sampled or in_window:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if is_sampled:
                if prev_sampled_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_sampled_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    flows.append(np.mean(mag))

                prev_sampled_gray = gray

            if in_window:
                # Duplicate-frame detection over consecutive window frames
                window_read += 1
                if prev_window_gray is None:
                    window_unique += 1  # First frame is always unique
                elif np.mean(cv2.absdiff(prev_window_gray, gray)) > 2.0:
                    # 2.0 is a robust middle ground for "new content".
                    window_unique += 1
                prev_window_gray = gray

        def finish():
            if flows:
                return float(np.mean(flows)), fps, window_unique, window_read
            return None

        return FrameSubscriber(consume, finish)
