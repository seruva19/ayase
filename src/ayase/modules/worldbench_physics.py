"""Estimate controlled-scene fall trajectories and visible target persistence.

This is an adaptation inspired by WorldBench's gravity and object-permanence
tasks, not the benchmark's SAM2/reference-mask evaluation. It assumes a fixed
camera, a single contrasting target against a near-uniform background, a clear
frame border, and approximately constant apparent target area. The largest
foreground component initializes the target; subsequent components must be
near its last position and have a similar area. Occlusion, frame exits,
background clutter, camera motion, perspective changes and identity switches
can therefore invalidate the measurements.

Vertical positions are fitted to a quadratic using original frame indices and
the decoded frame rate. ``worldbench_gravity_r2`` is fit quality, not proof of
gravity: even a linear trajectory may fit well. With a known constant
``pixels_per_meter``, ``worldbench_gravity_rel_err`` compares signed downward
acceleration with standard gravity. ``worldbench_permanence_score`` is the
fraction of decoded frames in which a matching, area-consistent target was
visible; ordinary occlusions also reduce it. The fit needs at least five
observations and a nonconstant vertical signal. A missing or invalid FPS skips
gravity values, and missing calibration skips only the relative error.

Method inspiration: https://arxiv.org/abs/2601.21282
"""

import logging

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class WorldBenchPhysicsModule(PipelineModule):
    name = "worldbench_physics"
    description = "Controlled-scene free-fall fit and visible target persistence"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = (
        "Adapted controlled-scene OpenCV component tracking and quadratic fit; "
        "not WorldBench's SAM2/reference-mask evaluation."
    )
    implementation_review = "Synthetic CPU validation; controlled-scene assumptions apply."
    provenance = "adapted"
    sources = {"*": "WorldBench (Upadhyay et al., arXiv:2601.21282): https://arxiv.org/abs/2601.21282"}
    deviations = {
        "worldbench_gravity_r2": "Additional quadratic-fit quality for 2-D pixel centroids from OpenCV components; WorldBench uses SAM2 and calibrated 3-D positions.",
        "worldbench_gravity_rel_err": "Uses signed vertical 2-D acceleration and a supplied constant pixel scale rather than WorldBench's SAM2 and camera calibration.",
        "worldbench_permanence_score": "Visible, area-consistent tracking fraction; does not detect hidden objects or implement WorldBench's reference-mask evaluation.",
    }
    models = []
    stage_safe = True
    stage_group = "cpu"
    default_config = {
        "pixels_per_meter": None,
        "gravity_m_per_s2": 9.80665,
        "max_frames": 300,
        "foreground_threshold": 30,
        "min_area_pixels": 25,
        "max_area_fraction": 0.25,
        "max_area_ratio": 2.0,
        "max_match_distance": 80.0,
    }
    metric_info = {
        "worldbench_gravity_r2": "Quadratic vertical trajectory fit R² (0–1, higher=better fit)",
        "worldbench_gravity_rel_err": "Relative error of calibrated downward acceleration (lower=better)",
        "worldbench_permanence_score": "Fraction of decoded frames with an area-consistent visible target (0–1, higher=more visible)",
    }
    metric_groups = {
        "worldbench_gravity_r2": "motion",
        "worldbench_gravity_rel_err": "motion",
        "worldbench_permanence_score": "motion",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "opencv_components"

    def _components(self, frame):
        """Find contrasting connected components using the frame border as background."""
        import cv2
        import numpy as np

        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 3
        ):
            return []

        border = np.concatenate((frame[0], frame[-1], frame[1:-1, 0], frame[1:-1, -1]))
        background = np.median(border, axis=0).astype(np.int16)
        difference = np.max(np.abs(frame.astype(np.int16) - background), axis=2)
        threshold = float(self.config["foreground_threshold"])
        mask = (difference > threshold).astype(np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        minimum = float(self.config["min_area_pixels"])
        maximum = float(self.config["max_area_fraction"]) * frame.shape[0] * frame.shape[1]
        return [
            (float(centroids[i, 0]), float(centroids[i, 1]), float(stats[i, cv2.CC_STAT_AREA]))
            for i in range(1, count)
            if minimum <= stats[i, cv2.CC_STAT_AREA] <= maximum
        ]

    def _track_video(self, path):
        """Return FPS, decoded-frame count and accepted (index, x, y, area) observations."""
        import cv2
        import numpy as np

        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                return None
            try:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
            except (TypeError, ValueError, OverflowError):
                fps = float("nan")

            max_frames = int(self.config["max_frames"])
            max_distance = float(self.config["max_match_distance"])
            area_ratio = float(self.config["max_area_ratio"])
            threshold = float(self.config["foreground_threshold"])
            min_area = float(self.config["min_area_pixels"])
            max_fraction = float(self.config["max_area_fraction"])
            if not (
                max_frames > 0
                and np.isfinite(max_distance) and max_distance > 0
                and np.isfinite(area_ratio) and area_ratio >= 1
                and np.isfinite(threshold) and 0 <= threshold <= 255
                and np.isfinite(min_area) and min_area > 0
                and np.isfinite(max_fraction) and 0 < max_fraction < 1
            ):
                raise ValueError("Invalid WorldBench tracking configuration")

            observations = []
            frame_count = 0
            baseline_area = None
            while frame_count < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                index = frame_count
                frame_count += 1
                try:
                    components = self._components(frame)
                except (TypeError, ValueError, cv2.error):
                    # A malformed decoded frame remains in the time axis.
                    continue
                if not components:
                    continue

                if not observations:
                    target = max(components, key=lambda item: item[2])
                    baseline_area = target[2]
                else:
                    last_index, last_x, last_y, _ = observations[-1]
                    gap = index - last_index
                    matches = [
                        candidate for candidate in components
                        if baseline_area / area_ratio <= candidate[2] <= baseline_area * area_ratio
                        and np.hypot(candidate[0] - last_x, candidate[1] - last_y)
                        <= max_distance * gap
                    ]
                    if not matches:
                        continue
                    target = min(matches, key=lambda item: np.hypot(item[0] - last_x, item[1] - last_y))
                observations.append((index, *target))
            return fps, frame_count, observations
        finally:
            capture.release()

    @staticmethod
    def _fit_gravity(fps, observations):
        import numpy as np

        if len(observations) < 5 or not np.isfinite(fps) or fps <= 0:
            return None
        indices = np.asarray([point[0] for point in observations], dtype=float)
        y = np.asarray([point[2] for point in observations], dtype=float)
        span = indices[-1] - indices[0]
        if span <= 0 or not np.isfinite(y).all():
            return None
        variance = float(np.sum((y - y.mean()) ** 2))
        if not np.isfinite(variance) or variance <= 1e-12:
            return None

        # Normalize time to the observed interval for a well-conditioned fit.
        t = (indices - indices[0]) / span
        matrix = np.column_stack((np.ones_like(t), t, t * t))
        coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
        if rank != 3:
            return None
        residual = y - matrix @ coefficients
        r2 = 1.0 - float(np.sum(residual * residual)) / variance
        duration = span / fps
        if not np.isfinite(duration) or duration <= 0 or not np.isfinite(duration * duration):
            return None
        acceleration = 2.0 * coefficients[2] / (duration * duration)
        if not np.isfinite(r2) or not np.isfinite(acceleration):
            return None
        return max(0.0, min(1.0, r2)), float(acceleration)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        try:
            import numpy as np

            result = self._track_video(sample.path)
            if result is None:
                return sample
            fps, frame_count, observations = result
            if frame_count == 0 or len(observations) < 2:
                return sample

            try:
                fit = self._fit_gravity(fps, observations)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                logger.debug("WorldBench gravity fit failed for %s: %s", sample.path, exc)
                fit = None
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.worldbench_permanence_score = len(observations) / frame_count
            if fit is not None:
                r2, acceleration = fit
                sample.quality_metrics.worldbench_gravity_r2 = r2
                try:
                    scale = float(self.config["pixels_per_meter"])
                    gravity = float(self.config["gravity_m_per_s2"])
                    if np.isfinite(scale) and scale > 0 and np.isfinite(gravity) and gravity > 0:
                        relative_error = abs(acceleration / scale - gravity) / gravity
                        if np.isfinite(relative_error):
                            sample.quality_metrics.worldbench_gravity_rel_err = float(relative_error)
                except (TypeError, ValueError, OverflowError):
                    pass
        except Exception as exc:
            logger.warning("WorldBench physics failed for %s: %s", sample.path, exc)
        return sample
