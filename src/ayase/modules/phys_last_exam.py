"""Measure selected, explicitly configured physical relationships in video.

This is a constrained, reference-free adaptation inspired by World Models'
Last Exam in Physics, not its 40-task evaluator or its composite score:
https://arxiv.org/abs/2610.08791 and https://github.com/Einsia/phys-last-exam.
It uses no learned model. Both outputs are in [0, 1], higher is better.

Choose ``physics_domain`` and provide a fixed-camera scene with isolated,
uniformly bright or dark foreground silhouettes against a contrasting
background. ``object_roi`` and ``secondary_roi`` are optional pixel rectangles
``[x, y, width, height]`` except where required below. Each must contain exactly
one complete silhouette; the configured foreground threshold is applied to
grayscale pixels. The caller supplies scene semantics, camera stability and
the physical assumptions: these cannot be inferred from silhouettes alone.

* ``mechanics``: one rigid object released from rest, falling freely downward
  in the image plane. Compare its centroid to a downward quadratic trajectory.
* ``optics``: source and reflection in separate ROIs on opposite sides of a
  horizontal mirror at the required pixel coordinate ``mirror_y``. Measure
  their position symmetry; both ROIs are required.
* ``fluids``: an enclosed deforming fluid silhouette in a constant-depth,
  fixed-view cell. Compare its visible area with the initial area; all fluid
  must remain visible and the shape or position must change.
* ``thermal``: a uniformly colored thermometer column in an ROI, with a fixed
  base and width, cooling over the clip. Measure whether its top descends.
* ``em``: two separately visible objects released from rest with negligible
  other forces. Specify both ROIs and ``em_relation`` as ``attract`` or
  ``repel``; measure whether their separation changes in that direction.
* ``surface_tension``: an isolated, freely relaxing, approximately planar drop
  with negligible gravity. Measure area conservation and its progression from
  an elongated silhouette toward a circular one.

``phys_exam_observability`` is the fraction of decoded frames in which every
required complete silhouette is detected, provided the required event is
visible; otherwise it is zero. At least ``min_frames`` detections and
``min_observability`` coverage are needed for ``phys_exam_measurement_score``.
No score is emitted for an unobservable event or an unsupported setup. Occluded
objects, moving cameras, ambiguous foregrounds, 3-D perspective and unverified
scene semantics limit validity; this is not a general physics judge.
"""

import logging
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class _Object(NamedTuple):
    x: float
    y: float
    area: float
    width: int
    height: int
    top: int
    bottom: int
    roundness: float


class PhysLastExamModule(PipelineModule):
    name = "phys_last_exam"
    description = "Controlled visual measurements of selected physical relationships"
    input_type = "video"
    models = []
    implementation_status = "approximate"
    implementation_notes = (
        "Narrow reference-free, thresholded-silhouette measurements inspired by the "
        "benchmark; not its task implementations or composite score."
    )
    provenance = "adapted"
    sources = {
        "phys_exam_observability": "World Models' Last Exam in Physics — https://arxiv.org/abs/2610.08791",
        "phys_exam_measurement_score": "World Models' Last Exam in Physics — https://github.com/Einsia/phys-last-exam",
    }
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "phys_exam_observability": (
            "Uses thresholded silhouette coverage and event screening under caller-supplied "
            "scene assumptions rather than the benchmark's consistency screening."
        ),
        "phys_exam_measurement_score": (
            "Uses custom measurements of six constrained visual setups; it does not implement "
            "the benchmark's 40 task-specific evaluators or composite score."
        ),
    }
    metric_info = {
        "phys_exam_observability": "Coverage of the selected observable visual setup (0-1)",
        "phys_exam_measurement_score": "Configured physical relationship score (0-1; higher=better)",
    }
    metric_groups = {
        "phys_exam_observability": "temporal",
        "phys_exam_measurement_score": "motion",
    }
    default_config = {
        "physics_domain": None,
        "object_roi": None,
        "secondary_roi": None,
        "mirror_y": None,
        "em_relation": None,
        "foreground": "bright",
        "threshold": 160,
        "min_area": 9,
        "min_frames": 6,
        "max_frames": 120,
        "min_observability": 0.8,
        "min_motion_px": 2.0,
        "geometry_tolerance_px": 4.0,
        "area_tolerance": 0.1,
    }
    _DOMAINS = {"mechanics", "optics", "fluids", "thermal", "em", "surface_tension"}

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "opencv"

    @staticmethod
    def _roi(value, width: int, height: int) -> Tuple[int, int, int, int]:
        if value is None:
            return 0, 0, width, height
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("ROIs must be [x, y, width, height]")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
            raise ValueError("ROI coordinates must be integers")
        x, y, w, h = value
        if x < 0 or y < 0 or w < 3 or h < 3 or x + w > width or y + h > height:
            raise ValueError("ROI must fit within the frame")
        return x, y, w, h

    @staticmethod
    def _overlap(a, b) -> bool:
        return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])

    def _object(self, gray, roi) -> Optional[_Object]:
        x, y, w, h = roi
        patch = gray[y:y + h, x:x + w]
        threshold = int(self.config["threshold"])
        mode = cv2.THRESH_BINARY if self.config["foreground"] == "bright" else cv2.THRESH_BINARY_INV
        mask = cv2.threshold(patch, threshold, 255, mode)[1]
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = int(self.config["min_area"])
        components = [i for i in range(1, count) if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]
        if len(components) != 1:
            return None
        idx = components[0]
        left, top, bw, bh, area = (int(v) for v in stats[idx])
        # A cropped silhouette cannot supply its area, center or shape reliably.
        if left <= 0 or top <= 0 or left + bw >= w or top + bh >= h or area >= 0.9 * w * h:
            return None
        selected = (labels == idx).astype(np.uint8)
        moments = cv2.moments(selected, binaryImage=True)
        covariance = np.array([
            [moments["mu20"], moments["mu11"]],
            [moments["mu11"], moments["mu02"]],
        ]) / moments["m00"]
        eigenvalues = np.linalg.eigvalsh(covariance)
        isotropy = float(np.clip(eigenvalues[0] / max(eigenvalues[1], 1e-12), 0.0, 1.0))
        contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        circularity = min(1.0, 4 * np.pi * cv2.contourArea(contour) / max(perimeter ** 2, 1e-12))
        roundness = isotropy * circularity
        return _Object(
            x + float(centers[idx][0]), y + float(centers[idx][1]), float(area),
            bw, bh, y + top, y + top + bh - 1, roundness,
        )

    @staticmethod
    def _direction_score(values, increasing: bool) -> float:
        delta = np.diff(np.asarray(values, dtype=float))
        if not increasing:
            delta = -delta
        forward = float(np.maximum(delta, 0).sum())
        backward = float(np.maximum(-delta, 0).sum())
        return forward / (forward + backward) if forward + backward else 0.0

    def _area_score(self, objects: List[_Object]) -> float:
        areas = np.array([obj.area for obj in objects], dtype=float)
        error = float(np.mean(np.abs(areas - areas[0])) / areas[0])
        return float(np.exp(-error / float(self.config["area_tolerance"])))

    def _measure(self, domain: str, times, objects, others) -> Optional[float]:
        min_motion = float(self.config["min_motion_px"])
        x = np.array([obj.x for obj in objects])
        y = np.array([obj.y for obj in objects])

        if domain == "mechanics":
            if max(float(np.ptp(x)), float(np.ptp(y))) < min_motion:
                return None
            t = np.asarray(times, dtype=float)
            t = (t - t[0]) / (t[-1] - t[0])
            a, b, c = np.polyfit(t, y, 2)
            xfit = np.polyval(np.polyfit(t, x, 1), t)
            yfit = a * t * t + b * t + c
            residual = float(np.sqrt(np.mean((x - xfit) ** 2 + (y - yfit) ** 2)))
            strength = max(float(a), 0.0) / (abs(float(a)) + abs(float(b)) + 2.0)
            return float(strength * np.exp(-residual / max(1.0, 0.05 * float(np.ptp(y)))))

        if domain == "optics":
            other_x = np.array([obj.x for obj in others])
            other_y = np.array([obj.y for obj in others])
            error = np.hypot(x - other_x, y + other_y - 2 * float(self.config["mirror_y"]))
            return float(np.exp(-float(np.mean(error)) / float(self.config["geometry_tolerance_px"])))

        if domain == "fluids":
            widths = [obj.width for obj in objects]
            heights = [obj.height for obj in objects]
            if max(np.ptp(x), np.ptp(y), np.ptp(widths), np.ptp(heights)) < min_motion:
                return None
            return self._area_score(objects)

        if domain == "thermal":
            tops = [obj.top for obj in objects]
            if (np.ptp(tops) < min_motion or np.ptp([obj.bottom for obj in objects]) > 2
                    or np.ptp([obj.width for obj in objects]) > 2):
                return None
            return self._direction_score(tops, increasing=True)

        if domain == "em":
            distances = np.hypot(x - [obj.x for obj in others], y - [obj.y for obj in others])
            if np.ptp(distances) < min_motion:
                return None
            return self._direction_score(distances, increasing=self.config["em_relation"] == "repel")

        roundness = [obj.roundness for obj in objects]
        if np.ptp(roundness) < 0.05:
            return None
        relaxation = self._direction_score(roundness, increasing=True)
        return self._area_score(objects) * (relaxation + roundness[-1]) / 2.0

    def _validate_config(self, shape, domain):
        height, width = shape
        for key in ("threshold", "min_area", "min_frames", "max_frames"):
            value = self.config[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")
        if not 0 <= self.config["threshold"] <= 255 or self.config["min_area"] < 1:
            raise ValueError("invalid threshold or min_area")
        if self.config["min_frames"] < 6 or self.config["max_frames"] < self.config["min_frames"]:
            raise ValueError("max_frames must be at least min_frames, which must be at least 6")
        if self.config["foreground"] not in ("bright", "dark"):
            raise ValueError("foreground must be bright or dark")
        for key in ("min_motion_px", "geometry_tolerance_px", "area_tolerance"):
            if not np.isfinite(float(self.config[key])) or float(self.config[key]) <= 0:
                raise ValueError(f"{key} must be positive and finite")
        coverage = float(self.config["min_observability"])
        if not np.isfinite(coverage) or not 0 < coverage <= 1:
            raise ValueError("min_observability must be in (0, 1]")
        primary = self._roi(self.config["object_roi"], width, height)
        secondary = None
        if domain in ("optics", "em"):
            if self.config["object_roi"] is None or self.config["secondary_roi"] is None:
                raise ValueError("both object_roi and secondary_roi are required")
            secondary = self._roi(self.config["secondary_roi"], width, height)
            if self._overlap(primary, secondary):
                raise ValueError("the two ROIs must not overlap")
        if domain == "optics":
            mirror = self.config["mirror_y"]
            if mirror is None or not np.isfinite(float(mirror)) or not 0 <= float(mirror) < height:
                raise ValueError("optics requires mirror_y within the frame")
            mirror = float(mirror)
            if not ((primary[1] + primary[3] <= mirror <= secondary[1]) or
                    (secondary[1] + secondary[3] <= mirror <= primary[1])):
                raise ValueError("optics ROIs must be on opposite sides of mirror_y")
        if domain == "em" and self.config["em_relation"] not in ("attract", "repel"):
            raise ValueError("em requires em_relation attract or repel")
        return primary, secondary

    def _compute(self, path, domain):
        capture = cv2.VideoCapture(str(path))
        objects, others, times = [], [], []
        decoded = 0
        try:
            if not capture.isOpened():
                return None
            primary = secondary = None
            while decoded < self.config["max_frames"]:
                ok, frame = capture.read()
                if not ok:
                    break
                if decoded == 0:
                    primary, secondary = self._validate_config(frame.shape[:2], domain)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                first = self._object(gray, primary)
                second = self._object(gray, secondary) if secondary is not None else None
                if first is not None and (secondary is None or second is not None):
                    objects.append(first)
                    if second is not None:
                        others.append(second)
                    times.append(decoded)
                decoded += 1
        finally:
            capture.release()
        if decoded < self.config["min_frames"]:
            return None
        coverage = len(objects) / decoded
        if len(objects) < self.config["min_frames"] or coverage < self.config["min_observability"]:
            return coverage, None
        score = self._measure(domain, times, objects, others)
        if score is None:
            return 0.0, None
        return coverage, float(np.clip(score, 0.0, 1.0))

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        domain = self.config.get("physics_domain")
        if not isinstance(domain, str) or domain not in self._DOMAINS:
            logger.debug("phys_last_exam requires a supported physics_domain")
            return sample
        try:
            result = self._compute(sample.path, domain)
            if result is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.phys_exam_observability = result[0]
            sample.quality_metrics.phys_exam_measurement_score = result[1]
        except Exception as exc:
            logger.warning("phys_last_exam could not measure %s: %s", sample.path, exc)
        return sample
