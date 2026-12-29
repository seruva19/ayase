"""Physics-IQ and Physics-IQ Verified physical-understanding metrics.

Faithful port of the Physics-IQ benchmark evaluation protocol
(``google-deepmind/physics-IQ-benchmark``, ICCV 2025). A *generated*
continuation video is compared against the *real* future ("continuation")
video via binary motion masks derived from frame differencing.

Metrics (all reference-based — the sample is the generated video, the
reference is the real continuation):

  Spatial IoU           IoU of the time-collapsed motion masks       (0-1, higher=better)
  Spatiotemporal IoU    mean per-frame IoU of the motion masks       (0-1, higher=better)
  Weighted Spatial IoU  IoU of the per-pixel motion-frequency maps   (0-1, higher=better)
  MSE                   mean per-frame RGB MSE on [0,1] frames        (lower=better)
  Physics-IQ score      combined score                               (0-100, higher=better)

The binary motion masks, the three IoU formulas and the MSE are ported
verbatim from the upstream code:

  * ``physiq/binary_mask_generator.py`` — ``generate_mask`` (grayscale +
    GaussianBlur, ``cv2.accumulateWeighted`` running-average background,
    ``cv2.absdiff`` + fixed ``threshold``, MORPH_OPEN then MORPH_CLOSE;
    the first frame's mask is all zeros).
  * ``physiq/calculate_and_write_metrics_to_csv.py`` — ``load_view``
    (downscale to a quarter resolution, mask binarise ``> 127``),
    ``spatiotemporal_iou_per_frame``, ``spatial_binary_masks``,
    ``weighted_spatial_mask``, ``compute_weighted_spatial_iou`` and
    ``mse_per_frame``.

The legacy combined score follows ``physiq/calculate_iq_score.py``:

    score = mean( ST/var_ST, spatial/var_spatial, weighted/var_weighted )
            - (mse - var_mse)
    score = clamp(round(score * 100, 2), 0, 100)

DEVIATION (documented): the legacy ``physics_iq_neutral_score`` uses neutral ``var_*``
terms because a single-reference sample has no second real take. The reference
``var_*`` terms are the *physical
variance* — the metric between two *independent real takes* (take-1 vs
take-2) of the same scenario. For the legacy score the normalisation is set to
its neutral identity (``var_ST = var_spatial =
var_weighted = 1`` and ``var_mse = 0``), so the score reduces to
``clamp(round((mean(ST, spatial, weighted) - mse) * 100, 2), 0, 100)``.
The four sub-metrics themselves are exact.

When ``variance_reference_path`` points to an independent second real take,
the module also emits Physics-IQ Verified (arXiv 2026,
``calculate_iq_score_stable.py``): generated/real IoUs are divided by the
real-take/real-take IoUs, MSE uses the inverse ratio, each of the four
components is clipped to [0, 1], and their arithmetic mean is reported.

Physics-IQ star gives jointly empty masks zero credit. Its dataset score
normalizes cohort means against the second real take. Short prefixes provide
diagnostics only, with motion credit divided by the full reference length.

This is a deterministic algorithmic metric — there is no learned model,
so a faithful port *is* the real backend (``self._backend = "port"``).
There is no heuristic fallback: a missing / non-video / too-short /
undecodable reference leaves every ``physics_iq_*`` field ``None``.
"""

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ayase._ffprobe_cache import ffprobe_stdout
from ayase.base_modules import ReferenceBasedModule
from ayase.in_memory import is_in_memory_path
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.video_alignment import pts_indices

logger = logging.getLogger(__name__)


@dataclass
class _Video:
    path: Path
    fps: float
    pts: np.ndarray
    width: int
    height: int
    frames: Optional[np.ndarray] = None

    def selected_frames(self, indices):
        """Stream selected RGB frames, including repeated nearest neighbours."""
        if self.frames is not None:
            for index in indices:
                yield self.frames[index]
            return
        cap = cv2.VideoCapture(str(self.path))
        try:
            current = -1
            rgb = None
            for index in indices:
                if current != index:
                    while current < index:
                        if not cap.grab():
                            raise ValueError("Video ended before the selected frame")
                        current += 1
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError("Cannot decode selected frame")
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield rgb
        finally:
            cap.release()


class PhysicsIQModule(ReferenceBasedModule):
    name = "physics_iq"
    input_type = "vid +ref"
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    cohort_policy = "replay"
    implementation_status = "implemented"
    implementation_notes = "Complete source-protocol style mask extraction, binary/weighted/spatiotemporal IoUs and MSE; variance-reference ratio normalization produces verified components. Own neutral aggregate kept separate. setup unavailable flag does not prevent actual process."
    implementation_review = "Source inspection; confidence medium; pretrained inference not validated."
    deviations = {
        "physics_iq_st_star": "Jointly empty frames earn zero, missing frames earn no credit.",
        "physics_iq_star": "Normalize motion-only ST and spatial IoUs across paired takes.",
        "physics_iq_star_valid_pairs": "Count only aligned pairs used for adapted normalization.",
        "physics_iq_star_status": "Report the outcome of the adapted cohort normalization.",
    }
    provenance = {
        "physics_iq_st_star": "adapted",
        "physics_iq_p00": "own",
        "physics_iq_ref_activity": "own",
        "physics_iq_valid_frames": "utility",
        "physics_iq_star": "adapted",
        "physics_iq_star_valid_pairs": "adapted",
        "physics_iq_star_status": "adapted",
        "physics_iq_mse": "published",
        "physics_iq_neutral_score": "own",
        "physics_iq_spatial_iou": "published",
        "physics_iq_spatiotemporal_iou": "published",
        "physics_iq_verified_mse_score": "published",
        "physics_iq_verified_score": "published",
        "physics_iq_verified_spatial_score": "published",
        "physics_iq_verified_spatiotemporal_score": "published",
        "physics_iq_verified_weighted_spatial_score": "published",
        "physics_iq_weighted_spatial_iou": "published",
    }
    sources = {
        "physics_iq_st_star": "Adapted ST — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_p00": "Ayase joint empty-mask frequency",
        "physics_iq_ref_activity": "Ayase reference motion frequency",
        "physics_iq_valid_frames": "Ayase temporal alignment",
        "physics_iq_star": "Adapted IQ — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_star_valid_pairs": "Ayase paired cohort — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_star_status": "Ayase paired cohort — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_mse": "Physics-IQ (Motamed et al., ICCV 2025) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_neutral_score": "Physics-IQ score claimed — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_spatial_iou": "Physics-IQ (Motamed et al., ICCV 2025) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_spatiotemporal_iou": "Physics-IQ (Motamed et al., ICCV 2025) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_verified_mse_score": "Physics-IQ (Motamed et al., ICCV 2025) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_verified_score": "Physics-IQ Verified (calculate_iq_score_stable.py) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_verified_spatial_score": "Physics-IQ Verified (calculate_iq_score_stable.py) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_verified_spatiotemporal_score": "Physics-IQ Verified (calculate_iq_score_stable.py) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_verified_weighted_spatial_score": "Physics-IQ Verified (calculate_iq_score_stable.py) — https://github.com/google-deepmind/physics-IQ-benchmark",
        "physics_iq_weighted_spatial_iou": "Physics-IQ (Motamed et al., ICCV 2025) — https://github.com/google-deepmind/physics-IQ-benchmark",
    }
    description = (
        "Physics-IQ physical-understanding protocol (motion-mask IoU + MSE vs real continuation)"
    )
    default_config = {
        "temporal_alignment": "strict",
        "fps_tolerance": 0.05,
        "start_time_tolerance": 1e-3,
        "vfr_jitter_tolerance": 0.15,
        # cv2.threshold cutoff on the running-average frame difference
        # (upstream ``threshold_value`` in binary_mask_generator.generate_mask).
        "motion_threshold": 10,
        # cv2.accumulateWeighted running-average weight (upstream 0.3).
        "accumulate_alpha": 0.3,
        # GaussianBlur kernel size, (k, k) (upstream 5).
        "gaussian_kernel": 5,
        # Morphology structuring-element size for OPEN then CLOSE (upstream 5).
        "morph_kernel": 5,
        # Binarise the downscaled mask with ``> threshold`` (upstream 127).
        "mask_binarize_threshold": 127,
        # target_size = (W // factor, H // factor); upstream downscales by 4.
        "downscale_factor": 4,
        # Frame-count cap (fps alignment): 0 = use all matched frames.
        # The upstream code considers ``fps * 5`` frames from the start.
        "max_frames": 0,
        # Minimum matched frames required to compute motion (need >= 2).
        "min_frames": 2,
        # Optional explicit reference path when sample.reference_path is unset.
        "reference_path": None,
        # Independent second real take used for Physics-IQ Verified physical
        # variance. The legacy score remains available when this is omitted.
        "variance_reference_path": None,
        # stable implementation's divide-by-zero guard.
        "ratio_epsilon": 1e-8,
    }
    metric_info = {
        "physics_iq_st_star": "Motion-only frame IoU summed over the reference window (0-1)",
        "physics_iq_p00": "Fraction of matched frames with two empty masks",
        "physics_iq_ref_activity": "Fraction of matched frames with reference motion",
        "physics_iq_valid_frames": "Number of matched reference frames",
        "physics_iq_star": "Cohort Physics-IQ star normalized by real takes (0-100)",
        "physics_iq_star_valid_pairs": "Unique samples with two aligned comparisons",
        "physics_iq_star_status": "Cohort normalization status",
        "physics_iq_neutral_score": "Combined Physics-IQ score (0-100, higher=better)",
        "physics_iq_spatial_iou": "IoU of time-collapsed motion masks vs real continuation (0-1)",
        "physics_iq_spatiotemporal_iou": "Mean per-frame motion-mask IoU vs real continuation (0-1)",
        "physics_iq_weighted_spatial_iou": "IoU of per-pixel motion-frequency maps vs real continuation (0-1)",
        "physics_iq_mse": "Mean per-frame RGB MSE vs real continuation (lower=better)",
        "physics_iq_verified_score": "Physics-IQ Verified arithmetic score (0-100, higher=better)",
        "physics_iq_verified_spatial_score": "Physical-variance-normalized spatial IoU (0-1)",
        "physics_iq_verified_spatiotemporal_score": "Physical-variance-normalized spatiotemporal IoU (0-1)",
        "physics_iq_verified_weighted_spatial_score": "Physical-variance-normalized weighted spatial IoU (0-1)",
        "physics_iq_verified_mse_score": "Inverse physical-variance-normalized MSE (0-1)",
    }
    metric_groups = dict.fromkeys(metric_info, "fr_quality")

    def __init__(self, config=None):
        super().__init__(config)
        self.motion_threshold = int(self.config.get("motion_threshold", 10))
        self.accumulate_alpha = float(self.config.get("accumulate_alpha", 0.3))
        self.gaussian_kernel = int(self.config.get("gaussian_kernel", 5))
        self.morph_kernel = int(self.config.get("morph_kernel", 5))
        self.mask_binarize_threshold = int(self.config.get("mask_binarize_threshold", 127))
        self.downscale_factor = max(1, int(self.config.get("downscale_factor", 4)))
        self.max_frames = int(self.config.get("max_frames", 0))
        self.min_frames = max(2, int(self.config.get("min_frames", 2)))
        self.ratio_epsilon = float(self.config.get("ratio_epsilon", 1e-8))
        self.alignment = self.config["temporal_alignment"]
        if self.alignment not in ("strict", "resample"):
            raise ValueError("temporal_alignment must be strict or resample")
        self.reset_cohort()
        # Set to "port" only once a computation actually succeeds.
        self._backend = None

    def setup(self) -> None:
        # Pure cv2/numpy algorithm — no model to load. cv2 and numpy are
        # imported at module scope, so process() is fully self-contained even
        # when setup() is never called (e.g. from tests).
        # Record provenance: "unavailable" once configured, upgraded to "port"
        # the first time a computation actually succeeds. This ensures samples
        # that are skipped (no reference, non-video, too short) report
        # "unavailable" rather than the pre-setup None sentinel.
        self._backend = "unavailable"
        logger.info("Physics-IQ initialised (deterministic port; no model)")

    def reset_cohort(self) -> None:
        self._pairs = {}

    def _video(self, path, start=None, limit=0):
        """Read timing before mask extraction, retaining no full-size file frames."""
        if is_in_memory_path(path):
            media = self.pipeline._memory_input(path) if self.pipeline else None
            if media is None or not media.is_video:
                raise ValueError("Missing video buffer")
            frames = media.frames[:limit or None]
            fps = media.fps
            if media.timestamps:
                pts = np.asarray(media.timestamps[:len(frames)])
                if not fps and len(pts) > 1:
                    step = np.median(np.diff(pts))
                    fps = 1 / step if step > 0 else None
            elif fps:
                pts = np.arange(len(frames)) / fps + float(start or 0)
            if not fps:
                raise ValueError("Missing video time base")
            return _Video(path, fps, pts, media.width, media.height, frames)

        if not path.is_file():
            raise ValueError("Missing video file")
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid video frame rate")
            pts = self._file_pts(path, cap, limit)
        finally:
            cap.release()
        if not len(pts):
            raise ValueError("Empty video")
        if start is not None:
            pts = pts - pts[0] + float(start)
        return _Video(path, fps, pts, width, height)

    @staticmethod
    def _file_pts(path, cap, limit):
        # OpenCV can normalize away a nonzero first PTS. Prefer absolute timestamps
        # when a local probe is available, without provisioning external tools.
        probe = shutil.which("ffprobe")
        if probe:
            try:
                result = ffprobe_stdout(
                    [probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "frame=best_effort_timestamp_time", "-of", "json", str(path.resolve())],
                    timeout=120,
                )
                rows = json.loads(result)["frames"][:limit or None]
                return np.array([float(row["best_effort_timestamp_time"]) for row in rows])
            except (OSError, subprocess.SubprocessError, ValueError, KeyError):
                logger.debug("Cannot probe frame timestamps for %s", path)
        times = []
        while (not limit or len(times) < limit) and cap.grab():
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        return np.asarray(times)

    def _align(self, video, ref, diag):
        target = ref.pts
        diag.update(
            temporal_alignment=self.alignment,
            target_fps=ref.fps,
            target_frames=len(target),
            coverage=0.0,
        )
        offset = video.pts[0] - target[0]
        if abs(offset) <= self.config["start_time_tolerance"]:
            offset = 0.0
        if offset > 0 or (offset and self.alignment == "strict"):
            diag["status"] = "start_mismatch"
            return []
        if self.alignment == "strict" and abs(video.fps - ref.fps) > self.config["fps_tolerance"]:
            diag["status"] = "fps_mismatch"
            return []
        for source in (video, ref):
            steps = np.diff(source.pts)
            irregular = np.any(np.abs(steps * source.fps - 1) > self.config["vfr_jitter_tolerance"])
            if (
                not np.isfinite(source.pts).all()
                or np.any(steps <= 0)
                or (self.alignment == "strict" and irregular)
            ):
                diag["status"] = "vfr_mismatch"
                return []
        if self.alignment == "resample":
            diag["resample_method"] = "nearest_pts"
            times = target - target[0] - offset
            indices = [i for i in pts_indices(video.pts, times) if i is not None]
        else:
            # Small step errors can accumulate until equal ordinals no longer
            # describe the same frame. Never score such a drift as a full match.
            n = min(len(target), len(video.pts))
            drift = (video.pts[:n] - video.pts[0]) - (target[:n] - target[0])
            if np.any(np.abs(drift) > 0.5 / ref.fps):
                diag["status"] = "vfr_mismatch"
                return []
            indices = range(n)
        diag["coverage"] = len(indices) / len(target)
        diag["status"] = "ok" if len(indices) == len(target) else "prefix_truncated"
        return indices

    def _decode_masks_and_rgb(self, frames, target_size):
        """Build the running background on the aligned grid, before downscaling."""
        rgb_frames: List[np.ndarray] = []
        masks: List[np.ndarray] = []
        avg_frame: Optional[np.ndarray] = None
        kernel = np.ones((self.morph_kernel, self.morph_kernel), np.uint8)
        gk = self.gaussian_kernel
        for frame in frames:
            # RGB frame for MSE: resize then normalise to [0,1] (load_view).
            rgb = cv2.resize(frame, target_size).astype(np.float64) / 255.0
            rgb_frames.append(rgb)

            # Full-resolution motion mask (generate_mask).
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            gray = cv2.GaussianBlur(gray, (gk, gk), 0)
            if avg_frame is None:
                # First frame: seed background, emit an all-zero mask.
                avg_frame = gray.astype("float")
                mask_full = np.zeros_like(gray, dtype=np.uint8)
            else:
                cv2.accumulateWeighted(gray, avg_frame, self.accumulate_alpha)
                avg_gray = cv2.convertScaleAbs(avg_frame)
                frame_diff = cv2.absdiff(gray, avg_gray)
                _, binary = cv2.threshold(
                    frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY
                )
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                mask_full = binary

            # Downscale then binarise the mask (load_view: resize, > 127).
            mask_ds = cv2.resize(mask_full, target_size)
            masks.append(mask_ds > self.mask_binarize_threshold)

        return np.stack(rgb_frames), np.stack(masks)

    # ------------------------------------------------------------------
    # metric primitives (calculate_and_write_metrics_to_csv).
    # ------------------------------------------------------------------
    @staticmethod
    def _spatiotemporal_iou_per_frame(mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
        """Per-frame IoU for two (n_frames, h, w) bool arrays.

        Union of 0 (no motion in either mask) yields an IoU of 1.0, matching the
        upstream ``spatiotemporal_iou_per_frame``.
        """
        spatial_axes = tuple(range(1, mask1.ndim))
        intersection = np.logical_and(mask1, mask2).sum(axis=spatial_axes)
        union = np.logical_or(mask1, mask2).sum(axis=spatial_axes)
        return np.where(union == 0, 1.0, intersection / np.maximum(union, 1))

    @staticmethod
    def _spatial_binary_masks(mask_frames: np.ndarray) -> np.ndarray:
        """Collapse the time dimension: True where any frame has a mask pixel."""
        return mask_frames.any(axis=0)

    @staticmethod
    def _weighted_spatial_mask(mask_frames: np.ndarray) -> np.ndarray:
        """Per-pixel fraction of frames that have a mask pixel."""
        return np.sum(mask_frames, axis=0, dtype=np.uint16) / len(mask_frames)

    @staticmethod
    def _compute_weighted_spatial_iou(weighted_1: np.ndarray, weighted_2: np.ndarray) -> float:
        """IoU between two per-pixel motion-frequency maps."""
        intersection = np.minimum(weighted_1, weighted_2)
        union = np.maximum(weighted_1, weighted_2)
        valid_pixels = union > 0
        if np.sum(valid_pixels) == 0:
            return 1.0
        return float(np.sum(intersection[valid_pixels]) / np.sum(union[valid_pixels]))

    @staticmethod
    def _mse_per_frame(video1: np.ndarray, video2: np.ndarray) -> np.ndarray:
        """Per-frame MSE for two (n_frames, h, w, c) arrays in [0,1]."""
        diff = video1.astype(np.float32) - video2.astype(np.float32)
        return (diff ** 2).mean(axis=(1, 2, 3))

    # ------------------------------------------------------------------
    def _compute(self, video, ref, diag):
        indices = self._align(video, ref, diag)
        n = len(indices)
        if len(ref.pts) < self.min_frames and diag["status"] == "ok":
            diag["status"] = "insufficient_frames"
            return None
        if not n:
            return None
        target_size = (
            max(1, ref.width // self.downscale_factor),
            max(1, ref.height // self.downscale_factor),
        )
        ref_rgb, ref_masks = self._decode_masks_and_rgb(ref.selected_frames(range(n)), target_size)
        gen_rgb, gen_masks = self._decode_masks_and_rgb(video.selected_frames(indices), target_size)
        frame_iou = self._spatiotemporal_iou_per_frame(ref_masks, gen_masks)
        active = ref_masks.any(axis=(1, 2))
        union_active = active | gen_masks.any(axis=(1, 2))
        diag.update(
            st_star=float(frame_iou[union_active].sum() / len(ref.pts)),
            p00=float((~union_active).mean()),
            ref_activity=float(active.mean()),
            valid_frames=n,
            static_scene=not active.any(),
        )
        if n < len(ref.pts):
            return None
        st_iou = float(frame_iou.mean())

        # Spatial IoU: IoU of the time-collapsed motion masks.
        spatial_ref = self._spatial_binary_masks(ref_masks)
        spatial_gen = self._spatial_binary_masks(gen_masks)
        spatial_iou = float(
            self._spatiotemporal_iou_per_frame(
                spatial_ref[np.newaxis], spatial_gen[np.newaxis]
            )[0]
        )

        # Weighted spatial IoU: IoU of the per-pixel motion-frequency maps.
        weighted_iou = self._compute_weighted_spatial_iou(
            self._weighted_spatial_mask(ref_masks),
            self._weighted_spatial_mask(gen_masks),
        )

        # MSE: mean per-frame RGB MSE on [0,1] frames.
        mse = float(np.mean(self._mse_per_frame(ref_rgb, gen_rgb)))

        # Combined score (calculate_iq_score) with neutral physical-variance
        # normalisation — see the module docstring DEVIATION note.
        combined = (st_iou + spatial_iou + weighted_iou) / 3.0 - mse
        score = round(max(min(combined * 100.0, 100.0), 0.0), 2)

        return spatial_iou, st_iou, weighted_iou, mse, score

    def _compute_verified_scores(
        self,
        generated: Tuple[float, float, float, float],
        physical_variance: Tuple[float, float, float, float],
    ) -> Tuple[float, float, float, float, float]:
        """Return the upstream stable arithmetic score and four components.

        Tuple order is spatial IoU, spatiotemporal IoU, weighted spatial IoU,
        and MSE. This is the one-view/one-scenario form of the reference
        ``IQTable.compute_scores_scenario_by_view`` calculation.
        """
        gen_spatial, gen_st, gen_weighted, gen_mse = generated
        var_spatial, var_st, var_weighted, var_mse = physical_variance
        eps = self.ratio_epsilon

        spatial = float(np.clip(gen_spatial / (var_spatial + eps), 0.0, 1.0))
        spatiotemporal = float(np.clip(gen_st / (var_st + eps), 0.0, 1.0))
        weighted = float(np.clip(gen_weighted / (var_weighted + eps), 0.0, 1.0))
        # code computes (generated / (variance + eps)) ** -1.
        mse = (
            1.0
            if gen_mse <= 0.0
            else float(np.clip((var_mse + eps) / gen_mse, 0.0, 1.0))
        )
        verified = round(float(np.mean((spatial, spatiotemporal, weighted, mse))) * 100.0, 2)
        return verified, spatial, spatiotemporal, weighted, mse

    def compute_reference_score(
        self, sample_path: Path, reference_path: Path
    ) -> Optional[float]:
        """ReferenceBasedModule hook: return the combined Physics-IQ score."""
        try:
            ref = self._video(reference_path, limit=self.max_frames)
            limit = len(ref.pts) if self.alignment == "strict" else 0
            result = self._compute(self._video(sample_path, limit=limit), ref, {})
        except (ValueError, OSError, cv2.error):
            return None
        return None if result is None else result[4]

    def _resolve_reference(self, sample: Sample) -> Optional[Path]:
        reference = getattr(sample, "reference_path", None)
        if reference is None:
            reference = self.config.get("reference_path")
        if reference is None:
            return None
        return reference if isinstance(reference, Path) else Path(reference)

    def _variance_path(self, sample):
        return sample.metadata.get("variance_reference_path") or self.config.get(
            "variance_reference_path"
        )

    def process(self, sample: Sample) -> Sample:
        key = str(sample.path)
        self._pairs.pop(key, None)
        diag = {}
        try:
            if sample.quality_metrics is not None:
                for field in self.metric_info:
                    if field in QualityMetrics.model_fields:
                        setattr(sample.quality_metrics, field, None)
            sample.metadata.pop("physics_iq_diagnostics", None)
            sample.metadata.get("sidecar_refs", {}).pop(self.name, None)
            reference = self._resolve_reference(sample)
            if reference is None or not sample.is_video:
                return sample
            ref = self._video(reference, sample.metadata.get("reference_start_time"), self.max_frames)
            limit = len(ref.pts) if self.alignment == "strict" else 0
            video = self._video(sample.path, sample.metadata.get("start_time"), limit)
            result = self._compute(video, ref, diag)
            if diag["status"] != "ok":
                self._warn(sample, diag["status"])
            if "st_star" in diag:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                q = sample.quality_metrics
                q.physics_iq_st_star = diag["st_star"]
                q.physics_iq_p00 = diag["p00"]
                q.physics_iq_ref_activity = diag["ref_activity"]
                q.physics_iq_valid_frames = diag["valid_frames"]
            if result is not None:
                (q.physics_iq_spatial_iou, q.physics_iq_spatiotemporal_iou,
                 q.physics_iq_weighted_spatial_iou, q.physics_iq_mse,
                 q.physics_iq_neutral_score) = result
                self._backend = "port"
                variance = self._variance_path(sample)
                if variance:
                    other = diag["variance_reference"] = {}
                    second = self._video(
                        Path(variance), sample.metadata.get("variance_reference_start_time"), limit
                    )
                    baseline = self._compute(second, ref, other)
                    if other["status"] != "ok":
                        self._warn(sample, other["status"], "variance reference")
                    if baseline is not None:
                        (q.physics_iq_verified_score, q.physics_iq_verified_spatial_score,
                         q.physics_iq_verified_spatiotemporal_score,
                         q.physics_iq_verified_weighted_spatial_score,
                         q.physics_iq_verified_mse_score) = self._compute_verified_scores(
                            result[:4], baseline[:4]
                        )
                        self._backend = "verified_port"
                        self._pairs[key] = (
                            (diag["st_star"], result[0], result[2], result[3]),
                            (other["st_star"], baseline[0], baseline[2], baseline[3]),
                        )
        except Exception as exc:
            diag.get("variance_reference", diag)["status"] = "unavailable"
            logger.warning("Physics-IQ failed for %s: %s", sample.path, exc)
        if diag:
            sample.metadata["physics_iq_diagnostics"] = diag
            if self.pipeline is not None:
                try:
                    self.pipeline.record_sidecar(sample, self.name, diag, coverage=diag.get("coverage"))
                except Exception as exc:
                    logger.warning("Physics-IQ sidecar failed for %s: %s", sample.path, exc)
        return sample

    @staticmethod
    def _warn(sample, status, role="candidate"):
        sample.validation_issues.append(ValidationIssue(
            severity=ValidationSeverity.WARNING,
            issue_type="physics_iq_temporal_alignment",
            message=f"Physics-IQ {role} temporal alignment failed ({status})",
        ))

    def post_process(self, all_samples):
        if self.pipeline is None:
            return
        keys = dict.fromkeys(str(sample.path) for sample in all_samples)
        pairs = [self._pairs[key] for key in keys if key in self._pairs]
        score = None
        payload = {}
        if not pairs:
            status = ("no_valid_pairs" if any(self._variance_path(s) for s in all_samples)
                      else "missing_variance_reference")
        else:
            a, b = np.mean(pairs, axis=0)
            if not np.isfinite([a, b]).all() or np.any(b[:3] <= 0):
                status = "degenerate_denominator"
                # Preserve non-finite observations without emitting invalid JSON.
                for name, values in (("mean_a", a), ("mean_b", b)):
                    payload[name] = [float(x) if np.isfinite(x) else str(x) for x in values]
                for sample in all_samples:
                    if str(sample.path) in self._pairs:
                        sample.metadata["physics_iq_diagnostics"].update(payload)
            else:
                status = "ok"
                score = 100 * float(np.clip(np.mean(a[:3] / b[:3]) - a[3] + b[3], 0, 1))
        self.pipeline.add_dataset_metric("physics_iq_star", score)
        self.pipeline.add_dataset_metric("physics_iq_star_valid_pairs", len(pairs))
        self.pipeline.add_dataset_metric("physics_iq_star_status", status)
        payload.update(status=status, valid_pairs=len(pairs), physics_iq_star=score)
        allowed = self.pipeline._module_allowed_provenance.get(
            id(self), self.pipeline._allowed_provenance
        )
        if "adapted" in allowed:
            self.pipeline.record_dataset_sidecar("physics_iq_star", payload)
