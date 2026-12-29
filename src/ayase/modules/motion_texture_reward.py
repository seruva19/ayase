"""Screen generated videos for motion and texture before lazy WMReward ranking.

The filter uses up to 80 frames at 16 fps. It averages adjacent grayscale
motion masks and measures retained Laplacian energy per tile, capped by the
conditioning image, last conditioning video frame or first generated frame.
Group-relative admission keeps at least half the candidates, including ties.
Only admitted peers compete on minimum prediction error. WMReward samples
up to 49 frames uniformly over the original clip, independently of the filter.
Use predictor_fn(sample) for a caller-owned scorer returning a scalar error.
"""

import logging
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from ayase.in_memory import is_in_memory_path
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

from .wmreward import MAX_FRAMES, WMRewardModule

logger = logging.getLogger(__name__)


def _energies(gray, grid):
    """Mean squared Laplacian per tile, including uneven edge tiles."""
    energy = cv2.Laplacian(gray, cv2.CV_64F) ** 2
    return np.array([
        tile.mean()
        for row in np.array_split(energy, min(grid, gray.shape[0]))
        for tile in np.array_split(row, min(grid, gray.shape[1]), axis=1)
    ])


class MotionTextureRewardModule(PipelineModule):
    name = "motion_texture_reward"
    description = "Motion and texture admission followed by minimum WMReward error"
    input_type = "vid"
    cohort_policy = "replay"
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    borrowed_config_keys = ("predictor_fn", "predictor")
    implementation_status = "implemented"
    implementation_notes = (
        "Two-phase candidate screening: 80-frame motion/texture group filter followed by "
        "lazy WMReward latent prediction error on admitted candidates."
    )
    implementation_review = (
        "Offline unit/contract tests and synthetic screening parity verified."
    )
    default_config = {
        "filter_frames": 80, "filter_fps": 16.0, "motion_threshold": 10,
        "texture_grid": 4, "task_type": "auto", "reference_path": None,
        "alpha": 0.24, "beta": 0.58, "tie_tolerance": 0.0,
        "tie_breaker": "candidate_order", "expected_candidates": None,
        "predictor_fn": None, "predictor": None, "device": "auto", "checkpoint_path": None,
    }
    metric_info = {
        "mtr_motion_fraction": "Mean fraction of moving pixels between sampled frames",
        "mtr_motion_ratio": "Motion relative to the positive group median",
        "mtr_texture_preservation": "Fraction of reference texture energy retained per tile",
        "mtr_deficit": "Maximum motion or texture shortfall (lower is better)",
        "mtr_admitted": "Candidate admitted by the group filter (1 or 0)",
        "mtr_selected": "Selected candidate (1 or 0, unset for a singleton)",
        **WMRewardModule.metric_info,
    }
    metric_groups = dict.fromkeys(metric_info, "temporal")
    provenance = dict.fromkeys(metric_info, "adapted")
    sources = dict.fromkeys(metric_info, "Motion-Texture Reward https://arxiv.org/abs/2612.04640")
    sources.update(WMRewardModule.sources)
    deviations = dict.fromkeys(
        metric_info, "Positive-only motion median, explicit static and tie rules, "
        "and a separate 49-frame WMReward window for admitted candidates."
    )

    def __init__(self, config=None):
        super().__init__(config)
        self._wm = None

    def _media(self, path):
        if not is_in_memory_path(path):
            return None
        media = self.pipeline._memory_input(path) if self.pipeline else None
        if media is None:
            raise ValueError("RGB buffer unavailable")
        return media

    def _frames(self, path):
        media = self._media(path)
        target = float(self.config["filter_fps"])
        limit = int(self.config["filter_frames"])
        if target <= 0 or limit < 1:
            raise ValueError("Invalid filter window")
        cap = None if media else cv2.VideoCapture(str(path))
        try:
            fps = media.fps if media else cap.get(cv2.CAP_PROP_FPS)
            timestamps = media.timestamps if media else None
            i = count = 0
            next_time = 0.0
            while count < limit:
                if media:
                    if i >= media.num_frames:
                        break
                    frame = media.frames[i]
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                time = timestamps[i] - timestamps[0] if timestamps else i / (fps or target)
                i += 1
                if time + 1e-9 < next_time:
                    continue
                yield cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY if media else cv2.COLOR_BGR2GRAY)
                count += 1
                next_time = (math.floor(max(time, next_time) * target + 1e-9) + 1) / target
        finally:
            if cap is not None:
                cap.release()

    def _reference(self, sample, first):
        task = self.config["task_type"]
        for kind, key, extensions in (
            ("i2v", "condition_image_path", IMAGE_EXTENSIONS),
            ("v2v", "condition_video_path", VIDEO_EXTENSIONS),
        ):
            if task not in ("auto", kind):
                continue
            for source in (sample.metadata.get(key), sample.reference_path,
                           self.config["reference_path"]):
                if not source:
                    continue
                path = Path(source)
                media = self._media(path)
                if media:
                    if media.is_video != (kind == "v2v"):
                        continue
                    rgb = media.frames[-1] if media.is_video else media.frames
                    return kind, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if path.suffix.lower() not in extensions:
                    continue
                if kind == "i2v":
                    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                else:
                    cap = cv2.VideoCapture(str(path))
                    image = None
                    try:
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    finally:
                        cap.release()
                if image is not None:
                    return kind, image
        if task in ("auto", "t2v"):
            return "t2v", first
        raise ValueError(f"No usable condition for task {task}")

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        try:
            prior = sample.metadata.pop("mtr", None) or {}
            sample.metadata.get("sidecar_refs", {}).pop(self.name, None)
            qm = sample.quality_metrics or QualityMetrics()
            if prior.get("_scored_lpr"):
                qm.latent_prediction_reward = None
            for field in self.metric_info:
                if field.startswith("mtr_"):
                    setattr(qm, field, None)
            previous = None
            motion = texture = 0.0
            count = 0
            grid = int(self.config["texture_grid"])
            for gray in self._frames(sample.path):
                if previous is None:
                    task, ref = self._reference(sample, gray)
                    if ref.shape != gray.shape:
                        ref = cv2.resize(ref, gray.shape[::-1], interpolation=cv2.INTER_AREA)
                    energies = _energies(ref, grid)
                    total = float(energies.sum())
                else:
                    diff = cv2.absdiff(gray, previous)
                    motion += float(np.mean(diff > self.config["motion_threshold"]))
                if total > 1e-12:
                    texture += float(np.minimum(energies, _energies(gray, grid)).sum()) / total
                previous = gray
                count += 1
            if count:
                qm.mtr_motion_fraction = motion / max(1, count - 1)
                qm.mtr_texture_preservation = texture / count
                sample.quality_metrics = qm
                sample.metadata["mtr"] = dict(task_type=task, frames_used=count,
                                              zero_reference_texture=total <= 1e-12)
        except Exception as exc:
            logger.warning("Motion-texture filter failed for %s: %s", sample.path, exc)
        return sample

    def _predictor(self):
        scorer = self.config["predictor_fn"]
        if scorer is None:
            scorer = self.config["predictor"]
        if scorer is None:
            if self.test_mode:
                return None
            if self._wm is None:
                self._wm = WMRewardModule(self.config)
            scorer = self._wm
        if isinstance(scorer, WMRewardModule):
            if not scorer._mounted and not self.test_mode:
                scorer.on_mount()
            if not scorer.available and "score" not in vars(scorer):
                return None

            def predict(sample):
                media = self._media(sample.path)
                return scorer.score(sample, frames=media.frames if media else None)
            return predict
        return scorer if callable(scorer) else scorer.score

    def post_process(self, all_samples):
        groups = defaultdict(list)
        for sample in all_samples:
            qm = sample.quality_metrics
            if qm and qm.mtr_motion_fraction is not None and qm.mtr_texture_preservation is not None:
                meta = sample.metadata
                groups[meta.get("group_id") or meta.get("condition") or "default"].append(sample)
        for group_id, rows in groups.items():
            self.select_group(rows, group_id=group_id)

    def select_group(self, rows, *, group_id=None, expected_candidates=None):
        """Finalize one ordered group of screened samples and return its winner, if any."""
        if not rows:
            return None
        cfg = self.config
        meta = rows[0].metadata
        if expected_candidates is None:
            expected_candidates = meta.get("expected_candidates")
        if expected_candidates is None:
            expected_candidates = cfg["expected_candidates"]
        n = len(rows)
        expected = n if expected_candidates is None else expected_candidates
        ids = [str(s.metadata.get("candidate_id", i)) for i, s in enumerate(rows)]
        metrics = [s.quality_metrics for s in rows]
        positive = [q.mtr_motion_fraction for q in metrics if q.mtr_motion_fraction > 0]
        middle = median(positive) if positive else 1.0
        for q in metrics:
            q.mtr_motion_ratio = q.mtr_motion_fraction / middle
            q.mtr_deficit = max(cfg["alpha"] - q.mtr_motion_ratio,
                                cfg["beta"] - q.mtr_texture_preservation)
        k = math.ceil(n / 2)
        d_k = sorted(q.mtr_deficit for q in metrics)[k - 1]
        threshold = max(0.0, d_k)
        scores = {}
        errors = {}
        calls = 0
        winner = None
        for sample, q in zip(rows, metrics):
            q.mtr_admitted = float(q.mtr_deficit <= threshold)
            q.mtr_selected = None if n == 1 else 0.0
            if sample.metadata.get("mtr", {}).pop("_scored_lpr", False):
                q.latent_prediction_reward = None
        try:
            predictor = self._predictor() if n > 1 else None
        except Exception as exc:
            errors["setup"] = type(exc).__name__
            predictor = None
        statuses = []
        for i, q in enumerate(metrics):
            if not q.mtr_admitted:
                statuses.append("rejected")
            elif predictor is None:
                statuses.append("singleton_no_selection" if n == 1 else "predictor_unavailable")
            else:
                calls += 1
                try:
                    score = float(predictor(rows[i]))
                    if not math.isfinite(score):
                        raise ValueError("Non-finite score")
                    scores[i] = score
                    if q.latent_prediction_reward is None:
                        q.latent_prediction_reward = score
                        rows[i].metadata.setdefault("mtr", {})["_scored_lpr"] = True
                    statuses.append("scored")
                except Exception as exc:
                    errors[ids[i]] = type(exc).__name__
                    statuses.append("predictor_failed")
        if n == 1:
            status = "singleton_no_selection"
        elif not scores:
            status = "predictor_failed" if calls else "predictor_unavailable"
        else:
            best = min(scores.values())
            tolerance = max(0.0, cfg["tie_tolerance"])
            tied = [i for i, score in scores.items() if score <= best + tolerance]
            if len(tied) > 1 and cfg["tie_breaker"] == "tie":
                status = "tie"
            else:
                winner = tied[0]
                metrics[winner].mtr_selected = 1.0
                status = "selected"
        common = dict(
            group_id=group_id or meta.get("group_id") or meta.get("condition") or "default",
            candidate_ids=ids, expected_candidates=expected, incomplete_group=n != expected,
            median_motion=middle, k=k, d_k=d_k, relax_threshold=threshold,
            degenerate_static_group=not positive, singleton_no_selection=n == 1,
            predictor_calls=calls, candidate_savings_ratio=1 - calls / n,
            filter_frames=cfg["filter_frames"], filter_fps=cfg["filter_fps"],
            predictor_max_frames=MAX_FRAMES, predictor_errors=errors,
            admitted_ids=[ids[i] for i, q in enumerate(metrics) if q.mtr_admitted],
            tie_breaker=cfg["tie_breaker"], tie_tolerance=cfg["tie_tolerance"],
            selection_status=status, winner_id=ids[winner] if winner is not None else None,
        )
        for i, sample in enumerate(rows):
            diag = sample.metadata.setdefault("mtr", {})
            diag.setdefault("zero_reference_texture", False)
            diag.update(common, candidate_status=statuses[i], candidate_id=ids[i])
            diag.update({field: getattr(metrics[i], field) for field in self.metric_info})
            if self.pipeline:
                self.pipeline.record_sidecar(sample, self.name, diag)
        return rows[winner] if winner is not None else None

    def reset_cohort(self):
        # Admission state lives only on the current rows. Keep the mounted model.
        if self._wm is not None:
            self._wm.reset_cohort()

    def teardown(self):
        if self._wm is not None:
            self._wm.on_dispose()
            self._wm = None
