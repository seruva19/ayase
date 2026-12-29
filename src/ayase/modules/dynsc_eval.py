"""DynSC-Eval dynamic subject consistency adaptation (SAM 2.1 + DINOv2/DINOv3).

Measures object-level local continuity and global identity preservation over
dynamic subject sets (subjects entering mid-video, exiting/re-appearing,
undergoing occlusion, or swapping/morphing locally against a stable background),
inspired by *Towards Subject Consistency over Dynamic Subject Sets in Video
Generation* (arXiv:2610.01052).

Because an official reproducible upstream package has not been verified, this
module explicitly declares ``provenance = "adapted"`` across all six outputs
and sidecar records.

Outputs (all lower=better, ``None`` when no valid tracks exist):
- ``dynsc_break_track_ratio`` — Spike Rate (SR): fraction of valid tracks with
  at least one discrete identity break event (0-1).
- ``dynsc_events_per_100s`` — Event Rate (ER): discrete break events per 100
  valid track-seconds (>= 0).
- ``dynsc_adjacent_distance`` — Mean Adjacent Drift (MAD): mean cosine distance
  between consecutive temporally smoothed observations along valid tracks (0-2).
- ``dynsc_endpoint_drift`` — Endpoint Drift (ED): mean cosine distance between
  each track's reference anchor and its final visible observation (0-2).
- ``dynsc_mean_deviation`` — Mean Reference Drift (MRD): mean cosine distance
  from each track's reference anchor across valid observations (0-2).
- ``dynsc_max_deviation`` — Worst-frame Drift (WFD): mean worst-frame cosine
  distance from each track's reference anchor (0-2).

Full per-track trajectories, visibility spans, gaps, break/uncertain event
timestamps, mask memory statistics, and per-stage timings are stored in sidecar
``dynsc_eval.jsonl`` (schema v1).
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ayase.in_memory import is_in_memory_path
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

DYNSC_PAPER_URL = "https://arxiv.org/abs/2610.01052"
DYNSC_SIDECAR_SCHEMA_VERSION = 1

ENCODER_VARIANTS: Dict[str, Dict[str, Any]] = {
    "dinov2_vitl14": {
        "model_id": "facebook/dinov2-large",
        "gated": False,
        "calibration_tag": "dinov2_vitl14_v1",
        "notes": "Open default adaptation encoder (DINOv2 ViT-L/14)",
    },
    "dinov2_vitb14": {
        "model_id": "facebook/dinov2-base",
        "gated": False,
        "calibration_tag": "dinov2_vitb14_v1",
        "notes": "Lighter open adaptation encoder (DINOv2 ViT-B/14)",
    },
    "dinov3_vitl16": {
        "model_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "gated": True,
        "calibration_tag": "dinov3_vitl16_v1",
        "notes": "Paper encoder (requires HuggingFace access approval / HF_TOKEN)",
    },
}

DEFAULT_SUBJECT_PROMPT = "person . animal . vehicle . object"
DEFAULT_BG_FILL: Tuple[int, int, int] = (124, 116, 104)

_DYNSC_FIELDS: Tuple[str, ...] = (
    "dynsc_break_track_ratio",
    "dynsc_events_per_100s",
    "dynsc_adjacent_distance",
    "dynsc_endpoint_drift",
    "dynsc_mean_deviation",
    "dynsc_max_deviation",
)


@dataclass
class PackedMask:
    """Bit-packed 2D boolean mask (8x smaller than unpacked bool arrays)."""

    shape: Tuple[int, int]
    packed: bytes
    area: int
    bbox_xyxy: Tuple[int, int, int, int]

    @property
    def packed_bytes(self) -> int:
        return len(self.packed)

    @property
    def unpacked_bytes(self) -> int:
        return int(self.shape[0] * self.shape[1])

    def unpack(self) -> np.ndarray:
        h, w = self.shape
        total = h * w
        if total == 0:
            return np.zeros((h, w), dtype=bool)
        bits = np.unpackbits(np.frombuffer(self.packed, dtype=np.uint8))[:total]
        return bits.reshape((h, w)).astype(bool)


def pack_mask(mask: np.ndarray) -> PackedMask:
    """Pack a 2D boolean mask into a compact :class:`PackedMask`."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    h, w = arr.shape
    ys, xs = np.nonzero(arr)
    area = int(ys.size)
    if area == 0:
        bbox = (0, 0, 0, 0)
    else:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    packed = np.packbits(arr.ravel()).tobytes()
    return PackedMask(shape=(h, w), packed=packed, area=area, bbox_xyxy=bbox)


@dataclass
class TrackObservation:
    """Single visible observation of a tracked subject on one sampled frame."""

    frame_idx: int
    timestamp_sec: float
    bbox_xyxy: Tuple[int, int, int, int]
    mask: Optional[PackedMask] = None
    mask_area: int = 0
    detection_score: float = 1.0


@dataclass
class SubjectTrack:
    """Sequence of visible observations belonging to one tracked subject."""

    track_id: int
    label: str = "subject"
    observations: List[TrackObservation] = field(default_factory=list)
    reid_merges: List[Dict[str, Any]] = field(default_factory=list)


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float32)
    if arr_f.ndim == 1:
        norm = float(np.linalg.norm(arr_f))
        return arr_f / norm if norm > 1e-12 else arr_f
    norms = np.linalg.norm(arr_f, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return arr_f / safe


def _cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    dot = float(np.dot(u, v))
    return float(min(2.0, max(0.0, 1.0 - dot)))


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter / union) if union > 0 else 0.0


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def nms_boxes_xyxy(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    phrases: Sequence[str],
    iou_threshold: float = 0.6,
) -> Tuple[List[Tuple[float, float, float, float]], List[float], List[str]]:
    """Greedy class-agnostic NMS to remove duplicate open-vocab boxes."""
    if not boxes:
        return [], [], []
    order = sorted(range(len(boxes)), key=lambda i: float(scores[i]), reverse=True)
    kept: List[int] = []
    for idx in order:
        box = boxes[idx]
        if all(_box_iou_xyxy(box, boxes[k]) < iou_threshold for k in kept):
            kept.append(idx)
    return (
        [tuple(float(c) for c in boxes[i]) for i in kept],  # type: ignore[misc]
        [float(scores[i]) for i in kept],
        [str(phrases[i]) if i < len(phrases) else "subject" for i in kept],
    )


def extract_subject_crop(
    frame_rgb: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    mask_bool: Optional[np.ndarray] = None,
    *,
    padding_ratio: float = 0.10,
    mask_background: bool = True,
    bg_fill: Tuple[int, int, int] = DEFAULT_BG_FILL,
) -> np.ndarray:
    """Extract a padded RGB crop for one tracked object, optionally masking background."""
    h, w = frame_rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))

    bw = x1 - x0
    bh = y1 - y0
    pad_x = int(round(bw * max(0.0, float(padding_ratio))))
    pad_y = int(round(bh * max(0.0, float(padding_ratio))))
    px0 = max(0, x0 - pad_x)
    py0 = max(0, y0 - pad_y)
    px1 = min(w, x1 + pad_x)
    py1 = min(h, y1 + pad_y)

    crop = np.ascontiguousarray(frame_rgb[py0:py1, px0:px1], dtype=np.uint8).copy()
    if mask_background and mask_bool is not None:
        sub_mask = np.asarray(mask_bool[py0:py1, px0:px1], dtype=bool)
        if sub_mask.shape[:2] == crop.shape[:2] and sub_mask.any():
            crop[~sub_mask] = np.asarray(bg_fill, dtype=np.uint8)
    return crop


def smooth_track_embeddings(
    embeddings: np.ndarray,
    frame_indices: Sequence[int],
    *,
    smoothing_window: int = 3,
    max_gap_frames: int = 8,
) -> np.ndarray:
    """Apply segment-aware temporal moving-average smoothing on unit embeddings.

    Never averages across visibility gaps larger than ``max_gap_frames`` so
    long exits do not bleed across separate appearances.
    """
    normed = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
    n = len(normed)
    if n == 0:
        return normed
    w = max(1, int(smoothing_window))
    if w == 1 or n == 1:
        return normed

    # Partition observations into contiguous visibility segments.
    segments: List[Tuple[int, int]] = []
    seg_start = 0
    for i in range(1, n):
        gap = int(frame_indices[i]) - int(frame_indices[i - 1]) - 1
        if gap > max_gap_frames:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, n))

    radius = w // 2
    out = np.empty_like(normed)
    for s0, s1 in segments:
        for i in range(s0, s1):
            lo = max(s0, i - radius)
            hi = min(s1, i + radius + 1)
            mean_vec = normed[lo:hi].mean(axis=0)
            out[i] = _l2_normalize_rows(mean_vec)
    return out


def merge_reidentified_tracks(
    tracks: Sequence[SubjectTrack],
    embeddings_by_track: Dict[int, np.ndarray],
    *,
    reid_max_gap_frames: int = 40,
    reid_cosine_threshold: float = 0.18,
    tail_head_k: int = 3,
) -> Tuple[List[SubjectTrack], Dict[int, np.ndarray]]:
    """Merge non-overlapping tracks that match by appearance after an exit/re-entry."""
    ordered = sorted(
        [t for t in tracks if t.observations],
        key=lambda t: (t.observations[0].frame_idx, t.track_id),
    )
    if len(ordered) <= 1:
        return list(ordered), dict(embeddings_by_track)

    merged_tracks: List[SubjectTrack] = []
    merged_embs: Dict[int, np.ndarray] = {}

    for cand in ordered:
        cand_obs = sorted(cand.observations, key=lambda o: o.frame_idx)
        cand_emb = _l2_normalize_rows(embeddings_by_track[cand.track_id])
        cand_first = cand_obs[0].frame_idx
        k_head = min(tail_head_k, len(cand_emb))
        cand_head_vec = _l2_normalize_rows(cand_emb[:k_head].mean(axis=0))

        best_idx: Optional[int] = None
        best_dist = float("inf")

        for idx, prev in enumerate(merged_tracks):
            prev_last = prev.observations[-1].frame_idx
            gap = cand_first - prev_last - 1
            if gap < 0 or gap > reid_max_gap_frames:
                continue
            prev_emb = merged_embs[prev.track_id]
            k_tail = min(tail_head_k, len(prev_emb))
            prev_tail_vec = _l2_normalize_rows(prev_emb[-k_tail:].mean(axis=0))
            dist = _cosine_distance(prev_tail_vec, cand_head_vec)
            if dist <= reid_cosine_threshold and dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx is not None:
            target = merged_tracks[best_idx]
            prev_last = target.observations[-1].frame_idx
            target.reid_merges.append(
                {
                    "merged_track_id": cand.track_id,
                    "from_frame": prev_last,
                    "to_frame": cand_first,
                    "gap_frames": int(cand_first - prev_last - 1),
                    "cosine_distance": round(float(best_dist), 6),
                }
            )
            target.observations.extend(cand_obs)
            merged_embs[target.track_id] = np.concatenate(
                [merged_embs[target.track_id], cand_emb], axis=0
            )
        else:
            clone = SubjectTrack(
                track_id=cand.track_id,
                label=cand.label,
                observations=list(cand_obs),
                reid_merges=list(cand.reid_merges),
            )
            merged_tracks.append(clone)
            merged_embs[clone.track_id] = cand_emb

    return merged_tracks, merged_embs


def evaluate_tracks(
    tracks: Sequence[SubjectTrack],
    embeddings_by_track: Dict[int, np.ndarray],
    *,
    effective_fps: float,
    min_track_frames: int = 4,
    min_track_duration_sec: float = 0.0,
    smoothing_window: int = 3,
    max_gap_frames: int = 8,
    break_threshold: float = 0.25,
    uncertain_threshold_ratio: float = 0.8,
    event_cooldown_frames: int = 2,
    boundary_trim_frames: int = 0,
    reference_frames: int = 1,
) -> Dict[str, Any]:
    """Compute DynSC-Eval local and global consistency metrics across tracks.

    Returns a dict with ``status`` (``"ok"`` or ``"not_applicable"``),
    ``metrics`` (6 scalar fields, all ``None`` when ``not_applicable``),
    ``tracks`` (per-track diagnostics), ``events``, ``uncertain_events``, and
    ``summary``.
    """
    eff_fps = float(effective_fps) if (effective_fps and effective_fps > 0) else 1.0
    uncertain_thr = float(break_threshold) * float(
        min(1.0, max(0.0, uncertain_threshold_ratio))
    )
    trim = max(0, int(boundary_trim_frames))
    ref_k = max(1, int(reference_frames))
    cooldown = max(1, int(event_cooldown_frames))

    track_reports: List[Dict[str, Any]] = []
    all_events: List[Dict[str, Any]] = []
    all_uncertain: List[Dict[str, Any]] = []

    valid_break_flags: List[bool] = []
    valid_durations_sec: List[float] = []
    valid_event_counts: List[int] = []
    valid_adj_means: List[float] = []
    valid_ed: List[float] = []
    valid_mrd: List[float] = []
    valid_wfd: List[float] = []

    for track in sorted(tracks, key=lambda t: t.track_id):
        obs_sorted = sorted(track.observations, key=lambda o: o.frame_idx)
        raw_emb = embeddings_by_track.get(track.track_id)
        if raw_emb is None or len(obs_sorted) == 0:
            track_reports.append(
                {
                    "track_id": track.track_id,
                    "label": track.label,
                    "valid": False,
                    "invalid_reason": "empty_observations",
                    "num_observations": 0,
                    "visible_duration_sec": 0.0,
                }
            )
            continue

        if len(raw_emb) != len(obs_sorted):
            raise ValueError(
                f"Track {track.track_id}: observations ({len(obs_sorted)}) != "
                f"embeddings ({len(raw_emb)})"
            )

        if trim > 0 and len(obs_sorted) > 2 * trim:
            obs_eval = obs_sorted[trim:-trim]
            emb_eval = raw_emb[trim:-trim]
        else:
            obs_eval = obs_sorted
            emb_eval = raw_emb

        n_obs = len(obs_eval)
        visible_duration_sec = float(n_obs / eff_fps)
        frame_indices = [o.frame_idx for o in obs_eval]
        timestamps = [float(o.timestamp_sec) for o in obs_eval]

        gaps: List[Dict[str, Any]] = []
        for i in range(1, n_obs):
            gap = frame_indices[i] - frame_indices[i - 1] - 1
            if gap > 0:
                gaps.append(
                    {
                        "from_frame": frame_indices[i - 1],
                        "to_frame": frame_indices[i],
                        "gap_frames": int(gap),
                        "gap_sec": round(float(gap / eff_fps), 4),
                        "exceeds_max_gap": bool(gap > max_gap_frames),
                    }
                )

        if n_obs < min_track_frames:
            track_reports.append(
                {
                    "track_id": track.track_id,
                    "label": track.label,
                    "valid": False,
                    "invalid_reason": f"too_few_observations<{min_track_frames}",
                    "first_frame": frame_indices[0],
                    "last_frame": frame_indices[-1],
                    "first_time_sec": round(timestamps[0], 4),
                    "last_time_sec": round(timestamps[-1], 4),
                    "num_observations": n_obs,
                    "visible_duration_sec": round(visible_duration_sec, 4),
                    "gaps": gaps,
                    "reid_merges": list(track.reid_merges),
                }
            )
            continue

        if visible_duration_sec + 1e-9 < min_track_duration_sec:
            track_reports.append(
                {
                    "track_id": track.track_id,
                    "label": track.label,
                    "valid": False,
                    "invalid_reason": f"too_short_duration<{min_track_duration_sec}",
                    "first_frame": frame_indices[0],
                    "last_frame": frame_indices[-1],
                    "first_time_sec": round(timestamps[0], 4),
                    "last_time_sec": round(timestamps[-1], 4),
                    "num_observations": n_obs,
                    "visible_duration_sec": round(visible_duration_sec, 4),
                    "gaps": gaps,
                    "reid_merges": list(track.reid_merges),
                }
            )
            continue

        raw_normed = _l2_normalize_rows(np.asarray(emb_eval, dtype=np.float32))
        smoothed = smooth_track_embeddings(
            raw_normed,
            frame_indices,
            smoothing_window=smoothing_window,
            max_gap_frames=max_gap_frames,
        )

        # Segment bounds so causal/anti-causal break windows never cross large gaps.
        seg_bounds: List[Tuple[int, int]] = []
        seg_start = 0
        for i in range(1, n_obs):
            if (frame_indices[i] - frame_indices[i - 1] - 1) > max_gap_frames:
                seg_bounds.append((seg_start, i))
                seg_start = i
        seg_bounds.append((seg_start, n_obs))
        seg_for_idx: List[Tuple[int, int]] = [(0, n_obs)] * n_obs
        for s0, s1 in seg_bounds:
            for k in range(s0, s1):
                seg_for_idx[k] = (s0, s1)

        half_w = max(1, (max(1, int(smoothing_window)) + 1) // 2)

        # Local continuity: consecutive visible transitions within max_gap_frames.
        # Adjacent distance uses smoothed embeddings; break detection compares
        # non-overlapping pre/post windows inside the same visibility segment so
        # smoothing suppresses single-frame jitter without smearing sharp swaps.
        adj_dists: List[float] = []
        track_events: List[Dict[str, Any]] = []
        track_uncertain: List[Dict[str, Any]] = []

        for i in range(1, n_obs):
            gap = frame_indices[i] - frame_indices[i - 1] - 1
            if gap > max_gap_frames:
                continue
            d_adj = _cosine_distance(smoothed[i - 1], smoothed[i])
            adj_dists.append(d_adj)

            s0, s1 = seg_for_idx[i]
            pre_lo = max(s0, i - half_w)
            post_hi = min(s1, i + half_w)
            pre_vec = _l2_normalize_rows(raw_normed[pre_lo:i].mean(axis=0))
            post_vec = _l2_normalize_rows(raw_normed[i:post_hi].mean(axis=0))
            d_step = _cosine_distance(pre_vec, post_vec)

            if d_step >= break_threshold:
                if (
                    track_events
                    and (frame_indices[i] - track_events[-1]["end_frame"]) <= cooldown
                ):
                    ev = track_events[-1]
                    ev["end_frame"] = frame_indices[i]
                    ev["end_time_sec"] = round(timestamps[i], 4)
                    if d_step > ev["peak_distance"]:
                        ev["peak_distance"] = round(float(d_step), 6)
                        ev["peak_frame"] = frame_indices[i]
                        ev["timestamp_sec"] = round(timestamps[i], 4)
                else:
                    track_events.append(
                        {
                            "track_id": track.track_id,
                            "label": track.label,
                            "start_frame": frame_indices[i - 1],
                            "end_frame": frame_indices[i],
                            "peak_frame": frame_indices[i],
                            "timestamp_sec": round(timestamps[i], 4),
                            "end_time_sec": round(timestamps[i], 4),
                            "peak_distance": round(float(d_step), 6),
                            "gap_frames": int(gap),
                        }
                    )
            elif d_step >= uncertain_thr:
                track_uncertain.append(
                    {
                        "track_id": track.track_id,
                        "label": track.label,
                        "frame_idx": frame_indices[i],
                        "timestamp_sec": round(timestamps[i], 4),
                        "distance": round(float(d_step), 6),
                        "gap_frames": int(gap),
                    }
                )

        if not adj_dists:
            track_reports.append(
                {
                    "track_id": track.track_id,
                    "label": track.label,
                    "valid": False,
                    "invalid_reason": "no_local_transitions_within_max_gap",
                    "first_frame": frame_indices[0],
                    "last_frame": frame_indices[-1],
                    "first_time_sec": round(timestamps[0], 4),
                    "last_time_sec": round(timestamps[-1], 4),
                    "num_observations": n_obs,
                    "visible_duration_sec": round(visible_duration_sec, 4),
                    "gaps": gaps,
                    "reid_merges": list(track.reid_merges),
                }
            )
            continue

        # Global drift against initial reference anchor.
        k_actual = min(ref_k, n_obs)
        ref_vec = _l2_normalize_rows(smoothed[:k_actual].mean(axis=0))
        ref_dists = [_cosine_distance(ref_vec, smoothed[i]) for i in range(n_obs)]
        # Exclude exact self-comparison at index 0 when reference_frames == 1?
        # Keep all observations (indices 1..n_obs-1 for deviations from initial anchor)
        # so a constant track has MRD=0, WFD=0, ED=0 and a 100%-swapped tail isn't diluted
        # by self-distance 0 at t=0.
        post_ref_dists = ref_dists[1:] if (k_actual == 1 and n_obs > 1) else ref_dists

        ed = float(ref_dists[-1])
        mrd = float(sum(post_ref_dists) / len(post_ref_dists))
        wfd = float(max(post_ref_dists))
        mad = float(sum(adj_dists) / len(adj_dists))

        valid_break_flags.append(len(track_events) > 0)
        valid_durations_sec.append(visible_duration_sec)
        valid_event_counts.append(len(track_events))
        valid_adj_means.append(mad)
        valid_ed.append(ed)
        valid_mrd.append(mrd)
        valid_wfd.append(wfd)
        all_events.extend(track_events)
        all_uncertain.extend(track_uncertain)

        track_reports.append(
            {
                "track_id": track.track_id,
                "label": track.label,
                "valid": True,
                "invalid_reason": None,
                "first_frame": frame_indices[0],
                "last_frame": frame_indices[-1],
                "first_time_sec": round(timestamps[0], 4),
                "last_time_sec": round(timestamps[-1], 4),
                "num_observations": n_obs,
                "visible_duration_sec": round(visible_duration_sec, 4),
                "num_local_transitions": len(adj_dists),
                "gaps": gaps,
                "reid_merges": list(track.reid_merges),
                "num_break_events": len(track_events),
                "break_events": track_events,
                "uncertain_events": track_uncertain,
                "adjacent_distance": round(mad, 6),
                "endpoint_drift": round(ed, 6),
                "mean_deviation": round(mrd, 6),
                "max_deviation": round(wfd, 6),
            }
        )

    num_tracks_total = len(track_reports)
    num_valid_tracks = len(valid_break_flags)
    total_visible_duration_sec = float(sum(valid_durations_sec))
    total_events = int(sum(valid_event_counts))

    all_events.sort(key=lambda e: (e["timestamp_sec"], e["track_id"]))
    all_uncertain.sort(key=lambda e: (e["timestamp_sec"], e["track_id"]))

    if num_valid_tracks == 0 or total_visible_duration_sec <= 0.0:
        metrics: Dict[str, Optional[float]] = {k: None for k in _DYNSC_FIELDS}
        return {
            "status": "not_applicable",
            "reason": "no_valid_tracks",
            "metrics": metrics,
            "summary": {
                "num_tracks_total": num_tracks_total,
                "num_valid_tracks": 0,
                "valid_track_ratio": 0.0,
                "total_visible_duration_sec": 0.0,
                "total_break_events": 0,
                "total_uncertain_events": 0,
            },
            "tracks": track_reports,
            "events": [],
            "uncertain_events": [],
        }

    sr = float(sum(1 for flag in valid_break_flags if flag) / num_valid_tracks)
    er = float(100.0 * total_events / total_visible_duration_sec)
    mad_agg = float(sum(valid_adj_means) / len(valid_adj_means))
    ed_agg = float(sum(valid_ed) / len(valid_ed))
    mrd_agg = float(sum(valid_mrd) / len(valid_mrd))
    wfd_agg = float(sum(valid_wfd) / len(valid_wfd))

    metrics = {
        "dynsc_break_track_ratio": sr,
        "dynsc_events_per_100s": er,
        "dynsc_adjacent_distance": mad_agg,
        "dynsc_endpoint_drift": ed_agg,
        "dynsc_mean_deviation": mrd_agg,
        "dynsc_max_deviation": wfd_agg,
    }
    return {
        "status": "ok",
        "reason": None,
        "metrics": metrics,
        "summary": {
            "num_tracks_total": num_tracks_total,
            "num_valid_tracks": num_valid_tracks,
            "valid_track_ratio": round(
                float(num_valid_tracks / max(1, num_tracks_total)), 6
            ),
            "total_visible_duration_sec": round(total_visible_duration_sec, 4),
            "total_break_events": total_events,
            "total_uncertain_events": len(all_uncertain),
        },
        "tracks": track_reports,
        "events": all_events,
        "uncertain_events": all_uncertain,
    }


def _resolve_precision(requested: str, device: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    req = str(requested or "auto").lower()
    if req not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported DynSC-Eval dtype: {requested!r}")
    if not str(device).startswith("cuda"):
        return ("float32" if req == "auto" else req), None
    try:
        import torch

        cap = torch.cuda.get_device_capability(torch.device(device))
    except Exception:
        cap = None
    if req == "auto":
        if cap is not None and cap[0] < 8:
            return "float16", cap
        return "bfloat16", cap
    return req, cap


def _extract_caption_nouns(caption: str) -> Optional[str]:
    if not caption or not caption.strip():
        return None
    matches = re.findall(
        r"\b(?:a|an|the)\s+((?:[a-zA-Z-]+\s){0,2}[a-zA-Z-]+)\b",
        caption.lower(),
    )
    cleaned: List[str] = []
    seen = set()
    stop = {"video", "scene", "clip", "frame", "background", "foreground", "camera", "shot"}
    for m in matches:
        phrase = m.strip()
        words = [w for w in phrase.split() if w not in stop]
        if not words:
            continue
        cand = " ".join(words)
        if cand not in seen:
            seen.add(cand)
            cleaned.append(cand)
    if not cleaned:
        return None
    return " . ".join(cleaned[:6])


class DynSCEvalModule(PipelineModule):
    """Dynamic subject consistency evaluator using SAM 2.1 tracks + batched DINO features."""

    name = "dynsc_eval"
    description = (
        "Dynamic subject consistency over multi-object SAM 2.1 trajectories "
        "with batched DINOv2/DINOv3 features (adapted from DynSC-Eval)"
    )
    input_type = "video"
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    borrowed_config_keys = ("tracker", "tracker_fn", "encoder", "encoder_fn")
    implementation_status = "implemented"
    provenance = "adapted"
    metric_groups = {field: "temporal" for field in _DYNSC_FIELDS}
    metric_info = {
        "dynsc_break_track_ratio": (
            "DynSC-Eval Spike Rate (SR): fraction of valid tracks with >=1 break event (0-1, lower=better)"
        ),
        "dynsc_events_per_100s": (
            "DynSC-Eval Event Rate (ER): identity break events per 100 valid track-seconds (lower=better)"
        ),
        "dynsc_adjacent_distance": (
            "DynSC-Eval Mean Adjacent Drift (MAD): mean adjacent smoothed cosine distance (0-2, lower=better)"
        ),
        "dynsc_endpoint_drift": (
            "DynSC-Eval Endpoint Drift (ED): mean first-to-last cosine drift per valid track (0-2, lower=better)"
        ),
        "dynsc_mean_deviation": (
            "DynSC-Eval Mean Reference Drift (MRD): mean cosine deviation from track reference (0-2, lower=better)"
        ),
        "dynsc_max_deviation": (
            "DynSC-Eval Worst-frame Drift (WFD): mean worst-frame cosine deviation from track reference (0-2, lower=better)"
        ),
    }
    sources = {
        field: f"DynSC-Eval (arXiv:2610.01052) — {DYNSC_PAPER_URL}"
        for field in _DYNSC_FIELDS
    }
    deviations = {
        field: (
            "Adapted protocol using vendored GroundingDINO SwinB + SAM 2.1 Hiera-L "
            "and versioned DINOv2/DINOv3 encoder; official upstream DynSC-Eval package "
            "was unavailable for parameter verification."
        )
        for field in _DYNSC_FIELDS
    }
    implementation_notes = (
        "Vendored pure-PyTorch GroundingDINO SwinB + SAM 2.1 Hiera-L build dynamic "
        "multi-object mask trajectories (including mid-video entries and exit/re-entry "
        "Re-ID), bit-packed to reduce mask memory 8x. Batched DINOv2/DINOv3 crop "
        "embeddings compute 6 local/global consistency metrics and write full track/event "
        "diagnostics to sidecar dynsc_eval.jsonl."
    )
    implementation_review = (
        "Offline unit/contract tests verified; real GPU inference validated via Colab smoke gate."
    )
    models = [
        {
            "id": "GD-ML/VMBench",
            "type": "huggingface",
            "url": "https://huggingface.co/GD-ML/VMBench",
            "task": "GroundingDINO SwinB + SAM 2.1 Hiera-L tracking checkpoints",
            "notes": "groundingdino_swinb_cogcoor.pth and sam2.1_hiera_large.pt via ayase.vendor",
        },
        {
            "id": "facebook/dinov2-large",
            "type": "huggingface",
            "task": "Default open DINOv2 ViT-L/14 crop appearance encoder (adapted variant)",
            "auto_download": True,
        },
        {
            "id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "type": "huggingface",
            "task": "Official paper DINOv3 ViT-L/16 encoder (gated repo; opt-in via encoder_variant='dinov3_vitl16')",
            "auto_download": False,
        },
    ]
    default_config = {
        "device": "auto",
        "dtype": "auto",
        "encoder_variant": "dinov2_vitl14",
        "encoder_model_id": None,
        "encoder_batch_size": 32,
        "eval_fps": 4.0,
        "max_frames": 120,
        "long_side": 720,
        "keyframe_step_sec": 1.0,
        "keyframe_step_frames": None,
        "subject_prompt": None,
        "box_threshold": 0.32,
        "text_threshold": 0.25,
        "nms_iou_threshold": 0.60,
        "match_iou_threshold": 0.45,
        "min_mask_pixels": 64,
        "min_mask_area_ratio": 0.002,
        "crop_padding_ratio": 0.10,
        "mask_background": True,
        "smoothing_window": 3,
        "max_gap_frames": 8,
        "min_track_frames": 4,
        "min_track_duration_sec": 0.0,
        "break_threshold": 0.25,
        "uncertain_threshold_ratio": 0.80,
        "event_cooldown_frames": 2,
        "boundary_trim_frames": 0,
        "reference_frames": 1,
        "enable_exit_reid": True,
        "reid_max_gap_frames": 40,
        "reid_cosine_threshold": 0.18,
        "models_dir": "models",
        "tracker": None,
        "tracker_fn": None,
        "encoder": None,
        "encoder_fn": None,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.encoder_variant = str(self.config.get("encoder_variant", "dinov2_vitl14"))
        if self.encoder_variant not in ENCODER_VARIANTS and not self.config.get(
            "encoder_model_id"
        ):
            raise ValueError(
                f"Unsupported encoder_variant {self.encoder_variant!r}; expected one of "
                f"{sorted(ENCODER_VARIANTS)} or explicit encoder_model_id"
            )
        self.encoder_model_id = str(
            self.config.get("encoder_model_id")
            or ENCODER_VARIANTS[self.encoder_variant]["model_id"]
        )
        self.encoder_batch_size = max(1, int(self.config.get("encoder_batch_size", 32)))
        self.eval_fps: Optional[float] = (
            float(self.config["eval_fps"])
            if self.config.get("eval_fps") is not None
            else None
        )
        self.max_frames = max(4, int(self.config.get("max_frames", 120)))
        self.long_side = max(0, int(self.config.get("long_side", 720)))
        self.keyframe_step_sec = float(self.config.get("keyframe_step_sec", 1.0))
        raw_kf = self.config.get("keyframe_step_frames")
        self.keyframe_step_frames: Optional[int] = int(raw_kf) if raw_kf is not None else None
        self.box_threshold = float(self.config.get("box_threshold", 0.32))
        self.text_threshold = float(self.config.get("text_threshold", 0.25))
        self.nms_iou_threshold = float(self.config.get("nms_iou_threshold", 0.60))
        self.match_iou_threshold = float(self.config.get("match_iou_threshold", 0.45))
        self.min_mask_pixels = max(1, int(self.config.get("min_mask_pixels", 64)))
        self.min_mask_area_ratio = max(0.0, float(self.config.get("min_mask_area_ratio", 0.002)))
        self.crop_padding_ratio = max(0.0, float(self.config.get("crop_padding_ratio", 0.10)))
        self.mask_background = bool(self.config.get("mask_background", True))
        self.smoothing_window = max(1, int(self.config.get("smoothing_window", 3)))
        self.max_gap_frames = max(0, int(self.config.get("max_gap_frames", 8)))
        self.min_track_frames = max(2, int(self.config.get("min_track_frames", 4)))
        self.min_track_duration_sec = max(
            0.0, float(self.config.get("min_track_duration_sec", 0.0))
        )
        self.break_threshold = float(self.config.get("break_threshold", 0.25))
        self.uncertain_threshold_ratio = float(
            self.config.get("uncertain_threshold_ratio", 0.80)
        )
        self.event_cooldown_frames = max(1, int(self.config.get("event_cooldown_frames", 2)))
        self.boundary_trim_frames = max(0, int(self.config.get("boundary_trim_frames", 0)))
        self.reference_frames = max(1, int(self.config.get("reference_frames", 1)))
        self.enable_exit_reid = bool(self.config.get("enable_exit_reid", True))
        self.reid_max_gap_frames = max(0, int(self.config.get("reid_max_gap_frames", 40)))
        self.reid_cosine_threshold = float(self.config.get("reid_cosine_threshold", 0.18))
        self.models_dir = str(self.config.get("models_dir", "models"))

        self._tracker_fn: Optional[Callable[..., Any]] = (
            self.config.get("tracker_fn") or self.config.get("tracker")
        )
        self._encoder_fn: Optional[Callable[..., Any]] = (
            self.config.get("encoder_fn") or self.config.get("encoder")
        )
        self._grounder: Any = None
        self._sam2: Any = None
        self._dino_model: Any = None
        self._dino_processor: Any = None
        self._device: str = "cpu"
        self._precision: str = "float32"
        self._backend: Optional[str] = None
        self._ml_available: bool = False
        if self._tracker_fn is not None and self._encoder_fn is not None:
            self._backend = f"injected:{self.encoder_variant}"
            self._ml_available = True

    def setup(self) -> None:
        if self._tracker_fn is not None and self._encoder_fn is not None:
            self._backend = f"injected:{self.encoder_variant}"
            self._ml_available = True
            return
        if self.test_mode:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            from ayase.config import resolve_model_path
            from ayase.runtime import (
                from_pretrained_with_attention,
                resolve_torch_device,
                shared_runtime_resource,
            )

            self._device = resolve_torch_device(self.config.get("device", "auto"))
            self._precision, _cap = _resolve_precision(
                str(self.config.get("dtype", "auto")), self._device
            )
            torch_dtype = getattr(torch, self._precision)

            if self._tracker_fn is None:
                from ayase.vendor.groundingdino import load_grounding_dino
                from ayase.vendor.sam2 import load_sam2

                self._grounder = shared_runtime_resource(
                    self,
                    ("vendor_groundingdino", self.models_dir, self._device),
                    lambda: load_grounding_dino(
                        models_dir=self.models_dir, device=self._device
                    ),
                )
                self._sam2 = shared_runtime_resource(
                    self,
                    ("vendor_sam2", self.models_dir, self._device),
                    lambda: load_sam2(models_dir=self.models_dir, device=self._device),
                )

            if self._encoder_fn is None:
                resolved = resolve_model_path(self.encoder_model_id, self.models_dir)

                def _load_dino():
                    proc = AutoImageProcessor.from_pretrained(resolved)
                    model = from_pretrained_with_attention(
                        AutoModel,
                        resolved,
                        self.config,
                        device=self._device,
                        dtype=torch_dtype,
                    )
                    model = model.to(device=self._device, dtype=torch_dtype).eval()
                    return model, proc

                try:
                    self._dino_model, self._dino_processor = shared_runtime_resource(
                        self,
                        (
                            "hf_dino_dynsc",
                            resolved,
                            self._device,
                            self._precision,
                            str(self.config.get("attention_backend", "auto")),
                        ),
                        _load_dino,
                    )
                except Exception as enc_exc:
                    msg = str(enc_exc)
                    if (
                        self.encoder_variant == "dinov3_vitl16"
                        or "GatedRepoError" in type(enc_exc).__name__
                        or "gated" in msg.lower()
                        or "401" in msg
                        or "403" in msg
                    ):
                        logger.warning(
                            "DynSC-Eval encoder %r (%s) is unavailable/gated: %s. "
                            "Provide HuggingFace access or switch to encoder_variant='dinov2_vitl14' "
                            "(never silently substituting encoders).",
                            self.encoder_variant,
                            self.encoder_model_id,
                            enc_exc,
                        )
                    else:
                        logger.warning("DynSC-Eval encoder setup failed: %s", enc_exc)
                    self._dino_model = None
                    self._dino_processor = None
                    self._backend = None
                    self._ml_available = False
                    return

            tracker_tag = "injected" if self._tracker_fn is not None else "sam2.1+gdino"
            enc_tag = (
                "injected" if self._encoder_fn is not None else self.encoder_variant
            )
            self._backend = f"dynsc_eval:{tracker_tag}:{enc_tag}:{self._precision}"
            self._ml_available = True
        except Exception as exc:
            logger.warning("DynSC-Eval setup failed: %s", exc)
            self._backend = None
            self._ml_available = False

    def _resolve_subject_prompt(self, sample: Sample) -> str:
        explicit = self.config.get("subject_prompt") or self.config.get("subject_noun")
        if explicit:
            if isinstance(explicit, (list, tuple)):
                return " . ".join(str(x).strip() for x in explicit if str(x).strip())
            return str(explicit).strip()

        meta = sample.metadata or {}
        for key in ("subject_prompts", "subject_prompt", "subject_noun", "subject", "main_subject"):
            val = meta.get(key)
            if val:
                if isinstance(val, (list, tuple)):
                    joined = " . ".join(str(x).strip() for x in val if str(x).strip())
                    if joined:
                        return joined
                else:
                    s = str(val).strip()
                    if s:
                        return s

        caption_text = getattr(getattr(sample, "caption", None), "text", None)
        if caption_text:
            extracted = _extract_caption_nouns(str(caption_text))
            if extracted:
                return extracted
        return DEFAULT_SUBJECT_PROMPT

    def _load_video_frames(
        self, sample: Sample
    ) -> Tuple[np.ndarray, float, float, float, List[int]]:
        """Load uniformly subsampled RGB frames from in-memory buffer or disk.

        Returns ``(frames_rgb [T,H,W,3] uint8, native_fps, effective_fps,
        video_duration_sec, source_frame_indices)``.
        """
        if is_in_memory_path(sample.path):
            media = self.pipeline._memory_input(sample.path) if self.pipeline else None
            if media is None:
                raise ValueError("In-memory RGB buffer unavailable")
            raw = np.asarray(media.frames, dtype=np.uint8)
            if raw.ndim == 3:
                raw = raw[None, ...]
            if raw.ndim != 4 or raw.shape[-1] != 3:
                raise ValueError(f"Expected [T,H,W,3] RGB array, got {raw.shape}")
            native_fps = float(getattr(media, "fps", 0.0) or 24.0)
            total_frames = int(raw.shape[0])
            if total_frames == 0:
                return np.zeros((0, 1, 1, 3), dtype=np.uint8), native_fps, native_fps, 0.0, []

            stride = 1
            if self.eval_fps and self.eval_fps > 0 and native_fps > self.eval_fps * 1.05:
                stride = max(1, int(round(native_fps / self.eval_fps)))
            indices = list(range(0, total_frames, stride))
            if len(indices) > self.max_frames:
                sel = np.linspace(0, len(indices) - 1, self.max_frames, dtype=int)
                indices = [indices[int(i)] for i in sel]
            frames = [self._resize_frame(raw[i]) for i in indices]
            video_duration = float(total_frames / native_fps)
            eff_fps = float(len(indices) / max(video_duration, 1e-6)) if len(indices) > 1 else native_fps
            return np.stack(frames, axis=0), native_fps, eff_fps, video_duration, indices

        cap = cv2.VideoCapture(str(sample.path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {sample.path}")
        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(native_fps) or native_fps <= 0:
                native_fps = 24.0
            total_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = 1
            if self.eval_fps and self.eval_fps > 0 and native_fps > self.eval_fps * 1.05:
                stride = max(1, int(round(native_fps / self.eval_fps)))

            frames_list: List[np.ndarray] = []
            src_indices: List[int] = []
            cur = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if cur % stride == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames_list.append(self._resize_frame(rgb))
                    src_indices.append(cur)
                cur += 1
            total_frames = max(cur, total_hint)
        finally:
            cap.release()

        if not frames_list:
            return np.zeros((0, 1, 1, 3), dtype=np.uint8), native_fps, native_fps, 0.0, []

        if len(frames_list) > self.max_frames:
            sel = np.linspace(0, len(frames_list) - 1, self.max_frames, dtype=int)
            frames_list = [frames_list[int(i)] for i in sel]
            src_indices = [src_indices[int(i)] for i in sel]

        video_duration = float(total_frames / native_fps)
        eff_fps = (
            float(len(frames_list) / max(video_duration, 1e-6))
            if len(frames_list) > 1
            else native_fps
        )
        return np.stack(frames_list, axis=0), native_fps, eff_fps, video_duration, src_indices

    def _resize_frame(self, rgb: np.ndarray) -> np.ndarray:
        if self.long_side <= 0:
            return np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        m = max(h, w)
        if m <= self.long_side:
            return np.ascontiguousarray(rgb, dtype=np.uint8)
        scale = self.long_side / float(m)
        nw = max(2, int(round(w * scale)))
        nh = max(2, int(round(h * scale)))
        return np.ascontiguousarray(
            cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )

    def _track_with_sam2(
        self,
        frames_rgb: np.ndarray,
        eff_fps: float,
        sample: Sample,
    ) -> Tuple[List[SubjectTrack], str]:
        """Discover dynamic subjects across keyframes and propagate masks via SAM 2.1."""
        prompt = self._resolve_subject_prompt(sample)
        n_frames, height, width = frames_rgb.shape[:3]
        min_area = max(
            self.min_mask_pixels, int(round(height * width * self.min_mask_area_ratio))
        )
        step = (
            max(1, self.keyframe_step_frames)
            if self.keyframe_step_frames is not None
            else max(1, int(round(eff_fps * self.keyframe_step_sec)))
        )

        state = self._sam2.init_state(frames_rgb)
        tracks_by_id: Dict[int, SubjectTrack] = {}
        next_track_id = 1
        # Track active propagated masks at the boundary of the previous segment.
        boundary_masks: Dict[int, np.ndarray] = {}

        for kf in range(0, n_frames, step):
            frame_rgb = frames_rgb[kf]
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            grounding = self._grounder.ground(
                frame_bgr,
                prompt,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
            )
            raw_boxes = grounding.boxes
            raw_scores = grounding.scores
            raw_phrases = grounding.phrases

            boxes_list = (
                raw_boxes.detach().cpu().tolist()
                if hasattr(raw_boxes, "detach")
                else list(raw_boxes)
            )
            scores_list = (
                raw_scores.detach().cpu().tolist()
                if hasattr(raw_scores, "detach")
                else list(raw_scores)
            )
            boxes_nms, scores_nms, phrases_nms = nms_boxes_xyxy(
                boxes_list, scores_list, raw_phrases, iou_threshold=self.nms_iou_threshold
            )

            # Seed dict for this segment: start from any active propagated masks at kf.
            segment_seeds: Dict[int, Tuple[np.ndarray, float]] = {
                tid: (mask, 1.0) for tid, mask in boundary_masks.items() if mask.sum() >= min_area
            }
            matched_existing: set[int] = set()

            for box, score, phrase in zip(boxes_nms, scores_nms, phrases_nms):
                cand_mask = np.asarray(self._sam2.image_mask(frame_rgb, box), dtype=bool)
                cand_area = int(cand_mask.sum())
                if cand_area < min_area:
                    continue
                best_tid: Optional[int] = None
                best_overlap = 0.0
                for tid, (existing_mask, _) in segment_seeds.items():
                    iou = _mask_iou(cand_mask, existing_mask)
                    inter = int(np.logical_and(cand_mask, existing_mask).sum())
                    containment = float(inter / max(1, cand_area))
                    if iou >= self.match_iou_threshold or containment >= 0.65:
                        overlap = max(iou, containment)
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_tid = tid
                if best_tid is not None:
                    matched_existing.add(best_tid)
                else:
                    tid = next_track_id
                    next_track_id += 1
                    tracks_by_id[tid] = SubjectTrack(
                        track_id=tid,
                        label=phrase or "subject",
                    )
                    segment_seeds[tid] = (cand_mask, float(score))

            if not segment_seeds:
                boundary_masks = {}
                continue

            self._sam2.reset_state(state)
            for tid, (seed_mask, _) in segment_seeds.items():
                self._sam2.add_new_mask(state, kf, tid, seed_mask)

            max_track_len = min(step, n_frames - 1 - kf)
            next_boundary: Dict[int, np.ndarray] = {}
            for out_idx, per_obj in self._sam2.propagate(
                state,
                max_frame_num_to_track=max_track_len,
                start_frame_idx=kf,
            ):
                if out_idx < 0 or out_idx >= n_frames:
                    continue
                if out_idx == kf + step:
                    # Save boundary masks for matching on the next keyframe;
                    # observations on kf + step will be recorded in the next segment.
                    next_boundary = {
                        int(tid): np.asarray(m, dtype=bool) for tid, m in per_obj.items()
                    }
                    continue
                ts_sec = float(out_idx / eff_fps)
                for tid_raw, mask_raw in per_obj.items():
                    tid = int(tid_raw)
                    mask_bool = np.asarray(mask_raw, dtype=bool)
                    area = int(mask_bool.sum())
                    if area < min_area:
                        continue
                    packed = pack_mask(mask_bool)
                    track = tracks_by_id.setdefault(
                        tid, SubjectTrack(track_id=tid, label="subject")
                    )
                    # Avoid duplicate observation on the same frame index.
                    if track.observations and track.observations[-1].frame_idx == out_idx:
                        continue
                    track.observations.append(
                        TrackObservation(
                            frame_idx=int(out_idx),
                            timestamp_sec=ts_sec,
                            bbox_xyxy=packed.bbox_xyxy,
                            mask=packed,
                            mask_area=packed.area,
                            detection_score=segment_seeds.get(tid, (mask_bool, 1.0))[1],
                        )
                    )
            boundary_masks = next_boundary

        return list(tracks_by_id.values()), prompt

    def _encode_crops_batch(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Extract L2-normalized DINO embeddings for all visible crops in batches."""
        if not crops:
            return np.zeros((0, 1), dtype=np.float32)

        chunks: List[np.ndarray] = []
        for start in range(0, len(crops), self.encoder_batch_size):
            batch = list(crops[start : start + self.encoder_batch_size])
            if self._encoder_fn is not None:
                raw = np.asarray(self._encoder_fn(batch), dtype=np.float32)
            else:
                import torch
                from PIL import Image

                pil_batch = [Image.fromarray(c) for c in batch]
                inputs = self._dino_processor(images=pil_batch, return_tensors="pt")
                torch_dtype = getattr(torch, self._precision)
                inputs = {
                    k: (
                        v.to(device=self._device, dtype=torch_dtype)
                        if torch.is_floating_point(v)
                        else v.to(device=self._device)
                    )
                    for k, v in inputs.items()
                }
                with torch.inference_mode():
                    outputs = self._dino_model(**inputs)
                    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        feats = outputs.pooler_output
                    else:
                        feats = outputs.last_hidden_state[:, 0, :]
                    raw = feats.detach().float().cpu().numpy()
            if raw.ndim == 1:
                raw = raw[None, :]
            chunks.append(_l2_normalize_rows(raw))
        return np.concatenate(chunks, axis=0)

    def _record_sidecar(
        self,
        sample: Sample,
        payload: Dict[str, Any],
        *,
        status: str,
    ) -> None:
        if self.pipeline is None:
            return
        summary_block = payload.get("summary") or {}
        self.pipeline.record_sidecar(
            sample,
            self.name,
            payload,
            summary={
                "status": status,
                "provenance": "adapted",
                "encoder_variant": self.encoder_variant,
                "num_valid_tracks": summary_block.get("num_valid_tracks", 0),
                "total_break_events": summary_block.get("total_break_events", 0),
            },
            schema_version=DYNSC_SIDECAR_SCHEMA_VERSION,
        )

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or not self._ml_available:
            return sample

        t_total0 = time.perf_counter()
        try:
            t_dec0 = time.perf_counter()
            frames_rgb, native_fps, eff_fps, video_duration_sec, _src_idx = (
                self._load_video_frames(sample)
            )
            decode_sec = time.perf_counter() - t_dec0
            n_frames = int(frames_rgb.shape[0])
            if n_frames == 0:
                payload = {
                    "schema_version": DYNSC_SIDECAR_SCHEMA_VERSION,
                    "method": self.name,
                    "provenance": "adapted",
                    "status": "not_applicable",
                    "reason": "empty_video",
                    "encoder_variant": self.encoder_variant,
                    "encoder_model_id": self.encoder_model_id,
                    "summary": {"num_tracks_total": 0, "num_valid_tracks": 0},
                    "tracks": [],
                    "events": [],
                    "uncertain_events": [],
                }
                sample.metadata["dynsc_eval_status"] = "not_applicable"
                sample.metadata["dynsc_eval_provenance"] = "adapted"
                self._record_sidecar(sample, payload, status="not_applicable")
                return sample

            t_trk0 = time.perf_counter()
            if self._tracker_fn is not None:
                raw_tracks = list(self._tracker_fn(frames_rgb, eff_fps, sample, self.config))
                prompt_used = self._resolve_subject_prompt(sample)
            else:
                raw_tracks, prompt_used = self._track_with_sam2(
                    frames_rgb, eff_fps, sample
                )
            track_sec = time.perf_counter() - t_trk0

            # Extract crops for all observations in a single flat list for batched encoding.
            crops: List[np.ndarray] = []
            crop_slices: Dict[int, Tuple[int, int]] = {}
            packed_mask_bytes = 0
            unpacked_mask_bytes = 0

            for track in raw_tracks:
                track.observations.sort(key=lambda o: o.frame_idx)
                start_i = len(crops)
                for obs in track.observations:
                    mask_bool: Optional[np.ndarray] = None
                    if obs.mask is not None:
                        packed_mask_bytes += obs.mask.packed_bytes
                        unpacked_mask_bytes += obs.mask.unpacked_bytes
                        mask_bool = obs.mask.unpack()
                    crop = extract_subject_crop(
                        frames_rgb[obs.frame_idx],
                        obs.bbox_xyxy,
                        mask_bool=mask_bool,
                        padding_ratio=self.crop_padding_ratio,
                        mask_background=self.mask_background,
                    )
                    crops.append(crop)
                crop_slices[track.track_id] = (start_i, len(crops))

            t_emb0 = time.perf_counter()
            flat_embs = self._encode_crops_batch(crops)
            embed_sec = time.perf_counter() - t_emb0

            embs_by_track: Dict[int, np.ndarray] = {}
            for track in raw_tracks:
                s0, s1 = crop_slices[track.track_id]
                embs_by_track[track.track_id] = flat_embs[s0:s1]

            t_score0 = time.perf_counter()
            if self.enable_exit_reid and len(raw_tracks) > 1:
                tracks_for_eval, embs_for_eval = merge_reidentified_tracks(
                    raw_tracks,
                    embs_by_track,
                    reid_max_gap_frames=self.reid_max_gap_frames,
                    reid_cosine_threshold=self.reid_cosine_threshold,
                )
            else:
                tracks_for_eval, embs_for_eval = raw_tracks, embs_by_track

            eval_out = evaluate_tracks(
                tracks_for_eval,
                embs_for_eval,
                effective_fps=eff_fps,
                min_track_frames=self.min_track_frames,
                min_track_duration_sec=self.min_track_duration_sec,
                smoothing_window=self.smoothing_window,
                max_gap_frames=self.max_gap_frames,
                break_threshold=self.break_threshold,
                uncertain_threshold_ratio=self.uncertain_threshold_ratio,
                event_cooldown_frames=self.event_cooldown_frames,
                boundary_trim_frames=self.boundary_trim_frames,
                reference_frames=self.reference_frames,
            )
            score_sec = time.perf_counter() - t_score0
            total_sec = time.perf_counter() - t_total0

            status = str(eval_out["status"])
            metrics = eval_out["metrics"]
            if status == "ok":
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                for field_name in _DYNSC_FIELDS:
                    setattr(sample.quality_metrics, field_name, metrics[field_name])
                if hasattr(sample.quality_metrics, "metric_provenance"):
                    for field_name in _DYNSC_FIELDS:
                        sample.quality_metrics.metric_provenance[field_name] = "adapted"
                if hasattr(sample.quality_metrics, "metric_backends") and self._backend:
                    for field_name in _DYNSC_FIELDS:
                        sample.quality_metrics.metric_backends[field_name] = self._backend
            else:
                sample.validation_issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.INFO,
                        message=(
                            f"DynSC-Eval not applicable ({eval_out['reason']}): "
                            "0 valid subject tracks"
                        ),
                        details={
                            "module": self.name,
                            "status": status,
                            "reason": eval_out["reason"],
                            "num_tracks_total": eval_out["summary"]["num_tracks_total"],
                        },
                    )
                )

            sample.metadata["dynsc_eval_status"] = status
            sample.metadata["dynsc_eval_provenance"] = "adapted"
            sample.metadata["dynsc_eval_encoder_variant"] = self.encoder_variant

            cal_tag = ENCODER_VARIANTS.get(self.encoder_variant, {}).get(
                "calibration_tag", f"custom:{self.encoder_variant}"
            )
            payload = {
                "schema_version": DYNSC_SIDECAR_SCHEMA_VERSION,
                "method": self.name,
                "provenance": "adapted",
                "status": status,
                "reason": eval_out["reason"],
                "backend": self._backend,
                "device": self._device,
                "precision": self._precision,
                "encoder_variant": self.encoder_variant,
                "encoder_model_id": self.encoder_model_id,
                "calibration_tag": cal_tag,
                "subject_prompt": prompt_used,
                "protocol": {
                    "native_fps": round(native_fps, 4),
                    "effective_fps": round(eff_fps, 4),
                    "video_duration_sec": round(video_duration_sec, 4),
                    "sampled_frames": n_frames,
                    "keyframe_step_sec": self.keyframe_step_sec,
                    "keyframe_step_frames": self.keyframe_step_frames,
                    "smoothing_window": self.smoothing_window,
                    "max_gap_frames": self.max_gap_frames,
                    "min_track_frames": self.min_track_frames,
                    "min_track_duration_sec": self.min_track_duration_sec,
                    "break_threshold": self.break_threshold,
                    "uncertain_threshold_ratio": self.uncertain_threshold_ratio,
                    "event_cooldown_frames": self.event_cooldown_frames,
                    "mask_background": self.mask_background,
                    "crop_padding_ratio": self.crop_padding_ratio,
                    "enable_exit_reid": self.enable_exit_reid,
                    "reid_max_gap_frames": self.reid_max_gap_frames,
                    "reid_cosine_threshold": self.reid_cosine_threshold,
                },
                "summary": {
                    **eval_out["summary"],
                    "num_crops_encoded": len(crops),
                    "metrics": {
                        k: (round(float(v), 6) if v is not None else None)
                        for k, v in metrics.items()
                    },
                },
                "timings_sec": {
                    "decode": round(decode_sec, 6),
                    "track": round(track_sec, 6),
                    "embed": round(embed_sec, 6),
                    "score": round(score_sec, 6),
                    "total": round(total_sec, 6),
                    "cost_sec_per_video_sec": round(
                        total_sec / max(video_duration_sec, 1e-6), 6
                    ),
                },
                "memory": {
                    "packed_mask_bytes": packed_mask_bytes,
                    "packed_mask_mb": round(packed_mask_bytes / (1024.0 * 1024.0), 6),
                    "unpacked_mask_bytes_est": unpacked_mask_bytes,
                    "compression_ratio": (
                        round(unpacked_mask_bytes / max(1, packed_mask_bytes), 2)
                        if packed_mask_bytes > 0
                        else 0.0
                    ),
                },
                "tracks": eval_out["tracks"],
                "events": eval_out["events"],
                "uncertain_events": eval_out["uncertain_events"],
            }
            self._record_sidecar(sample, payload, status=status)
        except Exception as exc:
            logger.warning("DynSC-Eval failed for %s: %s", sample.path, exc)
            sample.metadata["dynsc_eval_status"] = "failed"
            sample.metadata["dynsc_eval_provenance"] = "adapted"
            self._record_sidecar(
                sample,
                {
                    "schema_version": DYNSC_SIDECAR_SCHEMA_VERSION,
                    "method": self.name,
                    "provenance": "adapted",
                    "status": "failed",
                    "reason": str(exc),
                    "encoder_variant": self.encoder_variant,
                    "summary": {"num_tracks_total": 0, "num_valid_tracks": 0},
                    "tracks": [],
                    "events": [],
                    "uncertain_events": [],
                },
                status="failed",
            )
        return sample
