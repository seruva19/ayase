"""DenseReward spatiotemporal video reward scorer (VQ, MQ, TA) with sidecar region maps.

Scores prompt-conditioned videos across 1-second (24-frame) temporal windows and
optional disjoint 2x2 spatial crops using the published NVIDIA/DenseReward
Qwen2-VL-2B reward model (``nvidia/DenseReward``, ``dense_reward_step881``).

Follows the official ``scripts/score_window.py`` and ``scripts/score_video_regions.py``
protocols:
- ``temporal_alignment="strict_24fps"`` (default): requires average FPS within
  ``24.0 ± 0.1`` and non-VFR timestamps, extracts full 24-frame windows with exact
  frame offsets ``(0, 3, 7, 10, 13, 16, 20, 23)``, and explicitly reports any
  unprocessed tail duration.
- ``temporal_alignment="resample"`` (opt-in): aligns non-24 FPS / VFR videos onto
  a uniform 24 FPS timeline using PTS timestamps when available.
- Decodes all unique frame positions in a single pass (40 unique positions for a
  5-second video), slices full frames and optional disjoint 2x2 crops in memory
  (5 inputs in ``full_frame`` mode, 25 inputs in ``grid_2x2`` mode), passes RGB
  tensors ``[T, C, H, W]``, prompt text, and ``use_norm=False`` explicitly.
- Writes three separate scalar axes (``dense_reward_vq``, ``dense_reward_mq``,
  ``dense_reward_ta``, higher=better) to ``QualityMetrics`` without conflating
  their mean with the dataset's human ``Overall`` label, and stores the full
  per-window / per-crop score table in sidecar ``dense_reward.jsonl``.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ayase.in_memory import is_in_memory_path
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

DENSEREWARD_MODEL_REPO = "nvidia/DenseReward"
DENSEREWARD_MODEL_REVISION = "0aabf0f1340416b29fd028d9195f2063692329f5"
DENSEREWARD_MODEL_SUBDIR = "dense_reward_step881"
DENSEREWARD_CHECKPOINT_STEP = 881

DENSEREWARD_CODE_URL = "https://github.com/xiahongchi/DenseReward"
DENSEREWARD_CODE_REVISION = "2e69d7985b5224c13fc3cbedd9bb5b232f753dcd"

DEFAULT_TARGET_FPS = 24.0
DEFAULT_FPS_TOLERANCE = 0.1
DEFAULT_WINDOW_FRAMES = 24
DEFAULT_WINDOW_OFFSETS: Tuple[int, ...] = (0, 3, 7, 10, 13, 16, 20, 23)

CROP_GEOMETRY_FULL_FRAME = "full_frame_v1"
CROP_GEOMETRY_DISJOINT_2X2 = "disjoint2x2_v1"
DENSEREWARD_DIMS: Tuple[str, str, str] = ("VQ", "MQ", "TA")


def compute_crop_boxes(height: int, width: int, mode: str) -> List[Dict[str, Any]]:
    """Return ordered region boxes matching ``scripts/score_video_regions.py``.

    - ``full_frame``: 1 region covering the full frame.
    - ``grid_2x2``: 5 regions (full frame + 4 disjoint 2x2 quadrants).
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {height}x{width}")
    if mode not in {"full_frame", "grid_2x2"}:
        raise ValueError(f"Unsupported DenseReward mode: {mode!r}")

    boxes: List[Dict[str, Any]] = [
        {
            "region_id": "full_frame",
            "region_kind": "full_frame",
            "crop_index": None,
            "x0": 0,
            "y0": 0,
            "x1": int(width),
            "y1": int(height),
            "x0_norm": 0.0,
            "y0_norm": 0.0,
            "x1_norm": 1.0,
            "y1_norm": 1.0,
            "crop_geometry_version": CROP_GEOMETRY_FULL_FRAME,
        }
    ]
    if mode == "grid_2x2":
        if min(height, width) < 2:
            raise ValueError("grid_2x2 requires at least 2 pixels per spatial dimension")
        crop_index = 0
        for row in range(2):
            y0 = (row * height) // 2
            y1 = ((row + 1) * height) // 2
            for col in range(2):
                x0 = (col * width) // 2
                x1 = ((col + 1) * width) // 2
                boxes.append(
                    {
                        "region_id": f"grid_r{row}_c{col}",
                        "region_kind": "crop_2x2",
                        "crop_index": crop_index,
                        "x0": int(x0),
                        "y0": int(y0),
                        "x1": int(x1),
                        "y1": int(y1),
                        "x0_norm": float(x0 / width),
                        "y0_norm": float(y0 / height),
                        "x1_norm": float(x1 / width),
                        "y1_norm": float(y1 / height),
                        "crop_geometry_version": CROP_GEOMETRY_DISJOINT_2X2,
                    }
                )
                crop_index += 1
    return boxes


def _validate_window_offsets(
    window_offsets: Sequence[int], window_frames: int
) -> Tuple[int, ...]:
    offsets = tuple(int(o) for o in window_offsets)
    if len(offsets) < 2 or len(offsets) % 2 != 0:
        raise ValueError(
            f"window_offsets must have an even length >= 2 (FRAME_FACTOR=2), got {offsets}"
        )
    if list(offsets) != sorted(set(offsets)):
        raise ValueError(f"window_offsets must be strictly increasing, got {offsets}")
    if offsets[0] < 0 or offsets[-1] >= window_frames:
        raise ValueError(
            f"window_offsets {offsets} must lie within [0, {window_frames - 1}]"
        )
    return offsets


def plan_dense_reward_windows(
    total_frames: int,
    native_fps: float,
    *,
    temporal_alignment: str = "strict_24fps",
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    window_offsets: Sequence[int] = DEFAULT_WINDOW_OFFSETS,
    window_stride_frames: Optional[int] = None,
    start_frame_offset: int = 0,
    target_fps: float = DEFAULT_TARGET_FPS,
    fps_tolerance: float = DEFAULT_FPS_TOLERANCE,
    timestamps: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Plan exact 1-second windows and unique decoded frame indices.

    Returns a structured plan dict with ``status`` in:
    - ``"ok"``: at least one full window planned
    - ``"fps_mismatch"``: ``strict_24fps`` rejected non-24 FPS video
    - ``"vfr_rejected"``: ``strict_24fps`` rejected variable-frame-rate video
    - ``"too_short"``: fewer than one full window available after start offset
    """
    if temporal_alignment not in {"strict_24fps", "resample"}:
        raise ValueError(
            f"Unsupported temporal_alignment: {temporal_alignment!r} "
            "(expected 'strict_24fps' or 'resample')"
        )
    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    if window_frames <= 0:
        raise ValueError("window_frames must be positive")
    offsets = _validate_window_offsets(window_offsets, window_frames)
    stride = int(window_stride_frames) if window_stride_frames is not None else int(window_frames)
    if stride <= 0:
        raise ValueError("window_stride_frames must be positive")
    start_off = max(0, int(start_frame_offset))
    if target_fps <= 0 or not math.isfinite(target_fps):
        raise ValueError("target_fps must be finite and positive")

    eff_fps = (
        float(native_fps)
        if (native_fps and math.isfinite(native_fps) and native_fps > 0)
        else 0.0
    )

    rel_ts: Optional[np.ndarray] = None
    vfr_suspected = False
    if timestamps is not None and len(timestamps) == total_frames and total_frames >= 2:
        ts_arr = np.asarray(timestamps, dtype=np.float64)
        if np.all(np.isfinite(ts_arr)):
            rel_ts = ts_arr - float(ts_arr[0])
            deltas = np.diff(rel_ts)
            pos = deltas[deltas > 0]
            if len(pos) >= 2:
                med = float(np.median(pos))
                if med > 0:
                    spread = float((np.max(pos) - np.min(pos)) / med)
                    vfr_suspected = spread > 0.15

    if eff_fps <= 0:
        if rel_ts is not None and rel_ts[-1] > 0:
            eff_fps = float((total_frames - 1) / rel_ts[-1])
        else:
            eff_fps = float(target_fps)

    duration_sec = (
        float(rel_ts[-1] + (1.0 / eff_fps))
        if (rel_ts is not None and rel_ts[-1] > 0)
        else float(total_frames / eff_fps)
    )

    base: Dict[str, Any] = {
        "temporal_alignment": temporal_alignment,
        "total_frames": int(total_frames),
        "native_fps": float(eff_fps),
        "target_fps": float(target_fps),
        "fps_tolerance": float(fps_tolerance),
        "duration_sec": float(duration_sec),
        "window_frames": int(window_frames),
        "window_stride_frames": int(stride),
        "start_frame_offset": int(start_off),
        "window_offsets": list(offsets),
        "vfr_suspected": bool(vfr_suspected),
        "resampled": False,
        "windows": [],
        "unique_frame_indices": [],
        "num_windows": 0,
        "unprocessed_head_frames": int(start_off),
        "unprocessed_tail_frames": int(total_frames),
        "unprocessed_tail_sec": float(duration_sec),
        "coverage": 0.0,
        "status": "ok",
        "reason": None,
    }

    if temporal_alignment == "strict_24fps":
        if not math.isclose(eff_fps, target_fps, abs_tol=fps_tolerance):
            base["status"] = "fps_mismatch"
            base["reason"] = (
                f"Expected {target_fps:g} +/- {fps_tolerance:g} FPS in strict_24fps mode, "
                f"got {eff_fps:.3f} FPS"
            )
            return base
        if vfr_suspected:
            base["status"] = "vfr_rejected"
            base["reason"] = (
                "Variable frame rate detected in strict_24fps mode; "
                "set temporal_alignment='resample' to opt in to resampling"
            )
            return base

        windows: List[Dict[str, Any]] = []
        w_idx = 0
        pos_start = start_off
        while pos_start + window_frames <= total_frames:
            frame_indices = [pos_start + off for off in offsets]
            pos_end = pos_start + window_frames
            windows.append(
                {
                    "window_index": w_idx,
                    "start_frame": int(pos_start),
                    "end_frame": int(pos_end),
                    "t0": float(pos_start / eff_fps),
                    "t1": float(pos_end / eff_fps),
                    "frame_indices": frame_indices,
                }
            )
            w_idx += 1
            pos_start += stride

        if not windows:
            base["status"] = "too_short"
            base["reason"] = (
                f"Video has {total_frames} frames (start_frame_offset={start_off}), "
                f"fewer than one full {window_frames}-frame window"
            )
            return base

        unique_indices = sorted({idx for w in windows for idx in w["frame_indices"]})
        covered_end = windows[-1]["end_frame"]
        covered_span = max(0, covered_end - windows[0]["start_frame"])
        tail_frames = max(0, total_frames - covered_end)
        base.update(
            {
                "windows": windows,
                "unique_frame_indices": unique_indices,
                "num_windows": len(windows),
                "unprocessed_head_frames": int(windows[0]["start_frame"]),
                "unprocessed_tail_frames": int(tail_frames),
                "unprocessed_tail_sec": float(tail_frames / eff_fps),
                "coverage": float(min(1.0, covered_span / float(total_frames))),
            }
        )
        return base

    # Opt-in resample mode onto a uniform target_fps timeline.
    win_sec = window_frames / target_fps
    stride_sec = stride / target_fps
    start_sec = start_off / target_fps
    eps = 1e-6

    windows = []
    w_idx = 0
    t0 = start_sec
    while t0 + win_sec <= duration_sec + eps:
        t1 = t0 + win_sec
        target_times = [t0 + (off / target_fps) for off in offsets]
        if rel_ts is not None:
            frame_indices = [
                int(np.argmin(np.abs(rel_ts - t_val))) for t_val in target_times
            ]
        else:
            frame_indices = [
                min(total_frames - 1, max(0, int(round(t_val * eff_fps))))
                for t_val in target_times
            ]
        windows.append(
            {
                "window_index": w_idx,
                "start_frame": int(frame_indices[0]),
                "end_frame": int(frame_indices[-1] + 1),
                "t0": float(t0),
                "t1": float(t1),
                "frame_indices": frame_indices,
            }
        )
        w_idx += 1
        t0 += stride_sec

    if not windows:
        base["status"] = "too_short"
        base["reason"] = (
            f"Video duration {duration_sec:.3f}s (start={start_sec:.3f}s) is shorter "
            f"than one {win_sec:.3f}s window"
        )
        return base

    unique_indices = sorted({idx for w in windows for idx in w["frame_indices"]})
    processed_end_sec = windows[-1]["t1"]
    tail_sec = max(0.0, duration_sec - processed_end_sec)
    tail_frames = max(0, int(round(tail_sec * eff_fps)))
    covered_sec = max(0.0, processed_end_sec - windows[0]["t0"])
    base.update(
        {
            "resampled": True,
            "windows": windows,
            "unique_frame_indices": unique_indices,
            "num_windows": len(windows),
            "unprocessed_head_frames": int(round(windows[0]["t0"] * eff_fps)),
            "unprocessed_tail_frames": int(tail_frames),
            "unprocessed_tail_sec": float(tail_sec),
            "coverage": float(min(1.0, covered_sec / max(duration_sec, 1e-9))),
        }
    )
    return base


def inspect_and_decode_video(
    path: Path,
    *,
    temporal_alignment: str = "strict_24fps",
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    window_offsets: Sequence[int] = DEFAULT_WINDOW_OFFSETS,
    window_stride_frames: Optional[int] = None,
    start_frame_offset: int = 0,
    target_fps: float = DEFAULT_TARGET_FPS,
    fps_tolerance: float = DEFAULT_FPS_TOLERANCE,
) -> Tuple[Dict[str, Any], Dict[int, np.ndarray]]:
    """Inspect video metadata, plan windows, and decode unique frames in ONE pass."""
    timestamps: Optional[np.ndarray] = None
    decoder_used = "unknown"

    try:
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), ctx=cpu(0))
        total_frames = len(reader)
        native_fps = float(reader.get_avg_fps() or 0.0)
        decoder_used = "decord"
        try:
            ts_pair = reader.get_frame_timestamp(list(range(total_frames)))
            if ts_pair is not None and len(ts_pair) == total_frames:
                timestamps = np.asarray(ts_pair[:, 0], dtype=np.float64)
        except Exception:
            timestamps = None

        plan = plan_dense_reward_windows(
            total_frames,
            native_fps,
            temporal_alignment=temporal_alignment,
            window_frames=window_frames,
            window_offsets=window_offsets,
            window_stride_frames=window_stride_frames,
            start_frame_offset=start_frame_offset,
            target_fps=target_fps,
            fps_tolerance=fps_tolerance,
            timestamps=timestamps,
        )
        plan["decoder_used"] = decoder_used
        if plan["status"] != "ok":
            del reader
            return plan, {}

        unique_indices = plan["unique_frame_indices"]
        batch_np = reader.get_batch(unique_indices).asnumpy()
        del reader
        frame_map = {
            int(idx): np.ascontiguousarray(batch_np[i], dtype=np.uint8)
            for i, idx in enumerate(unique_indices)
        }
        return plan, frame_map
    except ImportError:
        pass
    except Exception as decord_exc:
        logger.debug("Decord decode fallback to OpenCV for %s: %s", path, decord_exc)

    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {path}")
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        decoder_used = "opencv"
        if total_frames <= 0:
            counted = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            total_frames = counted
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        plan = plan_dense_reward_windows(
            total_frames,
            native_fps,
            temporal_alignment=temporal_alignment,
            window_frames=window_frames,
            window_offsets=window_offsets,
            window_stride_frames=window_stride_frames,
            start_frame_offset=start_frame_offset,
            target_fps=target_fps,
            fps_tolerance=fps_tolerance,
            timestamps=None,
        )
        plan["decoder_used"] = decoder_used
        if plan["status"] != "ok":
            return plan, {}

        wanted = set(plan["unique_frame_indices"])
        max_wanted = max(wanted)
        frame_map: Dict[int, np.ndarray] = {}
        cur = 0
        while cur <= max_wanted:
            ok, bgr = cap.read()
            if not ok:
                break
            if cur in wanted:
                frame_map[cur] = np.ascontiguousarray(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8
                )
            cur += 1
        missing = [idx for idx in plan["unique_frame_indices"] if idx not in frame_map]
        if missing:
            raise ValueError(
                f"Failed to decode {len(missing)} planned frames from {path}: {missing[:5]}"
            )
        return plan, frame_map
    finally:
        cap.release()


def _resolve_precision(requested: str, device: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Resolve safe precision for DenseReward (Qwen2-VL-2B) without SM<8.0 bf16 slowdowns."""
    req = str(requested or "auto").lower()
    if req not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported DenseReward dtype: {requested!r}")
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


def _ensure_densereward_source(
    models_dir: Optional[str],
    *,
    source_dir_override: Optional[str] = None,
    code_url: str = DENSEREWARD_CODE_URL,
    code_revision: str = DENSEREWARD_CODE_REVISION,
) -> Optional[Path]:
    """Ensure ``densereward`` package is importable without mutating host site-packages."""
    if source_dir_override:
        override = Path(source_dir_override).expanduser().resolve()
        if str(override) not in sys.path:
            sys.path.insert(0, str(override))
        return override

    try:
        import densereward  # noqa: F401

        return None
    except ImportError:
        pass

    root = Path(models_dir or "models").expanduser().resolve() / ".ayase" / "sources"
    target = root / f"densereward-{code_revision[:12]}"
    if not (target / "densereward" / "inference.py").is_file():
        import shutil
        import tempfile

        root.mkdir(parents=True, exist_ok=True)
        url = f"{code_url.rstrip('/')}/archive/{code_revision}.zip"
        fd, tmp_zip_str = tempfile.mkstemp(
            prefix=f".tmp-densereward-{code_revision[:12]}-",
            suffix=".zip",
            dir=str(root),
        )
        os.close(fd)
        archive_path = Path(tmp_zip_str)
        extract_tmp = Path(
            tempfile.mkdtemp(
                prefix=f".tmp-densereward-{code_revision[:12]}-",
                dir=str(root),
            )
        )
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, archive_path.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh)
            extract_root = extract_tmp.resolve()
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.infolist():
                    dest = (extract_root / member.filename).resolve()
                    try:
                        dest.relative_to(extract_root)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"DenseReward archive contains unsafe member path: {member.filename!r}"
                        ) from exc
                zf.extractall(extract_root)
            candidates = [
                p for p in extract_tmp.iterdir() if p.is_dir() and (p / "densereward").is_dir()
            ]
            if not candidates:
                raise RuntimeError(f"DenseReward archive missing densereward/ package: {url}")
            if not (target / "densereward" / "inference.py").is_file():
                try:
                    candidates[0].rename(target)
                except OSError:
                    if not (target / "densereward" / "inference.py").is_file():
                        shutil.rmtree(target, ignore_errors=True)
                        candidates[0].rename(target)
        finally:
            archive_path.unlink(missing_ok=True)
            shutil.rmtree(extract_tmp, ignore_errors=True)

    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    return target


def _resolve_prompt(sample: Sample, default_prompt: str = "") -> Tuple[str, str]:
    if sample.caption is not None and sample.caption.text and sample.caption.text.strip():
        return sample.caption.text.strip(), "sample.caption"
    sidecar_txt = sample.path.with_suffix(".txt")
    if sidecar_txt.is_file():
        try:
            text = sidecar_txt.read_text(encoding="utf-8").strip()
            if text:
                return text, "sidecar_txt"
        except OSError:
            pass
    if default_prompt:
        return default_prompt, "config.default_prompt"
    return "", "empty"


def _aggregate_dimension(values: Sequence[float], method: str) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None
    if method == "mean":
        return float(sum(clean) / len(clean))
    if method == "min":
        return float(min(clean))
    if method == "median":
        return float(np.median(np.asarray(clean, dtype=np.float64)))
    raise ValueError(f"Unsupported aggregation method: {method!r}")


class DenseRewardModule(PipelineModule):
    """Spatiotemporal video reward scorer (VQ, MQ, TA) based on NVIDIA DenseReward."""

    name = "dense_reward"
    description = "DenseReward spatiotemporal video reward model (VQ/MQ/TA + 2x2 region maps)"
    input_type = "video"
    supports_in_memory_rgb = False
    required_input_capabilities = ("file",)
    borrowed_config_keys = ("scorer", "scorer_fn")
    implementation_status = "implemented"
    provenance = {
        "dense_reward_vq": "published",
        "dense_reward_mq": "published",
        "dense_reward_ta": "published",
    }
    metric_groups = {
        "dense_reward_vq": "alignment",
        "dense_reward_mq": "alignment",
        "dense_reward_ta": "alignment",
    }
    metric_info = {
        "dense_reward_vq": (
            "DenseReward Visual Quality score aggregated across windows "
            "(higher=better; raw unnormalized head by default)"
        ),
        "dense_reward_mq": (
            "DenseReward Motion Quality score aggregated across windows "
            "(higher=better; raw unnormalized head by default)"
        ),
        "dense_reward_ta": (
            "DenseReward Text Alignment score aggregated across windows "
            "(higher=better; raw unnormalized head by default)"
        ),
    }
    sources = {
        "dense_reward_vq": "DenseReward (2026) — https://arxiv.org/abs/2612.26930",
        "dense_reward_mq": "DenseReward (2026) — https://arxiv.org/abs/2612.26930",
        "dense_reward_ta": "DenseReward (2026) — https://arxiv.org/abs/2612.26930",
    }
    implementation_notes = (
        "Pinned NVIDIA/DenseReward (Qwen2-VL-2B step 881) in an isolated Python 3.12 "
        "managed environment; single-pass decoding of exact 24-FPS 1s window offsets "
        "(0, 3, 7, 10, 13, 16, 20, 23), full_frame and grid_2x2 modes, use_norm=False "
        "explicit, full region/window map stored in sidecar dense_reward.jsonl."
    )
    implementation_review = (
        "Offline unit/contract tests and GPU inference verified."
    )
    models = [
        {
            "id": DENSEREWARD_MODEL_REPO,
            "type": "huggingface",
            "task": "Qwen2-VL-2B dense spatiotemporal video reward model (VQ/MQ/TA)",
            "size": "8.83 GB",
            "auto_download": True,
            "notes": (
                f"Pinned revision {DENSEREWARD_MODEL_REVISION} "
                f"({DENSEREWARD_MODEL_SUBDIR}, step {DENSEREWARD_CHECKPOINT_STEP})"
            ),
        },
    ]
    default_config = {
        "temporal_alignment": "strict_24fps",
        "mode": "full_frame",
        "use_norm": False,
        "batch_size": 4,
        "window_frames": DEFAULT_WINDOW_FRAMES,
        "window_offsets": list(DEFAULT_WINDOW_OFFSETS),
        "window_stride_frames": None,
        "start_frame_offset": 0,
        "target_fps": DEFAULT_TARGET_FPS,
        "fps_tolerance": DEFAULT_FPS_TOLERANCE,
        "aggregation": "mean",
        "aggregate_scope": "full_frame",
        "default_prompt": "",
        "device": "auto",
        "dtype": "auto",
        "disable_flash_attn2": True,
        "checkpoint_dir": None,
        "source_dir": None,
        "model_repo": DENSEREWARD_MODEL_REPO,
        "model_revision": DENSEREWARD_MODEL_REVISION,
        "model_subdir": DENSEREWARD_MODEL_SUBDIR,
        "checkpoint_step": DENSEREWARD_CHECKPOINT_STEP,
        "scorer": None,
        "scorer_fn": None,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.temporal_alignment = str(
            self.config.get("temporal_alignment", "strict_24fps")
        )
        self.mode = str(self.config.get("mode", "full_frame"))
        if self.mode not in {"full_frame", "grid_2x2"}:
            raise ValueError(f"Unsupported DenseReward mode: {self.mode!r}")
        self.use_norm = bool(self.config.get("use_norm", False))
        self.batch_size = max(1, int(self.config.get("batch_size", 4)))
        self.window_frames = int(
            self.config.get("window_frames", DEFAULT_WINDOW_FRAMES)
        )
        self.window_offsets = _validate_window_offsets(
            self.config.get("window_offsets", DEFAULT_WINDOW_OFFSETS),
            self.window_frames,
        )
        raw_stride = self.config.get("window_stride_frames", None)
        self.window_stride_frames: Optional[int] = (
            int(raw_stride) if raw_stride is not None else None
        )
        self.start_frame_offset = max(0, int(self.config.get("start_frame_offset", 0)))
        self.target_fps = float(self.config.get("target_fps", DEFAULT_TARGET_FPS))
        self.fps_tolerance = float(
            self.config.get("fps_tolerance", DEFAULT_FPS_TOLERANCE)
        )
        self.aggregation = str(self.config.get("aggregation", "mean"))
        self.aggregate_scope = str(self.config.get("aggregate_scope", "full_frame"))
        if self.aggregate_scope not in {"full_frame", "all_regions"}:
            raise ValueError(
                f"Unsupported aggregate_scope: {self.aggregate_scope!r}"
            )
        self.default_prompt = str(self.config.get("default_prompt", ""))
        self._scorer: Any = self.config.get("scorer")
        self._scorer_fn: Optional[Callable[..., Any]] = self.config.get("scorer_fn")
        self._device: Optional[str] = None
        self._precision: str = "float32"
        self._cuda_capability: Optional[Tuple[int, int]] = None
        self._backend: Optional[str] = None
        self._ml_available: bool = False
        if self._scorer is not None or self._scorer_fn is not None:
            self._backend = "injected"
            self._ml_available = True

    def on_mount(self) -> None:
        if self._scorer is not None or self._scorer_fn is not None:
            self.setup()
            self._mounted = True
            return
        super().on_mount()

    def setup(self) -> None:
        if self._scorer is not None or self._scorer_fn is not None:
            self._backend = "injected"
            self._ml_available = True
            return
        if self.test_mode:
            return
        try:
            import torch
            from huggingface_hub import snapshot_download

            if bool(self.config.get("disable_flash_attn2", True)):
                os.environ.setdefault("DENSEREWARD_DISABLE_FLASH_ATTN2", "1")

            device = str(self.config.get("device", "auto"))
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._precision, self._cuda_capability = _resolve_precision(
                str(self.config.get("dtype", "auto")), device
            )
            torch_dtype = getattr(torch, self._precision)

            models_dir = self.config.get("models_dir")
            _ensure_densereward_source(
                models_dir,
                source_dir_override=self.config.get("source_dir"),
            )

            ckpt_override = self.config.get("checkpoint_dir")
            if ckpt_override:
                model_dir = Path(str(ckpt_override)).expanduser().resolve()
            else:
                subdir = str(self.config.get("model_subdir", DENSEREWARD_MODEL_SUBDIR))
                local_root = (
                    Path(models_dir).expanduser().resolve() / "dense_reward"
                    if models_dir
                    else None
                )
                snap = Path(
                    snapshot_download(
                        repo_id=str(
                            self.config.get("model_repo", DENSEREWARD_MODEL_REPO)
                        ),
                        revision=str(
                            self.config.get("model_revision", DENSEREWARD_MODEL_REVISION)
                        ),
                        allow_patterns=[f"{subdir}/*", "calibration.json", "licenses/*"],
                        local_dir=str(local_root) if local_root else None,
                    )
                )
                model_dir = snap / subdir if (snap / subdir).is_dir() else snap

            from densereward.inference import VideoVLMRewardInference

            step = int(self.config.get("checkpoint_step", DENSEREWARD_CHECKPOINT_STEP))
            self._scorer = VideoVLMRewardInference(
                str(model_dir),
                load_from_pretrained_step=step,
                device=device,
                dtype=torch_dtype,
            )
            self._backend = f"dense_reward:{self.mode}:{self._precision}"
            self._ml_available = True
        except Exception as exc:
            logger.warning("DenseReward setup failed: %s", exc)
            self._scorer = None
            self._backend = None
            self._ml_available = False

    def _score_inputs(
        self,
        frame_tensors: Sequence[Any],
        prompts: Sequence[str],
    ) -> Tuple[List[float], List[float], List[float]]:
        """Score prepared [T, C, H, W] RGB uint8 tensors in chunks of batch_size."""
        vq_all: List[float] = []
        mq_all: List[float] = []
        ta_all: List[float] = []

        for start in range(0, len(frame_tensors), self.batch_size):
            t_chunk = list(frame_tensors[start : start + self.batch_size])
            p_chunk = list(prompts[start : start + self.batch_size])
            if self._scorer_fn is not None:
                raw = self._scorer_fn(t_chunk, p_chunk, use_norm=self.use_norm)
            else:
                if self._scorer is None:
                    raise RuntimeError("DenseReward scorer is not initialized")
                import torch

                with torch.inference_mode():
                    raw = self._scorer.reward_from_frames(
                        t_chunk, p_chunk, use_norm=self.use_norm
                    )

            for dim, target_list in (("VQ", vq_all), ("MQ", mq_all), ("TA", ta_all)):
                vals = raw[dim]
                if hasattr(vals, "detach"):
                    vals = vals.detach().float().cpu().tolist()
                elif hasattr(vals, "tolist"):
                    vals = vals.tolist()
                if isinstance(vals, (int, float)):
                    vals = [vals]
                if len(vals) != len(t_chunk):
                    raise RuntimeError(
                        f"DenseReward returned {len(vals)} {dim} values for {len(t_chunk)} inputs"
                    )
                target_list.extend(float(v) for v in vals)

        return vq_all, mq_all, ta_all

    def _record_sidecar(
        self,
        sample: Sample,
        payload: Dict[str, Any],
        *,
        status: str,
        coverage: Optional[float],
        vq: Optional[float] = None,
        mq: Optional[float] = None,
        ta: Optional[float] = None,
    ) -> None:
        if self.pipeline is None:
            return
        self.pipeline.record_sidecar(
            sample,
            self.name,
            payload,
            summary={
                "status": status,
                "mode": self.mode,
                "temporal_alignment": self.temporal_alignment,
                "use_norm": self.use_norm,
                "dense_reward_vq": vq,
                "dense_reward_mq": mq,
                "dense_reward_ta": ta,
            },
            coverage=coverage,
        )

    def _record_failure(
        self,
        sample: Sample,
        status: str,
        reason: str,
        *,
        plan: Optional[Mapping[str, Any]] = None,
        prompt: str = "",
        prompt_source: str = "empty",
    ) -> None:
        logger.warning("DenseReward skipped %s (%s): %s", sample.path, status, reason)
        sample.validation_issues.append(
            ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message=f"DenseReward {status}: {reason}",
            )
        )
        payload: Dict[str, Any] = {
            "sample_id": str(sample.path),
            "status": status,
            "error": reason,
            "mode": self.mode,
            "temporal_alignment": self.temporal_alignment,
            "use_norm": self.use_norm,
            "aggregation": self.aggregation,
            "aggregate_scope": self.aggregate_scope,
            "crop_geometry_version": (
                CROP_GEOMETRY_DISJOINT_2X2
                if self.mode == "grid_2x2"
                else CROP_GEOMETRY_FULL_FRAME
            ),
            "prompt": prompt,
            "prompt_source": prompt_source,
            "model_repo": str(self.config.get("model_repo", DENSEREWARD_MODEL_REPO)),
            "model_revision": str(
                self.config.get("model_revision", DENSEREWARD_MODEL_REVISION)
            ),
            "checkpoint_step": int(
                self.config.get("checkpoint_step", DENSEREWARD_CHECKPOINT_STEP)
            ),
            "code_revision": DENSEREWARD_CODE_REVISION,
            "device": self._device or str(self.config.get("device", "auto")),
            "precision": self._precision,
            "entries": [],
        }
        if plan is not None:
            payload["plan"] = {k: v for k, v in plan.items() if k != "windows"}
            payload["unprocessed_tail_frames"] = plan.get("unprocessed_tail_frames")
            payload["unprocessed_tail_sec"] = plan.get("unprocessed_tail_sec")
        self._record_sidecar(
            sample,
            payload,
            status=status,
            coverage=float(plan.get("coverage", 0.0)) if plan is not None else 0.0,
        )

    def _prepare_sample_inputs(
        self,
        sample: Sample,
    ) -> Optional[Dict[str, Any]]:
        prompt, prompt_source = _resolve_prompt(sample, self.default_prompt)
        if not sample.path.is_file():
            self._record_failure(
                sample,
                "file_not_found",
                f"video file not found: {sample.path}",
                prompt=prompt,
                prompt_source=prompt_source,
            )
            return None

        t_dec0 = time.perf_counter()
        try:
            plan, frame_map = inspect_and_decode_video(
                sample.path,
                temporal_alignment=self.temporal_alignment,
                window_frames=self.window_frames,
                window_offsets=self.window_offsets,
                window_stride_frames=self.window_stride_frames,
                start_frame_offset=self.start_frame_offset,
                target_fps=self.target_fps,
                fps_tolerance=self.fps_tolerance,
            )
        except Exception as exc:
            self._record_failure(
                sample,
                "decode_failed",
                str(exc),
                prompt=prompt,
                prompt_source=prompt_source,
            )
            return None
        decode_sec = time.perf_counter() - t_dec0

        if plan["status"] != "ok":
            self._record_failure(
                sample,
                str(plan["status"]),
                str(plan.get("reason") or plan["status"]),
                plan=plan,
                prompt=prompt,
                prompt_source=prompt_source,
            )
            return None

        t_prep0 = time.perf_counter()
        first_frame = frame_map[plan["unique_frame_indices"][0]]
        height, width = int(first_frame.shape[0]), int(first_frame.shape[1])
        boxes = compute_crop_boxes(height, width, self.mode)

        use_torch = self._scorer is not None
        if use_torch:
            import torch
        else:
            torch = None

        tensors: List[Any] = []
        meta_rows: List[Dict[str, Any]] = []
        for win in plan["windows"]:
            win_rgb = np.stack([frame_map[idx] for idx in win["frame_indices"]], axis=0)
            # [T, H, W, C] -> [T, C, H, W] uint8 RGB
            win_chw = np.ascontiguousarray(np.transpose(win_rgb, (0, 3, 1, 2)))
            for box in boxes:
                x0, y0, x1, y1 = box["x0"], box["y0"], box["x1"], box["y1"]
                if box["region_kind"] == "full_frame":
                    crop_chw = win_chw
                else:
                    crop_chw = np.ascontiguousarray(win_chw[:, :, y0:y1, x0:x1])
                tensor = torch.from_numpy(crop_chw) if torch is not None else crop_chw
                tensors.append(tensor)
                meta_rows.append(
                    {
                        "sample_id": str(sample.path),
                        "window_index": int(win["window_index"]),
                        "region_id": box["region_id"],
                        "region_kind": box["region_kind"],
                        "crop_index": box["crop_index"],
                        "t0": float(win["t0"]),
                        "t1": float(win["t1"]),
                        "frame_indices": list(win["frame_indices"]),
                        "x0": int(x0),
                        "y0": int(y0),
                        "x1": int(x1),
                        "y1": int(y1),
                        "x0_norm": float(box["x0_norm"]),
                        "y0_norm": float(box["y0_norm"]),
                        "x1_norm": float(box["x1_norm"]),
                        "y1_norm": float(box["y1_norm"]),
                        "crop_geometry_version": box["crop_geometry_version"],
                    }
                )
        prepare_sec = time.perf_counter() - t_prep0

        return {
            "sample": sample,
            "prompt": prompt,
            "prompt_source": prompt_source,
            "plan": plan,
            "height": height,
            "width": width,
            "tensors": tensors,
            "meta_rows": meta_rows,
            "decode_sec": decode_sec,
            "prepare_sec": prepare_sec,
        }

    def _finalize_prepared(
        self,
        prep: Dict[str, Any],
        vq_vals: Sequence[float],
        mq_vals: Sequence[float],
        ta_vals: Sequence[float],
        *,
        forward_sec: float,
    ) -> None:
        sample: Sample = prep["sample"]
        plan: Dict[str, Any] = prep["plan"]
        meta_rows: List[Dict[str, Any]] = prep["meta_rows"]

        entries: List[Dict[str, Any]] = []
        agg_vq: List[float] = []
        agg_mq: List[float] = []
        agg_ta: List[float] = []

        for row, vq, mq, ta in zip(meta_rows, vq_vals, mq_vals, ta_vals):
            finite = math.isfinite(vq) and math.isfinite(mq) and math.isfinite(ta)
            entry = dict(row)
            entry.update(
                {
                    "VQ": float(vq) if math.isfinite(vq) else None,
                    "MQ": float(mq) if math.isfinite(mq) else None,
                    "TA": float(ta) if math.isfinite(ta) else None,
                    "status": "ok" if finite else "non_finite",
                }
            )
            entries.append(entry)
            include = (
                self.aggregate_scope == "all_regions"
                or row["region_kind"] == "full_frame"
            )
            if finite and include:
                agg_vq.append(float(vq))
                agg_mq.append(float(mq))
                agg_ta.append(float(ta))

        vq_score = _aggregate_dimension(agg_vq, self.aggregation)
        mq_score = _aggregate_dimension(agg_mq, self.aggregation)
        ta_score = _aggregate_dimension(agg_ta, self.aggregation)

        if vq_score is None or mq_score is None or ta_score is None:
            self._record_failure(
                sample,
                "non_finite",
                "DenseReward produced no finite VQ/MQ/TA window scores",
                plan=plan,
                prompt=prep["prompt"],
                prompt_source=prep["prompt_source"],
            )
            return

        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.dense_reward_vq = vq_score
        sample.quality_metrics.dense_reward_mq = mq_score
        sample.quality_metrics.dense_reward_ta = ta_score

        if plan["unprocessed_tail_frames"] > 0:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.INFO,
                    message=(
                        f"DenseReward unprocessed tail: {plan['unprocessed_tail_sec']:.3f}s "
                        f"({plan['unprocessed_tail_frames']} frames; "
                        f"coverage={plan['coverage']:.3f})"
                    ),
                )
            )

        payload: Dict[str, Any] = {
            "sample_id": str(sample.path),
            "status": "ok",
            "mode": self.mode,
            "temporal_alignment": self.temporal_alignment,
            "use_norm": self.use_norm,
            "aggregation": self.aggregation,
            "aggregate_scope": self.aggregate_scope,
            "overall_policy": (
                "separate_axes_only; mean(VQ,MQ,TA) is not equated to human Overall label"
            ),
            "crop_geometry_version": (
                CROP_GEOMETRY_DISJOINT_2X2
                if self.mode == "grid_2x2"
                else CROP_GEOMETRY_FULL_FRAME
            ),
            "prompt": prep["prompt"],
            "prompt_source": prep["prompt_source"],
            "frame_height": prep["height"],
            "frame_width": prep["width"],
            "native_fps": plan["native_fps"],
            "total_frames": plan["total_frames"],
            "duration_sec": plan["duration_sec"],
            "resampled": plan["resampled"],
            "vfr_suspected": plan["vfr_suspected"],
            "decoder_used": plan.get("decoder_used", "unknown"),
            "window_frames": plan["window_frames"],
            "window_stride_frames": plan["window_stride_frames"],
            "start_frame_offset": plan["start_frame_offset"],
            "window_offsets": plan["window_offsets"],
            "num_windows": plan["num_windows"],
            "num_model_inputs": len(entries),
            "unique_decoded_positions": len(plan["unique_frame_indices"]),
            "unique_frame_indices": plan["unique_frame_indices"],
            "unprocessed_head_frames": plan["unprocessed_head_frames"],
            "unprocessed_tail_frames": plan["unprocessed_tail_frames"],
            "unprocessed_tail_sec": plan["unprocessed_tail_sec"],
            "coverage": plan["coverage"],
            "aggregated": {
                "VQ": vq_score,
                "MQ": mq_score,
                "TA": ta_score,
            },
            "model_repo": str(self.config.get("model_repo", DENSEREWARD_MODEL_REPO)),
            "model_revision": str(
                self.config.get("model_revision", DENSEREWARD_MODEL_REVISION)
            ),
            "checkpoint_step": int(
                self.config.get("checkpoint_step", DENSEREWARD_CHECKPOINT_STEP)
            ),
            "code_revision": DENSEREWARD_CODE_REVISION,
            "device": self._device or str(self.config.get("device", "auto")),
            "precision": self._precision,
            "cuda_capability": (
                list(self._cuda_capability) if self._cuda_capability else None
            ),
            "batch_size": self.batch_size,
            "timings_sec": {
                "decode": round(float(prep["decode_sec"]), 6),
                "prepare": round(float(prep["prepare_sec"]), 6),
                "forward": round(float(forward_sec), 6),
            },
            "entries": entries,
        }
        self._record_sidecar(
            sample,
            payload,
            status="ok",
            coverage=float(plan["coverage"]),
            vq=vq_score,
            mq=mq_score,
            ta=ta_score,
        )

    def _run_sample(self, sample: Sample) -> None:
        prep = self._prepare_sample_inputs(sample)
        if prep is None:
            return
        t_fwd0 = time.perf_counter()
        try:
            prompts = [prep["prompt"]] * len(prep["tensors"])
            vq_vals, mq_vals, ta_vals = self._score_inputs(prep["tensors"], prompts)
        except Exception as exc:
            self._record_failure(
                sample,
                "inference_failed",
                str(exc),
                plan=prep["plan"],
                prompt=prep["prompt"],
                prompt_source=prep["prompt_source"],
            )
            return
        forward_sec = time.perf_counter() - t_fwd0
        self._finalize_prepared(prep, vq_vals, mq_vals, ta_vals, forward_sec=forward_sec)

    def process_batch(self, samples: List[Sample]) -> List[Sample]:
        if not self._ml_available:
            return samples

        prepared: List[Dict[str, Any]] = []
        for sample in samples:
            if not sample.is_video or is_in_memory_path(sample.path):
                continue
            item = self._prepare_sample_inputs(sample)
            if item is not None:
                prepared.append(item)

        if not prepared:
            return samples

        # Pack model inputs across the batch, falling back to per-sample isolation on error.
        flat_tensors: List[Any] = []
        flat_prompts: List[str] = []
        slices: List[Tuple[int, int]] = []
        for item in prepared:
            start = len(flat_tensors)
            flat_tensors.extend(item["tensors"])
            flat_prompts.extend([item["prompt"]] * len(item["tensors"]))
            slices.append((start, len(flat_tensors)))

        t_fwd0 = time.perf_counter()
        try:
            vq_all, mq_all, ta_all = self._score_inputs(flat_tensors, flat_prompts)
            total_fwd = time.perf_counter() - t_fwd0
            total_inputs = max(1, len(flat_tensors))
            for item, (s0, s1) in zip(prepared, slices):
                share_fwd = total_fwd * ((s1 - s0) / float(total_inputs))
                self._finalize_prepared(
                    item,
                    vq_all[s0:s1],
                    mq_all[s0:s1],
                    ta_all[s0:s1],
                    forward_sec=share_fwd,
                )
            return samples
        except Exception as batch_exc:
            logger.warning(
                "DenseReward batch forward failed (%s); isolating %d samples individually",
                batch_exc,
                len(prepared),
            )

        for item in prepared:
            t_i0 = time.perf_counter()
            try:
                prompts = [item["prompt"]] * len(item["tensors"])
                vq_vals, mq_vals, ta_vals = self._score_inputs(item["tensors"], prompts)
                self._finalize_prepared(
                    item,
                    vq_vals,
                    mq_vals,
                    ta_vals,
                    forward_sec=time.perf_counter() - t_i0,
                )
            except Exception as item_exc:
                self._record_failure(
                    item["sample"],
                    "inference_failed",
                    str(item_exc),
                    plan=item["plan"],
                    prompt=item["prompt"],
                    prompt_source=item["prompt_source"],
                )
        return samples

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video or is_in_memory_path(sample.path):
            return sample
        self._run_sample(sample)
        return sample
