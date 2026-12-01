"""Synthetic intervention pairs for calibrating video metrics in Ayase.

These are Ayase substitutions inspired by IsoVRBench, not a reproduction of
its benchmark. Table 1 of https://arxiv.org/abs/2610.17234 includes different
interventions, including re-rendering. No ranking or perceptibility is implied:
an intervention can be imperceptible on particular content.

``generate_intervention_pair`` accepts RGB-like video arrays in ``(T,H,W,C)``
order (one, three, or four channels), or grayscale arrays in ``(T,H,W)`` order.
Frames must be uint8, uint16, or finite floating-point values in [0, 1]. Audio,
when supplied, is PCM in ``(samples,)`` or ``(samples, channels)`` order. Both
clips own independent copies of their arrays and retain the original timing.

The named interventions and their optional keyword parameters are:

* ``frame_shuffle``: seeded frame permutation, guaranteed to change indices.
* ``reversal``: reverse temporal order.
* ``local_freeze``: ``start`` (seeded by default), ``length`` (default 2);
  hold the first frame across that contiguous interval.
* ``spatial_jitter``: ``max_shift`` (default 1 pixel); independently shift
  frames with edge replication and no wraparound.
* ``blur``: ``kernel_size`` (default 3); an odd Gaussian kernel of at least 3.
* ``color_shift``: ``offsets`` (default (0.1, -0.05, 0.02)) in normalized
  pixel units for the first three channels, clipped to their valid range; at
  least one offset must be nonzero.
* ``single_frame_duplication``: ``target_index`` (seeded by default); replace
  that frame with its predecessor, keeping the original frame count.
* ``av_desync``: ``shift_seconds`` (default 0.1); positive delays audio with
  silence padding, negative advances it, without wrapping or changing video.

All random choices use the supplied seed. Missing audio makes ``av_desync``
inapplicable and raises ``InterventionNotApplicable``. Invalid data or
parameters raise ``ValueError`` (unknown keywords raise ``TypeError``).
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Optional, Tuple

import numpy as np

INTERVENTIONS = (
    "frame_shuffle",
    "reversal",
    "local_freeze",
    "spatial_jitter",
    "blur",
    "color_shift",
    "single_frame_duplication",
    "av_desync",
)


class InterventionNotApplicable(ValueError):
    """The intervention requires media absent from, or too small for, a clip."""


@dataclass(frozen=True, eq=False)
class CalibrationClip:
    """An independently owned video and optional audio snapshot."""

    frames: np.ndarray
    fps: float
    audio: Optional[np.ndarray] = None
    sample_rate: Optional[int] = None


def _integer(value, name, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _validate_video(frames):
    if not isinstance(frames, np.ndarray) or frames.ndim not in (3, 4):
        raise ValueError("frames must be a (T,H,W) or (T,H,W,C) NumPy array")
    if any(size == 0 for size in frames.shape):
        raise ValueError("frames must have non-empty dimensions")
    if frames.ndim == 4 and frames.shape[-1] not in (1, 3, 4):
        raise ValueError("frames must have one, three, or four channels")
    if frames.dtype in (np.dtype("uint8"), np.dtype("uint16")):
        return
    if np.issubdtype(frames.dtype, np.floating):
        if np.all(np.isfinite(frames)) and np.all((frames >= 0) & (frames <= 1)):
            return
        raise ValueError("floating-point frames must be finite and in [0, 1]")
    raise ValueError("frames must have dtype uint8, uint16, or normalized float")


def _validate_audio(audio, sample_rate):
    if audio is None:
        if sample_rate is not None:
            raise ValueError("sample_rate requires audio")
        return None
    if not isinstance(audio, np.ndarray) or audio.ndim not in (1, 2):
        raise ValueError("audio must be a (samples,) or (samples, channels) NumPy array")
    if any(size == 0 for size in audio.shape):
        raise ValueError("audio must have non-empty dimensions")
    if not (np.issubdtype(audio.dtype, np.integer) or np.issubdtype(audio.dtype, np.floating)):
        raise ValueError("audio must contain integer or floating-point PCM samples")
    if np.issubdtype(audio.dtype, np.floating) and not np.all(np.isfinite(audio)):
        raise ValueError("audio samples must be finite")
    return _integer(sample_rate, "sample_rate", minimum=1)


def _require_multiple_frames(frames, name):
    if len(frames) < 2:
        raise InterventionNotApplicable(f"{name} requires at least two frames")


def _frame_shuffle(frames, rng):
    _require_multiple_frames(frames, "frame_shuffle")
    order = rng.permutation(len(frames))
    if np.array_equal(order, np.arange(len(frames))):
        order = np.roll(order, 1)
    return frames[order]


def _reversal(frames, rng):
    _require_multiple_frames(frames, "reversal")
    return frames[::-1].copy()


def _local_freeze(frames, rng, *, start=None, length=2):
    _require_multiple_frames(frames, "local_freeze")
    length = _integer(length, "length", minimum=2)
    if length > len(frames):
        raise ValueError("length cannot exceed the number of frames")
    if start is None:
        start = int(rng.integers(0, len(frames) - length + 1))
    else:
        start = _integer(start, "start", minimum=0)
        if start + length > len(frames):
            raise ValueError("freeze interval must fit within the clip")
    result = frames.copy()
    result[start + 1 : start + length] = frames[start]
    return result


def _spatial_jitter(frames, rng, *, max_shift=1):
    max_shift = _integer(max_shift, "max_shift", minimum=1)
    height, width = frames.shape[1:3]
    if height == width == 1:
        raise InterventionNotApplicable("spatial_jitter requires a spatial dimension above 1")
    max_y, max_x = min(max_shift, height - 1), min(max_shift, width - 1)
    result = np.empty_like(frames)
    for index, frame in enumerate(frames):
        dy = int(rng.integers(-max_y, max_y + 1))
        dx = int(rng.integers(-max_x, max_x + 1))
        if dy == dx == 0:
            if max_x:
                dx = 1
            else:
                dy = 1
        y = np.clip(np.arange(height) - dy, 0, height - 1)
        x = np.clip(np.arange(width) - dx, 0, width - 1)
        result[index] = frame[y[:, None], x[None, :]]
    return result


def _blur(frames, rng, *, kernel_size=3):
    kernel_size = _integer(kernel_size, "kernel_size", minimum=3)
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")

    import cv2

    result = np.empty_like(frames)
    for index, frame in enumerate(frames):
        blurred = cv2.GaussianBlur(
            frame.astype(np.float64), (kernel_size, kernel_size), 0, borderType=cv2.BORDER_REPLICATE
        ).reshape(frame.shape)
        if np.issubdtype(frames.dtype, np.integer):
            blurred = np.rint(np.clip(blurred, 0, np.iinfo(frames.dtype).max))
        result[index] = blurred.astype(frames.dtype)
    return result


def _color_shift(frames, rng, *, offsets=(0.1, -0.05, 0.02)):
    if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
        raise InterventionNotApplicable("color_shift requires three or four video channels")
    try:
        offsets = np.asarray(offsets, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("offsets must contain three finite numbers in [-1, 1]") from exc
    if offsets.shape != (3,) or not np.all(np.isfinite(offsets)) or np.any(np.abs(offsets) > 1):
        raise ValueError("offsets must contain three finite numbers in [-1, 1]")
    if not np.any(offsets):
        raise ValueError("at least one color offset must be nonzero")
    maximum = np.iinfo(frames.dtype).max if np.issubdtype(frames.dtype, np.integer) else 1.0
    result = frames.copy()
    for index, frame in enumerate(frames):
        shifted = np.clip(frame[..., :3].astype(np.float64) + offsets * maximum, 0, maximum)
        if np.issubdtype(frames.dtype, np.integer):
            shifted = np.rint(shifted)
        result[index, ..., :3] = shifted.astype(frames.dtype)
    return result


def _single_frame_duplication(frames, rng, *, target_index=None):
    _require_multiple_frames(frames, "single_frame_duplication")
    if target_index is None:
        target_index = int(rng.integers(1, len(frames)))
    else:
        target_index = _integer(target_index, "target_index", minimum=1)
        if target_index >= len(frames):
            raise ValueError("target_index must be less than the number of frames")
    result = frames.copy()
    result[target_index] = frames[target_index - 1]
    return result


_VIDEO_INTERVENTIONS = {
    "frame_shuffle": _frame_shuffle,
    "reversal": _reversal,
    "local_freeze": _local_freeze,
    "spatial_jitter": _spatial_jitter,
    "blur": _blur,
    "color_shift": _color_shift,
    "single_frame_duplication": _single_frame_duplication,
}


def _av_desync(audio, sample_rate, *, shift_seconds=0.1):
    if audio is None:
        raise InterventionNotApplicable("av_desync requires an audio track and sample_rate")
    shift_seconds = _real(shift_seconds, "shift_seconds")
    sample_shift = shift_seconds * sample_rate
    if not math.isfinite(sample_shift) or abs(sample_shift) >= len(audio):
        raise ValueError("audio shift must be shorter than the audio track")
    sample_shift = round(sample_shift)
    if sample_shift == 0 or abs(sample_shift) >= len(audio):
        raise ValueError("audio shift must be at least one sample and shorter than the track")
    silence = (int(np.iinfo(audio.dtype).max) + 1) // 2 if audio.dtype.kind == "u" else 0
    result = np.full_like(audio, silence)
    if sample_shift > 0:
        result[sample_shift:] = audio[:-sample_shift]
    else:
        result[:sample_shift] = audio[-sample_shift:]
    return result


def generate_intervention_pair(
    name: str,
    frames: np.ndarray,
    fps: float,
    *,
    audio: Optional[np.ndarray] = None,
    sample_rate: Optional[int] = None,
    seed: int = 0,
    **parameters,
) -> Tuple[CalibrationClip, CalibrationClip]:
    """Return independently owned ``(clean, perturbed)`` clips for ``name``.

    Intervention parameters are listed in the module docstring. Video and audio
    lengths, dtypes, dimensions, FPS and sample rate are preserved. Input arrays
    and the returned clips do not share memory. For ``av_desync``, the sample
    offset is ``round(shift_seconds * sample_rate)``; it must be nonzero and
    smaller than the audio length.
    """
    if not isinstance(name, str) or name not in INTERVENTIONS:
        raise ValueError(f"unknown intervention: {name!r}")
    _validate_video(frames)
    fps = _real(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    sample_rate = _validate_audio(audio, sample_rate)
    rng = np.random.default_rng(_integer(seed, "seed", minimum=0))
    clean = CalibrationClip(
        frames.copy(), fps, None if audio is None else audio.copy(), sample_rate
    )
    if name == "av_desync":
        new_frames = clean.frames.copy()
        new_audio = _av_desync(clean.audio, sample_rate, **parameters)
    else:
        new_frames = _VIDEO_INTERVENTIONS[name](clean.frames, rng, **parameters)
        new_audio = None if clean.audio is None else clean.audio.copy()
    return clean, CalibrationClip(new_frames, fps, new_audio, sample_rate)
