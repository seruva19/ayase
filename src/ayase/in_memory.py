"""Validated, borrowed RGB buffers for synchronous pipeline evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Literal, Optional, Sequence, Union
from urllib.parse import quote
from uuid import uuid4

import numpy as np

from .models import CaptionMetadata, ImageMetadata, Sample, VideoMetadata
from .runtime import readonly_view

IN_MEMORY_SCHEME = "rgb://"


def _memory_path(path: Union[str, Path]) -> Optional[Path]:
    # Windows abspath may prepend a drive and cwd to the normalized rgb:\ prefix.
    text = str(path).replace("\\", "/")
    match = re.search(r"(?:^|/)rgb:/+", text, re.IGNORECASE)
    return Path(IN_MEMORY_SCHEME + text[match.end():]) if match else None


def is_in_memory_path(path: Union[str, Path]) -> bool:
    return _memory_path(path) is not None


def _finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(eq=False)
class InMemoryMedia:
    """An RGB image or video. Keep the source buffer unchanged during evaluation."""

    frames: Any = field(repr=False)
    content_version: str
    fps: Optional[float] = None
    timestamps: Optional[Sequence[float]] = None
    ordinals: Optional[Sequence[int]] = None
    input_protocol: Literal["pre_codec_rgb", "decoded_video_rgb"] = "pre_codec_rgb"
    group_id: Optional[str] = None
    candidate_id: Optional[str] = None
    condition: Optional[str] = None
    caption: Optional[str] = None
    reference: Optional[Union[Path, str, InMemoryMedia]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    sample_id: Optional[str] = None
    transfer_ms: float = field(init=False, default=0.0)
    cuda_sync_ms: float = field(init=False, default=0.0)
    _identifier: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.content_version, str) or not self.content_version.strip():
            raise ValueError("content_version must be a non-empty string")
        if self.input_protocol not in ("pre_codec_rgb", "decoded_video_rgb"):
            raise ValueError("Unknown RGB input_protocol")
        for name in ("group_id", "candidate_id", "condition", "caption", "sample_id"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
        if self.reference is not None and not isinstance(self.reference, (Path, str, InMemoryMedia)):
            raise ValueError("reference must be a path or InMemoryMedia")
        if not isinstance(self.frames, np.ndarray):
            try:
                import torch
            except ImportError as exc:
                raise ValueError("Expected a uint8 array or tensor") from exc

            tensor = self.frames
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
                raise ValueError("Expected a uint8 array or tensor")
            if tensor.is_cuda:
                start = perf_counter()
                torch.cuda.synchronize(tensor.device)
                self.cuda_sync_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            self.frames = tensor.detach().contiguous().cpu().numpy()
            self.transfer_ms = (perf_counter() - start) * 1000
        if (self.frames.dtype != np.uint8 or self.frames.ndim not in (3, 4)
                or self.frames.shape[-1] != 3 or min(self.frames.shape) <= 0):
            raise ValueError("Expected non-empty uint8 RGB [H,W,3] or [T,H,W,3]")
        self.frames = readonly_view(self.frames)
        if self.fps is not None:
            if not _finite(self.fps) or self.fps <= 0:
                raise ValueError("fps must be finite and positive")
            self.fps = float(self.fps)
        elif self.is_video and self.timestamps is None and self.ordinals is None:
            raise ValueError("Video requires fps, timestamps or ordinals")
        for name in ("timestamps", "ordinals"):
            values = getattr(self, name)
            if values is None:
                continue
            try:
                values = tuple(values)
            except TypeError as exc:
                raise ValueError(f"Expected a sequence of {name}") from exc
            if len(values) != self.num_frames:
                raise ValueError(f"Expected one {name} entry per frame")
            if name == "timestamps":
                if not all(_finite(v) for v in values):
                    raise ValueError("timestamps must be finite")
                self.timestamps = tuple(map(float, values))
            else:
                if not all(isinstance(v, Integral) and not isinstance(v, bool) and v >= 0
                           for v in values):
                    raise ValueError("ordinals must be non-negative integers")
                self.ordinals = tuple(map(int, values))
            if any(a > b for a, b in zip(values, values[1:])):
                raise ValueError(f"{name} must be nondecreasing")
        if not math.isfinite(self.duration):
            raise ValueError("Video duration must be finite")
        self._identifier = self.sample_id or self.candidate_id or uuid4().hex

    @property
    def is_video(self) -> bool:
        return self.frames.ndim == 4

    @property
    def num_frames(self) -> int:
        return self.frames.shape[0] if self.is_video else 1

    @property
    def height(self) -> int:
        return self.frames.shape[-3]

    @property
    def width(self) -> int:
        return self.frames.shape[-2]

    @property
    def duration(self) -> float:
        if self.fps:
            return self.num_frames / self.fps
        if self.timestamps:
            return self.timestamps[-1] - self.timestamps[0]
        return 0.0

    def cache_state_key(self) -> tuple[Any, ...]:
        return (
            "in_memory", self.input_protocol, self.content_version, self.group_id,
            self.candidate_id, self.frames.shape, (self.fps, self.timestamps, self.ordinals),
            self.condition, self._identifier,
        )

    @property
    def synthetic_path(self) -> Path:
        parts = (self.group_id, self.candidate_id, self._identifier)
        prefix = "/".join(quote(item, safe="").replace(".", "%2E") for item in parts if item)
        digest = hashlib.sha256(json.dumps(self.cache_state_key()).encode()).hexdigest()
        return Path(f"{IN_MEMORY_SCHEME}{prefix}/{digest}")

    def to_sample(self) -> Sample:
        """Copy only JSON data into the result, never retain a borrowed buffer."""
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary")
        try:
            metadata = json.loads(json.dumps(self.metadata, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain only finite JSON data") from exc
        for name in ("input_protocol", "content_version", "group_id", "candidate_id",
                     "condition", "sample_id"):
            value = getattr(self, name)
            if value is not None:
                metadata[name] = value
        reference = self.reference
        if isinstance(reference, InMemoryMedia):
            reference = reference.synthetic_path
        sample = Sample(
            path=self.synthetic_path, is_video=self.is_video, metadata=metadata,
            input_version=self.content_version,
            reference_path=Path(reference) if reference is not None else None,
        )
        if self.caption is not None:
            sample.caption = CaptionMetadata(text=self.caption, length=len(self.caption))
        if self.is_video:
            sample.video_metadata = VideoMetadata(
                width=self.width, height=self.height, frame_count=self.num_frames,
                fps=self.fps or 0.0, duration=self.duration, file_size=self.frames.nbytes,
            )
        else:
            sample.image_metadata = ImageMetadata(
                width=self.width, height=self.height, channels=3, format="RGB",
                file_size=self.frames.nbytes,
            )
        return sample


RgbVideoInput = InMemoryMedia
