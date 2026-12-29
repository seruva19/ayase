"""Image utility functions for Ayase.

Provides small loading and conversion helpers used by image-level metrics and
downstream adapters that need a public image API without constructing a full
pipeline.
"""

from __future__ import annotations

import io
import logging
from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from .in_memory import InMemoryMedia, is_in_memory_path

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}


def is_image_path(path: Path) -> bool:
    """Return True when *path* has a supported still-image extension."""
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video_path(path: Path) -> bool:
    """Return True when *path* has a supported video extension."""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def _registered_media(path: Path) -> Optional[InMemoryMedia]:
    from .runtime import current_pipeline

    pipeline = current_pipeline()
    return pipeline._memory_input(path) if pipeline is not None else None


def _rgb_frame(
    media: InMemoryMedia, index: int, color: str, size: Optional[tuple[int, int]] = None
) -> np.ndarray:
    from .runtime import readonly_view

    frame = media.frames[index] if media.is_video else media.frames
    if color == "bgr":
        frame = frame[..., ::-1]
    elif color == "gray":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if size is not None:
        frame = cv2.resize(frame, size)
    return readonly_view(frame)


def load_pil_image(path: Path, mode: str = "RGB") -> Optional[Image.Image]:
    """Load a still image as a PIL image."""
    if is_in_memory_path(path):
        frame = load_image_array(path)
        return Image.fromarray(frame).convert(mode) if frame is not None else None
    try:
        with Image.open(path) as img:
            return img.convert(mode)
    except Exception as e:
        logger.debug("Failed to load image %s: %s", path, e)
        return None


def load_image_array(path: Path, color: str = "rgb") -> Optional[np.ndarray]:
    """Load a still image into a numpy array.

    ``color`` can be ``"rgb"``, ``"bgr"``, or ``"gray"``.
    """
    if is_in_memory_path(path):
        media = _registered_media(path)
        return _rgb_frame(media, media.num_frames // 2, color) if media is not None else None
    try:
        flag = cv2.IMREAD_GRAYSCALE if color == "gray" else cv2.IMREAD_COLOR
        arr = cv2.imread(str(path), flag)
        if arr is None:
            return None
        if color == "rgb" and arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return arr
    except Exception as e:
        logger.debug("Failed to load image array %s: %s", path, e)
        return None


def image_from_bytes(data: bytes, mode: str = "RGB") -> Optional[Image.Image]:
    """Decode image bytes into a PIL image."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert(mode)
    except Exception as e:
        logger.debug("Failed to decode image bytes: %s", e)
        return None


def load_representative_frame(path: Path, color: str = "rgb") -> Optional[np.ndarray]:
    """Load a still image or the middle frame of a video into a numpy array.

    ``color`` is ``"rgb"`` (default), ``"bgr"``, or ``"gray"``. The returned
    array is ALWAYS a READ-ONLY numpy array (``writeable=False``) — both when a
    pipeline is active (a zero-copy view over the shared per-sample frame cache)
    and on the uncached fallback path. Do not mutate it in place; call
    ``frame.copy()`` first if you need a writable array. Returns ``None`` when
    the frame cannot be decoded.
    """
    if is_in_memory_path(path):
        return load_image_array(path, color=color)
    pipeline = None
    try:
        from .runtime import current_pipeline

        pipeline = current_pipeline()
        if pipeline is not None and hasattr(pipeline, "load_representative_frame"):
            return pipeline.load_representative_frame(path, color=color)
    except Exception:
        if getattr(pipeline, "video_decode_timeout", 0):
            raise
    # Uncached fallback: mark read-only so the contract is identical to the
    # cached path — a module mutating a returned frame fails in tests too,
    # rather than only in production under a live pipeline.
    from .runtime import readonly_view

    frame = _load_representative_frame_uncached(path, color=color)
    return readonly_view(frame) if frame is not None else None


def _load_representative_frame_uncached(path: Path, color: str = "rgb") -> Optional[np.ndarray]:
    """Uncached implementation for loading a representative frame."""
    path = Path(path)
    if is_image_path(path):
        return load_image_array(path, color=color)
    if not is_video_path(path):
        return load_image_array(path, color=color)

    frames = _FrameCache(0).read(path, (), None, color)
    return frames[0] if frames else None


def sample_frames(
    path: Path, max_frames: int = 8, color: str = "rgb", *,
    known_count_only: bool = False, floor_stride: bool = False,
    ordinals: Optional[Sequence[int]] = None,
) -> List[np.ndarray]:
    """Load uniformly spaced frames from a video, or one frame for an image.

    By default the grid uses sequential frame ordinals, independent of FPS.
    Explicit ``ordinals`` override the grid and preserve order and repeats.
    For elapsed seconds, resolve a complete PTS timeline with
    ``video_alignment.pts_indices`` first. None indicates unavailable alignment.

    ``max_frames`` caps the number of frames; ``color`` is ``"rgb"`` (default),
    ``"bgr"``, or ``"gray"``. The returned arrays are ALWAYS READ-ONLY
    (``writeable=False``) — both when a pipeline is active (zero-copy views over
    the shared per-sample cache of individual decoded frames) and
    on the uncached fallback path. The returned list is fresh each call, but
    the pixel buffers may be shared. Do NOT mutate
    returned frames in place — copy first (``frame.copy()``) if you need to
    write. Returns an empty list when no frames can be decoded.
    Set ``known_count_only`` when the metric requires indexed sampling and
    must skip streams without a positive frame count. Use floor_stride for
    known video inputs, including uncommon suffixes. It takes at most max_frames
    at a step of max(1, total // max_frames).
    """
    if is_in_memory_path(path):
        from .runtime import current_pipeline

        pipeline = current_pipeline()
        if pipeline is None:
            return []
        return pipeline.sample_frames(
            path, max_frames=max_frames, color=color, floor_stride=floor_stride, ordinals=ordinals
        )
    if ordinals is not None:
        from .runtime import current_pipeline

        pipeline = current_pipeline()
        if pipeline is not None:
            return pipeline.sample_frames(path, color=color, ordinals=ordinals)
        return _FrameCache(0).read(Path(path), (), max_frames, color, ordinals=ordinals)

    pipeline = None
    try:
        from .runtime import current_pipeline

        pipeline = current_pipeline()
        if pipeline is not None and hasattr(pipeline, "sample_frames"):
            if floor_stride:
                return pipeline.sample_frames(
                    path, max_frames=max_frames, color=color, floor_stride=True
                )
            if known_count_only:
                return pipeline.sample_frames(
                    path, max_frames=max_frames, color=color, known_count_only=True
                )
            return pipeline.sample_frames(path, max_frames=max_frames, color=color)
    except Exception:
        if getattr(pipeline, "video_decode_timeout", 0):
            raise
    # Uncached fallback: return read-only views so the contract matches the
    # cached path (a violating in-place mutation fails in tests, not only in
    # production under a live pipeline).
    from .runtime import clone_frames

    if known_count_only or floor_stride:
        return clone_frames(
            _sample_frames_uncached_detailed(
                path, max_frames, color, known_count_only=True, floor_stride=floor_stride
            )[0]
        )
    return clone_frames(_sample_frames_uncached(path, max_frames=max_frames, color=color))


def _convert_frame_color(frame: np.ndarray, color: str) -> np.ndarray:
    """Convert a decoded BGR frame to the requested color space."""
    if color == "gray":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if color == "rgb":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame  # "bgr" (native) or any passthrough


def _video_indices(
    total: int, max_frames: Optional[int], *, floor_stride: bool = False
) -> Iterable[int]:
    if total <= 0 or (max_frames is not None and max_frames <= 0):
        return ()
    if max_frames is None:
        return (total // 2,)
    if max_frames >= total:
        return range(total)
    if floor_stride:
        return range(0, total, max(1, total // max_frames))[:max_frames]
    return map(int, np.linspace(0, total - 1, min(max_frames, total), dtype=int))


def sample_video_pairs(
    sample_path: str, reference_path: str, max_frames: int
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Yield BGR pairs on the common frame-index grid of two videos.

    Use the shorter stream to build the grid from consecutive reads.
    Publish complete grids only. Decord rejects recovered frames.
    """
    from .runtime import current_pipeline

    if getattr(current_pipeline(), "_video_decoder", "opencv") == "decord":
        try:
            from decord import VideoReader

            sample = VideoReader(sample_path, fault_tol=1e-9)
            reference = VideoReader(reference_path, fault_tol=1e-9)
            total = min(len(sample), len(reference))
            indices = list(_video_indices(total, max_frames))
            if not indices:
                return
            samples = sample.get_batch(indices).asnumpy()
            references = reference.get_batch(indices).asnumpy()
        except Exception as exc:
            logger.warning(
                "Decord could not decode video pair %s and %s: %s",
                sample_path, reference_path, exc,
            )
            return
        for frame, reference_frame in zip(samples, references):
            yield (
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                cv2.cvtColor(reference_frame, cv2.COLOR_RGB2BGR),
            )
        return

    sample_capture = cv2.VideoCapture(sample_path)
    try:
        reference_capture = cv2.VideoCapture(reference_path)
        try:
            if not hasattr(sample_capture, "grab") or not hasattr(reference_capture, "grab"):
                total = min(
                    int(sample_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                    int(reference_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                )
                if total <= 0:
                    return
                for index in _video_indices(total, max_frames):
                    sample_capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    reference_capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    sample_ok, frame = sample_capture.read()
                    reference_ok, reference_frame = reference_capture.read()
                    if sample_ok and reference_ok:
                        yield frame, reference_frame
                return
            total = 0
            while sample_capture.grab() and reference_capture.grab():
                total += 1
        finally:
            reference_capture.release()
    finally:
        sample_capture.release()

    indices = list(_video_indices(total, max_frames))
    if indices:
        left = sample_frames(Path(sample_path), color="bgr", ordinals=indices)
        right = sample_frames(Path(reference_path), color="bgr", ordinals=indices)
        if len(left) == len(right) == len(indices):
            yield from zip(left, right)


DEFAULT_FRAME_CACHE_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class FrameRequest:
    """One consumer's grid. Size is (width, height), times are elapsed seconds."""

    mode: str = "uniform"
    limit: Optional[int] = 8
    ordinals: Sequence[int] = ()
    timestamps: Sequence[float] = ()
    pts: Sequence[float] = ()
    color: str = "bgr"
    size: Optional[tuple[int, int]] = None
    preserve_repeats: bool = True
    known_count_only: bool = False

    def __post_init__(self) -> None:
        # Freeze caller-owned lists and normalize NumPy scalar inputs for the wire format.
        for name in ("ordinals", "timestamps", "pts", "size"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, tuple(
                    v.item() if isinstance(v, np.generic) else v for v in values
                ))
        if isinstance(self.limit, np.integer):
            object.__setattr__(self, "limit", int(self.limit))

    def indices(self, total: int, known: bool = True) -> Sequence[int]:
        if not known and (self.known_count_only or self.mode == "floor_stride"):
            return ()
        if self.mode == "middle":
            return tuple(_video_indices(total, None))
        if self.mode not in ("ordinals", "timestamps"):
            return tuple(_video_indices(total, self.limit, floor_stride=self.mode == "floor_stride"))
        positions = self.ordinals
        if self.mode == "timestamps":
            from .video_alignment import pts_indices

            if len(self.pts) != total:
                return ()
            positions = pts_indices(self.pts, self.timestamps)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
               or not 0 <= i < total for i in positions):
            return ()
        indices = tuple(map(int, positions))
        return indices if self.preserve_repeats else tuple(dict.fromkeys(indices))


@dataclass
class FrameCacheStats:
    """Decoded counts materialized frames, returned counts deliveries including repeats."""

    opens: int = 0
    seeks: int = 0
    frames_decoded: int = 0
    frames_returned: int = 0
    cache_hits: int = 0
    evictions: int = 0

    def add(self, counters: dict[str, int]) -> None:
        for name, value in counters.items():
            setattr(self, name, getattr(self, name) + value)


def coalesce_frame_requests(
    total: int, requests: Sequence[FrameRequest], known: bool = True,
) -> tuple[list[int], list[list[int]]]:
    """Return unique decode ordinals and per-request offsets into that sorted grid."""
    grids = [request.indices(total, known) for request in requests]
    indices = sorted({i for grid in grids for i in grid})
    offsets = {index: offset for offset, index in enumerate(indices)}
    return indices, [[offsets[i] for i in grid] for grid in grids]


def _prefer_seek(
    cap: cv2.VideoCapture, indices: Sequence[int], total: int, budget: int,
) -> bool:
    unique = sorted(set(indices))
    if not unique or total < 12 * len(unique):
        return False
    if unique[-1] >= total:
        return False
    if len(unique) == 1:
        return True
    span = unique[-1] - unique[0]
    # Require wider spacing when the grid exceeds the available pixel budget.
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    gap = 24 if width * height * 3 * len(unique) > budget else 12
    return span >= gap * (len(unique) - 1)


def _selection_indices(
    total: int, limit: Optional[int],
    *, floor_stride: bool = False, requests=(), known=True,
) -> Iterable[int]:
    if requests:
        return sorted({i for request in requests for i in request.indices(total, known)})
    return _video_indices(total, limit, floor_stride=floor_stride)


class _FrameCache:
    """Byte-bounded LRU for exact decoded frames in a sample or batch."""

    def __init__(self, max_bytes: int = DEFAULT_FRAME_CACHE_BYTES) -> None:
        self.stats = FrameCacheStats()
        self._unknown: set[tuple[Any, ...]] = set()
        self._max_bytes = max(0, max_bytes)
        self.bytes_used = 0
        self.last_error: Optional[str] = None
        self._frames: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._totals: dict[tuple[Any, ...], int] = {}

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        self._max_bytes = max(0, value)
        self._make_room(0)

    def _make_room(self, size: int) -> None:
        while self.bytes_used + size > self.max_bytes:
            _, evicted = self._frames.popitem(last=False)
            self.bytes_used -= evicted.nbytes
            self.stats.evictions += 1

    def reset_stats(self) -> None:
        self.stats = FrameCacheStats()

    def stats_snapshot(self) -> dict[str, int]:
        return asdict(self.stats)

    def clear(self) -> None:
        self._unknown.clear()
        self._frames.clear()
        self._totals.clear()
        self.bytes_used = 0

    def absorb(self, decoded: "_FrameCache") -> None:
        if decoded is self:
            return
        self.stats.add(decoded.stats_snapshot())
        self._unknown.difference_update(decoded._totals)
        self._unknown.update(decoded._unknown)
        self._totals.update(decoded._totals)
        for key, frame in decoded._frames.items():
            self._store(key, frame)

    def _get(self, key: tuple[Any, ...]) -> Optional[np.ndarray]:
        frame = self._frames.get(key)
        if frame is not None:
            self.stats.cache_hits += 1
            self._frames.move_to_end(key)
        return frame

    def _store(self, key: tuple[Any, ...], frame: np.ndarray) -> np.ndarray:
        from .runtime import readonly_view

        frame.setflags(write=False)
        frame = readonly_view(frame)
        if (previous := self._frames.pop(key, None)) is not None:
            self.bytes_used -= previous.nbytes
        if frame.nbytes <= self.max_bytes:
            self._make_room(frame.nbytes)
            self._frames[key] = frame
            self.bytes_used += frame.nbytes
        return frame

    def _read(
        self,
        key: tuple[Any, ...],
        color: str,
        decode: Callable[[], Optional[np.ndarray]],
    ) -> Optional[np.ndarray]:
        from .runtime import readonly_view

        if color not in ("gray", "rgb"):
            color = "bgr"
        exact = (*key, color)
        frame = self._get(exact)
        if frame is not None:
            return readonly_view(frame)
        base_key = (*key, "bgr")
        base = self._get(base_key)
        if base is None:
            base = decode()
            if base is None:
                return None
            base = self._store(base_key, base)
        if color == "bgr":
            return readonly_view(base)
        return readonly_view(self._store(exact, _convert_frame_color(base, color)))

    def read_plan(
        self, path: Path, path_key: tuple[Any, ...], requests: Sequence[FrameRequest],
        *, decoder: str = "opencv", isolated: Any = None,
    ) -> List[List[np.ndarray]]:
        """Materialize one block, retaining the union locally even with a zero-byte LRU."""
        from .runtime import readonly_view

        requests = tuple(requests)
        if not requests:
            return []
        video = (*path_key, 0, decoder)
        if isolated is None:
            frames = self._read_grid(path, path_key, None, "bgr", decoder=decoder, requests=requests)
        else:
            frames = isolated.read(self, path, path_key, None, "bgr", decoder, requests=requests)
        total = self._totals.get(video)
        if not total:
            if isolated is not None or self.last_error:
                return [[] for _ in requests]
            # Indexed-only adapters with no count support the regular stream sampler.
            results = []
            for request in requests:
                if request.mode in ("middle", "timestamps", "floor_stride") or request.known_count_only:
                    results.append([])
                    continue
                frames = self.read(path, path_key, request.limit, request.color, decoder=decoder,
                                   ordinals=request.ordinals if request.mode == "ordinals" else None)
                if request.size is not None:
                    frames = [readonly_view(cv2.resize(f, tuple(request.size))) for f in frames]
                results.append(frames)
            return results
        indices, inverse = coalesce_frame_requests(total, requests, video not in self._unknown)
        if len(frames) != len(indices):
            return [[] for _ in requests]
        results = []
        for request, offsets in zip(requests, inverse):
            result = []
            for offset in offsets:
                frame = _convert_frame_color(frames[offset], request.color)
                if request.size is not None:
                    frame = cv2.resize(frame, tuple(request.size))
                frame.setflags(write=False)
                result.append(readonly_view(frame))
            self.stats.frames_returned += len(result)
            results.append(result)
        return results

    def read(
        self, path: Path, path_key: tuple[Any, ...], max_frames: Optional[int], color: str,
        *, decoder: str = "opencv", known_count_only: bool = False,
        prefetch_limits: Sequence[Optional[int] | FrameRequest] = (),
        floor_stride: bool = False, ordinals: Optional[Sequence[int]] = None,
    ) -> List[np.ndarray]:
        """Read a grid, or warm the LRU for legacy limits and declarative requests."""
        requests = tuple(
            r if isinstance(r, FrameRequest) else FrameRequest("middle" if r is None else "uniform", r)
            for r in prefetch_limits
        )
        frames = self._read_grid(
            path, path_key, max_frames, color, decoder=decoder, known_count_only=known_count_only,
            requests=requests, prefetch=bool(requests), floor_stride=floor_stride, ordinals=ordinals,
        )
        self.stats.frames_returned += len(frames)
        return frames

    def _read_grid(
        self,
        path: Path,
        path_key: tuple[Any, ...],
        max_frames: Optional[int],
        color: str,
        *,
        decoder: str = "opencv",
        known_count_only: bool = False,
        requests: Sequence[FrameRequest] = (),
        prefetch: bool = False,
        floor_stride: bool = False,
        ordinals: Optional[Sequence[int]] = None,
    ) -> List[np.ndarray]:
        """Read one exact grid, or the middle frame when no frame limit is supplied."""
        from .runtime import clone_frames

        self.last_error = None
        if not requests and not floor_stride and ordinals is None and not is_video_path(path):
            frame = self._read((*path_key, "image", 0), color, lambda: load_image_array(path, "bgr"))
            return [] if frame is None else [frame]

        if ordinals is not None:
            ordinals = tuple(ordinals)
            if not len(ordinals) or any(
                isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in ordinals
            ):
                return []
            ordinals = tuple(map(int, ordinals))
        elif max_frames == 0 and not prefetch:
            return []

        if decoder == "decord":
            for _ in range(2):
                self.last_error = None
                frames = self._read_decord(
                    path, path_key, max_frames, color,
                    floor_stride=floor_stride, ordinals=ordinals, requests=requests, prefetch=prefetch,
                )
                if self.last_error is None:
                    return frames
            return []

        key = (*path_key, 0, "opencv")
        total = self._totals.get(key)
        if key in self._unknown and (known_count_only or floor_stride):
            return []

        def grid(count: int) -> Sequence[int]:
            if ordinals is not None:
                return ordinals
            return list(_selection_indices(
                count, max_frames, floor_stride=floor_stride,
                requests=requests, known=key not in self._unknown,
            ))

        if total and not prefetch:
            indices = grid(total)
            if all((*key, i, "bgr") in self._frames or (*key, i, color) in self._frames for i in indices):
                # Color conversion can evict a later BGR hit. Pin the full grid.
                hits = {}
                converted = set()
                for i in indices:
                    frame = self._get((*key, i, color))
                    if frame is not None:
                        converted.add(i)
                    hits[i] = frame if frame is not None else self._get((*key, i, "bgr"))
                result = []
                for i in indices:
                    frame = hits[i]
                    if color in ("gray", "rgb") and i not in converted:
                        frame = self._store((*key, i, color), _convert_frame_color(frame, color))
                    result.append(frame)
                return clone_frames(result)

        # A reported count is only a prediction. Stage an entire attempt
        # separately so no partial seek or failed retry can poison the LRU.
        for attempt in range(2):
            self.stats.opens += 1
            cap = None
            try:
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    raise OSError("cannot open video")
                reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                reported = int(reported) if np.isfinite(reported) and reported > 0 else 0
                if not reported:
                    self._unknown.add(key)
                if not reported and (known_count_only or floor_stride):
                    return []
                if not hasattr(cap, "grab") and hasattr(cap, "set"):
                    # Indexed-only adapters expose no way to walk a packet stream.
                    if not reported:
                        if max_frames is None or prefetch or requests or ordinals is not None:
                            return []
                        return clone_frames(_sample_stream(cap, max_frames, color, self.stats))
                    self._totals[key] = reported
                    result = []
                    for i in grid(reported):
                        def fetch():
                            self.stats.seeks += 1
                            if not cap.set(cv2.CAP_PROP_POS_FRAMES, i) and not attempt:
                                raise OSError("indexed read failed")
                            ok, frame = cap.read()
                            self.stats.frames_decoded += int(ok and frame is not None)
                            return frame if ok else None

                        frame = self._read((*key, i), color, fetch)
                        if frame is not None and not prefetch:
                            result.append(frame)
                    return result

                predicted = total or reported
                indices = grid(predicted)
                staged = _FrameCache(self.max_bytes)
                selected = {}

                def keep(index: int, frame: np.ndarray) -> None:
                    if prefetch:
                        staged._store((*key, index, "bgr"), frame)
                    else:
                        selected[index] = frame

                fps = None
                if not attempt and _prefer_seek(cap, indices, predicted, self.max_bytes):
                    fps = _verified_cfr(path, cap, predicted, len(set(indices)))
                if fps:
                    for index in sorted(set(indices)):
                        self.stats.seeks += 1
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                            raise OSError("seek failed")
                        ok, frame = cap.read()
                        self.stats.frames_decoded += int(ok and frame is not None)
                        position = cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000
                        if not ok or frame is None or not abs(position - index) < 0.25:
                            raise OSError("unconfirmed seek")
                        keep(index, frame)
                    actual = predicted
                else:
                    actual = _sample_frames_sequential(cap, indices, keep, self.stats)
                if not actual:
                    raise OSError("no decodable frames")
                if actual != predicted and ordinals is None:
                    logger.warning("Frame count for %s changed from %s to %s", path, predicted, actual)
                    total = actual
                    if not attempt:
                        continue
                    raise OSError("unstable frame count")
                if ordinals is not None and max(ordinals) >= actual:
                    raise IndexError("requested ordinal outside video")
                self._totals[key] = actual
                if prefetch:
                    self.absorb(staged)
                    return []
                # Publish only this attempt, including any previously cached
                # ordinals. Keep repeated positions in the caller's order.
                result = []
                for i in indices:
                    frame = self._store((*key, i, "bgr"), selected[i])
                    if color in ("rgb", "gray"):
                        frame = self._store((*key, i, color), _convert_frame_color(frame, color))
                    result.append(frame)
                return result
            except Exception as exc:
                logger.warning("Video decode attempt %s for %s failed: %s", attempt + 1, path, exc)
                # Sequential/seek attempts publish only after validation. Indexed-only
                # adapters write incrementally and must discard a failed attempt.
                if cap is not None and not hasattr(cap, "grab"):
                    self.clear()
                if attempt:
                    self.last_error = f"Could not decode {path}: {exc}"
            finally:
                if cap is not None:
                    cap.release()
        return []

    def _read_decord(
        self, path: Path, path_key: tuple[Any, ...], max_frames: Optional[int], color: str,
        *, floor_stride: bool = False, ordinals: Optional[Sequence[int]] = None, requests=(), prefetch=False,
    ) -> List[np.ndarray]:
        from .runtime import readonly_view

        key = (*path_key, 0, "decord")
        reader = None
        if color not in ("rgb", "gray"):
            color = "bgr"

        def open_reader():
            nonlocal reader
            if reader is None:
                from decord import VideoReader

                # A positive fractional threshold below one recovered frame
                # rejects substituted frames in Decord's fault-tolerance path.
                self.stats.opens += 1
                reader = VideoReader(str(path), fault_tol=1e-9)
            return reader

        try:
            total = self._totals.get(key)
            if total is None:
                total = len(open_reader())
                self._totals[key] = total
            if total <= 0:
                raise ValueError("no decodable frames")
            indices = list(ordinals) if ordinals is not None else list(
                _selection_indices(total, max_frames, floor_stride=floor_stride, requests=requests)
            )
            result = []
            for start in range(0, len(indices), 32):
                chunk = indices[start : start + 32]
                ready = {}
                native = {}
                missing = []
                for index in chunk:
                    exact = self._get((*key, index, color))
                    if exact is not None:
                        ready[index] = readonly_view(exact)
                    else:
                        base = self._get((*key, index, "bgr"))
                        if base is None:
                            missing.append(index)
                        else:
                            native[index] = base
                if missing:
                    batch = open_reader().get_batch(missing)
                    pixels = batch.asnumpy() if hasattr(batch, "asnumpy") else np.asarray(batch)
                    if pixels.ndim != 4 or pixels.shape[0] != len(missing) or pixels.shape[-1] != 3:
                        raise ValueError("unexpected Decord RGB batch shape")
                    self.stats.frames_decoded += len(missing)
                    for index, frame in zip(missing, pixels):
                        # Own each pixel buffer so the LRU never retains a whole batch via a view.
                        native[index] = self._store(
                            (*key, index, "bgr"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        )
                for index in chunk:
                    if index in ready:
                        if not prefetch:
                            result.append(ready[index])
                    else:
                        base = native[index]
                        frame = (
                            base
                            if color == "bgr"
                            else self._store((*key, index, color), _convert_frame_color(base, color))
                        )
                        if not prefetch:
                            result.append(readonly_view(frame))
            return result
        except Exception as exc:
            self.clear()
            self.last_error = f"Decord could not decode {path}: {exc}"
            logger.warning("%s", self.last_error)
            return []


def optical_flow_key(media_state_key, pair_indices, direction, scale, algorithm, params, preprocessing):
    """Use immutable, fully specified flow settings. Never infer algorithm equivalence."""
    def freeze(value):
        if isinstance(value, dict):
            return (dict, frozenset((freeze(k), freeze(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return (type(value), tuple(map(freeze, value)))
        return (type(value), value)

    return ("optical_flow", freeze((media_state_key, pair_indices, direction, scale,
                                    algorithm, params, preprocessing)))


def iter_video_frames(path, *, timeout=None, cancelled=None, stats=None):
    """Yield (ordinal, immutable BGR, fps, count). Timeout bounds each decoder read."""
    from .runtime import readonly_view

    if cancelled and cancelled():
        return
    if is_in_memory_path(path):
        media = _registered_media(path)
        if media is not None:
            for index in range(media.num_frames):
                if cancelled and cancelled():
                    return
                if stats is not None:
                    stats.frames_returned += 1
                ordinal = media.ordinals[index] if media.ordinals is not None else index
                yield ordinal, _rgb_frame(media, index, "bgr"), media.fps or 0.0, media.num_frames
        return
    if stats is not None:
        stats.opens += 1
    if timeout:
        from ._decode import Decoder

        decoder = Decoder(timeout)
        try:
            while not (cancelled and cancelled()):
                info, frames = decoder._request({"path": str(path), "stream": True})
                if info.get("error"):
                    raise OSError(info["error"])
                if not frames:
                    return
                if stats is not None:
                    stats.frames_decoded += 1
                    stats.frames_returned += 1
                yield info["index"], readonly_view(frames[0]), info["fps"], info["total"]
        finally:
            decoder.close()
        return

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported) if np.isfinite(reported) and reported > 0 else 0
        index = 0
        while not (cancelled and cancelled()):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame.setflags(write=False)
            if stats is not None:
                stats.frames_decoded += 1
                stats.frames_returned += 1
            yield index, readonly_view(frame), fps if np.isfinite(fps) else 0, total
            index += 1
    finally:
        cap.release()


def stream_video_frames(
    path, subscribers, *, timeout=None, cancelled=None, stats=None, on_error=None,
):
    """Broadcast sequential frames. A failed consumer cannot interrupt its peers."""
    from contextlib import closing

    from .runtime import readonly_view

    active = list(subscribers)
    if not active:
        return
    error = None
    with closing(iter_video_frames(path, timeout=timeout, cancelled=cancelled, stats=stats)) as source:
        for index, frame, fps, total in source:
            for n, consume in enumerate(active):
                if stats is not None and n:
                    stats.frames_returned += 1
                try:
                    consume(index, readonly_view(frame), fps, total)
                except Exception as exc:
                    active = [cb for cb in active if cb is not consume]
                    if on_error is not None:
                        on_error(consume, exc)
                    elif error is None:
                        error = exc
            if not active:
                break
    if error is not None:
        raise error


@dataclass
class FrameSubscriber:
    consume: Callable
    finish: Callable


def video_stream_result(module, sample):
    """Compute only summaries ahead of time. Each module commits its own result."""
    from .runtime import current_pipeline

    pipeline = current_pipeline()
    if pipeline is not None and module in pipeline.modules:
        return pipeline._stream_result(module, sample)
    subscriber = module.frame_subscriber(sample)
    if subscriber is None:
        return None
    stream_video_frames(sample.path, [subscriber.consume],
                        timeout=module.config.get("video_decode_timeout"))
    return subscriber.finish()


def _prefetch_frames(
    path: Path, path_key: tuple[Any, ...], limits: Sequence[Optional[int] | FrameRequest],
    decoder: str, budget: int,
) -> _FrameCache:
    cache = _FrameCache(budget)
    cache.read(path, path_key, None, "bgr", decoder=decoder, prefetch_limits=limits)
    return cache


# When CAP_PROP_FRAME_COUNT is unreliable, scan at most this many frames per
# kept frame so a broken container still yields spread-out samples with bounded
# work/memory.
_SEQUENTIAL_FALLBACK_STRIDE = 4


def _sample_stream(
    cap: "cv2.VideoCapture", max_frames: int, color: str, stats=None
) -> List[np.ndarray]:
    """Fallback sampler for videos whose frame count is unknown (<=0).

    Some webm / pipe-muxed files report ``CAP_PROP_FRAME_COUNT <= 0`` so
    seek-based sampling returns nothing. Read sequentially instead, keeping
    every ``stride``-th frame up to ``max_frames`` and scanning at most
    ``max_frames * stride`` frames so both memory and time stay bounded.
    """
    frames: List[np.ndarray] = []
    if max_frames <= 0:
        return frames
    stride = _SEQUENTIAL_FALLBACK_STRIDE
    scan_cap = max_frames * stride
    read_idx = 0
    while len(frames) < max_frames and read_idx < scan_cap:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if stats is not None:
            stats.frames_decoded += 1
        if read_idx % stride == 0:
            frames.append(_convert_frame_color(frame, color))
        read_idx += 1
    return frames


def _verified_cfr(path: Path, cap: cv2.VideoCapture, total: int, count: int) -> Optional[float]:
    """Permit sparse seeks only with a complete constant-rate packet timeline."""
    if not count or total < count * 12 or not path.is_file():
        return None
    try:
        import av

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return None
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.codec_context.name not in ("h264", "hevc", "mjpeg"):
                return None
            ticks = float(stream.time_base) * fps
            stamps = []
            for packet in container.demux(stream):
                if not packet.size:
                    continue
                if packet.pts is None or packet.is_corrupt or len(stamps) >= total:
                    return None
                stamps.append(packet.pts)
            if len(stamps) == total and all(
                abs(pts * ticks - i) < 0.1 for i, pts in enumerate(sorted(stamps))
            ):
                return fps
    except Exception as exc:
        logger.debug("Cannot confirm constant frame rate for %s: %s", path, exc)
    return None


def _sample_frames_sequential(
    cap: cv2.VideoCapture, indices: Sequence[int], keep: Callable[[int, np.ndarray], None], stats=None
) -> int:
    """Count in decode order, converting only requested frames to BGR."""
    wanted = set(indices)
    index = 0
    if not hasattr(cap, "grab"):
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                return index
            if stats is not None:
                stats.frames_decoded += 1
            if index in wanted:
                keep(index, frame)
            index += 1
    while cap.grab():
        if index in wanted:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise OSError(f"could not retrieve frame {index}")
            if stats is not None:
                stats.frames_decoded += 1
            keep(index, frame)
        index += 1
    return index


def _sample_frames_uncached_detailed(
    path: Path, max_frames: int = 8, color: str = "rgb", *,
    known_count_only: bool = False, floor_stride: bool = False,
) -> tuple[List[np.ndarray], Optional[int]]:
    """Return one complete ordinal request and the verified frame count."""
    path = Path(path)
    cache = _FrameCache(0)
    frames = cache.read(
        path, (), max_frames, color, known_count_only=known_count_only, floor_stride=floor_stride
    )
    if not floor_stride and not is_video_path(path):
        return frames, len(frames)
    return frames, cache._totals.get((0, "opencv"))


def _sample_frames_uncached(path: Path, max_frames: int = 8, color: str = "rgb") -> List[np.ndarray]:
    """Uncached implementation for uniformly spaced frame sampling."""
    return _sample_frames_uncached_detailed(path, max_frames=max_frames, color=color)[0]


def arrays_to_pil(frames: Sequence[np.ndarray]) -> List[Image.Image]:
    """Convert RGB/grayscale arrays to PIL images."""
    images: List[Image.Image] = []
    for frame in frames:
        if frame.ndim == 2:
            images.append(Image.fromarray(frame, mode="L").convert("RGB"))
        else:
            images.append(Image.fromarray(frame.astype(np.uint8)).convert("RGB"))
    return images


def image_stats_features(frame: np.ndarray, bins: int = 16) -> np.ndarray:
    """Return compact deterministic image features for proxy distribution metrics."""
    if frame is None:
        return np.zeros(bins * 3 + 8, dtype=np.float64)
    if frame.ndim == 2:
        rgb = np.stack([frame, frame, frame], axis=-1)
    else:
        rgb = frame[:, :, :3]
    rgb = rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    hist_parts = []
    for c in range(3):
        hist, _ = np.histogram(rgb[:, :, c], bins=bins, range=(0.0, 1.0), density=True)
        hist_parts.append(hist.astype(np.float64))
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    stats = np.array([
        float(rgb.mean()),
        float(rgb.std()),
        float(gray.mean() / 255.0),
        float(gray.std() / 255.0),
        float(grad.mean() / 255.0),
        float(grad.std() / 255.0),
        float(w / max(h, 1)),
        float(min(h, w) / max(max(h, w), 1)),
    ], dtype=np.float64)
    return np.concatenate(hist_parts + [stats])


def batch_existing(paths: Iterable[Path]) -> List[Path]:
    """Return existing image/video paths from an iterable."""
    return [Path(p) for p in paths if Path(p).exists()]
