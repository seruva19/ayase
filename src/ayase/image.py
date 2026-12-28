"""Image utility functions for Ayase.

Provides small loading and conversion helpers used by image-level metrics and
downstream adapters that need a public image API without constructing a full
pipeline.
"""

from __future__ import annotations

import io
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}


def is_image_path(path: Path) -> bool:
    """Return True when *path* has a supported still-image extension."""
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video_path(path: Path) -> bool:
    """Return True when *path* has a supported video extension."""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def load_pil_image(path: Path, mode: str = "RGB") -> Optional[Image.Image]:
    """Load a still image as a PIL image."""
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


def _selection_indices(
    total: int, limit: Optional[int], prefetch_limits: tuple[Optional[int], ...],
    *, floor_stride: bool = False,
) -> Iterable[int]:
    if prefetch_limits:
        return sorted({idx for size in prefetch_limits for idx in _video_indices(total, size)})
    return _video_indices(total, limit, floor_stride=floor_stride)


class _FrameCache:
    """Byte-bounded LRU for exact decoded frames in a sample or batch."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.bytes_used = 0
        self.last_error: Optional[str] = None
        self._frames: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._totals: dict[tuple[Any, ...], int] = {}

    def clear(self) -> None:
        self._frames.clear()
        self._totals.clear()
        self.bytes_used = 0

    def absorb(self, decoded: "_FrameCache") -> None:
        self._totals.update(decoded._totals)
        for key, frame in decoded._frames.items():
            self._store(key, frame)

    def _get(self, key: tuple[Any, ...]) -> Optional[np.ndarray]:
        frame = self._frames.get(key)
        if frame is not None:
            self._frames.move_to_end(key)
        return frame

    def _store(self, key: tuple[Any, ...], frame: np.ndarray) -> np.ndarray:
        from .runtime import readonly_view

        frame.setflags(write=False)
        frame = readonly_view(frame)
        if frame.nbytes <= self.max_bytes:
            if (previous := self._frames.pop(key, None)) is not None:
                self.bytes_used -= previous.nbytes
            while self.bytes_used + frame.nbytes > self.max_bytes:
                _, evicted = self._frames.popitem(last=False)
                self.bytes_used -= evicted.nbytes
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

    def read(
        self,
        path: Path,
        path_key: tuple[Any, ...],
        max_frames: Optional[int],
        color: str,
        *,
        decoder: str = "opencv",
        known_count_only: bool = False,
        prefetch_limits: tuple[Optional[int], ...] = (),
        floor_stride: bool = False,
        ordinals: Optional[Sequence[int]] = None,
    ) -> List[np.ndarray]:
        """Read one exact grid, or the middle frame when no frame limit is supplied."""
        from .runtime import clone_frames

        self.last_error = None
        if not floor_stride and ordinals is None and not is_video_path(path):
            frame = self._read((*path_key, "image", 0), color, lambda: load_image_array(path, "bgr"))
            return [] if frame is None else [frame]

        if ordinals is not None:
            ordinals = tuple(ordinals)
            if not len(ordinals) or any(
                isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in ordinals
            ):
                return []
            ordinals = tuple(map(int, ordinals))
        elif max_frames == 0 and not prefetch_limits:
            return []

        if decoder == "decord":
            for _ in range(2):
                self.last_error = None
                frames = self._read_decord(
                    path, path_key, max_frames, color, prefetch_limits,
                    floor_stride=floor_stride, ordinals=ordinals,
                )
                if self.last_error is None:
                    return frames
            return []

        key = (*path_key, 0, "opencv")
        total = self._totals.get(key)

        def grid(count: int) -> Sequence[int]:
            if ordinals is not None:
                return ordinals
            return list(_selection_indices(
                count, max_frames, prefetch_limits, floor_stride=floor_stride
            ))

        if total and not prefetch_limits:
            indices = grid(total)
            if all((*key, i, "bgr") in self._frames for i in indices):
                # Color conversion can evict a later BGR hit. Pin the full grid.
                hits = {i: self._frames[(*key, i, "bgr")] for i in indices}
                return [self._read((*key, i), color, lambda: hits[i]) for i in indices]

        # A reported count is only a prediction. Stage an entire attempt
        # separately so no partial seek or failed retry can poison the LRU.
        for attempt in range(2):
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened():
                    raise OSError("cannot open video")
                reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                reported = int(reported) if np.isfinite(reported) and reported > 0 else 0
                if not reported and (known_count_only or floor_stride):
                    return []
                if not hasattr(cap, "grab") and hasattr(cap, "set"):
                    # Indexed-only adapters expose no way to walk a packet stream.
                    if not reported:
                        if max_frames is None or prefetch_limits:
                            return []
                        return clone_frames(_sample_stream(cap, max_frames, color))
                    self._totals[key] = reported
                    result = []
                    for i in grid(reported):
                        def fetch():
                            if not cap.set(cv2.CAP_PROP_POS_FRAMES, i) and not attempt:
                                raise OSError("indexed read failed")
                            ok, frame = cap.read()
                            return frame if ok else None

                        frame = self._read((*key, i), color, fetch)
                        if frame is not None and not prefetch_limits:
                            result.append(frame)
                    return result

                predicted = total or reported
                indices = grid(predicted)
                staged = _FrameCache(self.max_bytes)
                selected = {}

                def keep(index: int, frame: np.ndarray) -> None:
                    if prefetch_limits:
                        staged._store((*key, index, "bgr"), frame)
                    else:
                        selected[index] = frame

                fps = None if attempt else _verified_cfr(path, cap, predicted, len(indices))
                if fps:
                    for index in sorted(set(indices)):
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                            raise OSError("seek failed")
                        ok, frame = cap.read()
                        position = cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000
                        if not ok or frame is None or not abs(position - index) < 0.25:
                            raise OSError("unconfirmed seek")
                        keep(index, frame)
                    actual = predicted
                else:
                    actual = _sample_frames_sequential(cap, indices, keep)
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
                if prefetch_limits:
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
                self.clear()
                if attempt:
                    self.last_error = f"Could not decode {path}: {exc}"
            finally:
                cap.release()
        return []

    def _read_decord(
        self, path: Path, path_key: tuple[Any, ...], max_frames: Optional[int], color: str,
        prefetch_limits: tuple[Optional[int], ...],
        *, floor_stride: bool = False, ordinals: Optional[Sequence[int]] = None,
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
                _selection_indices(total, max_frames, prefetch_limits, floor_stride=floor_stride)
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
                    for index, frame in zip(missing, pixels):
                        # Own each pixel buffer so the LRU never retains a whole batch via a view.
                        native[index] = self._store(
                            (*key, index, "bgr"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        )
                for index in chunk:
                    if index in ready:
                        if not prefetch_limits:
                            result.append(ready[index])
                    else:
                        base = native[index]
                        frame = (
                            base
                            if color == "bgr"
                            else self._store((*key, index, color), _convert_frame_color(base, color))
                        )
                        if not prefetch_limits:
                            result.append(readonly_view(frame))
            return result
        except Exception as exc:
            self.clear()
            self.last_error = f"Decord could not decode {path}: {exc}"
            logger.warning("%s", self.last_error)
            return []


def _prefetch_frames(
    path: Path, path_key: tuple[Any, ...], limits: tuple[Optional[int], ...],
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
    cap: "cv2.VideoCapture", max_frames: int, color: str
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
    cap: cv2.VideoCapture, indices: Sequence[int], keep: Callable[[int, np.ndarray], None]
) -> int:
    """Count in decode order, converting only requested frames to BGR."""
    wanted = set(indices)
    index = 0
    if not hasattr(cap, "grab"):
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                return index
            if index in wanted:
                keep(index, frame)
            index += 1
    while cap.grab():
        if index in wanted:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise OSError(f"could not retrieve frame {index}")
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
