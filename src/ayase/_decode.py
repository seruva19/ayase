"""Interruptible video decoding for pipelines with a decode deadline."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from ._managed_protocol import read_message, write_message


class DecodeError(RuntimeError):
    """The isolated decoder failed. Never retry this operation in the caller."""


class Decoder:
    """One reusable process per calling thread, with no inherited model state."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self._process = None
        self._lock = threading.Lock()
        self._closed = False

    def close(self):
        with self._lock:
            self._closed = True
            if self._process is not None:
                self._stop(self._process)

    def _stop(self, process):
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for pipe in (process.stdin, process.stdout):
            with suppress(OSError, ValueError):
                pipe.close()
        self._process = None

    def _request(self, request):
        with self._lock:
            if self._closed:
                raise DecodeError("Decoder closed")
            if self._process is None:
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")]
                )
                self._process = subprocess.Popen(
                    [sys.executable, "-m", "ayase._decode"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env=env,
                )
            process = self._process
        expired = threading.Event()

        def expire():
            expired.set()
            process.kill()

        timer = threading.Timer(self.timeout, expire)
        timer.daemon = True
        timer.start()
        try:
            write_message(process.stdin, request)
            info = read_message(process.stdout)
            frames = []
            for shape in info["shapes"]:
                size = int(np.prod(shape))
                pixels = process.stdout.read(size)
                if len(pixels) != size:
                    raise EOFError("Short video frame")
                frames.append(np.frombuffer(pixels, dtype=np.uint8).reshape(shape))
        except BaseException as exc:
            with self._lock:
                if process is self._process:
                    self._stop(process)
            if not isinstance(exc, Exception):
                raise
            detail = f"timed out after {self.timeout:g}s" if expired.is_set() else str(exc)
            raise DecodeError(f"Decoding {request['path']} failed: {detail}") from exc
        finally:
            timer.cancel()
            timer.join()
        if expired.is_set():
            with self._lock:
                if process is self._process:
                    self._stop(process)
            raise DecodeError(f"Decoding {request['path']} timed out after {self.timeout:g}s")
        return info, frames

    def read(
        self, cache, path, key, limit, color, decoder, known=False, floor=False,
        limits=(), ordinals=None, requests=(),
    ):
        from .image import _convert_frame_color, _selection_indices
        from .runtime import readonly_view

        if ordinals is not None:
            ordinals = tuple(ordinals)
            if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in ordinals):
                raise DecodeError("Invalid frame ordinal")
            ordinals = list(map(int, ordinals))
        video = (*key, 0, decoder)
        total = cache._totals.get(video)
        if video in cache._unknown and (known or floor):
            return []

        def grid(count):
            if ordinals is not None:
                return ordinals
            return list(_selection_indices(
                count, limit, floor_stride=floor, requests=requests, known=video not in cache._unknown,
            ))

        if total and not limits:
            indices = grid(total)
            if all((*video, i, "bgr") in cache._frames for i in indices):
                frames = [cache._get((*video, i, "bgr")) for i in indices]
                if not requests:
                    cache.stats.frames_returned += len(frames)
                return [readonly_view(_convert_frame_color(f, color)) for f in frames]

        try:
            info, frames = self._request(
                {
                    "path": str(path),
                    "limit": limit,
                    "ordinals": ordinals,
                    "decoder": decoder,
                    "known": known,
                    "floor": floor,
                    "limits": [asdict(r) if is_dataclass(r) else r for r in limits],
                    "requests": [asdict(r) for r in requests],
                    "budget": cache.max_bytes,
                }
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise DecodeError(f"Could not launch decoder for {path}: {exc}") from exc
        cache.stats.add(info.get("stats", {}))
        if info.get("unknown"):
            cache._unknown.add(video)
        if info.get("error"):
            raise DecodeError(info["error"])
        total = info["total"]
        if total and total > 0:
            indices = info["indices"] if limits else grid(total)
            if len(indices) != len(frames):
                raise DecodeError(f"Incomplete frame grid for {path}")
            cache._totals[video] = total
            for i, frame in zip(indices, frames):
                cache._store((*video, i, "bgr"), frame)
        if limits:
            return []
        if not requests:
            cache.stats.frames_returned += len(frames)
        return [readonly_view(_convert_frame_color(f, color)) for f in frames]


def _serve():
    from .image import FrameRequest, _FrameCache, iter_video_frames

    source = None

    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            try:
                request = read_message(sys.stdin.buffer)
            except EOFError:
                return
            path = Path(request["path"])
            if request.get("stream"):
                if source is None:
                    source = iter_video_frames(path)
                try:
                    item = next(source, None)
                except Exception as exc:
                    write_message(stream, {"shapes": [], "error": str(exc)})
                    return
                if item is None:
                    write_message(stream, {"shapes": []})
                    return
                index, frame, fps, total = item
                write_message(stream, {"shapes": [frame.shape], "index": index,
                                       "fps": fps, "total": total})
                stream.write(np.ascontiguousarray(frame).data)
                stream.flush()
                continue
            decoder = request["decoder"]
            limits = tuple(FrameRequest(**r) if isinstance(r, dict) else r for r in request["limits"])
            cache = _FrameCache(request["budget"] if limits else 0)
            ordinals = request["ordinals"]
            requests = tuple(FrameRequest(**r) for r in request["requests"])
            frames = cache._read_grid(
                path,
                (),
                request["limit"],
                "bgr",
                decoder=decoder,
                known_count_only=request["known"],
                floor_stride=request["floor"],
                ordinals=ordinals,
                requests=requests or tuple(
                    r if isinstance(r, FrameRequest)
                    else FrameRequest("middle" if r is None else "uniform", r)
                    for r in limits
                ),
                prefetch=bool(limits),
            )
            indices = ordinals or []
            if limits:
                for key, frame in cache._frames.items():
                    indices.append(key[-2])
                    frames.append(frame)
            write_message(
                stream,
                {
                    "error": cache.last_error,
                    "stats": cache.stats_snapshot(),
                    "unknown": (0, decoder) in cache._unknown,
                    "total": cache._totals.get((0, decoder)),
                    "indices": indices,
                    "shapes": [frame.shape for frame in frames],
                },
            )
            for frame in frames:
                stream.write(np.ascontiguousarray(frame, dtype=np.uint8).data)
            stream.flush()
            frame = frames = cache = None


if __name__ == "__main__":
    _serve()
