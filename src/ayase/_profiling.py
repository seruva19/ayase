"""Lightweight timing and process memory observations for a pipeline run."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from functools import wraps
from threading import Lock
from time import perf_counter

logger = logging.getLogger(__name__)


def process_peaks():
    """Report lifetime high-water marks without initializing a CUDA context."""
    data = {}
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t),
                    ("other", ctypes.c_size_t * 7),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
            ):
                data["peak_rss_bytes"] = counters.peak
        else:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            data["peak_rss_bytes"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            data["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as exc:
        logger.debug("Resource counters unavailable: %s", exc)
    return data


class RunProfile:
    def __init__(self):
        self.lock = Lock()
        self.timings = {}
        self.workers = {}

    @contextmanager
    def measure(self, operation):
        started = perf_counter()
        logger.debug("Starting %s", operation)
        try:
            yield
        finally:
            elapsed = perf_counter() - started
            with self.lock:
                row = self.timings.setdefault(operation, {"seconds": 0.0, "calls": 0})
                row["seconds"] += elapsed
                row["calls"] += 1
            logger.debug("Finished %s in %.3fs", operation, elapsed)

    def report(self):
        with self.lock:
            return {
                "process": process_peaks(),
                "workers": dict(self.workers),
                "operations": {k: v.copy() for k, v in self.timings.items()},
            }


def timed(operation):
    """Time a Pipeline method only when resource profiling was requested."""

    def decorate(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if self._profile is None:
                return method(self, *args, **kwargs)
            with self._profile.measure(operation):
                return method(self, *args, **kwargs)

        return wrapper

    return decorate
