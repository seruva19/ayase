"""Adaptive disk prefetch must preserve decoder isolation and phase accounting."""

import concurrent.futures
import math
import subprocess
import sys
from dataclasses import is_dataclass
from time import perf_counter

import cv2
import numpy as np
import pytest

import ayase
from ayase import runtime
from ayase.config import AyaseConfig, GeneralConfig
from ayase.models import Sample
from ayase.modules.basic import BasicQualityModule
from tests.test_candidate_group_isolation import group
from tests.test_in_memory_rgb_contract import media, media_api, runner


def write_clip(path, value, count=8):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (32, 32))
    assert writer.isOpened()
    try:
        for i in range(count):
            writer.write(np.full((32, 32, 3), value + i, np.uint8))
    finally:
        writer.release()
    return path


def watch_prefetch(monkeypatch):
    pools, submissions = [], []

    class CountingExecutor(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            pools.append(kwargs.get("thread_name_prefix"))
            super().__init__(*args, **kwargs)

        def submit(self, fn, *args, **kwargs):
            submissions.append(fn.__name__)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", CountingExecutor)
    monkeypatch.setattr(BasicQualityModule, "frame_prefetch_limits", lambda self: (None,))
    return pools, submissions


def test_threshold_and_forwarding():
    assert getattr(GeneralConfig(), "prefetch_min_samples", None) == 2, (
        "F5 contract: prefetch_min_samples default must be 2"
    )
    with pytest.raises(ValueError):
        GeneralConfig(prefetch_min_samples=0)
    config = AyaseConfig(general=GeneralConfig(prefetch_min_samples=5))
    assert runtime.runtime_module_config(config)["prefetch_min_samples"] == 5
    assert runner("basic_quality", prefetch_min_samples=5).pipeline.prefetch_min_samples == 5


def test_single_file_still_kills_stalled_decoder(tmp_path, monkeypatch):
    path = write_clip(tmp_path / "hang.avi", 40)
    app = runner("basic_quality", prefetch_workers=2, video_decode_timeout=0.25)
    pools, _ = watch_prefetch(monkeypatch)
    children = []
    popen = subprocess.Popen

    def stall(cmd, **kwargs):
        child = popen([sys.executable, "-c", "import time; time.sleep(15)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", stall)
    start = perf_counter()
    try:
        sample = Sample(path=path, is_video=True)
        app.run(tmp_path, samples=[sample])
        assert not pools, "F5 contract: singleton must not start a prefetch executor"
        assert len(children) == 1 and children[0].poll() is not None
        assert perf_counter() - start < 5
        assert any("timed out" in str(issue).lower() for issue in sample.validation_issues)
        assert not app.pipeline.get_run_status()["complete"]
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_two_videos_submit_background_work(tmp_path, monkeypatch):
    paths = [write_clip(tmp_path / f"{i}.avi", 40 + i * 50) for i in range(2)]
    app = runner("basic_quality", prefetch_workers=2, sample_batch_size=2, video_decode_timeout=0)
    pools, submissions = watch_prefetch(monkeypatch)
    results = app.run(tmp_path, samples=[Sample(path=p, is_video=True) for p in paths])
    assert pools and len(submissions) >= 2
    assert len(results) == 2 and all(s.quality_metrics.brightness > 0 for s in results.values())
    assert getattr(app.pipeline, "prefetch_min_samples", None) == 2, "F5 contract: threshold missing"


def test_rgb_never_prefetches_from_disk(monkeypatch):
    media_api()
    app = runner("basic_quality", prefetch_workers=4)
    pools, submissions = watch_prefetch(monkeypatch)

    def fail(*args, **kwargs):
        pytest.fail("disk decoder on RGB input")

    monkeypatch.setattr("ayase._decode.Decoder.__init__", fail)
    results = app.evaluate_rgb([media(20 + i, candidate_id=str(i)) for i in range(4)], batch_size=4)
    assert [s.quality_metrics.brightness for s in results] == [20, 21, 22, 23]
    assert not pools and not submissions


FIELDS = ("transfer_ms", "cuda_sync_ms", "prefetch_ms", "queue_ms", "compute_ms", "total_ms")


def timing_type():
    cls = getattr(runtime, "PhaseTimings", None)
    assert cls is not None, "F5 contract: runtime.PhaseTimings missing"
    assert is_dataclass(cls) and getattr(ayase, "PhaseTimings", None) is cls
    return cls


def check_times(times):
    assert isinstance(times, timing_type())
    values = times.to_dict()
    for key in FIELDS:
        assert values[key] == getattr(times, key)
        assert math.isfinite(values[key]) and values[key] >= 0
    assert values["total_ms"] >= values["compute_ms"] > 0


def test_merge_timings():
    cls = timing_type()
    times = cls()
    assert times.to_dict() == dict.fromkeys(FIELDS, 0.0)
    other = cls(**dict.fromkeys(FIELDS, 1.25))
    for _ in range(2):
        times.merge(other)
    assert times.to_dict() == dict.fromkeys(FIELDS, 2.5)


def test_disk_phase_timings(tmp_path):
    timing_type()
    app = runner("basic_quality")
    path = write_clip(tmp_path / "sample.avi", 80)
    app.run(tmp_path, samples=[Sample(path=path, is_video=True)])
    check_times(app.last_phase_timings)
    check_times(app.pipeline.last_phase_timings)


def test_rgb_and_group_phase_timings():
    timing_type()
    app = runner("basic_quality")
    app.evaluate_rgb([media()])
    check_times(app.last_phase_timings)
    check_times(app.pipeline.last_phase_timings)
    result = app.evaluate_group(group("timed"))
    check_times(result.phase_timings)
    check_times(app.last_phase_timings)
