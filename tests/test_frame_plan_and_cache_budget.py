"""Offline checks for planned and sequential video reads."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ayase import image
from ayase.image import FrameRequest, _FrameCache, _video_indices
from ayase.models import Sample
from ayase.pipeline import Pipeline, PipelineModule

PATH = Path("clip.mp4")


@pytest.fixture
def capture(monkeypatch):
    class Capture:
        count = 11
        reported = 11
        opened = []
        bad_seek = False

        def __init__(self, path):
            self.opened.append(self)
            self.pos = -1
            self.released = False
            self.retrieved = []

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                cv2.CAP_PROP_FRAME_COUNT: self.reported,
                cv2.CAP_PROP_FPS: 10,
                cv2.CAP_PROP_POS_MSEC: 100 * (self.pos + int(self.bad_seek)),
            }.get(prop, 16)

        def set(self, prop, index):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.pos = index - 1
            return True

        def grab(self):
            self.pos += 1
            return self.pos < self.count

        def retrieve(self):
            self.retrieved.append(self.pos)
            return True, np.full((16, 16, 3), (self.pos, 28, 93), np.uint8)

        def read(self):
            return self.retrieve() if self.grab() else (False, None)

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    return Capture


def ids(frames):
    return [int(frame[0, 0, 0]) for frame in frames]


@pytest.mark.parametrize("budget", [0, 128 * 1024 * 1024])
def test_inverse_mapping_and_telemetry(capture, budget):
    cache = _FrameCache(budget)
    requests = [
        FrameRequest("middle"),
        FrameRequest("uniform", 4),
        FrameRequest("floor_stride", 4),
        FrameRequest("ordinals", ordinals=[8, 1, 8], color="rgb", size=(7, 3)),
        FrameRequest("ordinals", ordinals=[8, 1, 8], preserve_repeats=False),
        FrameRequest("timestamps", timestamps=(1.5, 0, 1.5), pts=tuple(range(11)), color="gray"),
    ]
    rows = cache.read_plan(PATH, (), requests)
    assert [ids(row) for row in rows[:3]] == [[5], [0, 3, 6, 10], [0, 2, 4, 6]]
    assert [f[0, 0].tolist() for f in rows[3]] == [[93, 28, i] for i in [8, 1, 8]]
    assert rows[3][0].shape == (3, 7, 3)
    assert ids(rows[4]) == [8, 1]
    np.testing.assert_array_equal(rows[5], [
        cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (rows[4][1], rows[1][0], rows[4][1])
    ])
    assert all(not frame.flags.writeable for row in rows for frame in row)
    assert len(capture.opened) == 1 and capture.opened[0].released
    assert capture.opened[0].retrieved == [0, 1, 2, 3, 4, 5, 6, 8, 10]
    assert cache.stats_snapshot() == dict(
        opens=1, seeks=0, frames_decoded=9, frames_returned=17, cache_hits=0, evictions=0
    )


@pytest.mark.parametrize("count", [1, 2, 5, 17])
@pytest.mark.parametrize("unknown", [False, True])
def test_grid_parity(capture, count, unknown):
    capture.count = count
    capture.reported = 0 if unknown else count
    requests = [FrameRequest("middle"), FrameRequest("uniform", 7), FrameRequest("floor_stride", 7),
                FrameRequest("uniform", 7, known_count_only=True)]
    cache = _FrameCache()
    rows = cache.read_plan(PATH, (), requests)
    assert ids(rows[0]) == [count // 2]
    assert ids(rows[1]) == list(_video_indices(count, 7))
    assert ids(rows[2]) == ([] if unknown else list(_video_indices(count, 7, floor_stride=True)))
    assert ids(rows[3]) == ([] if unknown else ids(rows[1]))
    assert ids(cache.read(PATH, (), 7, "bgr", known_count_only=True)) == ids(rows[3])
    assert all(cap.released for cap in capture.opened)


def test_pipeline_legacy_and_new_requests(capture):
    class Legacy(PipelineModule):
        def frame_prefetch_limits(self):
            return (None, 3)

        def process(self, sample):
            self.frames = image.sample_frames(sample.path, 3, "bgr")
            self.middle = image.load_representative_frame(sample.path, "bgr")
            return sample

    class Planned(PipelineModule):
        def frame_requests(self):
            return (FrameRequest("ordinals", ordinals=(9, 0, 9)),)

        def process(self, sample):
            self.frames, = self.pipeline.read_frame_plan(sample.path, self.frame_requests())
            return sample

    a, b = Legacy(), Planned()
    pipeline = Pipeline([a, b])
    pipeline.start()
    try:
        pipeline.process_sample(Sample(path=PATH, is_video=True))
        assert ids(a.frames) == [0, 5, 10] and ids([a.middle]) == [5]
        assert ids(b.frames) == [9, 0, 9]
        assert pipeline.frame_cache_stats == dict(
            opens=1, seeks=0, frames_decoded=4, frames_returned=7, cache_hits=6, evictions=0
        )
    finally:
        pipeline.stop()


def test_budget_overwrite_absorb_and_passthrough(capture):
    assert Pipeline([])._frame_cache.max_bytes == image.DEFAULT_FRAME_CACHE_BYTES == 128 * 1024**2
    cache = _FrameCache(12)
    cache._store((1,), np.zeros(8, np.uint8))
    cache._store((1,), np.zeros(4, np.uint8))
    assert cache.bytes_used == 4
    other = _FrameCache(12)
    assert ids(other.read(PATH, (), 1, "bgr")) == [0]
    other._store((2,), np.zeros(8, np.uint8))
    cache.absorb(other)
    assert cache.bytes_used == 12 and cache.stats.opens == 1
    assert not cache.read(PATH, (), 1, "rgb")[0].flags.writeable
    assert list(cache._frames) == [(1,), (2,)] and cache.stats.evictions == 0
    cache._get((1,))
    cache._store((3,), np.zeros(6, np.uint8))
    assert list(cache._frames) == [(1,), (3,)] and cache.bytes_used == 10
    cache.max_bytes = 5
    assert cache.bytes_used == 0 and cache.stats.evictions == 3
    cache.reset_stats()
    assert not any(cache.stats_snapshot().values())


def test_cold_and_converted_hits(capture):
    cache = _FrameCache(16 * 16 * 4)
    for _ in range(2):
        assert len(cache.read(PATH, (), 1, "gray")) == 1
        assert cache.bytes_used == cache.max_bytes
    assert cache.stats_snapshot() == dict(
        opens=1, seeks=0, frames_decoded=1, frames_returned=2, cache_hits=1, evictions=0
    )
    cache.read(PATH, (), 1, "rgb")
    assert cache.stats.evictions == 2 and cache.bytes_used == 768


@pytest.mark.parametrize("positions,verified,bad,budget,seeks", [
    ([50, 51, 52], True, False, 100000, 0),
    ([0, 16, 32], True, False, 100000, 3),
    ([0, 16, 32], True, False, 1, 0),
    ([0, 50, 99], False, False, 100000, 0),
    ([0, 50, 99], True, True, 100000, 1),
])
def test_strategy(capture, monkeypatch, positions, verified, bad, budget, seeks):
    capture.count = capture.reported = 100
    capture.bad_seek = bad
    monkeypatch.setattr(image, "_verified_cfr", lambda *args: 10 if verified else None)
    cache = _FrameCache(budget)
    assert ids(cache.read(PATH, (), None, "bgr", ordinals=positions)) == positions
    assert cache.stats.seeks == seeks
    assert cache.stats.opens == 1 + bad
    assert cache.stats.frames_decoded == len(positions) + bad
    assert all(c.released for c in capture.opened)


@pytest.mark.parametrize("reverse,limit", [(False, 0), (True, 4)])
def test_shared_stream_matches_standalone(capture, reverse, limit):
    import torch

    from ayase.modules.motion import MotionModule
    from ayase.modules.motion_amplitude import MotionAmplitudeModule

    pairs = []

    def raft(a, b, num_flow_updates):
        assert num_flow_updates == 20
        pairs.append(tuple(round((float(t[0, 2, 0, 0]) + 1) * 127.5) for t in (a, b)))
        return [torch.full((1, 2, 16, 16), 4.0)]

    motion = MotionModule({"sample_rate": 2, "high_motion_threshold": -1})
    amplitude = MotionAmplitudeModule({"expected_motion": "slow", "max_frames": limit})
    amplitude._ml_available = True
    amplitude._model = raft
    modules = [amplitude, motion] if reverse else [motion, amplitude]
    expected = Sample(path=PATH, is_video=True)
    for module in modules:
        module.process(expected)
    assert len(capture.opened) == 2
    assert expected.quality_metrics.motion_score == 0.0
    assert expected.quality_metrics.motion_ac_score == 0.0
    assert len(expected.validation_issues) == 4
    indices = list(_video_indices(11, limit or 11))
    assert pairs == list(zip(indices, indices[1:]))
    pairs.clear()
    capture.opened.clear()

    class Populate(PipelineModule):
        def process(self, sample):
            self.pipeline._frame_cache._store(("sentinel",), np.zeros(12, np.uint8))
            return sample

    class Inspect(PipelineModule):
        def process(self, sample):
            self.entries = list(self.pipeline._frame_cache._frames)
            return sample

    inspect = Inspect()
    pipeline = Pipeline([Populate(), *modules, inspect], allow_provenance=["own", "adapted"])
    pipeline.start()
    try:
        pipeline._frame_cache.max_bytes = 12
        actual = pipeline.process_sample(Sample(path=PATH, is_video=True))
        assert not actual.failed_modules
        assert actual.quality_metrics.motion_score == expected.quality_metrics.motion_score
        assert actual.quality_metrics.motion_ac_score == expected.quality_metrics.motion_ac_score
        assert actual.validation_issues == expected.validation_issues
        assert pairs == list(zip(indices, indices[1:]))
        assert len(capture.opened) == 1 and capture.opened[0].released
        assert inspect.entries == [("sentinel",)]
        assert pipeline.frame_cache_stats == dict(
            opens=1, seeks=0, frames_decoded=11, frames_returned=22, cache_hits=0, evictions=0
        )
    finally:
        pipeline.stop()


@pytest.mark.parametrize("label,available", [(None, True), ("invalid", True), ("slow", False)])
def test_inactive_amplitude_never_opens(capture, label, available):
    from ayase.modules.motion_amplitude import MotionAmplitudeModule

    module = MotionAmplitudeModule({"expected_motion": label})
    module._ml_available = available
    sample = Sample(path=PATH, is_video=True)
    assert module.process(sample) is sample
    assert not capture.opened


def test_stream_cleanup_and_cancellation(capture):
    def fail(i, frame, fps, total):
        assert not frame.flags.writeable
        raise RuntimeError("consumer error")

    with pytest.raises(RuntimeError, match="consumer error"):
        image.stream_video_frames(PATH, [fail])
    seen = []
    image.stream_video_frames(PATH, [lambda i, *args: seen.append(i)], cancelled=lambda: len(seen) == 2)
    assert seen == [0, 1]
    assert len(capture.opened) == 2 and all(c.released for c in capture.opened)


def test_isolated_stream_and_plan(tmp_path):
    from ayase._decode import DecodeError, Decoder

    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for i in range(5):
            writer.write(np.full((24, 32, 3), 20 * i, np.uint8))
    finally:
        writer.release()
    stats = image.FrameCacheStats()
    frames = list(image.iter_video_frames(path, timeout=15, stats=stats))
    assert [i for i, *_ in frames] == list(range(5))
    assert all(not f.flags.writeable for _, f, _, _ in frames)
    assert stats.frames_decoded == stats.frames_returned == 5
    with pytest.raises(DecodeError, match="timed out"):
        list(image.iter_video_frames(path, timeout=0.001))
    cache = _FrameCache()
    worker = Decoder(15)
    try:
        pipeline = Pipeline([])
        pipeline.video_decode_timeout = 15
        pipeline._frame_cache.max_bytes = 0
        try:
            rows = pipeline.read_frame_plan(path, [
                FrameRequest("middle"),
                FrameRequest("ordinals", ordinals=(4, 0, 4), color="gray"),
            ])
            np.testing.assert_array_equal(rows[0], [frames[2][1]])
            np.testing.assert_array_equal(rows[1], [
                cv2.cvtColor(frames[i][1], cv2.COLOR_BGR2GRAY) for i in [4, 0, 4]
            ])
            assert pipeline.frame_cache_stats["frames_decoded"] == 3
            assert pipeline.frame_cache_stats["frames_returned"] == 4
        finally:
            pipeline.stop()
        worker.read(cache, path, (), None, "bgr", "opencv", limits=(
            FrameRequest("floor_stride", 2), FrameRequest("ordinals", ordinals=(4, 2, 4)),
        ))
        actual = worker.read(cache, path, (), None, "bgr", "opencv", ordinals=(4, 0, 2))
        np.testing.assert_array_equal(actual, [frames[i][1] for i in (4, 0, 2)])
        assert cache.stats.opens == 1 and cache.stats.frames_decoded == 3
        assert cache.stats.cache_hits == cache.stats.frames_returned == 3
    finally:
        worker.close()


def test_flow_identity():
    args = [("movie", 42), (1, 2), "forward", (16, 16), "raft", {"iters": 20}, "rgb"]
    alternatives = [("movie", 43), (2, 3), "backward", (8, 8), "farneback", {"iters": 12}, "gray"]
    keys = {image.optical_flow_key(*args)}
    for index, value in enumerate(alternatives):
        changed = args.copy()
        changed[index] = value
        keys.add(image.optical_flow_key(*changed))
    assert len(keys) == 8


def test_moving_pixels_match_original_farneback(capture, monkeypatch):
    from ayase.modules.motion import MotionModule

    texture = np.random.default_rng(99).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    frames = [np.roll(texture, i, axis=1) for i in range(capture.count)]
    monkeypatch.setattr(capture, "retrieve", lambda cap: (True, frames[cap.pos]))
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[::2]]
    magnitudes = []
    for left, right in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(left, right, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitudes.append(np.mean(magnitude))
    expected = float(np.mean(magnitudes))
    assert expected > 1
    sample = Sample(path=PATH, is_video=True)
    MotionModule({"sample_rate": 2, "high_motion_threshold": 1.0}).process(sample)
    assert sample.quality_metrics.motion_score == expected
    assert [issue.message for issue in sample.validation_issues] == [f"High motion: {expected:.2f}"]


def test_bad_request_does_not_discard_peer_grid(capture):
    rows = _FrameCache().read_plan(PATH, (), [
        FrameRequest("ordinals", ordinals=(12,)),
        FrameRequest("timestamps", timestamps=(1,), pts=(0, 1)),
        FrameRequest("uniform", 3),
    ])
    assert rows[:2] == [[], []]
    assert ids(rows[2]) == [0, 5, 10]


def test_failing_flow_does_not_interrupt_other_metric(capture):
    from ayase.modules.motion import MotionModule
    from ayase.modules.motion_amplitude import MotionAmplitudeModule

    def fail(*args, **kwargs):
        raise RuntimeError("model error")

    amplitude = MotionAmplitudeModule({"expected_motion": "fast"})
    amplitude._ml_available = True
    amplitude._model = fail
    pipeline = Pipeline([amplitude, MotionModule()], allow_provenance=["own", "adapted"])
    pipeline.start()
    try:
        sample = pipeline.process_sample(Sample(path=PATH, is_video=True))
        assert sample.quality_metrics.motion_score == 0.0
        assert sample.quality_metrics.motion_ac_score is None
        assert pipeline.frame_cache_stats["frames_returned"] == 13
        assert len(capture.opened) == 1 and capture.opened[0].released
    finally:
        pipeline.stop()


def test_stream_views_are_independent(capture, monkeypatch):
    from ayase._decode import Decoder

    def flatten(i, frame, *_):
        assert not frame.flags.writeable
        frame.shape = (-1,)

    shapes = []
    image.stream_video_frames(PATH, [flatten, lambda i, f, *_: shapes.append(f.shape)])
    assert shapes == [(16, 16, 3)] * capture.count
    replies = iter([({"index": 0, "fps": 10, "total": 1}, [np.zeros(1)]), ({}, [])])
    monkeypatch.setattr(Decoder, "_request", lambda *_: next(replies))
    frame, = list(image.iter_video_frames(PATH, timeout=1))
    assert not frame[1].flags.writeable


def test_equal_stream_consumers_fail_independently(capture):
    class Consumer:
        def __init__(self, fail):
            self.fail = fail
            self.seen = []

        def __eq__(self, other):
            return True

        def __call__(self, index, *_):
            self.seen.append(index)
            if self.fail:
                raise RuntimeError("failed")

    class Stream(PipelineModule):
        def frame_subscriber(self, sample):
            return image.FrameSubscriber(self.consumer, lambda: None)

        def process(self, sample):
            self.pipeline._stream_result(self, sample)
            return sample

    first, second = Stream(), Stream()
    first.consumer, second.consumer = Consumer(False), Consumer(True)
    pipeline = Pipeline([first, second])
    pipeline.start()
    try:
        pipeline.process_sample(Sample(path=PATH, is_video=True))
        assert first.consumer.seen == list(range(capture.count))
        assert second.consumer.seen == [0]
        assert len(capture.opened) == 1
    finally:
        pipeline.stop()


@pytest.mark.parametrize("hook", [False, True])
def test_late_motion_caption(capture, hook):
    import torch

    from ayase.models import CaptionMetadata
    from ayase.modules.motion import MotionModule
    from ayase.modules.motion_amplitude import MotionAmplitudeModule

    class Captioner(PipelineModule):
        def process(self, sample):
            sample.caption = CaptionMetadata(text="slow", length=4)
            return sample

    amplitude = MotionAmplitudeModule()
    amplitude._ml_available = True
    amplitude._model = lambda *a, **kw: [torch.zeros(1, 2, 16, 16)]
    captioner = Captioner()
    modules = [MotionModule(), amplitude] if hook else [MotionModule(), captioner, amplitude]
    pipeline = Pipeline(modules, allow_provenance=["own", "adapted"])
    if hook:
        pipeline.add_hook(amplitude.name, before=captioner.process)
    pipeline.start()
    try:
        sample = pipeline.process_sample(Sample(path=PATH, is_video=True))
        assert sample.quality_metrics.motion_ac_score == 1.0
        assert len(capture.opened) == 2
    finally:
        pipeline.stop()


def test_stop_releases_frames_and_keeps_counters(capture):
    pipeline = Pipeline([])
    pipeline.sample_frames(PATH, 3)
    pipeline.set_runtime_value(("stream",), object())
    before = pipeline.frame_cache_stats
    assert pipeline._frame_cache._frames and before["opens"] == 1
    pipeline.stop()
    assert not pipeline._frame_cache._frames and not pipeline._runtime_value_cache
    assert pipeline.frame_cache_stats == before


def test_excluded_plan_does_not_activate_legacy_prefetch(capture):
    class Legacy(PipelineModule):
        def frame_prefetch_limits(self):
            return (3,)

        def process(self, sample):
            return sample

    class Planned(Legacy):
        def frame_requests(self):
            return (FrameRequest("middle"),)

    legacy, planned = Legacy(), Planned()
    planned.name = "excluded"
    pipeline = Pipeline([legacy, planned])
    legacy._mounted = planned._mounted = True
    pipeline._availability_excluded[planned.name] = "disabled"
    pipeline._prepare_frame_cache([Sample(path=PATH, is_video=True)])
    assert not capture.opened


@pytest.mark.parametrize("timeout", [None, 1])
def test_disabled_frame_cache_counts_each_read_once(capture, timeout, monkeypatch):
    from ayase._decode import Decoder

    def read(self, cache, path, key, limit, color, decoder, *args):
        return cache.read(path, key, limit, color, ordinals=args[-1])

    monkeypatch.setattr(Decoder, "read", read)
    pipeline = Pipeline([])
    pipeline._frame_cache_enabled = False
    pipeline.video_decode_timeout = timeout
    try:
        pipeline.sample_frames(PATH, 2)
        pipeline.sample_frames(PATH, ordinals=[1, 4])
        pipeline.load_representative_frame(PATH)
        assert pipeline.frame_cache_stats["opens"] == 3
        assert pipeline.frame_cache_stats["frames_returned"] == 5
        assert not pipeline._frame_cache._frames
    finally:
        pipeline.stop()
