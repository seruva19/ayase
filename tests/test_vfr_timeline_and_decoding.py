"""Check presentation time and ordinal sampling against visible frame numbers."""

import json
import shutil
import subprocess
from itertools import product

import cv2
import numpy as np
import pytest

from ayase import image
from ayase._decode import DecodeError, Decoder
from ayase.models import Sample
from ayase.pipeline import Pipeline, PipelineModule
from ayase.video_alignment import VideoAlignment


@pytest.fixture(scope="module", autouse=True)
def offline():
    PipelineModule.set_test_mode(True)


STYLES = {
    "constant": "N",
    "slow_end": "if(lt(N,36),N,36+(N-36)*3)",
    "slow_start": "if(lt(N,36),3*N,108+(N-36))",
}


def ids(frames):
    return [sum(int(f[8, 8 + k * 16, 1] > 128) << k for k in range(7)) for f in frames]


@pytest.fixture(scope="module")
def decoder():
    worker = Decoder(20)
    try:
        yield worker
    finally:
        worker.close()


def make_clip(root, style, gop, ext):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    path = root / f"{style}-{gop}.mp4"
    raw = np.empty((72, 96, 160, 3), np.uint8)
    for i, frame in enumerate(raw):
        frame.fill(16 + 3 * i)
        for k in range(7):
            frame[:16, k * 16:(k + 1) * 16] = 235 if (i >> k & 1) else 12
        frame[50:68, 2 * i:2 * i + 16] = (96, 80, 190)
    tool = ["ffmpeg", "-v", "error", "-filter_threads", "1"]
    subprocess.run(tool + [
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "160x96", "-r", "24", "-i", "pipe:0",
        "-vf", f"setpts='{STYLES[style]}'", "-fps_mode", "vfr", "-c:v", "libx264",
        "-preset", "veryfast", "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-crf", "20", "-bf", "3", "-pix_fmt", "yuv420p", "-threads", "1", str(path),
    ], input=raw.tobytes(), check=True, timeout=30)
    if ext == "mkv":
        other = path.with_suffix(".mkv")
        subprocess.run(tool + ["-i", str(path), "-c", "copy", str(other)], check=True, timeout=30)
        path = other
    return path


def serial(path):
    cap = cv2.VideoCapture(str(path))
    try:
        return list(iter_frames(cap))
    finally:
        cap.release()


def iter_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


@pytest.mark.parametrize("style,gop,ext", product(STYLES, (12, 72), ("mp4", "mkv")))
def test_marked_video(tmp_path, style, gop, ext, decoder):
    from ayase.modules.basic import BasicQualityModule
    from ayase.modules.clip_temporal import CLIPTemporalModule

    path = make_clip(tmp_path, style, gop, ext)
    rows = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
        "frame=pts_time,key_frame", "-of", "json", str(path),
    ], timeout=30))["frames"]
    pts = [float(row["pts_time"]) for row in rows]
    assert len(pts) == 72 and min(np.diff(pts)) > 0
    assert (max(np.diff(pts)) > 0.12) == (style != "constant")
    assert [i for i, row in enumerate(rows) if row["key_frame"]] == list(range(0, 72, gop))
    ref = serial(path)
    assert ids(ref) == list(range(72))
    limits = (8, 32, 1_000_000)
    budget = 8 << 20
    cache = image._FrameCache(budget)
    prefetched = image._prefetch_frames(path, (), (*limits, None), "opencv", budget)
    for n in limits:
        grid = np.linspace(0, 71, min(n, 72), dtype=int).tolist()
        assert list(image._video_indices(72, n)) == grid
        for frames in (
            image.sample_frames(path, n, "bgr"),
            cache.read(path, (), n, "bgr"),
            prefetched.read(path, (), n, "bgr"),
            decoder.read(image._FrameCache(budget), path, (), n, "bgr", "opencv"),
        ):
            assert ids(frames) == grid
            np.testing.assert_array_equal(frames, [ref[i] for i in grid])
    assert len(prefetched._frames) == 72
    np.testing.assert_array_equal(image.load_representative_frame(path, "bgr"), ref[36])
    sample = Sample(path=path, is_video=True)
    assert ids(CLIPTemporalModule()._load_frames(sample)) == list(range(72))
    pipeline = Pipeline([BasicQualityModule()])
    pipeline.start()
    try:
        metrics = pipeline.process_sample(sample).quality_metrics
        assert metrics.brightness == float(cv2.cvtColor(ref[36], cv2.COLOR_BGR2GRAY).mean())
    finally:
        pipeline.stop()


def test_pts_boundaries():
    from ayase.video_alignment import pts_indices

    assert pts_indices([5, 6, 8], [-1, 0, 0.5, 1, 2, 2.1, 3, 4]) == [
        None, 0, 0, 1, 1, 2, 2, None
    ]
    assert VideoAlignment().source_indices([2, 2.5, 4, 5], [5, 6, 8]) == [0, 0, 1, 2]
    for stamps in ([], [1, None], [1, 1], [1, float("nan")], [2, 1]):
        assert pts_indices(stamps, [0, 1]) == [None, None]


def test_repeated_requests_and_colors(tmp_path, decoder):
    path = make_clip(tmp_path, "slow_end", 12, "mp4")
    ref = serial(path)
    indices = (36, 0, 36, 71)
    cache = image._FrameCache(1 << 20)
    for color in ("rgb", "gray", "bgr"):
        frames = decoder.read(cache, path, (), 4, color, "opencv", ordinals=indices)
        expected = [image._convert_frame_color(ref[i], color) for i in indices]
        np.testing.assert_array_equal(frames, expected)
        assert not frames[0].flags.writeable


def test_bad_stream_and_timeout(tmp_path, decoder):
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"broken")
    with pytest.raises(DecodeError):
        decoder.read(image._FrameCache(0), path, (), 4, "rgb", "opencv")
    impatient = Decoder(0.001)
    try:
        with pytest.raises(DecodeError, match="timed out"):
            impatient.read(image._FrameCache(0), path, (), 4, "rgb", "opencv")
    finally:
        impatient.close()


def test_unknown_length_and_short_tail(tmp_path, decoder):
    source = make_clip(tmp_path, "slow_start", 12, "mp4")
    path = tmp_path / "elementary.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(source), "-c", "copy", "-bsf:v",
        "h264_mp4toannexb", "-f", "h264", str(path),
    ], check=True, timeout=30)
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0
    finally:
        cap.release()
    reference = serial(path)
    assert ids(reference) == list(range(72))
    for clip in (path, tmp_path / "truncated.mp4"):
        if clip != path:
            data = path.read_bytes()
            clip.write_bytes(data[:len(data) * 3 // 4])
            reference = serial(clip)
            assert 8 < len(reference) < 72
        grid = np.linspace(0, len(reference) - 1, 8, dtype=int)
        expected = [reference[i] for i in grid]
        np.testing.assert_array_equal(image.sample_frames(clip, 8, "bgr"), expected)
        np.testing.assert_array_equal(
            image.load_representative_frame(clip, "bgr"), reference[len(reference) // 2]
        )
        cache = image._FrameCache(8 * reference[0].nbytes)
        np.testing.assert_array_equal(decoder.read(cache, clip, (), 8, "bgr", "opencv"), expected)
        assert cache.bytes_used <= cache.max_bytes


def test_retry_discards_all_pixels(monkeypatch, tmp_path):
    opened = []

    class Capture:
        def __init__(self, path):
            opened.append(self)
            self.attempt = len(opened)
            self.index = -1

        def isOpened(self):
            return True

        def get(self, prop):
            return 5

        def grab(self):
            self.index += 1
            return self.index < 5

        def retrieve(self):
            if self.attempt == 1 and self.index == 2:
                return False, None
            return True, np.full((2, 2, 3), self.attempt * 10 + self.index, np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    cache = image._FrameCache(36)
    path = tmp_path / "retry.mp4"
    assert [f[0, 0, 0] for f in cache.read(path, (), 3, "bgr")] == [20, 22, 24]
    assert [f[0, 0, 0] for f in cache.read(path, (), 3, "rgb")] == [20, 22, 24]
    assert len(opened) == 2
    assert cache.bytes_used <= cache.max_bytes


def test_pipeline_pts_requests_and_prefetch(tmp_path, decoder):
    from ayase.video_alignment import pts_indices

    path = make_clip(tmp_path, "slow_start", 12, "mkv")
    pts = [3 * i if i < 36 else 108 + i - 36 for i in range(72)]
    indices = pts_indices(pts, [108, 0, 108, 139])
    assert indices == [36, 0, 36, 67]
    assert ids(image.sample_frames(path, ordinals=indices)) == indices
    pipeline = Pipeline([])
    pipeline.video_decode_timeout = 20
    try:
        assert ids(pipeline.sample_frames(path, ordinals=indices)) == indices
    finally:
        pipeline.stop()
    cache = image._FrameCache(8 << 20)
    decoder.read(cache, path, (), None, "bgr", "opencv", limits=(8, 32, None))
    assert cache._totals[(0, "opencv")] == 72
    assert ids(cache.read(path, (), None, "bgr")) == [36]
    assert ids(cache.read(path, (), 8, "rgb")) == np.linspace(0, 71, 8, dtype=int).tolist()


def test_shared_module_grids(tmp_path):
    from ayase.modules.csim import CSIMModule
    from ayase.modules.gabor_flow_vq import MOVIEModule
    from ayase.modules.hdr_subband_flicker_score import HDRVQMModule
    from ayase.modules.unique_iqa import UNIQUEModule
    from ayase.modules.wadiqam import WaDIQaMModule
    from ayase.modules.wadiqam_fr import WaDIQaMFRModule

    path = make_clip(tmp_path, "slow_start", 12, "mkv")
    sample = Sample(path=path, is_video=True)
    ref = serial(path)
    expected = ref[::7][:10]
    for cls in (WaDIQaMModule, UNIQUEModule, MOVIEModule, HDRVQMModule):
        module = cls({"subsample": 10})
        assert cls.get_metadata()["video_decoder"] == "shared"
        np.testing.assert_array_equal(module._load_frames(sample), expected)
        if hasattr(module, "_load_frames_from_path"):
            np.testing.assert_array_equal(module._load_frames_from_path(path), expected)
    paired = WaDIQaMFRModule({"subsample": 10})
    np.testing.assert_array_equal(paired._load_frames(str(path), True), expected)
    assert ids(CSIMModule({"max_frames": 10})._frames(path)) == list(
        np.linspace(0, 71, 10, dtype=int)
    )
    assert ids(CSIMModule()._frames(path)) == list(range(72))


def test_pair_uses_common_ordinals(tmp_path):
    left = make_clip(tmp_path, "slow_start", 12, "mkv")
    right = make_clip(tmp_path, "slow_end", 72, "mp4")
    pairs = list(image.sample_video_pairs(str(left), str(right), 8))
    expected = np.linspace(0, 71, 8, dtype=int).tolist()
    assert ids([a for a, _ in pairs]) == ids([b for _, b in pairs]) == expected


def test_identical_pixels_are_not_deduplicated(tmp_path, decoder):
    path = tmp_path / "static.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 32))
    try:
        assert writer.isOpened()
        for _ in range(6):
            writer.write(np.full((32, 64, 3), (33, 99, 215), np.uint8))
    finally:
        writer.release()
    frames = decoder.read(image._FrameCache(0), path, (), 8, "bgr", "opencv")
    assert len(frames) == 6 and all(np.array_equal(f, frames[0]) for f in frames)


def test_confirmed_seek_and_full_replay(tmp_path, monkeypatch):
    path = make_clip(tmp_path, "constant", 12, "mp4")
    original = cv2.VideoCapture
    seeks = []

    class Capture:
        def __init__(self, path):
            self.reader = original(path)

        def __getattr__(self, attr):
            return getattr(self.reader, attr)

        def set(self, prop, index):
            seeks.append(index)
            return self.reader.set(prop, index + (index == 35))

    monkeypatch.setattr(image, "_verified_cfr", lambda *args: 24)
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    assert ids(image.sample_frames(path, 3)) == [0, 35, 71]
    assert seeks == [0, 35]
    seeks.clear()
    assert ids([image.load_representative_frame(path)]) == [36]
    assert seeks == [36]


@pytest.mark.parametrize("module,cls", [
    ("motion", "MotionModule"), ("flicker_detection", "FlickerDetectionModule"),
    ("fast_vqa", "FastVQAModule"), ("dover", "DOVERModule"),
    ("avc_reward", "AVCRewardModule"), ("dynamics_controllability", "DynamicsControllabilityModule"),
    ("playback_speed", "PlaybackSpeedModule"), ("jedi", "OfficialJEDiModule"),
    ("physics_iq", "PhysicsIQModule"), ("worldbench_physics", "WorldBenchPhysicsModule"),
])
def test_custom_decoders(module, cls):
    from importlib import import_module

    metric = getattr(import_module(f"ayase.modules.{module}"), cls)
    assert metric.get_metadata()["video_decoder"] == "custom"


def test_decord_failure_restarts_the_whole_grid(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    attempts = []

    class Reader:
        def __init__(self, path, fault_tol):
            attempts.append([])
            self.number = len(attempts)

        def __len__(self):
            return 40

        def get_batch(self, indices):
            attempts[-1].extend(indices)
            if self.number == 1 and indices[0] == 32:
                raise ValueError("short batch")
            return np.array([[[[i, self.number, 0]]] for i in indices], dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "decord", SimpleNamespace(VideoReader=Reader))
    cache = image._FrameCache(4096)
    frames = cache.read(tmp_path / "input.mp4", (), 40, "rgb", decoder="decord")
    assert attempts == [list(range(40)), list(range(40))]
    assert [frame[0, 0].tolist() for frame in frames] == [[i, 2, 0] for i in range(40)]


def test_shutdown_closes_both_broken_pipes():
    from unittest.mock import Mock

    worker = Decoder(1)
    process = Mock()
    process.stdin.close.side_effect = OSError(22, "Invalid argument")
    process.stdout.close.side_effect = ValueError("closed")
    worker._process = process
    worker.close()
    process.stdin.close.assert_called_once()
    process.stdout.close.assert_called_once()
    assert worker._process is None


def test_ordinal_iterator_and_bool(tmp_path, decoder):
    path = make_clip(tmp_path, "constant", 12, "mp4")
    cache = image._FrameCache(0)
    assert ids(cache.read(path, (), 2, "rgb", ordinals=iter([0, 3]))) == [0, 3]
    assert ids(decoder.read(cache, path, (), 2, "rgb", "opencv", ordinals=iter([0, 3]))) == [0, 3]
    assert not cache.read(path, (), 2, "rgb", ordinals=iter([True]))
    with pytest.raises(DecodeError):
        decoder.read(cache, path, (), 2, "rgb", "opencv", ordinals=iter([False]))


@pytest.mark.parametrize("mode", ["decord", "ordinals", "uncached"])
def test_decode_miss_excludes_empty_requests(tmp_path, monkeypatch, mode):
    path = tmp_path / "broken.mp4"
    path.touch()
    p = Pipeline([], required_fields=["brightness"])
    p._frame_cache_enabled = mode != "uncached"
    if mode == "decord":
        p._video_decoder = mode
        monkeypatch.setattr(image._FrameCache, "read", lambda *a, **kw: [])
    assert not p.sample_frames(path, 0)
    assert not p.sample_frames(path, ordinals=[])
    assert not p._decode_misses
    assert not p.sample_frames(path, ordinals=[1] if mode == "ordinals" else None)
    assert path in p._decode_misses
    p._decode_misses.clear()
    assert p.load_representative_frame(path) is None
    assert path in p._decode_misses
