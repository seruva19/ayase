"""Offline CLIP grid reuse, scoring and forward recovery contracts."""

from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from ayase import runtime
from ayase.models import CaptionMetadata, Sample
from ayase.modules.clip_temporal import CLIPTemporalModule
from ayase.modules.semantic_alignment import SemanticAlignmentModule
from ayase.pipeline import Pipeline


class Inputs(dict):
    def to(self, device):
        return self


class Processor:
    def __init__(self):
        self.image_processor = SimpleNamespace(size={"shortest_edge": 32}, image_mean=[0.5] * 3)

    def __call__(self, images=None, text=None, **kwargs):
        if images is None:
            return Inputs(count=len(text))
        return Inputs(rgb=torch.tensor(np.array([np.asarray(x)[0, 0] for x in images])).float())


class Model:
    dtype = torch.float32

    def __init__(self):
        self.calls = []
        self.failure = None
        self.config = SimpleNamespace(_commit_hash="v1")

    def get_image_features(self, rgb):
        self.calls.append(len(rgb))
        if self.failure == len(self.calls):
            raise RuntimeError("forward failed")
        if self.failure == "oom" and len(rgb) > 2:
            raise RuntimeError("CUDA out of memory")
        return torch.cat((rgb, torch.ones_like(rgb[:, :1]) * 80), dim=1)

    def get_text_features(self, count):
        return torch.tensor([[1., 2., 3., 1.]]).repeat(count, 1)


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("clips")
    result = []
    for candidate in range(4):
        path = root / f"{candidate}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (32, 32))
        assert writer.isOpened()
        try:
            for i in range(72):
                bgr = (20 + candidate * 50, 20 + i * 3, 30 + (i * (candidate + 1) * 5) % 210)
                writer.write(np.full((32, 32, 3), bgr, dtype=np.uint8))
        finally:
            writer.release()
        result.append(path)
    return result


def sample(path):
    return Sample(path=path, is_video=True, caption=CaptionMetadata(text="clip", length=4))


def setup_modules(shared=True, **config):
    temporal = CLIPTemporalModule(config)
    alignment = SemanticAlignmentModule(config)
    model, processor = Model(), Processor()
    if shared:
        Pipeline([temporal, alignment], allow_provenance=["adapted"])
    for module in (temporal, alignment):
        module._model = model
        module._processor = processor
        module._ml_available = True
        module._backend = "transformers"
    return temporal, alignment, model


def grid(owner, item, **kwargs):
    return runtime.cached_clip_video_frame_features(
        owner, owner._model, owner._processor, item,
        model_key=owner._clip_model_key, device="cpu", **kwargs,
    )


def scores(items):
    return np.array([[s.quality_metrics.clip_temp, s.quality_metrics.face_consistency,
                      s.quality_metrics.clip_score] for s in items])


@pytest.mark.parametrize("count", [1, 4])
def test_full_grid_then_subset(paths, count):
    items = list(map(sample, paths[:count]))
    temporal, alignment, model = setup_modules()
    pipeline = temporal.pipeline
    if count == 1:
        assert temporal.process(items[0]) is items[0]
    else:
        temporal.process_batch(items)
    assert sum(model.calls) == 72 * count
    before = pipeline._frame_cache.stats.frames_decoded
    calls = model.calls.copy()
    with patch.object(pipeline, "sample_frames", wraps=pipeline.sample_frames) as decode:
        if count == 1:
            alignment.process(items[0])
        else:
            alignment.process_batch(items)
        decode.assert_not_called()
    assert model.calls == calls
    assert pipeline._frame_cache.stats.frames_decoded == before
    assert runtime.clip_feature_cache_stats(alignment)["hits"] == 32 * count
    positions = np.linspace(0, 71, 32, dtype=int).tolist()
    full = grid(temporal, items[0], max_frames=72)
    subset = grid(alignment, items[0], max_frames=32)
    assert torch.equal(subset, full[positions])
    assert model.calls == calls
    baseline = list(map(sample, paths[:count]))
    first, second, independent = setup_modules(shared=False)
    for item in baseline:
        first.process(item)
        second.process(item)
    assert sum(independent.calls) == 104 * count
    actual, expected = scores(items), scores(baseline)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    if count == 4:
        for a, b in zip(actual.T, expected.T):
            assert len(set(b)) == 4
            assert sum((a[i] > a[j]) == (b[i] > b[j]) for i, j in combinations(range(4), 2)) == 6


def test_overlap_and_repetitions(paths):
    owner, _, model = setup_modules()
    item = sample(paths[0])
    a, b = [np.linspace(0, 71, n, dtype=int).tolist() for n in (16, 32)]
    grid(owner, item, max_frames=16)
    with patch.object(owner.pipeline, "sample_frames", wraps=owner.pipeline.sample_frames) as read:
        result = grid(owner, item, max_frames=32)
        read.assert_called_once_with(item.path, color="rgb", ordinals=sorted(set(b) - set(a)))
    assert sum(model.calls) == len(set(a) | set(b))
    torch.testing.assert_close(result, grid(owner, item, ordinals=b))
    owner.pipeline._runtime_value_cache.clear()
    assert runtime.clip_feature_cache_stats(owner)["entries"] == 0
    repeated = grid(owner, item, ordinals=[0, 5, 5, 10, 0])
    assert model.calls[-1] == 3
    unique = grid(owner, item, ordinals=[0, 5, 10])
    assert torch.equal(repeated, unique[[0, 1, 1, 2, 0]])


def test_feature_hits_survive_pixel_cache_clear(paths):
    owner, _, model = setup_modules()
    item = sample(paths[0])
    full = grid(owner, item, max_frames=72)
    owner.pipeline._frame_cache.clear()
    with patch.object(cv2, "VideoCapture", side_effect=AssertionError("unexpected open")):
        assert torch.equal(grid(owner, item, max_frames=3), full[[0, 35, 71]])
    assert sum(model.calls) == 72


def test_unknown_count_and_still_image(tmp_path):
    owner, alignment, model = setup_modules()
    item = sample(tmp_path / "unknown.avi")
    images = [np.full((2, 2, 3), i, np.uint8) for i in (0, 10)]
    grid(owner, item, max_frames=2, load_images=lambda _: images)
    grid(owner, item, max_frames=3, load_images=lambda _: images)
    assert model.calls == [2, 2]
    path = tmp_path / "still.png"
    assert cv2.imwrite(str(path), images[1])
    still = Sample(path=path, is_video=False, caption=item.caption)
    alignment.process(still)
    assert still.quality_metrics.clip_score is not None
    assert model.calls == [2, 2, 1]


def test_identity_dimensions():
    fields = dict(media_state_key=("a",), timeline_policy="ordinals", frame_position=0,
                  model_key="clip", model_revision="v1", processor_signature=("processor",),
                  color="rgb", resolution=None, normalize=True, device="cpu", dtype="float32",
                  amp_mode=(False, None), full_precision=False)
    cache = runtime._ClipFeatureCache(64)
    cache.put(runtime.clip_frame_feature_cache_key(**fields), torch.ones(4))
    changes = [("b",), "pts", 1, "other", "v2", ("other",), "bgr", (4, 4), False,
               "cuda", "float16", (True, "float16"), True]
    for name, value in zip(fields, changes):
        assert cache.get(runtime.clip_frame_feature_cache_key(**{**fields, name: value})) is None
    assert cache.misses == len(fields)


def test_predecoded_identity_and_mutation():
    owner, _, model = setup_modules()
    processor = owner._processor
    images = [np.full((2, 2, 3), i, np.uint8) for i in (4, 5, 4)]

    def encode(**kwargs):
        return runtime.cached_clip_image_features(
            owner, model, processor, images, model_key="clip", device="cpu",
            cache_key=("a",), frame_positions=[4, 5, 4], **kwargs,
        )

    expected = encode()
    processor = Processor()
    assert torch.equal(encode(), expected)
    processor.image_processor.size["shortest_edge"] = 64
    encode()
    model.config._commit_hash = "v2"
    encode()
    model.dtype = torch.float16
    encode()
    encode(normalize=False)
    encode(full_precision=True)
    assert model.calls == [2] * 6


@pytest.mark.parametrize("budget", [0, 15, 32])
def test_lru(paths, budget):
    owner, _, model = setup_modules(clip_feature_cache_max_bytes=budget)
    item = sample(paths[0])
    cache = runtime._clip_feature_cache(owner)
    for positions in ([0, 1], [0], [2], [0], [1]):
        assert len(grid(owner, item, ordinals=positions)) == len(positions)
        assert 0 <= cache.bytes_used <= budget
    if budget == 32:
        assert model.calls == [2, 1, 1]
        assert cache.evictions == 2
        for row in cache.rows.values():
            assert not row.requires_grad
            assert row.untyped_storage().nbytes() == 16
    else:
        assert model.calls == [2, 1, 1, 1, 1]
        assert cache.bytes_used == 0
    assert runtime.clip_feature_cache_stats(owner, reset=True)["encoded_frames"] == sum(model.calls)
    assert cache.snapshot()["encoded_frames"] == 0


@pytest.mark.parametrize("size", [1, 2, 4])
def test_group_chunk_mapping_and_tail(paths, size):
    items = [sample(paths[i]) for i in (3, 0, 2)]
    owner, alignment, model = setup_modules(max_frames=5, max_clip_images_per_forward=size)
    owner.process_batch(items)
    alignment.process_batch(items)
    assert model.calls == [size] * (15 // size) + ([15 % size] if 15 % size else [])
    independent, other, _ = setup_modules(shared=False, max_frames=5)
    baseline = [sample(i.path) for i in items]
    for item in baseline:
        independent.process(item)
        other.process(item)
    np.testing.assert_allclose(scores(items), scores(baseline), atol=1e-6, rtol=0)


def test_retry_and_atomic_failure(paths):
    owner, _, model = setup_modules(max_clip_images_per_forward=4, max_frames=5)
    items = list(map(sample, paths[:2]))
    model.failure = 2
    owner.process_batch(items)
    assert model.calls == [4, 4]
    assert all(item.quality_metrics is None for item in items)
    assert runtime.clip_feature_cache_stats(owner)["entries"] == 0
    model.failure = "oom"
    runtime.clip_feature_cache_stats(owner, reset=True)
    owner.process_batch(items)
    assert model.calls[2:] == [4, 2, 2, 2, 2, 2]
    stats = runtime.clip_feature_cache_stats(owner)
    assert stats["entries"] == stats["encoded_frames"] == 10
    assert stats["encoder_calls"] == 6
    model.failure = None
    for item in items:
        expected = grid(setup_modules(shared=False)[0], item, max_frames=5)
        assert torch.equal(grid(owner, item, max_frames=5), expected)
    assert len(model.calls) == 8


@pytest.mark.parametrize("warm", [False, True])
def test_decode_error_is_local_to_one_video(paths, warm, monkeypatch):
    from ayase import image
    from ayase._decode import DecodeError, Decoder

    items = list(map(sample, paths[:3]))
    temporal, alignment, _ = setup_modules(max_frames=5)
    pipeline = temporal.pipeline
    if warm:
        for item in items:
            pipeline.sample_frames(item.path, 2)
    failures = []

    def read(self, cache, path, key, limit, color, decoder, *args):
        ordinals = args[-1]
        if path == items[1].path:
            failures.append(ordinals is not None)
            raise DecodeError("timed out")
        return cache.read(path, key, limit, color, ordinals=ordinals)

    monkeypatch.setattr(Decoder, "read", read)
    pipeline.video_decode_timeout = 1
    try:
        # Let the cold read exception reach the shared batch helper.
        for module in (temporal, alignment):
            monkeypatch.setattr(module, "_load_frames", lambda s: image.sample_frames(s.path, 5))
            module.process_batch(items)
        assert failures == [warm, warm]
        assert pipeline._decode_errors == {items[1].path: "timed out"}
        assert items[1].quality_metrics is None
        healthy = [items[0], items[2]]
        expected = [sample(item.path) for item in healthy]
        first, second, _ = setup_modules(shared=False, max_frames=5)
        for item in expected:
            first.process(item)
            second.process(item)
        np.testing.assert_allclose(scores(healthy), scores(expected), atol=1e-6, rtol=0)
    finally:
        pipeline.stop()


def test_processor_set_signature():
    processor = Processor()

    def signature(value):
        processor.image_processor.config = {"options": value}
        return runtime.clip_processor_signature(processor)

    options = {1, "a", None}
    assert signature(options) == signature(set(reversed(tuple(options))))
    assert len({signature(v) for v in (options, frozenset(options), (1, "a", None))}) == 3


def test_stop_releases_clip_rows_and_preserves_stats(paths):
    owner, _, _ = setup_modules()
    pipeline = owner.pipeline
    grid(owner, sample(paths[0]), max_frames=3)
    cache = runtime._clip_feature_cache(owner)
    before = cache.snapshot()
    assert before["entries"] == before["encoded_frames"] == 3
    pipeline.stop()
    assert not cache.rows and not cache.totals
    assert runtime.clip_feature_cache_stats(pipeline) == dict(before, entries=0, bytes_used=0)
