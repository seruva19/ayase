"""RGB validation, ownership and cache identity."""

import gc
import importlib
import json
import os
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

import ayase
from ayase import AyasePipeline, image, runtime
from ayase.config import AyaseConfig
from ayase.modules.basic import BasicQualityModule
from ayase.modules.clip_temporal import CLIPTemporalModule
from ayase.modules.semantic_alignment import SemanticAlignmentModule
from tests.test_clip_feature_reuse_and_batching import Model, Processor, grid


def media_api():
    assert importlib.util.find_spec("ayase.in_memory"), "F2 contract: ayase.in_memory missing"
    api = importlib.import_module("ayase.in_memory")
    for name in ("InMemoryMedia", "RgbVideoInput"):
        assert getattr(ayase, name, None) is getattr(api, name)
    return api


def runner(*names, **options):
    config = AyaseConfig()
    for name, value in {"device": "cpu", **options}.items():
        setattr(config.general, name, value)
    return AyasePipeline(modules=list(names), config=config)


def media(value=30, **options):
    defaults = dict(frames=np.full((4, 32, 32, 3), value, np.uint8), fps=12,
                    content_version="v1", caption="running fast")
    return media_api().InMemoryMedia(**{**defaults, **options})


class RecordingModel(Model):
    def __init__(self):
        super().__init__()
        self.batches = []

    def get_image_features(self, rgb):
        self.batches.append(rgb[:, 0].tolist())
        return super().get_image_features(rgb)


def install_clip(monkeypatch):
    model, processor = RecordingModel(), Processor()

    def mount(self):
        self._mounted = self._ml_available = True
        self._device = "cpu"
        self._model, self._processor = model, processor
        self._backend = "transformers"

    for cls in (CLIPTemporalModule, SemanticAlignmentModule):
        monkeypatch.setattr(cls, "on_mount", mount)
    return model


def assert_clean(pipeline):
    assert not pipeline._in_memory_inputs
    assert not pipeline._runtime_value_cache
    assert not pipeline._frame_cache._frames


@pytest.mark.parametrize("kind", ["InMemoryMedia", "RgbVideoInput"])
@pytest.mark.parametrize("shape", [(4, 5), (1, 2, 4, 5, 3), (2, 4, 5, 1),
                                    (4, 5, 4), (0, 4, 5, 3), (2, 0, 5, 3), (4, 0, 3)])
def test_bad_shape(kind, shape):
    cls = getattr(media_api(), kind)
    with pytest.raises(ValueError):
        cls(frames=np.zeros(shape, np.uint8), fps=24, content_version="v")


@pytest.mark.parametrize("kind", ["InMemoryMedia", "RgbVideoInput"])
@pytest.mark.parametrize("override", [
    {"fps": -1}, {"fps": 0}, {"fps": np.nan}, {"fps": np.inf}, {"fps": None},
    {"timestamps": [0]}, {"timestamps": [1, 0]}, {"timestamps": [0, np.inf]},
    {"ordinals": [1]}, {"ordinals": [True, 1]}, {"ordinals": [-1, 0]},
    {"content_version": ""}, {"content_version": "  "}, {"input_protocol": "bgr"},
    {"frames": np.zeros((2, 4, 5, 3), np.float32)},
])
def test_bad_input(kind, override):
    cls = getattr(media_api(), kind)
    args = dict(frames=np.zeros((2, 4, 5, 3), np.uint8), fps=24, content_version="v")
    with pytest.raises(ValueError):
        cls(**{**args, **override})


def test_tensor_and_graph_release():
    cls = media_api().RgbVideoInput
    leaf = torch.ones((3, 10, 12, 3), requires_grad=True)
    derived = leaf * 2
    refs = [weakref.ref(x) for x in (leaf, derived)]
    with pytest.raises(ValueError):
        cls(frames=derived, fps=24, content_version="bad")
    tensor = derived.to(torch.uint8).transpose(1, 2)
    refs.append(weakref.ref(tensor))
    entry = cls(frames=tensor, fps=24, content_version="ok")
    assert isinstance(entry.frames, np.ndarray) and entry.frames.flags.c_contiguous
    assert not entry.frames.flags.writeable
    del tensor, derived, leaf
    gc.collect()
    assert all(ref() is None for ref in refs)
    app = runner("basic_quality")
    refs.extend([weakref.ref(entry), weakref.ref(entry.frames)])
    result, = app.evaluate_rgb([entry])
    assert result.quality_metrics.brightness is not None
    del entry
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert_clean(app.pipeline)


def test_image_video_reference_serialization_and_readonly(monkeypatch):
    api = media_api()
    source = np.full((4, 24, 32, 3), (11, 22, 33), np.uint8)
    ref = api.InMemoryMedia(frames=source[0].copy(), content_version="ref", sample_id="still")
    clip = media(frames=source, reference=ref, group_id="g", candidate_id="c",
                 condition="day", metadata={"step": 7})
    assert not ref.is_video and ref.to_sample().image_metadata is not None
    assert (clip.num_frames, clip.height, clip.width) == (4, 24, 32)
    assert clip.duration == pytest.approx(4 / 12)
    assert source.flags.writeable and not clip.frames.flags.writeable
    for path in ("rgb://g/c", Path("rgb://g/c"), os.path.abspath("rgb://g/c"), clip.synthetic_path):
        assert api.is_in_memory_path(path)
    assert not api.is_in_memory_path(Path("scene.rgb"))
    checks = []

    def inspect(self, sample):
        if sample.is_video:
            stream = list(image.iter_video_frames(sample.path))
            assert [row[0] for row in stream] == list(range(4))
            assert all(row[2:] == (12, 4) for row in stream)
            np.testing.assert_array_equal(stream[0][1], source[0, :, :, ::-1])
            frames = self.pipeline.sample_frames(sample.path, ordinals=[0, 2])
            assert len(frames) == 2
            still = image.load_image_array(sample.reference_path, color="rgb")
            np.testing.assert_array_equal(still, source[0])
            for frame in [*frames, still, stream[0][1]]:
                assert not frame.flags.writeable
                with pytest.raises(ValueError):
                    frame[0, 0, 0] = 90
            checks.append(True)
        return sample

    monkeypatch.setattr(BasicQualityModule, "process", inspect)
    app = runner("basic_quality")
    video, still = app.evaluate_rgb([clip, ref])
    assert checks == [True] and source.flags.writeable and np.all(source == [11, 22, 33])
    assert video.video_metadata is not None and video.reference_path == still.path
    assert video.caption.text == "running fast"
    assert video.metadata["step"] == 7 and video.metadata["condition"] == "day"
    for sample in (video, still):
        for state in (sample.model_dump(mode="json"), app.pipeline.dump_sample(sample)):
            encoded = json.dumps(state, allow_nan=False)
            assert "[11, 22, 33]" not in encoded and '"frames": [' not in encoded
    assert_clean(app.pipeline)


def test_timestamps_without_fps_and_ordinals():
    entry = media(fps=None, timestamps=[0, 0.1, 0.15, 0.3], ordinals=[2, 4, 5, 8])
    assert entry.is_video and entry.num_frames == 4 and np.isfinite(entry.duration)


def test_protocols_partition_live_feature_cache(monkeypatch):
    api = media_api()
    model = install_clip(monkeypatch)
    app = runner("semantic_alignment")
    entries = [media(v, input_protocol=p, sample_id="same") for v, p in
               [(20, "pre_codec_rgb"), (180, "decoded_video_rgb")]]
    assert entries[0].cache_state_key() != entries[1].cache_state_key()
    pipeline = app.pipeline
    pipeline.start()
    features = []
    try:
        with runtime.pipeline_context(pipeline):
            for entry in entries:
                with pipeline._scoped_in_memory_inputs([entry]):
                    sample = entry.to_sample()
                    assert sample.metadata["input_protocol"] == entry.input_protocol
                    assert runtime.media_state_key(sample.path) == entry.cache_state_key()
                    features.append(grid(pipeline.modules[0], sample, max_frames=4))
                    assert torch.equal(features[-1], grid(pipeline.modules[0], sample, max_frames=4))
    finally:
        pipeline.stop()
    assert api.IN_MEMORY_SCHEME == "rgb://"
    assert sum(model.calls) == 8 and not torch.equal(*features)


def test_missing_rgb_motion_after_registry_cleanup(monkeypatch):
    from ayase.pipeline import Pipeline

    pipeline = Pipeline([], required_fields=["motion_score"])
    entry = media()
    with pipeline._scoped_in_memory_inputs([entry]):
        sample = pipeline.process_sample(entry.to_sample())
    assert not pipeline._in_memory_inputs
    original = Path.is_file

    def guard(path):
        if path == sample.path:
            pytest.fail("RGB path probed on disk")
        return original(path)

    monkeypatch.setattr(Path, "is_file", guard)
    fields = pipeline.get_run_status()["coverage"]["fields"]
    assert fields["motion_score"]["reasons"] == {"missing_value": 1}


@pytest.mark.parametrize("field", ["input_protocol", "content_version", "candidate_id", "condition"])
def test_file_clip_metadata_without_group(tmp_path, field):
    from tests.test_clip_feature_reuse_and_batching import sample, setup_modules

    owner, _, model = setup_modules()
    item = sample(tmp_path / "input.avi")
    images = [np.full((2, 2, 3), 20, np.uint8)]
    for value in (None, "", "a", "b", "a"):
        if value is not None:
            item.metadata[field] = value
        grid(owner, item, max_frames=1, load_images=lambda _: images)
    assert model.calls == [1, 1, 1]


def test_reused_generator_buffer(monkeypatch):
    media_api()
    model = install_clip(monkeypatch)
    app = runner("semantic_alignment")
    buf = np.full((4, 32, 32, 3), 10, np.uint8)
    refs = [weakref.ref(buf)]
    samples, keys = [], []
    for version, value in [("step_1", 10), ("step_2", 140)]:
        buf.fill(value)
        entry = media(frames=buf, sample_id="same", content_version=version)
        keys.append(entry.cache_state_key())
        refs.append(weakref.ref(entry))
        sample, = app.evaluate_rgb([entry])
        samples.append(sample)
        assert sample.metadata["content_version"] == version
        assert_clean(app.pipeline)
    assert keys[0] != keys[1] and sum(model.calls) == 8
    scores = [s.quality_metrics.clip_score for s in samples]
    assert all(np.isfinite(scores)) and scores[0] != scores[1]
    del buf, entry
    gc.collect()
    assert all(ref() is None for ref in refs)
