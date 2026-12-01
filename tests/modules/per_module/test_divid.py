"""CPU-only checks of DiVid feature extraction and dataset lifecycle."""

import cv2
import numpy as np
import pytest

from ayase.models import Sample
from ..conftest import _test_module_basics


def _write_static_video(path, color):
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 35, size=(96, 96, 3), dtype=np.uint8)
    frame = np.clip(noise.astype(np.int16) + np.asarray(color), 0, 255).astype(np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 96))
    assert writer.isOpened()
    try:
        for _ in range(8):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _mock_embeddings(frames):
    return np.asarray([[frame[:, :, 0].mean(), frame[:, :, 2].mean()] for frame in frames])


def test_divid_basics_and_metadata():
    from ayase.modules.divid import DiVidModule

    _test_module_basics(DiVidModule, "divid")
    metadata = DiVidModule.get_metadata()
    assert set(metadata["dataset_output_fields"]) >= {
        "divid_semantic", "divid_style", "divid_subject", "divid_scene",
        "divid_motion", "divid_camera", "divid_overall",
    }


def test_video_semantics_and_static_camera_in_pipeline(tmp_path, monkeypatch):
    from ayase.modules.divid import DiVidModule
    from ayase.pipeline import Pipeline

    red, blue = tmp_path / "red.avi", tmp_path / "blue.avi"
    _write_static_video(red, (200, 0, 0))
    _write_static_video(blue, (0, 0, 200))
    samples = [Sample(path=red, is_video=True), Sample(path=blue, is_video=True)]
    module = DiVidModule({"test_mode": True})
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    calls = []
    add_metric = pipeline.add_dataset_metric

    def record_metric(name, value):
        calls.append(name)
        add_metric(name, value)

    monkeypatch.setattr(pipeline, "add_dataset_metric", record_metric)
    pipeline.start()
    module._clip_model = object()
    module._dino_model = object()
    monkeypatch.setattr(module, "_encode_clip", lambda frames, sample, view: _mock_embeddings(frames))
    monkeypatch.setattr(module, "_encode_subject", _mock_embeddings)

    outputs = pipeline.process_samples(samples)
    assert len(module._feature_cache) == 2
    assert all(sample.quality_metrics is None for sample in outputs)
    pipeline.stop()

    assert pipeline.stats.divid_semantic > 0.4
    assert pipeline.stats.divid_camera == pytest.approx(0.0, abs=1e-8)
    assert pipeline.stats.divid_motion == pytest.approx(0.0, abs=1e-8)
    assert all(getattr(pipeline.stats, f"divid_{axis}") is not None
               for axis in ("semantic", "style", "subject", "scene", "motion", "camera", "overall"))
    assert len(calls) == 7 and len(set(calls)) == 7
    assert not module._feature_cache
    module.post_process(outputs)
    module.on_dispose()
    assert len(calls) == 7

    # A new run can have fewer available encoders. Old results must not be
    # mistaken for measurements produced by this run.
    pipeline.start()
    pipeline.process_samples(samples)
    pipeline.stop()
    assert pipeline.stats.divid_style is not None
    assert pipeline.stats.divid_motion is not None
    assert pipeline.stats.divid_camera is not None
    assert pipeline.stats.divid_semantic is None
    assert pipeline.stats.divid_subject is None
    assert pipeline.stats.divid_scene is None
    assert pipeline.stats.divid_overall is None


def test_partial_axes_exclude_invalid_features_and_do_not_invent_overall():
    from ayase.modules.divid import DiVidModule

    module = DiVidModule()
    features = [
        {"semantic": [1, 0], "style": [1, 0], "camera": [0, 0], "motion": [0, 0]},
        {"semantic": [0, 1], "style": [0, 1], "camera": [0, 0], "motion": [0.01, 0]},
        {"semantic": [np.nan, 0], "style": [0, 0], "motion": [np.nan, 0]},
    ]
    result = module._axis_scores(features)
    assert result["divid_semantic"] == pytest.approx(0.5)
    assert result["divid_style"] == pytest.approx(0.5)
    assert result["divid_camera"] == 0
    assert 0 < result["divid_motion"] < 1
    assert set(result) == {"divid_semantic", "divid_style", "divid_camera", "divid_motion"}
    assert module.compute_distribution_metric(features) is None

    farther = module._axis_scores([{"motion": [0, 0]}, {"motion": [0.02, 0]}])
    assert farther["divid_motion"] > result["divid_motion"]


def test_model_adapters_with_cpu_mock_backends(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from ayase.modules.divid import DiVidModule

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, images, return_tensors):
            assert return_tensors == "pt"
            values = _mock_embeddings([np.asarray(image) for image in images])
            return Inputs(pixel_values=torch.tensor(values, dtype=torch.float32))

    class ClipModel:
        def get_image_features(self, pixel_values):
            return pixel_values

    class DinoModel:
        def __call__(self, pixel_values):
            return SimpleNamespace(last_hidden_state=pixel_values[:, None, :])

    module = DiVidModule({"test_mode": True})
    module._clip_model, module._clip_processor = ClipModel(), Processor()
    module._dino_model, module._dino_processor = DinoModel(), Processor()
    red = np.zeros((8, 8, 3), dtype=np.uint8)
    blue = red.copy()
    red[:, :, 0] = 255
    blue[:, :, 2] = 255
    frames = [red, blue]
    sample = Sample(path=tmp_path / "sample.avi", is_video=True)
    clip = module._encode_clip(frames, sample, "whole")
    dino = module._encode_subject(frames)
    np.testing.assert_allclose(clip, [[1, 0], [0, 1]], atol=1e-6)
    np.testing.assert_allclose(dino, [[255, 0], [0, 255]], atol=1e-6)


def test_failed_encoder_leaves_other_dataset_axes_available(tmp_path, monkeypatch):
    from ayase.modules.divid import DiVidModule

    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    monkeypatch.setattr("ayase.modules.divid.sample_frames", lambda *a, **k: [frame, frame])
    module = DiVidModule({"test_mode": True})
    module._clip_model = object()
    module._dino_model = object()

    def failed_clip(*args):
        raise RuntimeError("CLIP unavailable")

    monkeypatch.setattr(module, "_encode_clip", failed_clip)
    monkeypatch.setattr(module, "_encode_subject", lambda frames: np.ones((len(frames), 2)))
    scores = {}

    class PipelineStub:
        def add_dataset_metric(self, name, value):
            scores[name] = value

    module.pipeline = PipelineStub()
    for name in ("one.avi", "two.avi"):
        sample = Sample(path=tmp_path / name, is_video=True)
        assert module.process(sample) is sample
    module.post_process([])
    assert set(scores) == {"divid_style", "divid_subject", "divid_motion", "divid_camera"}
    assert all(value == pytest.approx(0.0, abs=1e-8) for value in scores.values())
    module.on_dispose()
    assert len(scores) == 4


def test_flow_resolves_camera_and_independent_object_motion():
    from ayase.modules.divid import _flow_descriptors

    rng = np.random.default_rng(11)
    background = cv2.GaussianBlur(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), (3, 3), 0)
    static = [background.copy() for _ in range(4)]
    static_motion, static_camera = _flow_descriptors(static)
    assert np.array_equal(static_motion, np.zeros(5))
    assert np.array_equal(static_camera, np.zeros(8))

    moving_camera = [
        cv2.warpAffine(background, np.float32([[1, 0, 2 * i], [0, 1, 0]]), (128, 128),
                       borderMode=cv2.BORDER_REFLECT)
        for i in range(4)
    ]
    camera_motion, camera = _flow_descriptors(moving_camera)
    assert camera[0] == pytest.approx(2 / 128, abs=0.005)
    assert camera_motion[2] < 0.004

    patch = rng.integers(0, 256, (36, 36, 3), dtype=np.uint8)
    moving_object = []
    for i in range(4):
        frame = background.copy()
        frame[40:76, 35 + 4 * i:71 + 4 * i] = patch
        moving_object.append(frame)
    object_motion, object_camera = _flow_descriptors(moving_object)
    assert object_motion[2] > camera_motion[2]
    assert abs(object_camera[0]) < camera[0] / 2


def test_no_video_decode_and_no_backends_are_safe(tmp_path, monkeypatch):
    from ayase.modules.divid import DiVidModule

    module = DiVidModule({"test_mode": True})
    monkeypatch.setattr(module, "_setup_clip", lambda: pytest.fail("must not load CLIP"))
    monkeypatch.setattr(module, "_setup_dino", lambda: pytest.fail("must not load DINO"))
    module.setup()
    image = Sample(path=tmp_path / "image.png", is_video=False)
    broken = Sample(path=tmp_path / "missing.avi", is_video=True)
    assert module.process(image) is image
    assert module.process(broken) is broken
    assert not module._feature_cache
