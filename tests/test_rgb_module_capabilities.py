"""RGB declarations, disk-free execution and explicit incompatibility."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from ayase import AyasePipeline, runtime
from ayase.config import AyaseConfig
from ayase.models import ValidationSeverity
from ayase.modules.aesthetic import AestheticModule
from ayase.modules.basic import BasicQualityModule
from ayase.modules.clip_temporal import CLIPTemporalModule
from ayase.modules.face_cross_similarity import FaceCrossSimilarityModule
from ayase.modules.fid import FIDModule
from ayase.modules.fvd import FVDModule
from ayase.modules.image_lpips import ImageLPIPSModule
from ayase.modules.mmd_selfsplit import JEDiCompatModule, JEDiModule
from ayase.modules.motion import MotionModule
from ayase.modules.motion_amplitude import MotionAmplitudeModule
from ayase.modules.semantic_alignment import SemanticAlignmentModule
from ayase.pipeline import Pipeline, PipelineModule
from tests.test_clip_feature_reuse_and_batching import Model, Processor
from tests.test_in_memory_rgb_contract import assert_clean, install_clip, media, media_api, runner


TARGETS = {
    BasicQualityModule: "brightness", AestheticModule: "aesthetic_v25_score",
    CLIPTemporalModule: "clip_temp", SemanticAlignmentModule: "clip_score",
    MotionModule: "motion_score", MotionAmplitudeModule: "motion_ac_score",
    FIDModule: None, FVDModule: None, JEDiModule: None, JEDiCompatModule: None,
    FaceCrossSimilarityModule: "face_identity_count", ImageLPIPSModule: "image_lpips",
}


@pytest.mark.parametrize("cls", [PipelineModule, *TARGETS])
def test_declarations(cls):
    supported = cls is not PipelineModule
    assert getattr(cls, "supports_in_memory_rgb", None) is supported, (
        f"F3 contract: {cls.__name__}.supports_in_memory_rgb"
    )
    required = ("rgb",) if supported else ("file",)
    assert cls.required_input_capabilities == required
    metadata = cls.get_metadata()
    assert metadata["supports_in_memory_rgb"] is supported
    assert metadata["required_input_capabilities"] == list(required)


def backend(cls):
    mod = cls({"device": "cpu", "num_frames": 4, "sample_rate": 1, "test_mode": True})
    mod.on_mount()  # Stream subscribers must be mounted, even with synthetic backends.
    mod._device = "cpu"
    mod._ml_available = True
    if cls in (CLIPTemporalModule, SemanticAlignmentModule):
        mod._model, mod._processor, mod._backend = Model(), Processor(), "transformers"
    elif cls is AestheticModule:
        mod._preprocessor = lambda **kw: SimpleNamespace(pixel_values=torch.ones(1))
        mod._model = lambda x: SimpleNamespace(logits=x)
    elif cls is MotionAmplitudeModule:
        mod._model = lambda a, b, **kw: [b[:, :2] - a[:, :2]]
        mod._backend = "raft_large"
    elif cls is FIDModule:
        mod._model, mod._backend = object(), "fid_inception_v3"
        mod._extract_inception_batch = lambda frames: np.array([x[0, 0] for x in frames])
    elif cls is FVDModule:
        mod._backend = "i3d"
        mod._extract_i3d_batch = lambda clips: np.array([x[0, 0, 0] for x in clips])
    elif issubclass(cls, JEDiModule):
        mod._model = lambda x: SimpleNamespace(pooler_output=x.mean(dim=(1, 3, 4)))
    elif cls is FaceCrossSimilarityModule:
        mod._backend = "insightface"
        mod._extract_embeddings = lambda rgb: [np.ones(8)]
    elif cls is ImageLPIPSModule:
        mod._compute_distance = lambda a, b: abs(float(a.mean()) - float(b.mean())) / 255
    return mod


def forbid_disk(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(str(args[0]))
        raise AssertionError("RGB attempted disk access")

    for name in ("imread", "VideoCapture"):
        monkeypatch.setattr(cv2, name, forbidden)
    for name in ("exists", "read_text", "stat", "resolve", "open"):
        original = getattr(Path, name)

        def guard(path, *args, _original=original, **kwargs):
            if "rgb:" in str(path).lower() or path.suffix == ".txt":
                forbidden(path)
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(Path, name, guard)
    return calls


@pytest.mark.parametrize("cls", TARGETS)
def test_disk_free_module(monkeypatch, cls):
    assert getattr(cls, "supports_in_memory_rgb", False), f"F3 contract: {cls.name} RGB missing"
    api = media_api()
    module = backend(cls)
    pipeline = Pipeline([module], allow_provenance=["adapted", "own"])
    entries = []
    for i in range(2):
        shape = (32, 32, 3) if cls in (FaceCrossSimilarityModule, ImageLPIPSModule,
                                      FIDModule) else (4, 32, 32, 3)
        ref = api.InMemoryMedia(frames=np.full(shape, 180, np.uint8), fps=12,
                                sample_id=f"ref{i}", content_version="ref")
        entries.append(media(frames=np.full(shape, 30 + i, np.uint8),
                             sample_id=f"x{i}", reference=ref))
    if cls in (SemanticAlignmentModule, MotionAmplitudeModule):
        entries.append(media(sample_id="no-caption", caption=None))
    with monkeypatch.context() as patch:
        calls = forbid_disk(patch)
        with runtime.pipeline_context(pipeline), pipeline._scoped_in_memory_inputs(entries):
            samples = [entry.to_sample() for entry in entries]
            module.process_batch(samples)
            if cls is FIDModule:
                module.process(samples[0])
    assert not calls
    field = TARGETS[cls]
    if field:
        assert all(np.isfinite(getattr(s.quality_metrics, field)) for s in samples[:2])
        if cls is ImageLPIPSModule:
            assert samples[0].quality_metrics.image_lpips == pytest.approx(150 / 255)
    else:
        count = 3 if cls is FIDModule else 2
        assert len(module._feature_cache) == count
        if cls in (FIDModule, FVDModule):
            np.testing.assert_array_equal(module._reference_cache, np.full((count, 3), 180))
            expected = [[30] * 3, [31] * 3, [30] * 3][:count]
            np.testing.assert_array_equal(module._feature_cache, expected)


def test_rgb_facade_never_probes_synthetic_paths(monkeypatch):
    assert getattr(BasicQualityModule, "supports_in_memory_rgb", False), "F3 contract: RGB missing"
    model = install_clip(monkeypatch)
    app = runner("basic_quality", "clip_temporal", "semantic_alignment")
    with monkeypatch.context() as patch:
        calls = forbid_disk(patch)
        results = app.evaluate_rgb([media(20, candidate_id="a"), media(60, candidate_id="b")],
                                   batch_size=2)
    assert not calls
    assert [s.quality_metrics.brightness for s in results] == [20, 60]
    assert sum(model.calls) == 8
    assert all(s.quality_metrics.clip_score is not None for s in results)


def test_sparse_ordinals_use_dense_motion_positions():
    from ayase.image import iter_video_frames

    ordinals = [1, 2, 3, 4, 6, 7]
    frames = np.stack([np.full((32, 32, 3), i * 10, np.uint8) for i in range(6)])
    entry = media_api().RgbVideoInput(
        frames=frames, fps=12, ordinals=ordinals, caption="running fast", content_version="v1"
    )
    motion = MotionModule()
    motion.on_mount()
    amplitude = backend(MotionAmplitudeModule)
    amplitude.max_frames = 2
    pipeline = Pipeline([motion, amplitude], allow_provenance=["own", "adapted"])
    sample = entry.to_sample()
    with runtime.pipeline_context(pipeline), pipeline._scoped_in_memory_inputs([entry]):
        rows = list(iter_video_frames(sample.path))
        assert [row[0] for row in rows] == ordinals
        motion.process(sample)
        assert sample.quality_metrics.motion_score is not None
        assert pipeline._stream_result(motion, sample)[-1] == 3
        assert pipeline._stream_result(amplitude, sample) == pytest.approx(np.sqrt(2) * 100 / 255)


def test_file_only_finalizer_filters_rgb(monkeypatch, tmp_path):
    from ayase.models import Sample

    seen = []
    monkeypatch.setattr(BasicQualityModule, "supports_in_memory_rgb", False)
    monkeypatch.setattr(BasicQualityModule, "process", lambda self, sample: sample)
    monkeypatch.setattr(BasicQualityModule, "post_process", lambda self, rows: seen.append(list(rows)))
    file = Sample(path=tmp_path / "input.png", is_video=False)
    entry = media()
    rgb = entry.to_sample()
    for inputs in ([file, rgb], [rgb], []):
        pipeline = Pipeline([BasicQualityModule()])
        with pipeline._scoped_in_memory_inputs([entry]):
            pipeline.start()
            try:
                for sample in inputs:
                    pipeline.process_sample(sample)
            finally:
                pipeline.stop()
    assert seen == [[file], []]


def test_rgb_reference_requires_capability_and_registration(monkeypatch):
    from ayase.base_modules import ReferenceBasedModule

    seen = []

    class Probe(ReferenceBasedModule):
        supports_in_memory_rgb = True

        def compute_reference_score(self, sample_path, reference_path):
            seen.append(reference_path)
            return 1.0

    entry = media(reference=media(80, sample_id="ref"))
    sample = entry.to_sample()
    probe = Probe()
    pipeline = Pipeline([probe])
    calls = forbid_disk(monkeypatch)
    with runtime.pipeline_context(pipeline):
        assert probe.process(sample) is sample
        assert not seen
        with pipeline._scoped_in_memory_inputs([entry]):
            assert probe.process(sample) is sample
            probe.supports_in_memory_rgb = False
            assert probe.process(sample) is sample
    assert not calls and seen == [sample.reference_path]


@pytest.mark.parametrize("strict", [False, True])
def test_unsupported_module(monkeypatch, strict):
    assert hasattr(PipelineModule, "supports_in_memory_rgb"), "F3 contract: capabilities missing"
    cls = BasicQualityModule
    calls = []

    def record(self, value):
        calls.append(value)
        return value

    cls.get_metadata()
    monkeypatch.setattr(cls, "supports_in_memory_rgb", False)
    monkeypatch.setattr(cls, "required_input_capabilities", ("file",))
    assert cls.get_metadata()["required_input_capabilities"] == ["file"]
    assert cls.get_metadata()["supports_in_memory_rgb"] is False
    app = AyasePipeline(modules=[cls.name], config=AyaseConfig(), required_fields=["brightness"])
    monkeypatch.setattr(cls, "process", record)
    monkeypatch.setattr(cls, "process_batch", record)
    inputs = [media(candidate_id=str(i)) for i in range(2)]
    if strict:
        with pytest.raises(ValueError, match=cls.name):
            app.evaluate_rgb(inputs, strict_input_capabilities=True, batch_size=2)
    else:
        results = app.evaluate_rgb(inputs, batch_size=2)
        assert len(results) == 2
        expected = {"status": "UNSUPPORTED_INPUT", "required_capabilities": ["file"]}
        for sample in results:
            assert sample.metadata["unsupported_modules"][cls.name] == expected
            issue, = [v for v in sample.validation_issues if v.issue_type == "unsupported_input"]
            assert issue.severity == ValidationSeverity.WARNING
            assert issue.details == {"module": cls.name, **expected}
        assert app.pipeline.unsupported_modules[cls.name].startswith("UNSUPPORTED_INPUT")
        status = app.pipeline.get_run_status()
        assert not status["complete"] and not status["required_outputs_satisfied"]
    assert not calls
    assert_clean(app.pipeline)
