import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from ayase.base_modules import BatchMetricModule
from ayase.cli import app
from ayase.config import AyaseConfig
from ayase.models import CaptionMetadata, QualityMetrics, Sample
from ayase.pipeline import AyasePipeline, ModuleRegistry, Pipeline, PipelineModule
from ayase.scanner import sample_from_path, scan_dataset


def _plugin_readiness_label(path: Path) -> str:
    return str(path.resolve())


class _LifecycleModule(PipelineModule):
    name = "lifecycle_test"
    description = "Lifecycle test module"

    def __init__(self, config=None):
        super().__init__(config)
        self.mount_calls = 0
        self.execute_calls = 0

    def on_mount(self) -> None:
        self.mount_calls += 1
        self._mounted = True

    def on_execute(self) -> None:
        self.execute_calls += 1

    def process(self, sample: Sample) -> Sample:
        return sample


def test_pipeline_start_mounts_modules_once():
    module = _LifecycleModule()
    pipeline = Pipeline([module])

    pipeline.start()
    pipeline.start()

    assert module.mount_calls == 1
    assert module.execute_calls == 2


class _TimingProbeModule(PipelineModule):
    name = "timing_probe"
    description = "Pipeline timing probe"

    def process(self, sample: Sample) -> Sample:
        return sample


def test_pipeline_records_module_timings(tmp_path: Path):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"video")
    module = _TimingProbeModule()
    pipeline = Pipeline([module])

    pipeline.start()
    pipeline.process_sample(Sample(path=media, is_video=True))

    report = pipeline.get_timing_report()
    assert report[module.name]["calls"] == 1.0
    assert report[module.name]["seconds"] >= 0.0


class _BatchAwareModule(PipelineModule):
    name = "batch_aware_probe"
    description = "Pipeline batch API probe"

    def __init__(self, config=None):
        super().__init__(config)
        self.batch_sizes = []
        self.single_calls = 0

    def process(self, sample: Sample) -> Sample:
        self.single_calls += 1
        return sample

    def process_batch(self, samples: list[Sample]) -> list[Sample]:
        self.batch_sizes.append(len(samples))
        for sample in samples:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.motion_score = float(len(sample.path.name))
        return samples


def test_pipeline_process_samples_uses_module_batch_override(tmp_path: Path):
    samples = []
    for name in ("a.mp4", "bb.mp4", "ccc.mp4"):
        path = tmp_path / name
        path.write_bytes(b"video")
        samples.append(Sample(path=path, is_video=True))

    module = _BatchAwareModule()
    pipeline = Pipeline([module])
    pipeline.start()

    results = pipeline.process_samples(samples, batch_size=2)

    assert results == samples
    assert module.batch_sizes == [2, 1]
    assert module.single_calls == 0
    assert pipeline.stats.total_samples == 3
    assert pipeline.get_timing_report()[module.name]["calls"] == 3.0


class _BatchHookModule(PipelineModule):
    name = "batch_hook_probe"
    description = "Pipeline batch hook probe"

    def process(self, sample: Sample) -> Sample:
        return sample

    def process_batch(self, samples: list[Sample]) -> list[Sample]:
        for sample in samples:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.motion_score = (
                float(len(sample.caption.text)) if sample.caption else 0.0
            )
        return samples


def test_pipeline_process_samples_applies_hooks(tmp_path: Path):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"video")
    original_caption = CaptionMetadata(text="abcdef", length=6)
    sample = Sample(path=media, is_video=True, caption=original_caption)

    pipeline = Pipeline([_BatchHookModule()])
    pipeline.add_hook(
        _BatchHookModule.name,
        before=lambda item: item.model_copy(
            update={"caption": CaptionMetadata(text="x", length=1)}
        ),
        after=lambda item: item.model_copy(update={"caption": original_caption}),
    )
    pipeline.start()

    result = pipeline.process_samples([sample], batch_size=2)[0]

    assert result.caption == original_caption
    assert result.quality_metrics is not None
    assert result.quality_metrics.motion_score == 1.0


class _FakeCLIPInputs(dict):
    def to(self, device):
        return self


class _FakeCLIPProcessor:
    def __init__(self):
        self.image_batches = []
        self.text_batches = []

    def __call__(self, **kwargs):
        images = kwargs.get("images")
        text = kwargs.get("text")
        if images is not None:
            count = len(images) if isinstance(images, list) else 1
            self.image_batches.append(count)
            return _FakeCLIPInputs(count=count)
        if text is not None:
            count = len(text) if isinstance(text, list) else 1
            self.text_batches.append(count)
            return _FakeCLIPInputs(count=count)
        return _FakeCLIPInputs(count=0)


class _FakeCLIPModel:
    def __init__(self, torch_module):
        self.torch = torch_module

    def get_image_features(self, count=0, **kwargs):
        values = self.torch.arange(
            max(count, 1) * 4,
            dtype=self.torch.float32,
        ).reshape(max(count, 1), 4)
        return values[:count] + 1.0

    def get_text_features(self, count=0, **kwargs):
        return self.torch.ones((count, 4), dtype=self.torch.float32)


class _OOMFallbackCLIPModel(_FakeCLIPModel):
    def get_image_features(self, count=0, **kwargs):
        if count > 2:
            raise RuntimeError("CUDA out of memory")
        return super().get_image_features(count=count, **kwargs)


def test_cached_clip_image_features_chunks_forward_size():
    torch = pytest.importorskip("torch")
    from ayase.runtime import cached_clip_image_features

    owner = type(
        "Owner",
        (),
        {"config": {"max_clip_images_per_forward": 2, "amp_enabled": False, "dtype": "fp32"}},
    )()
    processor = _FakeCLIPProcessor()
    features = cached_clip_image_features(
        owner,
        _FakeCLIPModel(torch),
        processor,
        [object(), object(), object(), object(), object()],
        model_key="fake-clip",
        device="cpu",
        cache_key=("chunking",),
    )

    assert processor.image_batches == [2, 2, 1]
    assert features.shape[0] == 5


def test_cached_clip_image_features_retries_smaller_on_cuda_oom():
    torch = pytest.importorskip("torch")
    from ayase.runtime import cached_clip_image_features

    owner = type(
        "Owner",
        (),
        {"config": {"max_clip_images_per_forward": 4, "amp_enabled": False, "dtype": "fp32"}},
    )()
    processor = _FakeCLIPProcessor()
    features = cached_clip_image_features(
        owner,
        _OOMFallbackCLIPModel(torch),
        processor,
        [object(), object(), object(), object()],
        model_key="fake-clip",
        device="cuda",
        cache_key=("oom-retry",),
    )

    assert processor.image_batches == [4, 2, 2]
    assert features.shape[0] == 4


@pytest.mark.parametrize("temporal_first", [True, False])
def test_hf_clip_modules_share_weights_and_image_features(tmp_path, monkeypatch, temporal_first):
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    from PIL import Image

    from ayase.modules.clip_temporal import CLIPTemporalModule
    from ayase.modules.semantic_alignment import SemanticAlignmentModule

    torch = pytest.importorskip("torch")
    model = _FakeCLIPModel(torch)
    model.to = lambda _: model
    model.eval = lambda: model
    processor = _FakeCLIPProcessor()
    transformer = ModuleType("transformers")
    transformer.CLIPModel = SimpleNamespace(from_pretrained=Mock(return_value=model))
    transformer.CLIPProcessor = SimpleNamespace(from_pretrained=Mock(return_value=processor))
    monkeypatch.setitem(sys.modules, "transformers", transformer)

    config = {"max_frames": 2, "device": "cpu"}
    temporal = CLIPTemporalModule(config)
    alignment = SemanticAlignmentModule(config)
    modules = [temporal, alignment] if temporal_first else [alignment, temporal]
    pipeline = Pipeline(modules, allow_provenance=["adapted"])
    frames = [np.full((2, 2, 3), fill_value=i + 1, dtype=np.uint8) for i in range(2)]
    monkeypatch.setattr(temporal, "_load_frames", lambda _: frames)
    monkeypatch.setattr(alignment, "_load_frames", lambda _: list(map(Image.fromarray, frames)))
    for module in modules:
        module.setup()
        module._mounted = True
    transformer.CLIPModel.from_pretrained.assert_called_once_with(
        "openai/clip-vit-base-patch32", use_safetensors=True
    )
    transformer.CLIPProcessor.from_pretrained.assert_called_once()

    sample = pipeline.process_sample(
        Sample(
            path=tmp_path / "clip.mp4",
            is_video=True,
            caption=CaptionMetadata(text="example caption", length=15),
        )
    )
    image_features = torch.nn.functional.normalize(model.get_image_features(count=2))
    text_features = torch.nn.functional.normalize(model.get_text_features(count=1))
    assert sample.quality_metrics.clip_temp == pytest.approx(
        (image_features[0] @ image_features[1]).item()
    )
    assert sample.quality_metrics.clip_score == pytest.approx(
        (image_features @ text_features.T).mean().item()
    )
    assert processor.image_batches == [2]


def test_hf_clip_legacy_weight_cache_does_not_satisfy_safetensors_only(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    from ayase.runtime import shared_hf_clip_resource

    checkpoint = Mock()
    checkpoint.to.return_value.eval.return_value = checkpoint

    def load(*args, use_safetensors=None):
        if use_safetensors:
            raise OSError("checkpoint has no safetensors")
        return checkpoint

    transformer = ModuleType("transformers")
    transformer.CLIPModel = SimpleNamespace(from_pretrained=Mock(side_effect=load))
    transformer.CLIPProcessor = SimpleNamespace(from_pretrained=Mock())
    monkeypatch.setitem(sys.modules, "transformers", transformer)
    owner = SimpleNamespace(config={}, pipeline=Pipeline([]))
    model, _, _ = shared_hf_clip_resource(
        owner, "example/legacy", "cpu", allow_legacy_weights=True
    )
    assert model is checkpoint
    with pytest.raises(OSError, match="no safetensors"):
        shared_hf_clip_resource(owner, "example/legacy", "cpu")
    transformer.CLIPProcessor.from_pretrained.assert_called_once()


def test_aesthetic_clip_cache_preserves_full_precision_and_frame_mean(tmp_path, monkeypatch):
    from ayase import image
    from ayase.modules.aesthetic_scoring import AestheticScoringModule

    torch = pytest.importorskip("torch")
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * 2
    monkeypatch.setattr(image, "sample_frames", lambda *args, **kwargs: frames)
    module = AestheticScoringModule({"max_clip_images_per_forward": 1})
    module._ml_available = True
    module._processor = _FakeCLIPProcessor()
    module._model = _FakeCLIPModel(torch)
    module._linear = lambda features: features[:, :1] * 10.0
    module.pipeline = Pipeline([])
    sample = Sample(path=tmp_path / "clip.mp4", is_video=True)

    features = module._model.get_image_features(count=2)
    scores = (features / features.norm(p=2, dim=-1, keepdim=True))[:, 0] * 10.0
    for _ in range(2):
        result = module.process(sample)
        assert result.quality_metrics.aesthetic_mlp_score == pytest.approx(
            sum(scores.tolist()) / len(scores)
        )
    assert module._processor.image_batches == [2]


def test_semantic_alignment_process_batch_batches_clip_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    import ayase.modules.semantic_alignment as alignment_module
    from ayase.modules.semantic_alignment import SemanticAlignmentModule

    def fake_sample_frames(path, max_frames=8, color="rgb"):
        frames = [np.full((2, 2, 3), fill_value=i + 1, dtype=np.uint8) for i in range(max_frames)]
        return frames

    monkeypatch.setattr(alignment_module, "sample_frames", fake_sample_frames)

    first_path = tmp_path / "first.mp4"
    second_path = tmp_path / "second.mp4"
    first_path.write_bytes(b"first")
    second_path.write_bytes(b"second")

    processor = _FakeCLIPProcessor()
    module = SemanticAlignmentModule(config={"max_frames": 2})
    module._mounted = True
    module._ml_available = True
    module._backend = "transformers"
    module._device = "cpu"
    module._processor = processor
    module._model = _FakeCLIPModel(torch)

    samples = [
        Sample(
            path=first_path,
            is_video=True,
            caption=CaptionMetadata(text="first caption", length=13),
        ),
        Sample(
            path=second_path,
            is_video=True,
            caption=CaptionMetadata(text="second caption", length=14),
        ),
    ]
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    pipeline.start()

    results = pipeline.process_samples(samples, batch_size=2)

    assert results == samples
    assert processor.image_batches == [4]
    assert processor.text_batches == [2]
    assert all(sample.quality_metrics is not None for sample in samples)
    assert all(sample.quality_metrics.clip_score is not None for sample in samples)


def test_clip_temporal_process_batch_batches_clip_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    import ayase.modules.clip_temporal as temporal_module
    from ayase.modules.clip_temporal import CLIPTemporalModule

    def fake_sample_frames(path, max_frames=8, color="rgb"):
        frames = [np.full((2, 2, 3), fill_value=i + 1, dtype=np.uint8) for i in range(max_frames)]
        return frames

    monkeypatch.setattr(temporal_module, "sample_frames", fake_sample_frames)

    first_path = tmp_path / "first.mp4"
    second_path = tmp_path / "second.mp4"
    first_path.write_bytes(b"first")
    second_path.write_bytes(b"second")

    processor = _FakeCLIPProcessor()
    module = CLIPTemporalModule(config={"max_frames": 3})
    module._mounted = True
    module._ml_available = True
    module._device = "cpu"
    module._processor = processor
    module._model = _FakeCLIPModel(torch)

    samples = [
        Sample(path=first_path, is_video=True),
        Sample(path=second_path, is_video=True),
    ]
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    pipeline.start()

    results = pipeline.process_samples(samples, batch_size=2)

    assert results == samples
    assert processor.image_batches == [6]
    assert all(sample.quality_metrics is not None for sample in samples)
    assert all(sample.quality_metrics.clip_temp is not None for sample in samples)
    assert all(sample.quality_metrics.face_consistency is not None for sample in samples)


class _FrameCacheProbeModule(PipelineModule):
    name = "frame_cache_probe"
    description = "Frame cache probe"

    def process(self, sample: Sample) -> Sample:
        from ayase.image import sample_frames

        first = sample_frames(sample.path, max_frames=3, color="rgb")
        second = sample_frames(sample.path, max_frames=3, color="rgb")
        assert len(first) == len(second) == 1
        assert first[0] is not second[0]
        return sample


def test_pipeline_frame_cache_reuses_decoded_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import ayase.image as image_utils

    media = tmp_path / "sample.mp4"
    media.write_bytes(b"video")
    calls = {"count": 0}

    class SingleFrameCapture:
        def __init__(self, path):
            calls["count"] += 1

        def isOpened(self):
            return True

        def get(self, prop):
            return 1

        def set(self, prop, position):
            return True

        def read(self):
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(image_utils.cv2, "VideoCapture", SingleFrameCapture)

    pipeline = Pipeline([_FrameCacheProbeModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=media, is_video=True))

    assert calls["count"] == 1


class _SharedResourceProbeModule(PipelineModule):
    name = "shared_resource_probe"
    description = "Shared resource probe"
    load_count = 0

    def on_mount(self) -> None:
        self.setup()
        self._mounted = True

    def setup(self) -> None:
        from ayase.runtime import shared_runtime_resource

        def factory():
            type(self).load_count += 1
            return object()

        self.resource = shared_runtime_resource(self, ("probe", "resource"), factory)

    def process(self, sample: Sample) -> Sample:
        return sample


def test_pipeline_shares_runtime_resources_between_modules():
    _SharedResourceProbeModule.load_count = 0
    first = _SharedResourceProbeModule()
    second = _SharedResourceProbeModule()
    pipeline = Pipeline([first, second])

    pipeline.start()

    assert first.resource is second.resource
    assert _SharedResourceProbeModule.load_count == 1


class _MissingPkgModule(PipelineModule):
    """Module whose on_mount() reports missing packages and stays unmounted."""

    name = "missing_pkg_test"
    description = "Simulates missing dependency"
    required_packages = ["nonexistent_pkg_xyz_42"]

    def __init__(self, config=None):
        super().__init__(config)
        self.process_calls = 0

    def process(self, sample: Sample) -> Sample:
        self.process_calls += 1
        return sample


def test_unmounted_module_skipped_during_processing():
    """Modules with missing packages stay unmounted and are skipped in process_sample."""
    # Temporarily disable test_mode so the package check runs normally
    prev = PipelineModule._global_test_mode
    PipelineModule._global_test_mode = False
    try:
        module = _MissingPkgModule()
        pipeline = Pipeline([module])
        pipeline.start()

        # Module should NOT be mounted (missing package)
        assert not module._mounted

        # Processing should skip the unmounted module
        sample = Sample(path=Path("test.mp4"), is_video=True)
        pipeline.process_sample(sample)
        assert module.process_calls == 0
    finally:
        PipelineModule._global_test_mode = prev


def test_scanner_attaches_exact_caption(tmp_path: Path):
    media = tmp_path / "clips" / "sample.mp4"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"not-a-real-video")

    caption_file = tmp_path / "clips" / "sample.txt"
    caption_file.write_text("a test caption", encoding="utf-8")

    samples = scan_dataset(tmp_path, include_videos=True, include_images=False)
    assert len(samples) == 1
    assert samples[0].caption is not None
    assert samples[0].caption.text == "a test caption"


def test_scanner_avoids_ambiguous_stem_caption(tmp_path: Path):
    media = tmp_path / "other" / "shared.mp4"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"not-a-real-video")

    c1 = tmp_path / "a" / "shared.txt"
    c1.parent.mkdir(parents=True)
    c1.write_text("caption-a", encoding="utf-8")

    c2 = tmp_path / "b" / "shared.txt"
    c2.parent.mkdir(parents=True)
    c2.write_text("caption-b", encoding="utf-8")

    samples = scan_dataset(tmp_path, include_videos=True, include_images=False)
    assert len(samples) == 1
    assert samples[0].caption is None


def test_sample_from_path_attaches_sidecar_caption(tmp_path: Path):
    media = tmp_path / "single.mp4"
    media.write_bytes(b"not-a-real-video")
    caption_file = tmp_path / "single.txt"
    caption_file.write_text("caption text", encoding="utf-8")

    sample = sample_from_path(media)

    assert sample is not None
    assert sample.caption is not None
    assert sample.caption.text == "caption text"


class _SparseMetricModule(PipelineModule):
    name = "sparse_metric_test"
    description = "Sparse metric test module"

    def process(self, sample: Sample) -> Sample:
        if sample.path.name == "second.mp4":
            sample.quality_metrics = QualityMetrics(motion_score=100.0)
        return sample


def test_pipeline_average_ignores_missing_metric_values():
    pipeline = Pipeline([_SparseMetricModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=Path("first.mp4"), is_video=True))
    pipeline.process_sample(Sample(path=Path("second.mp4"), is_video=True))
    assert pipeline.stats.avg_motion_score == 100.0


def test_video_memorability_is_clamped(tmp_path: Path):
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "bright.png"
    cv2.imwrite(str(img_path), img)

    from ayase.modules.video_memorability import VideoMemorabilityModule

    m = VideoMemorabilityModule()
    sample = Sample(path=img_path, is_video=False)
    result = m.process(sample)

    # Without ML backend, module skips and returns sample unchanged
    if not m._ml_available:
        assert result.quality_metrics is None or result.quality_metrics.video_memorability is None
    else:
        assert result.quality_metrics is not None
        assert result.quality_metrics.video_memorability is not None
        assert 0.0 <= result.quality_metrics.video_memorability <= 1.0


def test_hdr_detector_does_not_flag_bright_uint8_as_hdr():
    from ayase.modules.hdr_sdr_vqa import HDRSDRVQAModule

    frame = np.full((32, 32, 3), 255, dtype=np.uint8)
    assert HDRSDRVQAModule()._detect_hdr(frame) is False


class _BatchProbeModule(BatchMetricModule):
    name = "batch_probe"
    description = "Batch metric cache probe"

    def extract_features(self, sample: Sample):
        return np.array([len(str(sample.path))], dtype=np.float32)

    def compute_distribution_metric(self, features, reference_features=None) -> float:
        return float(len(features) + (len(reference_features) if reference_features else 0))


def test_batch_module_collects_reference_features(tmp_path: Path):
    sample_path = tmp_path / "sample.mp4"
    reference_path = tmp_path / "reference.mp4"
    sample_path.write_bytes(b"a")
    reference_path.write_bytes(b"b")

    module = _BatchProbeModule()
    sample = Sample(path=sample_path, is_video=True, reference_path=reference_path)
    module.process(sample)

    assert len(module._feature_cache) == 1
    assert len(module._reference_cache) == 1


def test_config_env_overrides_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "ayase.toml"
    config_path.write_text("[general]\nparallel_jobs = 16\n", encoding="utf-8")

    monkeypatch.setenv("AYASE_GENERAL__PARALLEL_JOBS", "32")
    cfg = AyaseConfig.load(config_path)

    assert cfg.general.parallel_jobs == 32


def test_config_env_parses_list_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "ayase.toml"
    config_path.write_text('[pipeline]\nmodules = ["metadata"]\n', encoding="utf-8")

    monkeypatch.setenv("AYASE_PIPELINE__MODULES", '["basic_quality", "motion"]')
    monkeypatch.setenv("AYASE_PIPELINE__PLUGIN_FOLDERS", '["plugins", "custom_plugins"]')
    cfg = AyaseConfig.load(config_path)

    assert cfg.pipeline.modules == ["basic_quality", "motion"]
    assert cfg.pipeline.plugin_folders == [Path("plugins"), Path("custom_plugins")]


class _RequiredFileProbeModule(PipelineModule):
    name = "required_file_probe"
    description = "Required file path safety probe"

    def process(self, sample: Sample) -> Sample:
        return sample


def test_required_files_reject_path_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = []

    def _fake_urlopen(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("unsafe path should be rejected before download")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    module = _RequiredFileProbeModule(
        config={
            "models_dir": str(tmp_path),
            "required_files": {"../escape.bin": "https://example.com/model.bin"},
        }
    )

    module._ensure_required_files()

    assert not calls
    assert not (tmp_path / "escape.bin").exists()


class _CaptionScoreModule(PipelineModule):
    name = "caption_score_probe"
    description = "Probe cache invalidation when sample context changes"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = (
            float(len(sample.caption.text)) if sample.caption else 0.0
        )
        return sample


class _FileSizeScoreModule(PipelineModule):
    name = "file_size_score_probe"
    description = "Probe cache invalidation when media file state changes"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = float(sample.path.stat().st_size)
        return sample


class _ReferenceSizeScoreModule(PipelineModule):
    name = "reference_size_score_probe"
    description = "Probe cache invalidation when reference file state changes"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        size = sample.reference_path.stat().st_size if sample.reference_path else 0
        sample.quality_metrics.motion_score = float(size)
        return sample


class _TestModeAwareScoreModule(PipelineModule):
    name = "test_mode_score_probe"
    description = "Probe cache/state invalidation across effective test mode"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = 0.0 if self.test_mode else 1.0
        return sample


class _AyasePipelineRunProbeModule(PipelineModule):
    name = "ayase_pipeline_run_probe"
    description = "Probe that AyasePipeline.run() starts from a clean pipeline each time"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = 1.0
        return sample


class _AyasePipelineConfigProbeModule(PipelineModule):
    name = "ayase_pipeline_config_probe"
    description = "Probe that AyasePipeline.run() preserves public module config"

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_score = float(self.config.get("score", 1.0))
        return sample


def test_pipeline_reprocesses_same_path_when_sample_context_changes():
    pipeline = Pipeline([_CaptionScoreModule()])
    pipeline.start()

    first = Sample(
        path=Path("same.mp4"),
        is_video=True,
        caption=CaptionMetadata(text="a", length=1),
    )
    second = Sample(
        path=Path("same.mp4"),
        is_video=True,
        caption=CaptionMetadata(text="abcdef", length=6),
    )

    result_1 = pipeline.process_sample(first)
    result_2 = pipeline.process_sample(second)

    assert result_1 is not result_2
    assert result_1.quality_metrics is not None
    assert result_2.quality_metrics is not None
    assert result_1.quality_metrics.motion_score == 1.0
    assert result_2.quality_metrics.motion_score == 6.0
    assert len(pipeline.results) == 1
    assert pipeline.stats.total_samples == 1
    assert pipeline.stats.avg_motion_score == 6.0


def test_load_state_skips_stale_caption_context_and_rebuilds_stats(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video-bytes")
    caption_path = tmp_path / "clip.txt"
    caption_path.write_text("short", encoding="utf-8")

    pipeline = Pipeline([_CaptionScoreModule()])
    pipeline.start()
    pipeline.process_sample(
        Sample(
            path=media_path,
            is_video=True,
            caption=CaptionMetadata(
                text="short",
                length=5,
                source_file=caption_path,
            ),
        )
    )

    state_path = tmp_path / "state" / "pipeline.json"
    pipeline.save_state(state_path)
    assert state_path.exists()

    caption_path.write_text("caption changed materially", encoding="utf-8")

    restored = Pipeline([_CaptionScoreModule()])
    restored.load_state(state_path)

    assert restored.results == {}
    assert restored.stats.total_samples == 0
    assert restored.stats.valid_samples == 0
    assert restored.stats.avg_motion_score is None


def test_load_state_skips_incompatible_pipeline_fingerprint(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "pipeline_state.json"

    first_pipeline = Pipeline([_FileSizeScoreModule()])
    first_pipeline.start()
    first_pipeline.process_sample(Sample(path=media_path, is_video=True))
    first_pipeline.save_state(state_path)

    second_pipeline = Pipeline([_FileSizeScoreModule(), _CaptionScoreModule()])
    second_pipeline.load_state(state_path)
    second_pipeline.start()

    sample = Sample(
        path=media_path,
        is_video=True,
        caption=CaptionMetadata(text="abc", length=3),
    )
    result = second_pipeline.process_sample(sample)

    assert result.quality_metrics is not None
    assert result.quality_metrics.motion_score == 3.0
    assert second_pipeline.stats.total_samples == 1


def test_sample_cache_signature_includes_freeform_metadata(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()

    first = Sample(path=media_path, is_video=True, metadata={"target_action": "walk"})
    second = Sample(path=media_path, is_video=True, metadata={"target_action": "run"})

    result_1 = pipeline.process_sample(first)
    result_2 = pipeline.process_sample(second)

    assert result_1 is not result_2


def test_pipeline_fingerprint_tracks_semantic_runtime_config():
    first = _FileSizeScoreModule(config={"dtype": "float16", "parallel_jobs": 1})
    second = _FileSizeScoreModule(config={"dtype": "float32", "parallel_jobs": 8})

    first_fingerprint = Pipeline([first])._pipeline_fingerprint()
    second_fingerprint = Pipeline([second])._pipeline_fingerprint()

    assert first_fingerprint != second_fingerprint
    assert first_fingerprint["modules"][0]["source_sha256"]
    assert first_fingerprint["runtime"]["python"]


def test_json_report_includes_run_status(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    report_path = tmp_path / "report.json"
    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=media_path, is_video=True))

    pipeline.export_report(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["run_status"]["complete"] is True
    assert report["run_status"]["requested_modules"] == ["file_size_score_probe"]
    assert report["run_status"]["failed_samples"] == {}


def test_sanitize_cached_sample_drops_unknown_metric_keys(caplog):
    import logging

    data = {
        "path": "clip.mp4",
        "is_video": True,
        "quality_metrics": {
            "motion_score": 3.0,
            "perceptual_hash": None,  # since-removed legacy field
            "some_future_metric": 1.5,  # unknown field
        },
    }
    with caplog.at_level(logging.WARNING):
        cleaned = Pipeline._sanitize_cached_sample("clip.mp4", data)

    assert cleaned["quality_metrics"] == {"motion_score": 3.0}
    assert "unknown metric field" in caplog.text
    assert "perceptual_hash" in caplog.text
    assert "some_future_metric" in caplog.text
    # the original input dict must not be mutated
    assert "perceptual_hash" in data["quality_metrics"]


def test_sanitize_cached_sample_noop_when_all_known():
    data = {"quality_metrics": {"motion_score": 3.0}}
    assert Pipeline._sanitize_cached_sample("k", data) is data


def test_load_state_restores_sample_with_legacy_metric_key(tmp_path: Path, caplog):
    import logging

    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video-bytes")
    state_path = tmp_path / "pipeline_state.json"

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=media_path, is_video=True))
    pipeline.save_state(state_path)

    # Simulate a state file written by an older version that still carried a
    # since-removed metric field on the cached sample.
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    for sample_dict in raw["results"].values():
        sample_dict["quality_metrics"]["perceptual_hash"] = None
    state_path.write_text(json.dumps(raw), encoding="utf-8")

    restored = Pipeline([_FileSizeScoreModule()])
    with caplog.at_level(logging.WARNING):
        restored.load_state(state_path)

    # The sample is restored (not discarded) and the legacy key is dropped.
    assert len(restored.results) == 1
    sample = next(iter(restored.results.values()))
    assert sample.quality_metrics.motion_score == float(media_path.stat().st_size)
    assert "perceptual_hash" in caplog.text


def test_load_state_skips_legacy_files_without_pipeline_fingerprint(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "legacy_state.json"

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    result = pipeline.process_sample(Sample(path=media_path, is_video=True))
    state_path.write_text(
        json.dumps(
            {
                "results": {str(media_path): result.model_dump(mode="json")},
                "stats": pipeline.stats.model_dump(mode="json"),
                "cache_manifest": {
                    str(media_path): pipeline._sample_state_manifest(result),
                },
            }
        ),
        encoding="utf-8",
    )

    restored = Pipeline([_FileSizeScoreModule()])
    restored.load_state(state_path)

    assert restored.results == {}
    assert restored.stats.total_samples == 0


def test_load_state_replaces_existing_results_when_state_is_incompatible(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "bad_state.json"

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=media_path, is_video=True))
    assert pipeline.stats.total_samples == 1

    state_path.write_text(
        json.dumps(
            {
                "pipeline_fingerprint": {"modules": []},
                "results": {},
                "stats": {
                    "total_samples": 0,
                    "valid_samples": 0,
                    "invalid_samples": 0,
                    "total_size": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    pipeline.load_state(state_path)

    assert pipeline.results == {}
    assert pipeline.stats.total_samples == 0
    assert pipeline.stats.avg_motion_score is None


def test_load_state_replaces_existing_results_when_state_is_legacy(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "legacy_state.json"

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    result = pipeline.process_sample(Sample(path=media_path, is_video=True))
    assert pipeline.stats.total_samples == 1

    state_path.write_text(
        json.dumps(
            {
                "results": {str(media_path): result.model_dump(mode="json")},
                "stats": pipeline.stats.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )

    pipeline.load_state(state_path)

    assert pipeline.results == {}
    assert pipeline.stats.total_samples == 0


def test_load_state_preserves_existing_results_when_state_file_is_corrupt(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "corrupt_state.json"

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()
    pipeline.process_sample(Sample(path=media_path, is_video=True))
    assert pipeline.stats.total_samples == 1

    state_path.write_text("{not json", encoding="utf-8")
    pipeline.load_state(state_path)

    assert sorted(pipeline.results) == [str(media_path)]
    assert pipeline.stats.total_samples == 1
    assert pipeline.stats.avg_motion_score == 5.0


def test_load_state_rejects_resume_cache_from_different_test_mode(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    state_path = tmp_path / "pipeline_state.json"
    prev = PipelineModule._global_test_mode
    PipelineModule._global_test_mode = False
    try:
        first_pipeline = Pipeline([_TestModeAwareScoreModule(config={"test_mode": True})])
        first_pipeline.start()
        first_pipeline.process_sample(Sample(path=media_path, is_video=True))
        first_pipeline.save_state(state_path)

        second_pipeline = Pipeline([_TestModeAwareScoreModule(config={"test_mode": False})])
        second_pipeline.load_state(state_path)
        second_pipeline.start()

        result = second_pipeline.process_sample(Sample(path=media_path, is_video=True))

        assert result.quality_metrics is not None
        assert result.quality_metrics.motion_score == 1.0
        assert second_pipeline.stats.total_samples == 1
    finally:
        PipelineModule._global_test_mode = prev


def test_pipeline_reprocesses_same_path_when_media_file_changes(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"1234")

    pipeline = Pipeline([_FileSizeScoreModule()])
    pipeline.start()

    first = pipeline.process_sample(Sample(path=media_path, is_video=True))
    media_path.write_bytes(b"1234567890")
    second = pipeline.process_sample(Sample(path=media_path, is_video=True))

    assert first is not second
    assert first.quality_metrics is not None
    assert second.quality_metrics is not None
    assert first.quality_metrics.motion_score == 4.0
    assert second.quality_metrics.motion_score == 10.0
    assert pipeline.stats.total_samples == 1
    assert pipeline.stats.avg_motion_score == 10.0


def test_pipeline_reprocesses_same_path_when_reference_file_changes(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    ref_path = tmp_path / "ref.png"
    ref_path.write_bytes(b"12")

    pipeline = Pipeline([_ReferenceSizeScoreModule()])
    pipeline.start()

    first = pipeline.process_sample(Sample(path=media_path, is_video=True, reference_path=ref_path))
    ref_path.write_bytes(b"123456")
    second = pipeline.process_sample(
        Sample(path=media_path, is_video=True, reference_path=ref_path)
    )

    assert first is not second
    assert first.quality_metrics is not None
    assert second.quality_metrics is not None
    assert first.quality_metrics.motion_score == 2.0
    assert second.quality_metrics.motion_score == 6.0
    assert pipeline.stats.total_samples == 1
    assert pipeline.stats.avg_motion_score == 6.0


def test_duplicate_module_name_raises():
    class _DuplicateNameA(PipelineModule):
        name = "duplicate_name_probe"
        description = "First duplicate probe"

        def process(self, sample: Sample) -> Sample:
            return sample

    with pytest.raises(ValueError, match="Duplicate module name 'duplicate_name_probe'"):

        class _DuplicateNameB(PipelineModule):
            name = "duplicate_name_probe"
            description = "Second duplicate probe"

            def process(self, sample: Sample) -> Sample:
                return sample


def test_module_registry_readiness_updates():
    original = dict(ModuleRegistry._readiness)
    try:
        ModuleRegistry._readiness.clear()
        ModuleRegistry._record_readiness("demo_probe", False, "first failure")
        ModuleRegistry._record_readiness("demo_probe", True, None)

        assert ModuleRegistry.readiness_report()["demo_probe"] == {
            "status": "ready",
            "error": None,
        }
    finally:
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original)


def test_broken_plugin_does_not_leak_registered_module(tmp_path: Path):
    plugin_path = tmp_path / "broken_plugin.py"
    plugin_path.write_text(
        "from ayase.pipeline import PipelineModule\n"
        "class BrokenPluginModule(PipelineModule):\n"
        "    name = 'broken_plugin_probe'\n"
        "    description = 'broken'\n"
        "    def process(self, sample):\n"
        "        return sample\n"
        "raise RuntimeError('boom')\n",
        encoding="utf-8",
    )

    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    original_external_labels = {
        key: set(value) for key, value in ModuleRegistry._external_plugin_labels.items()
    }
    original_external_modules = dict(ModuleRegistry._external_plugin_modules)
    try:
        ModuleRegistry.discover_external_modules([tmp_path])

        assert "broken_plugin_probe" not in ModuleRegistry._modules
        assert (
            ModuleRegistry.readiness_report()[_plugin_readiness_label(plugin_path)]["status"]
            == "missing"
        )
    finally:
        ModuleRegistry._modules.clear()
        ModuleRegistry._modules.update(original_modules)
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original_readiness)
        ModuleRegistry._external_plugin_labels.clear()
        ModuleRegistry._external_plugin_labels.update(original_external_labels)
        ModuleRegistry._external_plugin_modules.clear()
        ModuleRegistry._external_plugin_modules.update(original_external_modules)


def test_removed_plugin_prunes_stale_readiness_entry(tmp_path: Path):
    plugin_path = tmp_path / "broken_plugin.py"
    plugin_path.write_text("raise RuntimeError('boom')\n", encoding="utf-8")

    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    original_external_labels = {
        key: set(value) for key, value in ModuleRegistry._external_plugin_labels.items()
    }
    original_external_modules = dict(ModuleRegistry._external_plugin_modules)
    try:
        ModuleRegistry.discover_external_modules([tmp_path])
        assert (
            ModuleRegistry.readiness_report()[_plugin_readiness_label(plugin_path)]["status"]
            == "missing"
        )

        plugin_path.unlink()
        ModuleRegistry.discover_external_modules([tmp_path])

        assert _plugin_readiness_label(plugin_path) not in ModuleRegistry.readiness_report()
    finally:
        ModuleRegistry._modules.clear()
        ModuleRegistry._modules.update(original_modules)
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original_readiness)
        ModuleRegistry._external_plugin_labels.clear()
        ModuleRegistry._external_plugin_labels.update(original_external_labels)
        ModuleRegistry._external_plugin_modules.clear()
        ModuleRegistry._external_plugin_modules.update(original_external_modules)


def test_same_named_plugins_in_different_folders_keep_distinct_readiness_entries(tmp_path: Path):
    first_dir = tmp_path / "first_plugins"
    second_dir = tmp_path / "second_plugins"
    first_dir.mkdir()
    second_dir.mkdir()
    first_plugin = first_dir / "same.py"
    second_plugin = second_dir / "same.py"
    first_plugin.write_text("raise RuntimeError('one')\n", encoding="utf-8")
    second_plugin.write_text("raise RuntimeError('two')\n", encoding="utf-8")

    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    original_external_labels = {
        key: set(value) for key, value in ModuleRegistry._external_plugin_labels.items()
    }
    original_external_modules = dict(ModuleRegistry._external_plugin_modules)
    try:
        ModuleRegistry.discover_external_modules([first_dir, second_dir])
        report = ModuleRegistry.readiness_report()

        assert report[_plugin_readiness_label(first_plugin)] == {
            "status": "missing",
            "error": "one",
        }
        assert report[_plugin_readiness_label(second_plugin)] == {
            "status": "missing",
            "error": "two",
        }
    finally:
        ModuleRegistry._modules.clear()
        ModuleRegistry._modules.update(original_modules)
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original_readiness)
        ModuleRegistry._external_plugin_labels.clear()
        ModuleRegistry._external_plugin_labels.update(original_external_labels)
        ModuleRegistry._external_plugin_modules.clear()
        ModuleRegistry._external_plugin_modules.update(original_external_modules)


def test_updated_plugin_is_reloaded_on_rediscovery(tmp_path: Path):
    plugin_path = tmp_path / "hello_plugin.py"
    plugin_path.write_text(
        "from ayase.pipeline import PipelineModule\n"
        "class HelloPluginModule(PipelineModule):\n"
        "    name = 'hello_plugin_probe'\n"
        "    description = 'version one'\n"
        "    def process(self, sample):\n"
        "        return sample\n",
        encoding="utf-8",
    )

    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    original_external_labels = {
        key: set(value) for key, value in ModuleRegistry._external_plugin_labels.items()
    }
    original_external_modules = dict(ModuleRegistry._external_plugin_modules)
    try:
        ModuleRegistry.discover_external_modules([tmp_path])
        assert ModuleRegistry.get_module("hello_plugin_probe") is not None
        assert ModuleRegistry.get_module("hello_plugin_probe").description == "version one"

        plugin_path.write_text(
            "from ayase.pipeline import PipelineModule\n"
            "class HelloPluginModule(PipelineModule):\n"
            "    name = 'hello_plugin_probe'\n"
            "    description = 'version two'\n"
            "    def process(self, sample):\n"
            "        return sample\n",
            encoding="utf-8",
        )

        ModuleRegistry.discover_external_modules([tmp_path])

        assert ModuleRegistry.get_module("hello_plugin_probe") is not None
        assert ModuleRegistry.get_module("hello_plugin_probe").description == "version two"
    finally:
        ModuleRegistry._modules.clear()
        ModuleRegistry._modules.update(original_modules)
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original_readiness)
        ModuleRegistry._external_plugin_labels.clear()
        ModuleRegistry._external_plugin_labels.update(original_external_labels)
        ModuleRegistry._external_plugin_modules.clear()
        ModuleRegistry._external_plugin_modules.update(original_external_modules)


def test_removed_successful_plugin_is_unregistered(tmp_path: Path):
    plugin_path = tmp_path / "hello_plugin.py"
    plugin_path.write_text(
        "from ayase.pipeline import PipelineModule\n"
        "class HelloPluginModule(PipelineModule):\n"
        "    name = 'hello_plugin_probe'\n"
        "    description = 'version one'\n"
        "    def process(self, sample):\n"
        "        return sample\n",
        encoding="utf-8",
    )

    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    original_external_labels = {
        key: set(value) for key, value in ModuleRegistry._external_plugin_labels.items()
    }
    original_external_modules = dict(ModuleRegistry._external_plugin_modules)
    try:
        ModuleRegistry.discover_external_modules([tmp_path])
        assert ModuleRegistry.get_module("hello_plugin_probe") is not None

        plugin_path.unlink()
        ModuleRegistry.discover_external_modules([tmp_path])

        assert ModuleRegistry.get_module("hello_plugin_probe") is None
    finally:
        ModuleRegistry._modules.clear()
        ModuleRegistry._modules.update(original_modules)
        ModuleRegistry._readiness.clear()
        ModuleRegistry._readiness.update(original_readiness)
        ModuleRegistry._external_plugin_labels.clear()
        ModuleRegistry._external_plugin_labels.update(original_external_labels)
        ModuleRegistry._external_plugin_modules.clear()
        ModuleRegistry._external_plugin_modules.update(original_external_modules)


def test_stats_counts_image_only_dataset(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    dataset = Path("dataset")
    dataset.mkdir()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(dataset / "photo.png"), image)

    result = runner.invoke(app, ["stats", str(dataset)])

    assert result.exit_code == 0
    assert "Total samples: 1" in result.output


def test_filter_list_mode_does_not_require_output(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    dataset = Path("dataset")
    dataset.mkdir()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(dataset / "photo.png"), image)

    result = runner.invoke(app, ["filter", str(dataset), "--mode", "list"])

    assert result.exit_code == 0
    assert "photo.png" in result.output


def test_scan_with_explicit_output_does_not_create_implicit_artifact_dir(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    dataset = Path("dataset")
    dataset.mkdir()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(dataset / "photo.png"), image)

    result = runner.invoke(
        app,
        [
            "scan",
            str(dataset),
            "--modules",
            "metadata",
            "--format",
            "json",
            "--output",
            "report.json",
        ],
    )

    assert result.exit_code == 0
    assert Path("report.json").exists()
    assert not Path("reports").exists()


def test_run_stops_pipeline_when_no_valid_inputs(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    Path("note.txt").write_text("not media", encoding="utf-8")
    stop_calls = []

    monkeypatch.setattr("ayase.cli._parse_pipeline_str", lambda *args, **kwargs: [])

    def _stop(self):
        stop_calls.append(self)

    monkeypatch.setattr("ayase.cli.Pipeline.stop", _stop)

    result = runner.invoke(app, ["run", "note.txt", "--pipeline", "metadata"])

    assert result.exit_code == 0
    assert len(stop_calls) == 1


def test_scan_stops_pipeline_when_scanning_raises(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    stop_calls = []
    monkeypatch.setattr("ayase.cli._select_modules", lambda *args, **kwargs: [])

    def _stop(self):
        stop_calls.append(self)

    monkeypatch.setattr("ayase.cli.Pipeline.stop", _stop)

    result = runner.invoke(app, ["scan", "missing_dataset"])

    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    assert len(stop_calls) == 1


class _BrokenReadinessModule(PipelineModule):
    name = "broken_readiness_probe"
    description = "Probe modules check readiness at mount time"
    cleanup_calls = 0

    def on_mount(self) -> None:
        raise RuntimeError("mount failed")

    def on_dispose(self) -> None:
        type(self).cleanup_calls += 1

    def process(self, sample: Sample) -> Sample:
        return sample


def test_modules_check_fails_when_module_mount_fails(monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    _BrokenReadinessModule.cleanup_calls = 0
    try:
        ModuleRegistry._modules = {_BrokenReadinessModule.name: _BrokenReadinessModule}
        ModuleRegistry._readiness = {
            _BrokenReadinessModule.name: {"status": "ready", "error": None}
        }
        monkeypatch.setattr("ayase.cli._discover_all_modules", lambda config: None)
        monkeypatch.setattr("ayase.cli.AyaseConfig.load", classmethod(lambda cls: AyaseConfig()))

        result = runner.invoke(app, ["modules", "check"])

        assert result.exit_code == 1
        assert "mount failed" in result.output
        assert _BrokenReadinessModule.cleanup_calls == 1
    finally:
        ModuleRegistry._modules = original_modules
        ModuleRegistry._readiness = original_readiness


def test_run_rejects_unknown_format(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    Path("clip.jpg").write_bytes(b"image")
    monkeypatch.setattr("ayase.cli._parse_pipeline_str", lambda *args, **kwargs: [])

    result = runner.invoke(app, ["run", "clip.jpg", "--pipeline", "metadata", "--format", "xml"])

    assert result.exit_code == 1
    assert "Unknown format: xml" in result.output


def test_stats_rejects_unknown_format(tmp_path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    dataset = Path("dataset")
    dataset.mkdir()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(dataset / "photo.png"), image)

    result = runner.invoke(app, ["stats", str(dataset), "--format", "xml"])

    assert result.exit_code == 1
    assert "Unknown format: xml" in result.output


class _ConfigAwareReadinessModule(PipelineModule):
    name = "config_aware_readiness_probe"
    description = "Probe that modules check mounts with loaded runtime config"
    cleanup_calls = 0

    def on_mount(self) -> None:
        if self.config.get("models_dir") != str(Path("custom_models")):
            raise RuntimeError(f"wrong models_dir={self.config.get('models_dir')!r}")
        self._mounted = True

    def on_dispose(self) -> None:
        type(self).cleanup_calls += 1

    def process(self, sample: Sample) -> Sample:
        return sample


def test_modules_check_uses_loaded_runtime_config(monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    original_modules = dict(ModuleRegistry._modules)
    original_readiness = dict(ModuleRegistry._readiness)
    _ConfigAwareReadinessModule.cleanup_calls = 0
    try:
        ModuleRegistry._modules = {_ConfigAwareReadinessModule.name: _ConfigAwareReadinessModule}
        ModuleRegistry._readiness = {
            _ConfigAwareReadinessModule.name: {"status": "ready", "error": None}
        }
        monkeypatch.setattr("ayase.cli._discover_all_modules", lambda config: None)
        monkeypatch.setattr(
            "ayase.cli.AyaseConfig.load",
            classmethod(
                lambda cls: AyaseConfig.model_validate({"general": {"models_dir": "custom_models"}})
            ),
        )

        result = runner.invoke(app, ["modules", "check"])

        assert result.exit_code == 0
        assert "All 1 module(s) loaded successfully." in result.output
        assert _ConfigAwareReadinessModule.cleanup_calls == 1
    finally:
        ModuleRegistry._modules = original_modules
        ModuleRegistry._readiness = original_readiness


def test_ayase_pipeline_run_replaces_previous_run_state(tmp_path: Path):
    first_dataset = tmp_path / "first"
    second_dataset = tmp_path / "second"
    first_dataset.mkdir()
    second_dataset.mkdir()

    first_image = np.zeros((16, 16, 3), dtype=np.uint8)
    second_image = np.ones((16, 16, 3), dtype=np.uint8) * 255
    cv2.imwrite(str(first_dataset / "first.png"), first_image)
    cv2.imwrite(str(second_dataset / "second.png"), second_image)

    ayase = AyasePipeline(modules=[_AyasePipelineRunProbeModule.name])

    first_results = ayase.run(first_dataset)
    assert sorted(first_results) == [str(first_dataset / "first.png")]
    assert ayase.stats.total_samples == 1

    second_results = ayase.run(second_dataset)

    assert sorted(second_results) == [str(second_dataset / "second.png")]
    assert ayase.results is ayase.pipeline.results
    assert ayase.stats.total_samples == 1


def test_ayase_pipeline_run_preserves_public_pipeline_hooks(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    ayase = AyasePipeline(modules=[_CaptionScoreModule.name])
    ayase.pipeline.add_hook(
        _CaptionScoreModule.name,
        before=lambda sample: sample.model_copy(update={"caption": None}),
    )

    results = ayase.run(
        tmp_path,
        samples=[
            Sample(
                path=media_path,
                is_video=True,
                caption=CaptionMetadata(text="abcdef", length=6),
            )
        ],
    )

    result = results[str(media_path)]
    assert result.quality_metrics is not None
    assert result.quality_metrics.motion_score == 0.0


def test_ayase_pipeline_run_preserves_public_pipeline_module_config(tmp_path: Path):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"video")
    ayase = AyasePipeline(modules=[_AyasePipelineConfigProbeModule.name])
    ayase.pipeline.modules[0].config["score"] = 7.0

    results = ayase.run(
        tmp_path,
        samples=[Sample(path=media_path, is_video=True)],
    )

    result = results[str(media_path)]
    assert result.quality_metrics is not None
    assert result.quality_metrics.motion_score == 7.0


def test_pipeline_repeated_start_resets_previous_run_state(tmp_path: Path):
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    first_image.write_bytes(b"first")
    second_image.write_bytes(b"second")

    pipeline = Pipeline([_AyasePipelineRunProbeModule()])

    pipeline.start()
    first_result = pipeline.process_sample(Sample(path=first_image, is_video=False))
    pipeline.stop()

    assert first_result.quality_metrics is not None
    assert pipeline.stats.total_samples == 1
    assert sorted(pipeline.results) == [str(first_image)]

    pipeline.start()
    second_result = pipeline.process_sample(Sample(path=second_image, is_video=False))
    pipeline.stop()

    assert second_result.quality_metrics is not None
    assert pipeline.stats.total_samples == 1
    assert sorted(pipeline.results) == [str(second_image)]


def test_download_hf_snapshot_uses_stable_models_dir(monkeypatch, tmp_path):
    import huggingface_hub

    from ayase.config import download_hf_snapshot

    captured = {}

    def fake_snapshot_download(**kwargs):
        captured.update(kwargs)
        return kwargs["local_dir"]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    resolved = download_hf_snapshot("org/model", str(tmp_path), revision="pinned")

    assert resolved == (tmp_path / "org--model").resolve()
    assert captured["repo_id"] == "org/model"
    assert captured["revision"] == "pinned"


class TestNoSourceCodeDownloads:
    """Ayase downloads weights, never code.

    Source trees live in ``ayase.vendor`` or are supplied by the operator as a
    local checkout. A module that declares a ``.zip`` of sources, or reaches for a
    git host at run time, puts unreviewed third-party code on ``sys.path`` on an
    end user's machine and makes the installed version unreproducible.
    """

    def test_no_module_declares_a_source_archive(self):
        from ayase.pipeline import ModuleRegistry

        registry = ModuleRegistry()
        registry.discover_modules()
        offenders = []
        for name, module_cls in registry._modules.items():
            for entry in getattr(module_cls, "models", []) or []:
                url = str(entry.get("url", ""))
                if url.endswith(".zip") and "source" in url.lower():
                    offenders.append(f"{name}: {url}")
        assert not offenders, "source archives declared: " + "; ".join(offenders)

    def test_no_module_fetches_code_from_a_git_host(self):
        import re
        from pathlib import Path

        import ayase.modules

        pattern = re.compile(r"https?://(github\.com|gitlab\.com)[^\s\"']*\.zip")
        model_weight_archive = (
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
        )
        offenders = []
        for path in Path(ayase.modules.__file__).parent.glob("*.py"):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for match in pattern.finditer(line):
                    if path.name == "avgen_bench.py" and match.group() == model_weight_archive:
                        continue
                    offenders.append(f"{path.name}:{number}")
        assert not offenders, "code archive URLs: " + "; ".join(offenders)


class TestVendorLicenceNotice:
    """A metric that runs non-MIT vendored code has to say so.

    Ayase is MIT; four vendored components are not. A user who puts such a number
    in a commercial report needs to learn the terms from the tool, not from a
    lawyer afterwards.
    """

    AFFECTED = {
        "chronomagic": "cotracker",
        "dynamics_controllability": "cotracker",
        "imagebind_score": "imagebind",
        "physics": "cotracker",
        "video_edit_motion_fidelity": "cotracker",
        "vmbench_pas": "cotracker",
        "vmbench_tcs": "cotracker",
        "mj_video": "mj_video",
        "vbench2": "vbench",
    }

    def test_every_affected_module_declares_its_components(self):
        from ayase.pipeline import ModuleRegistry

        registry = ModuleRegistry()
        registry.discover_modules()
        missing = []
        for name, component in self.AFFECTED.items():
            module_cls = registry._modules.get(name)
            if module_cls is None:
                continue
            declared = getattr(module_cls, "vendor_components", ())
            if component not in declared:
                missing.append(f"{name} does not declare {component}")
        assert not missing, "; ".join(missing)

    def test_notice_names_the_licence_and_fires_once(self, caplog):
        import logging

        from ayase import licenses

        licenses._announced.clear()
        with caplog.at_level(logging.WARNING, logger="ayase.licenses"):
            licenses.announce(["cotracker"])
            licenses.announce(["cotracker"])

        notices = [r for r in caplog.records if "CC BY-NC 4.0" in r.getMessage()]
        assert len(notices) == 1

    def test_every_declared_component_is_known(self):
        from ayase.licenses import PERMISSIVE_COMPONENTS, VENDOR_LICENSES
        from ayase.pipeline import ModuleRegistry

        registry = ModuleRegistry()
        registry.discover_modules()
        known = set(VENDOR_LICENSES) | PERMISSIVE_COMPONENTS
        unknown = []
        for name, module_cls in registry._modules.items():
            for component in getattr(module_cls, "vendor_components", ()) or ():
                if component not in known:
                    unknown.append(f"{name}: {component}")
        assert not unknown, "undeclared licence for: " + "; ".join(unknown)

    def test_models_doc_contains_vendor_licence_disclosure(self):
        from ayase.models_doc import generate_models_doc

        document = generate_models_doc(fetch_licenses=False)
        assert "## Project and Vendored Runtime Licenses" in document
        assert "CC BY-NC-SA 4.0" in document
        assert "`imagebind_score`" in document
        assert "no licence file in the upstream snapshot" in document

    def test_readme_links_to_models_doc_without_duplicating_details(self):
        from pathlib import Path

        readme = Path(__file__).resolve().parent.parent / "README.md"
        document = readme.read_text(encoding="utf-8")
        _, heading, remainder = document.partition("\n## License\n")
        assert heading
        assert "](MODELS.md)" in remainder.split("\n## ", 1)[0]
        assert "CC BY-NC" not in document
        assert "no licence file" not in document

    def test_vendored_trees_keep_their_licence_files(self):
        from pathlib import Path

        import ayase

        vendor = Path(ayase.__file__).resolve().parent / "vendor"
        expected = {
            "vqa2/LICENSE",
            "vila/LICENSE",
            "s2wrapper/LICENSE.md",
            "vbench/vbench2/third_party/RAFT/LICENSE",
            "vbench/vbench2/third_party/LLaVA_NeXT/LICENSE",
            "vbench/vbench2/third_party/YOLO-World/mmyolo/LICENSE",
        }
        missing = [p for p in expected if not (vendor / p).is_file()]
        assert not missing, "licence files stripped from: " + "; ".join(missing)

def _write_mini_video(tmp_path: Path) -> Path:
    path = tmp_path / "mini.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32))
    for i in range(6):
        writer.write(np.full((32, 32, 3), 80 + i * 10, dtype=np.uint8))
    writer.release()
    return path


def test_scene_detection_handles_tensor_predictions_with_detach(tmp_path: Path):
    from ayase.modules.scene_detection import SceneDetectionModule

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def __array__(self, dtype=None):
            raise TypeError("can't convert cuda:0 device type tensor to numpy")

    class FakeModel:
        device = "cpu"

        def predict_video(self, _path):
            return None, FakeTensor(np.array([0.0, 0.0, 0.9, 0.0, 0.0], dtype=np.float32)), None

        def predictions_to_scenes(self, preds, threshold):
            assert isinstance(preds, np.ndarray)
            return np.array([[0, 2], [3, 4]])

    sample = Sample(path=_write_mini_video(tmp_path), is_video=True)
    mod = SceneDetectionModule()
    mod._model = FakeModel()
    mod._ml_available = True
    result = mod.process(sample)
    assert result is sample
    assert result.quality_metrics is not None
    assert result.quality_metrics.scene_detection_count == 2.0


def test_afine_fr_accepts_video_reference(tmp_path: Path):
    from ayase.modules.afine import AFINEModule

    calls = []

    class FakeModel:
        def __call__(self, x, ref=None):
            calls.append((x.shape, ref.shape if ref is not None else None))

            class _Val:
                def item(self):
                    return 0.25

            return _Val()

    video = _write_mini_video(tmp_path)
    sample = Sample(path=video, reference_path=video, is_video=True)
    mod = AFINEModule({"mode": "fr", "subsample": 2})
    mod._create_metric = lambda name, device="cpu": FakeModel()
    result = mod.process(sample)
    assert result is sample
    assert calls and all(ref_shape is not None for _, ref_shape in calls)
    assert result.quality_metrics is not None
    assert result.quality_metrics.afine_score == 0.25


def test_composite_modules_skip_submodules_in_test_mode(tmp_path: Path):
    from ayase.modules.avenue_av_edit import AvenueAVEditModule
    from ayase.modules.gscomp_qa import GSCompQAModule
    from ayase.modules.vabench import VABenchModule

    sample = Sample(path=_write_mini_video(tmp_path), is_video=True)
    for cls in (VABenchModule, AvenueAVEditModule):
        mod = cls()
        assert mod.test_mode is True
        mod.on_mount()
        assert mod._scorers == {}
        assert mod.process(sample) is sample

    gs = GSCompQAModule()
    assert gs.test_mode is True
    gs.on_mount()
    assert gs._nlpd is None
    ply = tmp_path / "scene.ply"
    ply.write_bytes(b"")
    s = Sample(path=ply, is_video=False)
    assert gs.process(s) is s


def test_ttscore_handles_none_metadata_gracefully(tmp_path: Path):
    from ayase.modules.ttscore import TTScoreModule

    sample = Sample(path=_write_mini_video(tmp_path), is_video=True)
    mod = TTScoreModule()
    mod._models = {"content_ids": object()}
    sample.metadata = None
    result = mod.process(sample)
    assert result is sample


def test_on_dispose_clears_heavy_references():
    from ayase.modules.iqa_t1 import IQAT1Module
    from ayase.modules.ivebench import IVEBenchModule
    from ayase.modules.visualquality_r1 import VisualQualityR1Module

    disposed = []

    class DummySub:
        def on_dispose(self):
            disposed.append(True)

    ive = IVEBenchModule()
    ive._lpips = DummySub()
    ive._judge = DummySub()
    ive.on_dispose()
    assert ive._lpips is None and ive._judge is None and len(disposed) == 2

    iqa = IQAT1Module()
    iqa._model = object()
    iqa._processor = object()
    iqa.on_dispose()
    assert iqa._model is None and iqa._processor is None

    vq = VisualQualityR1Module()
    vq._model = object()
    vq._processor = object()
    vq.on_dispose()
    assert vq._model is None and vq._processor is None
