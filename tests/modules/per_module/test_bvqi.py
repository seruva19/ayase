"""Tests for bvqi module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_bvqi_basics():
    from ayase.modules.bvqi import BVQIModule
    _test_module_basics(BVQIModule, "bvqi")

def test_bvqi_image(image_sample):
    from ayase.modules.bvqi import BVQIModule
    image_sample.quality_metrics = QualityMetrics()
    m = BVQIModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_bvqi_video(video_sample):
    from ayase.modules.bvqi import BVQIModule
    video_sample.quality_metrics = QualityMetrics()
    m = BVQIModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_bvqi_test_mode_skips_model_setup(monkeypatch):
    from ayase.modules.bvqi import BVQIModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = BVQIModule()
    monkeypatch.setattr(module, "_setup_models", lambda: (_ for _ in ()).throw(AssertionError()))
    module.setup()
    assert not module._ml_available


def test_bvqi_dataset_aggregation_uses_all_three_signed_indices():
    import numpy as np
    from ayase._bvqi_runtime import aggregate_indices

    components = [[1, 3, 2], [2, 2, 3], [3, 1, 1]]
    actual = aggregate_indices(components)
    values = np.asarray(components, dtype=float)
    z = (values - values.mean(axis=0)) / values.std(axis=0)
    expected = 1 / (1 + np.exp(-z[:, 0]))
    expected += 1 / (1 + np.exp(z[:, 1]))
    expected += 1 / (1 + np.exp(z[:, 2]))
    np.testing.assert_allclose(actual, expected)
    assert aggregate_indices(components[:1]) is None
    assert aggregate_indices([[1, 2, 3], [1, 3, 4]]) is None


def test_bvqi_defers_scoring_until_dataset_is_ready(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.bvqi import BVQIModule

    samples = [Sample(path=tmp_path / f"{index}.mp4", is_video=True) for index in range(3)]
    values = [(1.0, 3.0, 2.0), (2.0, 2.0, 3.0), (3.0, 1.0, 1.0)]
    module = BVQIModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict_components", lambda path: values[int(path.stem)])
    for sample in samples:
        assert module.process(sample) is sample
        assert sample.quality_metrics is None
    module.post_process(samples)
    assert all(0 < sample.quality_metrics.bvqi_score < 3 for sample in samples)
    assert samples[0].metadata["bvqi_components"] == {
        "method": "bvqi_v1_python", "semantic": 1.0, "spatial": 3.0, "temporal": 2.0,
    }


def test_bvqi_incomplete_or_failed_set_is_left_unscored(video_sample, monkeypatch):
    from ayase.modules.bvqi import BVQIModule

    module = BVQIModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict_components", lambda path: (1.0, 2.0, 3.0))
    module.process(video_sample)
    module.post_process([video_sample])
    assert video_sample.quality_metrics is None
    monkeypatch.setattr(module, "_predict_components", lambda path: (_ for _ in ()).throw(ValueError()))
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None


def test_bvqi_curvature_matches_three_frame_reference():
    import numpy as np
    from ayase._bvqi_runtime import v1_curvature

    points = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(v1_curvature(points), [3.141592 / 2 * np.sqrt(2)])


def test_bvqi_recomputes_cached_samples_and_clears_stale_score(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.bvqi import BVQIModule

    cached = Sample(path=tmp_path / "cached.mp4", is_video=True, quality_metrics=QualityMetrics(bvqi_score=2.9))
    cached.metadata["bvqi_components"] = {
        "method": "bvqi_v1_python", "semantic": 1.0, "spatial": 2.0, "temporal": 3.0,
    }
    fresh = Sample(path=tmp_path / "fresh.mp4", is_video=True)
    module = BVQIModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict_components", lambda path: (3.0, 4.0, 5.0))
    module.process(fresh)
    module.post_process([cached, fresh])
    assert cached.quality_metrics.bvqi_score != 2.9
    assert fresh.quality_metrics.bvqi_score is not None
    module.post_process([cached])
    assert cached.quality_metrics.bvqi_score is None


def test_bvqi_pipeline_finalizes_and_records_provenance(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.bvqi import BVQIModule
    from ayase.pipeline import Pipeline

    paths = [tmp_path / f"{index}.mp4" for index in range(3)]
    for path in paths:
        path.write_bytes(b"synthetic")
    samples = [Sample(path=path, is_video=True) for path in paths]
    module = BVQIModule({"test_mode": True})
    module._ml_available = True
    source_provenance = BVQIModule.get_metadata()["provenance"]
    assert source_provenance == {"bvqi_score": "adapted"}
    assert BVQIModule.field_provenance() == source_provenance
    values = [(1.0, 3.0, 2.0), (2.0, 2.0, 3.0), (3.0, 1.0, 1.0)]
    monkeypatch.setattr(module, "_predict_components", lambda path: values[int(path.stem)])
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    pipeline.start()
    processed = [pipeline.process_sample(sample) for sample in samples]
    pipeline.stop()
    assert all(sample.quality_metrics.bvqi_score is not None for sample in processed)
    assert all(sample.quality_metrics.metric_provenance["bvqi_score"] == "adapted" for sample in processed)
