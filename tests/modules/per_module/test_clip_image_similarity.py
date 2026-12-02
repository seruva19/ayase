"""Basic offline contracts for clip_image_similarity."""

from tests.modules.conftest import _test_module_basics


def test_module_metadata():
    from ayase.pipeline import ModuleRegistry

    module_cls = ModuleRegistry.get_module("clip_image_similarity")
    assert module_cls is not None
    _test_module_basics(module_cls, "clip_image_similarity")


def test_unmounted_module_handles_samples(image_sample, video_sample):
    from ayase.pipeline import ModuleRegistry

    module = ModuleRegistry.get_module("clip_image_similarity")(config={"test_mode": True})
    assert module.process(image_sample) is image_sample
    assert module.process(video_sample) is video_sample


def test_reference_similarity_is_written(image_sample, monkeypatch):
    from ayase.modules.clip_image_similarity import CLIPImageSimilarityModule

    module = CLIPImageSimilarityModule()
    module._ml_available = True
    image_sample.reference_path = image_sample.path
    monkeypatch.setattr(module, "_compute_similarity", lambda candidate, reference: 0.75)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.clip_image_similarity == 0.75

