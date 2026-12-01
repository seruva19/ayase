import pytest

from tests.modules.conftest import _test_module_basics


def test_compressedvqa_both_branches(video_sample, monkeypatch):
    from ayase.modules.compressedvqa_aev import CompressedVQAAEVModule

    _test_module_basics(CompressedVQAAEVModule, "compressedvqa_aev")
    module = CompressedVQAAEVModule({"test_mode": True})
    module.setup()
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "_score_fr", lambda sample: 0.9)
    monkeypatch.setattr(module, "_score_nr", lambda sample: 0.7)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.compressedvqa_aev_fr == pytest.approx(0.9)
    assert video_sample.quality_metrics.compressedvqa_aev_nr == pytest.approx(0.7)


def test_compressedvqa_nr_without_reference(video_sample, monkeypatch):
    from ayase.modules.compressedvqa_aev import CompressedVQAAEVModule

    module = CompressedVQAAEVModule({"test_mode": True})

    def unexpected(*args):
        pytest.fail("The full-reference branch ran without a reference")

    monkeypatch.setattr(module, "_score_fr", unexpected)
    monkeypatch.setattr(module, "_score_nr", lambda sample: 0.8)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.compressedvqa_aev_fr is None
    assert video_sample.quality_metrics.compressedvqa_aev_nr == pytest.approx(0.8)

def test_swin_feature_similarity_respects_spatial_correspondence():
    import torch

    from ayase.modules.compressedvqa_aev import CompressedVQAAEVModule

    reference = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], device="cpu")
    swapped = reference.flip(2)
    assert CompressedVQAAEVModule._similarity([reference], [reference], spatial=True) == 1
    assert CompressedVQAAEVModule._similarity([reference], [swapped], spatial=True) == 0
    assert CompressedVQAAEVModule._similarity([reference], [swapped]) == pytest.approx(1)
