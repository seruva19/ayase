from tests.modules.conftest import _test_module_basics


def test_gamma_mock_inference_and_unavailable_backend(image_sample, monkeypatch):
    from ayase.modules.gamma_iqa import GammaIQAModule

    _test_module_basics(GammaIQAModule, "gamma_iqa")
    module = GammaIQAModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    module._assets = (None, None)
    monkeypatch.setattr(module, "_score_image", lambda path: 0.64)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.gamma_iqa_score == 0.64
