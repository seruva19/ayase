from tests.modules.conftest import _test_module_basics


def test_infographic_ocr_limits_visual_data_score(image_sample, monkeypatch):
    from ayase.modules.infographic_eval import InfographicEvalModule, _value_recall

    _test_module_basics(InfographicEvalModule, "infographic_eval")
    assert _value_recall("20% 5", "20 50") == 0
    assert _value_recall("2,000 2,000", "2000") == 0.5
    module = InfographicEvalModule({"test_mode": True, "expected_values": ["30%", 250]})
    module.setup()
    monkeypatch.setattr(module, "_recognize", lambda image: "30% 200")
    monkeypatch.setattr(module, "_ask", lambda *args: '{"data":1,"layout":0.75,"typography":0.8}')
    assert module.process(image_sample) is image_sample
    metrics = image_sample.quality_metrics
    assert metrics.infographic_data_accuracy == 0.5
    assert metrics.infographic_layout_score == 0.75
    assert metrics.infographic_typography_score == 0.8
