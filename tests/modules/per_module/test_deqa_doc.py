import pytest

from tests.modules.conftest import _test_module_basics


def test_deqa_doc_expected_mos():
    from ayase.modules.deqa_doc import _mos

    assert _mos([1, 0, 0, 0, 0]) == 5
    assert _mos([0, 0, 0, 0, 1]) == 1
    assert _mos([0.1, 0.2, 0.4, 0.2, 0.1]) == pytest.approx(3)
    with pytest.raises(ValueError):
        _mos([0.2] * 4)


def test_deqa_doc_offline_model_output(image_sample, monkeypatch):
    from ayase.modules.deqa_doc import DeQADocModule

    _test_module_basics(DeQADocModule, "deqa_doc")
    module = DeQADocModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    monkeypatch.setattr(module, "_predict_levels", lambda path: [0.25, 0.75, 0, 0, 0])
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.deqa_doc_score == 4.25

def test_deqa_doc_worker_is_valid_python():
    from ayase.modules.deqa_doc import _WORKER

    compile(_WORKER, "<deqa-doc-worker>", "exec")
