import pytest

from tests.modules.conftest import _test_module_basics


@pytest.mark.parametrize("verdicts,expected", [("[true,false,true]", 2 / 3), ("[true,1,true]", None)])
def test_tiif_checks_each_condition(image_sample, monkeypatch, verdicts, expected):
    from ayase.modules.tiif_bench import TIIFBenchModule

    _test_module_basics(TIIFBenchModule, "tiif_bench")
    module = TIIFBenchModule({"test_mode": True, "instruction": "Two red boats with white sails"})
    module.setup()
    calls = []
    replies = iter(['["two boats","red hulls","white sails"]', verdicts])

    def infer(image, prompt, tokens):
        calls.append(prompt)
        return next(replies)

    monkeypatch.setattr(module, "_ask", infer)
    assert module.process(image_sample) is image_sample
    assert all(term in calls[1] for term in ("two boats", "red hulls", "white sails"))
    if expected is None:
        assert image_sample.quality_metrics is None
    else:
        assert image_sample.quality_metrics.tiif_instruction_score == pytest.approx(expected)
