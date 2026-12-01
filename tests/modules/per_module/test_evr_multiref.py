import pytest

from tests.modules.conftest import _test_module_basics


@pytest.mark.parametrize("count", [1, 3])
def test_evr_scores_checked_conditions(image_sample, tmp_path, monkeypatch, count):
    from PIL import Image

    from ayase.modules.evr_multiref import EVRMultiRefModule

    _test_module_basics(EVRMultiRefModule, "evr_multiref")
    refs = []
    for i in range(count):
        ref = tmp_path / f"ref-{i}.png"
        Image.new("RGB", (4, 4), (i, 0, 0)).save(ref)
        refs.append(ref)
    image_sample.reference_path = refs[0]
    module = EVRMultiRefModule({"test_mode": True, "reference_paths": refs if count > 1 else None,
                               "instruction": "Place the subjects together"})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    module._model = object()
    responses = iter(['{"consistency":["identity","clothing"],"harmony":["lighting"]}',
                      "yes", "no", "yes"])
    calls = []

    def ask(images, prompt, tokens):
        assert [image.getpixel((0, 0))[0] for image in images[:-1]] == list(range(count))
        calls.append(prompt)
        return next(responses)

    monkeypatch.setattr(module, "_ask", ask)
    assert module.process(image_sample) is image_sample
    assert len(calls) == 4
    metrics = image_sample.quality_metrics
    assert metrics.evr_consistency_score == 0.5
    assert metrics.evr_harmony_score == 1
    assert metrics.evr_overall == 0.75


def test_evr_rejects_missing_criteria():
    from ayase.modules.evr_multiref import _parse_criteria

    with pytest.raises(ValueError):
        _parse_criteria('{"consistency":["identity"]}')
