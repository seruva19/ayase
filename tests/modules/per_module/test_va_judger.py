import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_va_judger_five_axes_and_audio_skip(video_sample, monkeypatch):
    from ayase.modules.va_judger import VAJudgerModule, _ratings

    _test_module_basics(VAJudgerModule, "va_judger")
    module = VAJudgerModule({"test_mode": True, "instruction": "A bird singing"})
    module.setup()
    module._model = object()
    monkeypatch.setattr(module, "_audio", lambda path: None)
    monkeypatch.setattr(module, "_generate", lambda *args: pytest.fail("audio is required"))
    assert module.process(video_sample).quality_metrics is None
    response = '<think>Evidence</think><answer>{"visual":10,"audio":9,"text_align":8,"semantic":7,"av_sync":6}</answer>'
    assert _ratings(response) == (1, 0.9, 0.8, 0.7, 0.6)
    with pytest.raises(ValueError):
        _ratings('{"visual":10}')
    monkeypatch.setattr(module, "_audio", lambda path: np.ones(640, dtype=np.float32))
    monkeypatch.setattr(module, "_generate", lambda *args: response)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.va_judger_av_sync == 0.6
    assert video_sample.quality_metrics.va_judger_overall == pytest.approx(0.8)
