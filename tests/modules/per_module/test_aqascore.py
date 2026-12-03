"""Caption-query aggregation and the published single-description default."""

import numpy as np
from ..conftest import _test_module_basics
from ayase.models import CaptionMetadata
from ayase.modules import aqascore


def test_basics(video_sample):
    _test_module_basics(aqascore.AQAScoreModule, "aqascore")
    assert aqascore.AQAScoreModule().process(video_sample).quality_metrics is None


def test_multi_query_preserves_order_claim(monkeypatch, video_sample):
    mod = aqascore.AQAScoreModule({"enabled": True, "multi_query": True})
    mod._backend = "qwen_omni"
    video_sample.caption = CaptionMetadata(text="Rain and then thunder", length=21)
    monkeypatch.setattr(aqascore, "load_audio", lambda *a, **kw: np.ones(8000))
    calls = []
    def score(path, query, audio):
        calls.append(query)
        return .75 if query == "Rain" else 0.
    monkeypatch.setattr(mod, "_score_qwen", score)
    assert mod.process(video_sample).quality_metrics.aqascore_score == .25
    assert calls == ["Rain and then thunder", "Rain", "thunder"]
