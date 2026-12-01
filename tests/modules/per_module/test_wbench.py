"""Offline tests for single-turn and multi-turn WBench scoring."""

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_basics():
    from ayase.modules.wbench import WBenchModule

    _test_module_basics(WBenchModule, "wbench")


@pytest.mark.parametrize("turn_count", [1, 2])
def test_scores_and_aggregation(video_sample, monkeypatch, turn_count):
    from ayase import image
    from ayase.models import CaptionMetadata
    from ayase.modules.wbench import WBenchModule

    module = WBenchModule({"turns": ["move", "stop"] if turn_count == 2 else None,
                            "weights": {"physics": 2}})
    module._model = object()
    video_sample.caption = CaptionMetadata(text="move", length=4)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8)] * 4
    monkeypatch.setattr(image, "sample_frames", lambda *a, **kw: frames)

    def judge(segments, turns):
        assert len(segments) == len(turns) == turn_count
        assert sum(map(len, segments)) == 4
        return dict(video_quality=0.8, setting_adherence=0.5, interaction_adherence=0.6,
                    consistency=0.6, physics=0.2)

    monkeypatch.setattr(module, "_judge", judge)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.wbench_video_quality == pytest.approx(0.4)
    consistency = 0.6 if turn_count == 1 else 0.8
    assert result.wbench_consistency == pytest.approx(consistency)
    assert result.wbench_total == pytest.approx((0.4 + 0.5 + 0.6 + consistency + 0.4) / 6)


def test_missing_turns_skip(video_sample):
    from ayase.modules.wbench import WBenchModule

    module = WBenchModule()
    module._model = object()
    video_sample.caption = None
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
