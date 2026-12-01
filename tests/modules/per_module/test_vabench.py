from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("reference", [None, Path("reference.png")])
def test_vabench_alignment(video_sample, monkeypatch, reference):
    from ayase.models import QualityMetrics
    from ayase.modules.vabench import VABenchModule

    module = VABenchModule()
    video_sample.reference_path = reference
    fields = {
        "text_video": {"clip_score": 0.6},
        "image_video": {"i2v_clip_winmed": 0.2},
        "text_audio": {"laion_clap_score": 0.4},
        "video_audio": {"imagebind_av_score": 0.8},
        "sync": {"desync_score": 0.4},
    }
    for key, values in fields.items():
        scorer = Mock()
        scorer.process.side_effect = lambda probe, values=values: probe.model_copy(
            update={"quality_metrics": QualityMetrics(**values)}
        )
        module._scorers[key] = scorer
    monkeypatch.setattr("ayase.modules.vabench.get_audio_metadata", lambda path: None)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.vabench_t2v == (0.2 if reference else 0.6)
    assert result.vabench_t2a == 0.4
    assert result.vabench_v2a == 0.8
    assert result.vabench_av_sync == pytest.approx(0.8)
    assert result.vabench_overall == pytest.approx(0.75 if reference else 0.8)
    unused = "text_video" if reference else "image_video"
    module._scorers[unused].process.assert_not_called()
    assert result.clip_score is None


@pytest.mark.parametrize("channels, expected", [(1, None), (2, 0.5)])
def test_vabench_stereo(video_sample, monkeypatch, channels, expected):
    from ayase.modules.vabench import VABenchModule

    module = VABenchModule()
    module._scorers["sync"] = Mock()
    monkeypatch.setattr(module, "_score", lambda *args: None)
    monkeypatch.setattr(
        "ayase.modules.vabench.get_audio_metadata", lambda path: SimpleNamespace(channels=channels)
    )
    load = Mock(return_value=np.array([[1.0, 0.5], [-1.0, -0.5]]))
    monkeypatch.setattr("ayase.modules.vabench.load_audio", load)
    assert module.process(video_sample) is video_sample
    if expected is None:
        assert video_sample.quality_metrics is None
        load.assert_not_called()
    else:
        assert video_sample.quality_metrics.vabench_stereo_spatial == expected
        assert video_sample.quality_metrics.vabench_overall == expected
        assert load.call_args.kwargs["mono"] is False
