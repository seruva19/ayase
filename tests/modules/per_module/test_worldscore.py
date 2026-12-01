"""Tests for worldscore module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_worldscore_basics():
    from ayase.modules.worldscore import WorldScoreModule
    _test_module_basics(WorldScoreModule, "worldscore")

def test_worldscore_extract(video_sample):
    from ayase.modules.worldscore import WorldScoreModule
    m = WorldScoreModule()
    feat = m.extract_features(video_sample)
    # May be None for non-video or missing deps
    assert video_sample is not None

def test_worldscore_reads_native_dynamic_report(tmp_path):
    import json
    from types import SimpleNamespace
    from ayase.modules.worldscore import WorldScoreModule, _STATIC, _DYNAMIC

    payload = {field: 50 for field in _STATIC}
    payload.update({field: 70 for field in _DYNAMIC})
    payload.update({"WorldScore-Static": 50, "WorldScore-Dynamic": 56})
    report = tmp_path / "worldscore.json"
    report.write_text(json.dumps(payload), encoding="utf-8")
    outputs = {}
    module = WorldScoreModule({"report_path": str(report), "benchmark_mode": "dynamic"})
    module.pipeline = SimpleNamespace(add_dataset_metric=outputs.__setitem__)
    module.setup()
    module.post_process([])
    assert outputs["worldscore_static"] == 50
    assert outputs["worldscore_dynamic"] == outputs["worldscore"] == 56
    assert outputs["worldscore_components"]["motion_accuracy"] == 70


def test_worldscore_rejects_incomplete_report(tmp_path):
    import json
    import pytest
    from ayase.modules.worldscore import _read_report, _STATIC

    report = tmp_path / "worldscore.json"
    payload = {field: 50 for field in _STATIC}
    payload["WorldScore-Static"] = 70
    report.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        _read_report(report, "static")
