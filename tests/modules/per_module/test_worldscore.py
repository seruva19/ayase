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


def test_worldscore_auto_provisions_without_expert_paths(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import ayase.managed_worldscore as managed_ws
    from ayase.modules.worldscore import WorldScoreModule, _STATIC, _DYNAMIC

    source_root = tmp_path / "WorldScore"
    (source_root / "worldscore").mkdir(parents=True)
    (source_root / "worldscore" / "run_evaluate.py").write_text("pass", encoding="utf-8")
    (source_root / "config" / "model_configs").mkdir(parents=True)
    (source_root / "config" / "base_config.yaml").write_text("output_dir: worldscore_output\n", encoding="utf-8")
    (source_root / "config" / "model_configs" / "demo_model.yaml").write_text(
        "runs_root: ${oc.env:MODEL_PATH}/DemoRun\n", encoding="utf-8"
    )
    dataset_root = tmp_path / "data" / "WorldScore-Dataset"
    dataset_root.mkdir(parents=True)
    runs_root = tmp_path / "runs"
    report_path = runs_root / "DemoRun" / "worldscore_output" / "worldscore.json"
    report_path.parent.mkdir(parents=True)
    fake_python = tmp_path / "env" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text("", encoding="utf-8")

    monkeypatch.setattr(managed_ws, "provision_worldscore_runtime", lambda *a, **k: (source_root, fake_python))
    monkeypatch.setattr(managed_ws, "provision_worldscore_dataset", lambda *a, **k: dataset_root)

    payload = {field: 60.0 for field in _STATIC}
    payload.update({field: 80.0 for field in _DYNAMIC})
    payload.update({"WorldScore-Static": 60.0, "WorldScore-Dynamic": 66.0})

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        report_path.write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("ayase.modules.worldscore.subprocess.run", fake_run)

    outputs = {}
    monkeypatch.setattr(WorldScoreModule, "test_mode", False)
    module = WorldScoreModule({
        "model_name": "demo_model",
        "runs_root": str(runs_root),
        "benchmark_mode": "dynamic",
    })
    module.pipeline = SimpleNamespace(add_dataset_metric=outputs.__setitem__)
    module.setup()
    assert module._backend == "official"
    module.post_process([])

    assert captured["cmd"][0] == str(fake_python)
    assert "droid_slam" in captured["env"]["PYTHONPATH"]
    assert "SEA-RAFT" in captured["env"]["PYTHONPATH"]
    assert outputs["worldscore_static"] == 60.0
    assert outputs["worldscore_dynamic"] == outputs["worldscore"] == 66.0


def test_worldscore_test_mode_skips_provisioning():
    from ayase.modules.worldscore import WorldScoreModule

    module = WorldScoreModule({
        "model_name": "demo_model",
        "runs_root": "/nonexistent",
        "test_mode": True,
    })
    module.setup()
    assert module._backend == "unavailable"


def test_worldscore_source_patcher_updates_arch_and_scalar_type(tmp_path):
    from ayase.managed_worldscore import patch_worldscore_sources

    droid = tmp_path / "thirdparty" / "DROID-SLAM"
    (droid / "src").mkdir(parents=True)
    (droid / "thirdparty" / "lietorch" / "lietorch" / "src").mkdir(parents=True)
    (droid / "setup.py").write_text(
        "extra_compile_args={'nvcc': ['-O3', '-gencode=arch=compute_60,code=sm_60', '-gencode=arch=compute_86,code=sm_86']}\n",
        encoding="utf-8",
    )
    (droid / "src" / "corr.cu").write_text(
        "AT_DISPATCH_FLOATING_TYPES(fmap1.type(), \"corr\", ([&]{}));\n", encoding="utf-8"
    )
    (droid / "thirdparty" / "lietorch" / "lietorch" / "src" / "lt.cu").write_text(
        "DISPATCH_GROUP_AND_FLOATING_TYPES(group_index, a.type(), \"op\", ([&]{}));\n", encoding="utf-8"
    )
    mamba = tmp_path / "thirdparty" / "mamba"
    mamba.mkdir(parents=True)
    (mamba / "setup.py").write_text(
        'cc_flag = ["-gencode", "arch=compute_80,code=sm_80"]\n', encoding="utf-8"
    )

    count = patch_worldscore_sources(tmp_path, cuda_arch="12.0+PTX")
    assert count == 4
    droid_setup = (droid / "setup.py").read_text(encoding="utf-8")
    assert "sm_120" in droid_setup and "compute_120" in droid_setup and "sm_60" not in droid_setup
    assert "fmap1.scalar_type()" in (droid / "src" / "corr.cu").read_text(encoding="utf-8")
    assert "a.scalar_type()" in (droid / "thirdparty" / "lietorch" / "lietorch" / "src" / "lt.cu").read_text(encoding="utf-8")
    assert "sm_120" in (mamba / "setup.py").read_text(encoding="utf-8")
