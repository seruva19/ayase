"""Tests for the persistent isolated module bridge."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ayase.managed_module import (
    ManagedModuleBridge,
    _WORKER_BOOTSTRAP,
    _worker_environment,
    attach_managed_backend,
)
from ayase.models import QualityMetrics, Sample, ValidationSeverity
from ayase.pipeline import Pipeline


def test_worker_bootstrap_ignores_dependencies_next_to_installed_package(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "ayase"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "_managed_module_worker.py").write_text(
        "import numpy\nprint(numpy.__version__)\n", encoding="utf-8"
    )
    (package.parent / "numpy.py").write_text(
        "raise RuntimeError('wrong ABI')\n", encoding="utf-8"
    )
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [sys.executable, "-c", _WORKER_BOOTSTRAP, str(package)],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        text=True,
    )
    assert result.stdout.strip()


def test_dataset_forwarding_preserves_the_active_module_context(tmp_path):
    from ayase.managed_module import ManagedModuleBridge

    module = SimpleNamespace(name="probe", config={}, process=lambda sample: sample)
    for method in ("process_batch", "post_process", "on_execute", "on_dispose"):
        setattr(module, method, lambda *args: None)
    previous = object()
    observed = []
    pipeline = SimpleNamespace(_active_dataset_module=previous)
    pipeline.add_dataset_metric = lambda key, value: observed.append(
        (key, value, pipeline._active_dataset_module)
    )
    module.pipeline = pipeline
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path)
    bridge._forward_dataset_metrics({"dataset_metrics": {"fvd": 7.5}})
    assert observed == [("fvd", 7.5, module)]
    assert pipeline._active_dataset_module is previous


def test_wire_sample_omits_only_restorable_null_metric_defaults(tmp_path):
    from ayase._managed_protocol import dump_sample

    sample = Sample(
        path=tmp_path / "sample.png",
        is_video=False,
        quality_metrics=QualityMetrics(aesthetic_v25_score=0.0),
        metadata={"optional": None},
    )
    document = dump_sample(sample)
    assert document["quality_metrics"]["aesthetic_v25_score"] == 0.0
    assert "blur_score" not in document["quality_metrics"]
    assert document["metadata"] == {"optional": None}
    assert Sample.model_validate(document).model_dump(mode="json") == sample.model_dump(
        mode="json"
    )

    sample.quality_metrics.set_lip_sync_legacy_protocol("verse_bench")
    assert dump_sample(sample) == sample.model_dump(mode="json")


_BACKEND_SOURCE = """
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

class TinyManagedModule(PipelineModule):
    name = "tiny_managed"

    def setup(self):
        import os
        import subprocess
        import sys
        print("backend stdout", flush=True)
        os.write(1, b"backend fd 1\\n")
        subprocess.run([sys.executable, "-c", "print('backend child stdout')"], check=True)
        self.ready = True
        self.retained = []

    def on_execute(self):
        if self.config.get("exit_on_execute"):
            import os
            os._exit(17)
        if self.config.get("delay_on_execute"):
            import time
            time.sleep(5)
        self.executing = True

    def process(self, sample):
        crash_marker = self.config.get("crash_marker")
        if crash_marker:
            print("crash probe processed", sample.path.stem, flush=True)
        if crash_marker and sample.path.stem == "crash":
            import os
            from pathlib import Path
            if Path(crash_marker).exists():
                os._exit(17)
        if sample.metadata.get("fail"):
            raise RuntimeError("synthetic worker failure")
        self.retained.append(sample)
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.aesthetic_v25_score = 0.5
        sample.metadata["processed"] = self.ready and self.executing
        sample.metadata["marker"] = self.config.get("marker")
        self.pipeline.add_dataset_metric("fvd", 7.5)
        return sample

    def post_process(self, all_samples):
        if not self.config.get("crash_marker"):
            for sample in self.retained:
                sample.metadata["retained_post_processed"] = True
        for sample in all_samples:
            sample.metadata["post_processed"] = True
        self.pipeline.add_dataset_metric("kvd", 12.5)

    def on_dispose(self):
        if self.config.get("update_on_dispose"):
            for sample in self.retained:
                sample.metadata["disposed"] = True
            self.pipeline.add_dataset_metric("fvd", 0.0)
            self.pipeline.add_dataset_metric("kvd", 13.5)
        if self.config.get("fail_on_dispose"):
            raise RuntimeError("deferred score failed")
        super().on_dispose()
"""


def _tiny_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, unavailable: bool = False):
    unique = str(abs(hash(str(tmp_path))))
    module_name = f"tiny_backend_{unique}"
    source = tmp_path / f"{module_name}.py"
    module_source = _BACKEND_SOURCE.replace(
        'name = "tiny_managed"', f'name = "tiny_managed_{unique}"'
    )
    if unavailable:
        module_source = module_source.replace(
            "self.ready = True",
            'self.ready = False\n        self._backend = "unavailable"\n        self._ml_available = False',
        )
    source.write_text(module_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    current = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(tmp_path), *(item for item in [current] if item)])
    )
    imported = importlib.import_module(module_name)
    return imported.TinyManagedModule(
        {"_ayase_managed_worker": True, "models_dir": str(tmp_path / "models")}
    )


def test_real_worker_preserves_identity_and_forwards_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayase.video_alignment import VideoAlignment

    module = _tiny_module(tmp_path, monkeypatch)
    pipeline = Pipeline([module])
    module.pipeline = pipeline
    module.config["update_on_dispose"] = True
    original_process = module.process.__func__
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    module._managed_bridge = bridge

    bridge.start()
    module.on_execute()
    sample = Sample(path=tmp_path / "image.png", is_video=False)
    result = module.process(sample)
    assert result is sample
    assert sample.metadata["processed"] is True

    batch = [Sample(path=tmp_path / f"{index}.png", is_video=False) for index in range(2)]
    batch[1] = Sample(
        path=tmp_path / "edited.mp4", is_video=True, source_video=tmp_path / "source.mp4",
        edit_instruction="Change the sky", video_alignment=VideoAlignment(mode="normalized"),
    )
    processed = module.process_batch(batch)
    assert all(left is right for left, right in zip(batch, processed))
    assert processed[1].source_video == tmp_path / "source.mp4"
    assert processed[1].edit_instruction == "Change the sky"
    assert processed[1].video_alignment == VideoAlignment(mode="normalized")
    assert pipeline.stats.fvd == 7.5
    module.post_process(batch)
    assert all(item.metadata["post_processed"] for item in batch)
    assert all(item.metadata["retained_post_processed"] for item in batch)
    assert pipeline.stats.kvd == 12.5

    pipeline.results[str(sample.path)] = sample
    sample.metadata["later"] = True
    module.on_dispose()
    assert pipeline.stats.fvd == 0.0
    assert pipeline.stats.kvd == 13.5
    assert sample.metadata["disposed"] and sample.metadata["later"]
    assert module.process.__func__ is original_process
    assert module._managed_bridge is None
    assert module._mounted is False
    log = (tmp_path / "runtime" / "worker.log").read_text(encoding="utf-8")
    assert "backend stdout" in log
    assert "backend fd 1" in log
    assert "backend child stdout" in log
    assert not (tmp_path / "runtime" / "requests").exists()
    assert not (tmp_path / "runtime" / "config.json").exists()


def test_process_failure_is_visible_and_returns_original_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    module._managed_bridge = bridge
    bridge.start()
    try:
        sample = Sample(path=tmp_path / "bad.png", is_video=False, metadata={"fail": True})
        assert module.process(sample) is sample
        assert sample.validation_issues[-1].severity == ValidationSeverity.WARNING
        assert "synthetic worker failure" in sample.validation_issues[-1].message
        assert module.name in sample.failed_modules
    finally:
        module.on_dispose()


def test_remote_same_value_write_replays_host_metric_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayase.models import QualityMetrics, observe_metric_writes

    module = _tiny_module(tmp_path, monkeypatch)
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    module._managed_bridge = bridge
    bridge.start()
    try:
        module.on_execute()
        sample = Sample(
            path=tmp_path / "same.png",
            is_video=False,
            quality_metrics=QualityMetrics(aesthetic_v25_score=0.5),
        )
        written = set()
        with observe_metric_writes(lambda metrics, field: written.add(field)):
            module.process(sample)
        assert "aesthetic_v25_score" in written
    finally:
        module.on_dispose()


def test_worker_rejects_known_unavailable_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch, unavailable=True)
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    module._managed_bridge = bridge

    with pytest.raises(RuntimeError, match="backend='unavailable'.*ml_available=False"):
        bridge.start()
    bridge.dispose()


def test_workers_sharing_interpreter_keep_config_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _tiny_module(tmp_path, monkeypatch)
    second = type(first)({"_ayase_managed_worker": True, "marker": "second"})
    first.config["marker"] = "first"
    first_bridge = ManagedModuleBridge(first, Path(sys.executable), tmp_path / "worker-first")
    second_bridge = ManagedModuleBridge(second, Path(sys.executable), tmp_path / "worker-second")
    first._managed_bridge = first_bridge
    second._managed_bridge = second_bridge
    first_bridge.start()
    second_bridge.start()
    try:
        first.on_execute()
        second.on_execute()
        first_sample = Sample(path=tmp_path / "first.png", is_video=False)
        second_sample = Sample(path=tmp_path / "second.png", is_video=False)
        first.process(first_sample)
        second.process(second_sample)
        assert first_sample.metadata["marker"] == "first"
        assert second_sample.metadata["marker"] == "second"
    finally:
        first.on_dispose()
        second.on_dispose()


def test_attach_skips_test_mode_without_provisioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    module.config["test_mode"] = True
    monkeypatch.setattr(
        "ayase.managed_module.ensure_managed_environment",
        lambda *args, **kwargs: pytest.fail("test mode must not provision"),
    )
    assert attach_managed_backend(module) is False


def test_protocol_reads_multiple_frames_and_rejects_truncation():
    from io import BytesIO

    from ayase._managed_protocol import read_message, write_message

    stream = BytesIO()
    write_message(stream, {"label": "кадр", "index": 0})
    second_frame = stream.tell()
    write_message(stream, {"index": 1})
    stream.seek(0)
    assert read_message(stream) == {"label": "кадр", "index": 0}
    assert read_message(stream) == {"index": 1}
    with pytest.raises(EOFError, match="header"):
        read_message(stream)
    with pytest.raises(EOFError, match="body"):
        read_message(BytesIO(stream.getvalue()[second_frame:-1]))


@pytest.mark.parametrize("failure", ["timeout", "eof"])
def test_worker_transport_failure_stops_worker(tmp_path, monkeypatch, failure):
    module = _tiny_module(tmp_path, monkeypatch)
    module.config["exit_on_execute"] = failure == "eof"
    module.config["delay_on_execute"] = failure == "timeout"
    module.pipeline = Pipeline([module])
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    module._managed_bridge = bridge
    bridge.start()
    process = bridge._process
    assert process is not None
    try:
        if failure == "timeout":
            with pytest.raises(TimeoutError, match="timed out"):
                bridge.request("on_execute", {}, timeout=0.05)
        else:
            with pytest.raises(RuntimeError, match="header ended early"):
                bridge.request("on_execute", {})
    finally:
        bridge.dispose()
    assert process.poll() is not None
    assert bridge._transport is None


def test_checkpoint_retries_a_batch_after_worker_exits_mid_request(tmp_path, monkeypatch):
    template = _tiny_module(tmp_path, monkeypatch)
    marker = tmp_path / "interrupt"
    paths = [tmp_path / f"{name}.png" for name in ("done", "before", "crash", "after")]
    for path in paths:
        path.write_bytes(b"fixture")

    def build(label):
        module = type(template)({**template.config, "crash_marker": str(marker)})
        pipeline = Pipeline([module])
        bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / label)
        module._managed_bridge = bridge
        bridge.start()
        module._mounted = True
        return pipeline, bridge

    def inputs():
        return [Sample(path=path, is_video=False) for path in paths]

    uninterrupted, bridge = build("uninterrupted")
    try:
        uninterrupted.start()
        uninterrupted.process_samples(inputs(), batch_size=3)
        uninterrupted.stop()
    finally:
        bridge.dispose()

    marker.touch()
    checkpoint = tmp_path / "state.json"
    interrupted, bridge = build("interrupted")
    try:
        interrupted.start()
        batch = inputs()
        interrupted.process_sample(batch[0])
        interrupted.process_samples(batch[1:], batch_size=3)
        assert not interrupted.results[str(paths[0])].failed_modules
        assert all(interrupted.results[str(path)].failed_modules for path in paths[1:])
        interrupted.save_state(checkpoint)
    finally:
        bridge.dispose()

    marker.unlink()
    resumed, bridge = build("resumed")
    try:
        resumed.load_state(checkpoint)
        assert not resumed.results[str(paths[0])].failed_modules
        assert all(resumed.results[str(path)].failed_modules for path in paths[1:])
        resumed.start()
        resumed.process_samples(inputs(), batch_size=3)
        resumed.stop()
    finally:
        bridge.dispose()

    assert list(resumed.results) == list(uninterrupted.results)
    for path in resumed.results:
        assert resumed.results[path].model_dump() == uninterrupted.results[path].model_dump()
    assert resumed.stats.model_dump() == uninterrupted.stats.model_dump()
    log = (tmp_path / "resumed" / "worker.log").read_text(encoding="utf-8")
    assert "crash probe processed done" not in log
    for path in paths[1:]:
        assert log.count(f"crash probe processed {path.stem}") == 1


def test_worker_config_rejects_unsupported_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    module.config["callback"] = lambda: None
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    with pytest.raises(TypeError, match="config.callback contains unsupported function"):
        bridge.start()


def test_attach_uses_dependency_spec_and_sets_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    module._global_test_mode = False
    module.config.pop("_ayase_managed_worker")
    module.config["models_dir"] = str(tmp_path / "models")
    dependency = SimpleNamespace(
        requirements=("backend-package==1.0",),
        python_version="3.10.15",
        pip_options=("--no-index",),
        source_roots=(),
    )
    observed = {}

    def fake_ensure(name, requirements, models_dir, **kwargs):
        observed.update(name=name, requirements=requirements, models_dir=models_dir, kwargs=kwargs)
        return Path(sys.executable)

    class FakeBridge:
        def __init__(self, target, interpreter, runtime_root):
            self.target = target

        def start(self):
            return None

        def dispose(self):
            return None

    monkeypatch.setattr("ayase.managed_module._dependency_for", lambda name: dependency)
    monkeypatch.setattr("ayase.managed_module.ensure_managed_environment", fake_ensure)
    monkeypatch.setattr("ayase.managed_module.ManagedModuleBridge", FakeBridge)

    assert attach_managed_backend(module) is True
    assert observed["kwargs"]["python_version"] == "3.10.15"
    assert observed["kwargs"]["pip_options"][:2] == (
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu124",
    )
    assert any(item.startswith("pydantic") for item in observed["requirements"])
    assert "backend-package==1.0" in observed["requirements"]
    assert module._backend == "managed:unknown"
    assert module._mounted is True


def test_platform_unsupported_dependency_falls_back_without_provisioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    module.config.pop("_ayase_managed_worker")
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    module._global_test_mode = False
    dependency = SimpleNamespace(
        config_conditions=(),
        unsupported_reason=None,
        unsupported_platforms=((sys.platform, "not available here"),),
    )
    monkeypatch.setattr("ayase.managed_module._dependency_for", lambda name: dependency)
    monkeypatch.setattr(
        "ayase.managed_module.ensure_managed_environment",
        lambda *args, **kwargs: pytest.fail("unsupported platform must use host fallback"),
    )
    assert attach_managed_backend(module) is False


@pytest.mark.skipif(os.name != "nt", reason="Windows conda DLL layout")
def test_native_worker_environment_prepends_conda_dll_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _tiny_module(tmp_path, monkeypatch)
    prefix = tmp_path / "conda"
    (prefix / "conda-meta").mkdir(parents=True)
    interpreter = prefix / "python.exe"

    environment = _worker_environment(module, interpreter)

    assert environment["CONDA_PREFIX"] == str(prefix)
    path_entries = environment["PATH"].split(os.pathsep)
    assert path_entries[:3] == [
        str(prefix / "Library" / "bin"),
        str(prefix / "Scripts"),
        str(prefix),
    ]


def test_stateless_worker_releases_samples_and_skips_empty_post_process(tmp_path, monkeypatch):
    from ayase.models import QualityMetrics
    from ayase.pipeline import PipelineModule

    name = f"stateless_{abs(hash(str(tmp_path)))}"
    source = tmp_path / f"{name}.py"
    source.write_text(
        "from ayase.pipeline import PipelineModule\n"
        "class Stateless(PipelineModule):\n"
        "    def process(self, sample):\n"
        "        sample.metadata['ok'] = True\n"
        "        return sample\n"
        "    def on_dispose(self):\n"
        "        self.pipeline.add_dataset_metric('fvd', 0.0)\n"
        "        super().on_dispose()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    module = importlib.import_module(name).Stateless(
        {"models_dir": str(tmp_path), "profile_resources": True}
    )
    pipeline = Pipeline([module])
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    bridge.start()
    module._mounted = True
    try:
        pipeline.start()
        outputs = pipeline.process_samples(
            [
                Sample(
                    path=tmp_path / f"{i}.png",
                    is_video=False,
                    quality_metrics=QualityMetrics(technical_score=0.5),
                )
                for i in range(50)
            ],
            batch_size=10,
        )
        assert all(s.metadata.get("ok") for s in outputs)
        assert module.post_process.__func__ is PipelineModule.post_process
        assert bridge.request("retained", {})["tokens"] == []
    finally:
        pipeline.stop()
    status = pipeline.get_run_status()
    assert status["complete"] and pipeline.stats.fvd == 0.0
    profile = status["profile"]
    assert "unnamed_module" in profile["workers"]
    assert profile["operations"]["rpc.unnamed_module.process_batch"]["calls"] == 5
    assert "rpc.unnamed_module.post_process" not in profile["operations"]


def test_remote_disposal_failure_marks_run_and_releases_worker(tmp_path, monkeypatch):
    module = _tiny_module(tmp_path, monkeypatch)
    module.config.update(update_on_dispose=True, fail_on_dispose=True)
    pipeline = Pipeline([module])
    bridge = ManagedModuleBridge(module, Path(sys.executable), tmp_path / "runtime")
    bridge.start()
    module._mounted = True
    process = bridge._process
    try:
        pipeline.start()
        sample = pipeline.process_sample(Sample(path=tmp_path / "one.png", is_video=False))
    finally:
        pipeline.stop()
    assert process.poll() is not None
    assert not pipeline.get_run_status()["complete"]
    assert module.name in sample.failed_modules
    assert "deferred score failed" in pipeline.module_failures[module.name]
    assert "disposed" not in sample.metadata
    assert pipeline.stats.fvd == 7.5
