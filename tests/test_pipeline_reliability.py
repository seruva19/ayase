"""Cross-module execution, caching and lifecycle regression tests."""

import sys
from pathlib import Path

import pytest

from ayase.base_modules import BatchMetricModule
from ayase.models import Sample
from ayase.pipeline import Pipeline, PipelineModule


def media(path, **kwargs):
    return Sample(path=path, is_video=True, **kwargs)


class Observer(PipelineModule):
    name = "reliability_observer"
    stage_safe = True

    def process(self, sample):
        sample.metadata["seen"] = True
        return sample


class Counter(BatchMetricModule):
    name = "reliability_counter"
    stage_accumulator_safe = True

    def extract_features(self, sample):
        return sample.path

    def compute_distribution_metric(self, features, reference_features=None):
        self.count = len(features)


@pytest.mark.parametrize("mode", ["sample_first", "staged"])
@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("size", [1, 2, 4])
def test_accumulator_counts_each_path_once(mode, cache, size):
    counter = Counter({"cache_enabled": cache})
    p = Pipeline([counter], execution_mode=mode)
    p.start()
    results = p.process_samples([media(x) for x in "aaba"], batch_size=size)
    assert results[0] is results[1] is results[3]
    with pytest.raises(ValueError, match="Conflicting"):
        p.process_sample(media("a", edit_instruction="different"))
    p.stop()
    assert p.stats.total_samples == counter.count == 2


@pytest.mark.parametrize("field", ["reference_mask_path", "style_reference_path"])
def test_auxiliary_media_in_cache_and_resume(tmp_path, field):
    p = Pipeline([Observer()])
    p.start()
    source = tmp_path / "source"
    source.touch()
    first, second = tmp_path / "first", tmp_path / "second"
    first.touch()
    second.touch()
    p.process_sample(media(source, **{field: first}))
    assert getattr(p.process_sample(media(source, **{field: second})), field) == second
    p.stop()
    p.save_state(tmp_path / "cache.json")
    second.write_bytes(b"changed")
    restored = Pipeline([Observer()])
    restored.load_state(tmp_path / "cache.json")
    assert not restored.results


def test_checkpoint_policy_and_hook_changes(tmp_path):
    class Adapted(Observer):
        name = "reliability_adapted"
        provenance = "adapted"

    path = tmp_path / "media"
    path.touch()
    saved = tmp_path / "cache.json"
    p = Pipeline([Adapted()])
    p.start()
    p.process_sample(media(path))
    p.stop()
    p.save_state(saved)
    allowed = Pipeline([Adapted()], allow_provenance=["adapted"])
    allowed.load_state(saved)
    assert not allowed.results
    allowed.start()
    assert allowed.process_sample(media(path)).metadata["seen"]
    allowed.stop()
    allowed.save_state(saved)
    allowed.load_state(saved)
    assert allowed.results
    allowed.add_hook(Adapted.name, before=lambda sample: sample)
    assert not allowed.results
    allowed.start()
    allowed.process_sample(media(path))
    allowed.stop()
    allowed.save_state(saved)
    for with_hook in (False, True):
        new = Pipeline([Adapted()], allow_provenance=["adapted"])
        if with_hook:
            new.add_hook(Adapted.name, before=lambda sample: sample)
        new.load_state(saved)
        assert not new.results


@pytest.mark.parametrize("size", [1, 2])
def test_unavailable_module_is_disposed_without_processing(size):
    class External(Observer):
        name = f"reliability_external_{size}"
        requires_external_backend = True
        disposed = 0

        def on_dispose(self):
            self.disposed += 1
            self.pipeline.add_dataset_metric("fvd", 1.0)
            super().on_dispose()

    module = External()
    p = Pipeline([module])
    for n in (1, 2):
        p.start()
        outputs = p.process_samples([media("a"), media("b")], batch_size=size)
        p.stop()
        assert all(not x.metadata for x in outputs)
        assert module.disposed == n and not module._mounted
        assert p.stats.fvd is None


@pytest.mark.parametrize("where", ["mount", "post"])
def test_interrupted_lifecycle_releases_resources(where):
    class Interrupted(PipelineModule):
        def process(self, sample):
            return sample

        def on_mount(self):
            super().on_mount()
            if where == "mount":
                raise KeyboardInterrupt

        def post_process(self, samples):
            raise KeyboardInterrupt

    p = Pipeline([Observer(), Interrupted()])
    with pytest.raises(KeyboardInterrupt):
        p.start()
        p.stop()
    assert all(not m._mounted for m in p.modules)


def test_setup_timeout_releases_lock_and_allows_retry(monkeypatch, tmp_path):
    from ayase.managed_runtime import _run_logged, _SetupLock

    lock = tmp_path / "setup.lock"
    log = tmp_path / "output.log"
    monkeypatch.setenv("AYASE_SETUP_TIMEOUT", "0.2")
    with pytest.raises(TimeoutError, match="timed out"):
        with _SetupLock(lock):
            _run_logged([sys.executable, "-c", "import time; time.sleep(20)"], log)
    assert not lock.exists()
    monkeypatch.setenv("AYASE_SETUP_TIMEOUT", "10")
    with _SetupLock(lock):
        assert _run_logged([sys.executable, "-c", "print('done')"], log) == 0
    assert "done" in log.read_text()


def test_decode_deadline_terminates_process_and_does_not_retry_in_process(monkeypatch, tmp_path):
    import subprocess
    from ayase import image
    from ayase._decode import DecodeError
    from ayase.runtime import pipeline_context

    children = []
    actual = subprocess.Popen

    def stalled(command, **kwargs):
        process = actual([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", stalled)
    monkeypatch.setattr(image, "_sample_frames_uncached", lambda *a, **k: pytest.fail("retry"))
    pipeline = Pipeline([Observer({"video_decode_timeout": 0.2})])
    pipeline.start()
    try:
        with pipeline_context(pipeline), pytest.raises(DecodeError, match="timed out"):
            image.sample_frames(tmp_path / "hang.mp4", 2)
        assert len(children) == 1 and children[0].poll() is not None
    finally:
        pipeline.stop()


def test_isolated_decode_matches_shared_cache_and_prefetch(tmp_path):
    import cv2
    import numpy as np

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for i in range(7):
            writer.write(np.full((24, 32, 3), (10 * i, 12, 150), dtype=np.uint8))
    finally:
        writer.release()

    class Reader(PipelineModule):
        def frame_prefetch_limits(self):
            return (3, None)

        def process(self, sample):
            self.frames = self.pipeline.sample_frames(path, 3)
            self.middle = self.pipeline.load_representative_frame(path, "gray")
            return sample

    expected = Pipeline([]).sample_frames(path, 3)
    assert len(expected) == 3
    for workers in (0, 1):
        reader = Reader({"prefetch_workers": workers} if workers else {"video_decode_timeout": 15})
        pipeline = Pipeline([reader])
        assert pipeline.video_decode_timeout == (120 if workers else 15)
        pipeline.start()
        try:
            pipeline.process_samples([media(path)])
        finally:
            pipeline.stop()
        assert pipeline.get_run_status()["complete"]
        np.testing.assert_array_equal(reader.frames, expected)
        np.testing.assert_array_equal(reader.middle, cv2.cvtColor(expected[1], cv2.COLOR_RGB2GRAY))
        assert not reader.frames[0].flags.writeable
        assert pipeline._decoder is None


def test_staged_checkpoint_only_serializes_new_samples(tmp_path, monkeypatch):
    import json
    from ayase._reporting import CheckpointJournal
    from ayase.cli import _run_pipeline

    pipeline = Pipeline([Observer({"staged_cohort_size": 2})], execution_mode="staged")
    output = tmp_path / "out.json"
    journal = CheckpointJournal(pipeline, output)
    serialized = []
    original = pipeline.dump_sample

    def dump(sample):
        serialized.append(str(sample.path))
        return original(sample)

    monkeypatch.setattr(pipeline, "dump_sample", dump)

    def inputs():
        for i in range(5):
            if i == 2:
                assert journal.path.is_file()
                assert len(pipeline.results) == 2
            yield media(str(i))

    _run_pipeline(pipeline, inputs(), checkpoint_every=2, checkpoint_fn=journal)
    assert serialized == list("01234")
    records = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [r["processed"] for r in records if "processed" in r] == [2, 4, 5]
    from typer.testing import CliRunner
    from ayase.cli import app

    with journal.path.open("ab") as stream:
        stream.write(b'{"key":"0","sample":{}}\n{"key":"incomplete')
    recovered = tmp_path / "recovered.json"
    result = CliRunner().invoke(app, ["recover", str(journal.path), "-o", str(recovered)])
    assert result.exit_code == 0, result.output
    partial = json.loads(recovered.read_text())
    assert not partial["run_status"]["complete"]
    assert [s["path"] for s in partial["samples"]] == list("01234")
    output.write_text("previous")
    monkeypatch.setattr(pipeline, "dump_sample", lambda sample: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pipeline.export_report(output)
    assert output.read_text() == "previous"
    assert journal.path.is_file()
    monkeypatch.setattr(pipeline, "dump_sample", original)
    pipeline.export_report(output)
    journal.finish(pipeline)
    assert not journal.path.exists()
    assert json.loads(output.read_text())["run_status"]["execution_mode"] == "staged"


def test_cli_strict_exports_failure_status(tmp_path, monkeypatch):
    import json
    from typer.testing import CliRunner
    from ayase import cli

    class Broken(PipelineModule):
        def process(self, sample):
            raise RuntimeError("synthetic failure")

    path = tmp_path / "input.png"
    path.touch()
    output = tmp_path / "out.json"
    monkeypatch.setattr(cli, "_parse_pipeline_str", lambda *a: [Broken()])
    monkeypatch.setattr(cli, "_export_artifacts", lambda *a: None)
    result = CliRunner().invoke(
        cli.app,
        [
            "run",
            str(path),
            "-p",
            "broken",
            "-o",
            str(output),
            "--strict",
            "--checkpoint-every",
            "1",
        ],
    )
    assert result.exit_code == 2, result.output
    assert not json.loads(output.read_text())["run_status"]["complete"]
    assert not list(tmp_path.glob("*.partial.jsonl"))


def test_scanner_streams_ordered_sidecars_in_parallel(tmp_path, monkeypatch):
    from threading import Barrier, get_ident
    from ayase.scanner import DatasetScanner

    for name in ("b", "a"):
        (tmp_path / f"{name}.mp4").touch()
        (tmp_path / f"{name}.txt").write_text(name)
    nested = tmp_path / "c"
    nested.mkdir()
    (nested / "a.mp4").touch()
    reader = DatasetScanner(tmp_path, parallel_jobs=2)
    barrier = Barrier(2)
    threads = set()
    load = reader._load_caption

    def parallel(path):
        threads.add(get_ident())
        barrier.wait(5)
        return load(path)

    monkeypatch.setattr(reader, "_load_caption", parallel)
    results = list(reader.scan())
    assert len(threads) == 2
    assert [s.path for s in results] == sorted(tmp_path.rglob("*.mp4"))
    assert [s.caption.text if s.caption else None for s in results] == ["a", "b", None]


def test_cpu_stage_and_resource_profile_match_sample_first(tmp_path):
    import cv2
    import numpy as np
    from ayase.modules.metadata import MetadataModule
    from ayase.modules.exposure import ExposureModule
    from ayase.modules.flicker_detection import FlickerDetectionModule
    from ayase.modules.color_consistency import ColorConsistencyModule
    from ayase.modules.tonal_dynamic_range import TonalDynamicRangeModule
    from ayase.modules.uiqm import UIQMModule
    from ayase.modules.uciqe import UCIQEModule

    paths = [tmp_path / f"{i}.png" for i in range(3)]
    for i, path in enumerate(paths):
        assert cv2.imwrite(
            str(path), np.random.default_rng(i).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        )

    def run(mode):
        modules = [
            cls({"staged_cohort_size": 2, "profile_resources": True})
            for cls in (
                MetadataModule,
                ExposureModule,
                FlickerDetectionModule,
                ColorConsistencyModule,
                TonalDynamicRangeModule,
                UIQMModule,
                UCIQEModule,
            )
        ]
        pipeline = Pipeline(modules, allow_provenance=["own", "adapted"], execution_mode=mode)
        pipeline.start()
        pipeline.process_samples([Sample(path=path, is_video=False) for path in paths])
        pipeline.stop()
        status = pipeline.get_run_status()
        assert status["complete"], status
        assert status["execution_mode"] == mode
        profile = status["profile"]
        assert profile["operations"]["mount"]["calls"] == (2 if mode == "staged" else 1)
        assert profile["operations"]["finalize"]["calls"] == 1
        assert profile["operations"]["dispose"]["calls"] >= 1
        assert profile["process"]["peak_rss_bytes"] > 0
        assert profile["modules"][modules[0].name]["calls"] == 3
        return [pipeline.dump_sample(sample) for sample in pipeline.results.values()]

    assert run("staged") == run("sample_first")


@pytest.mark.parametrize("size", [1, 2])
def test_decode_error_marks_sample_even_if_caught_by_module(monkeypatch, size):
    from ayase._decode import DecodeError, Decoder

    class Reader(PipelineModule):
        def process(self, sample):
            try:
                self.pipeline.sample_frames(sample.path)
            except Exception:
                pass
            return sample

    def read(self, cache, path, *args):
        if path.name == "bad.mp4":
            raise DecodeError("deadline")
        return []

    monkeypatch.setattr(Decoder, "read", read)
    pipeline = Pipeline([Reader({"video_decode_timeout": 10})])
    pipeline.start()
    bad, good = pipeline.process_samples([media("bad.mp4"), media("good.mp4")], batch_size=size)
    pipeline.stop()
    assert bad.failed_modules and not good.failed_modules
    assert not pipeline.get_run_status()["complete"]


def test_close_cancels_running_prefetch_process(monkeypatch):
    from threading import Event
    import subprocess
    from time import monotonic

    started = Event()
    children = []
    actual = subprocess.Popen

    def stalled(command, **kwargs):
        process = actual([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)
        children.append(process)
        started.set()
        return process

    class Reader(PipelineModule):
        def frame_prefetch_limits(self):
            return (3,)

        def process(self, sample):
            return sample

    monkeypatch.setattr(subprocess, "Popen", stalled)
    pipeline = Pipeline([Reader({"prefetch_workers": 1})])
    pipeline.start()
    batches = iter(
        pipeline.iter_processed_batches(
            [Sample(path=Path("first.png"), is_video=False), media("stalled.mp4")]
        )
    )
    try:
        assert next(batches)[0].path.name == "first.png"
        assert started.wait(5)
        before = monotonic()
        batches.close()
        assert monotonic() - before < 5
        assert children[0].poll() is not None
    finally:
        pipeline.stop()
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
