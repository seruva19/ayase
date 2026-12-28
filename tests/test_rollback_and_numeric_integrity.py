"""Position-level failure isolation and finite public results."""

import json
import sys

import pytest

from ayase.managed_module import ManagedModuleBridge
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import Pipeline, PipelineModule


def rows(root, seed=True):
    items = []
    for stem in ("bad", "good"):
        path = root / (stem + ".bmp")
        path.touch()
        items.append(Sample(path=path, is_video=False))
    if seed:
        items[0].quality_metrics = QualityMetrics(
            motion_score=3,
            metric_provenance={"motion_score": "own"},
            metric_backends={"integrity_probe": "old"},
        )
    return items


def strict(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)


class FailureProbe(PipelineModule):
    name = "integrity_probe"
    provenance = {"motion_score": "published"}
    metric_groups = {"motion_score": "motion"}
    stage_safe = True
    stage_group = "cpu"
    _backend = "new"

    def process(self, sample):
        qm = sample.quality_metrics = sample.quality_metrics or QualityMetrics()
        qm.motion_score = 1.0
        if sample.path.stem == "bad":
            sample.metadata["leak"] = True
            qm.motion_score = 99.0
            qm.metric_backends[self.name] = "partial"
            failure = self.config["failure"]
            if failure == "raise":
                raise ValueError("deliberate")
            if failure == "return":
                return None
            qm.motion_score = float(failure)
        return sample


@pytest.mark.parametrize("mode", ["sample_first", "staged"])
@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("seed", [True, False])
@pytest.mark.parametrize("failure", ["raise", "return", "nan", "inf", "-inf"])
def test_failed_write(tmp_path, mode, size, seed, failure):
    module = FailureProbe({"failure": failure})
    assert module.test_mode
    p = Pipeline([module], execution_mode=mode)
    p.start()
    bad, good = p.process_samples(rows(tmp_path, seed), batch_size=size)
    p.stop()
    status = p.get_run_status()
    assert status["execution_mode"] == mode
    assert not status["complete"]
    assert bad.failed_modules == [module.name] and not good.failed_modules
    assert len([i for i in bad.validation_issues if i.issue_type == "module_error"]) == 1
    assert "leak" not in bad.metadata
    qm = bad.quality_metrics
    if seed:
        assert qm.motion_score == 3
        assert qm.metric_provenance.get("motion_score") == "own"
        assert qm.metric_backends.get(module.name) == "old"
    else:
        assert qm is None
    assert good.quality_metrics.motion_score == 1
    assert p.stats.avg_motion_score == (2 if seed else 1)
    if failure not in ("raise", "return"):
        assert status["non_finite_count"] == 1
    p.export_report(tmp_path / "report.json")
    assert strict(tmp_path / "report.json")["stats"]["avg_motion_score"] == p.stats.avg_motion_score


@pytest.mark.parametrize("failure", ["flag", "short", "type", "swap", "replace", "path"])
def test_custom_batch(tmp_path, failure):
    class Custom(FailureProbe):
        name = "integrity_batch_" + failure

        def process_batch(self, samples):
            for item in samples:
                qm = item.quality_metrics = item.quality_metrics or QualityMetrics()
                qm.motion_score = (qm.motion_score or 0) + 1
            if failure == "flag":
                samples[0].failed_modules.append(self.name)
            elif failure == "short":
                samples.pop()
            elif failure == "type":
                samples[1] = None
            elif failure == "swap":
                samples.reverse()
            elif failure == "replace":
                samples[1] = samples[0].model_copy(deep=True)
            else:
                samples[0].path = samples[1].path
            return samples

    p = Pipeline([Custom()])
    p.start()
    bad, good = p.process_samples(rows(tmp_path), batch_size=2)
    p.stop()
    assert bad.path.stem == "bad" and bad.quality_metrics.motion_score == 3
    assert bad.failed_modules and bad.validation_issues
    assert bool(good.failed_modules) == (failure != "flag")
    if failure == "flag":
        assert good.quality_metrics.motion_score == 1
    else:
        assert good.quality_metrics is None
    assert p.stats.avg_motion_score == (2 if failure == "flag" else 3)


@pytest.mark.parametrize("failure", ["error", "flag", "nan", "malformed"])
def test_worker(tmp_path, monkeypatch, failure):
    bridge = ManagedModuleBridge(FailureProbe(), sys.executable, tmp_path)
    items = rows(tmp_path)
    docs = [item.model_dump() for item in items]
    docs[0]["quality_metrics"]["motion_score"] = float("nan") if failure == "nan" else 99
    docs[1]["quality_metrics"] = {"motion_score": 1}
    reply = {"samples": docs}
    if failure == "flag":
        docs[0]["failed_modules"] = [bridge.module.name]
    elif failure == "error":
        reply.update(ok=False, error="worker failed")
    elif failure == "malformed":
        docs[1] = {}
    monkeypatch.setattr(bridge, "request", lambda *_: reply)
    bad, good = bridge.process_batch(items)
    assert bad.quality_metrics.motion_score == 3 and bad.failed_modules
    assert bad.validation_issues
    if failure in ("flag", "nan"):
        assert good.quality_metrics.motion_score == 1 and not good.failed_modules
    else:
        assert good.failed_modules


@pytest.mark.parametrize("replace", [False, True])
def test_hook(tmp_path, replace):
    def after(item):
        if replace:
            item = item.model_copy(deep=True)
        item.quality_metrics.motion_score = float("inf")
        return item

    module = FailureProbe({"failure": "2"})
    p = Pipeline([module])
    p.add_hook(module.name, after=after)
    p.start()
    item = p.process_sample(rows(tmp_path)[0])
    p.stop()
    assert item.failed_modules and item.quality_metrics.motion_score == 2
    assert item.quality_metrics.metric_provenance == {"motion_score": "published"}
    assert p.stats.avg_motion_score == 2


@pytest.mark.parametrize("phase", ["post_process", "on_dispose"])
def test_finalizer(tmp_path, phase):
    class Late(FailureProbe):
        name = "integrity_late_" + phase

        def process(self, sample):
            self.item = sample
            return sample

        def write(self, *args):
            self.item.quality_metrics.crave_branch_scores = {"non_finite": [float("nan")]}
            self.pipeline.stats.chd_metadata = {"nested": [(float("-inf"),)]}
            self.pipeline.add_dataset_metric("fvd", float("inf"))

    setattr(Late, phase, Late.write)
    p = Pipeline([Late()])
    p.start()
    p.stats.fvd = 4
    item = p.process_sample(rows(tmp_path)[0])
    p.stop()
    assert item.failed_modules and item.quality_metrics.crave_branch_scores is None
    assert p.stats.fvd == 4 and p.stats.chd_metadata is None
    assert p.get_run_status()["non_finite_count"] == 3
    item.metadata["late"] = [float("nan")]
    p.stats.chd_metadata = {"external": (float("inf"),)}
    p.export_report(tmp_path / "report.json")
    p.save_state(tmp_path / "state.json")
    for name in ("report", "state"):
        assert strict(tmp_path / (name + ".json"))["stats"]["chd_metadata"]["external"] == [None]


def test_zero_missing_and_exact_match(tmp_path):
    import cv2
    import numpy as np
    from ayase.modules.erp_psnr import SphericalPSNRModule

    first, second = rows(tmp_path)
    first.quality_metrics.motion_score = 0.0
    assert cv2.imwrite(str(first.path), np.zeros((8, 8), dtype=np.uint8))
    first.reference_path = first.path
    p = Pipeline([SphericalPSNRModule()], allow_provenance=["own", "adapted"])
    p.start()
    p.process_samples([first, second])
    p.stop()
    assert p.stats.avg_motion_score == 0.0
    assert first.metadata["metric_status"]["psnr_sphw"] == "exact_match"
    assert first.quality_metrics.psnr_sphw is None
    assert second.metadata["metric_status"]["psnr_sphw"] == "not_applicable"
    p.export_report(tmp_path / "report.json")
    assert strict(tmp_path / "report.json")["run_status"]["complete"]


def test_default_batch_direct(tmp_path):
    module = FailureProbe({"failure": "raise"})
    bad, good = module.process_batch(rows(tmp_path))
    assert bad.quality_metrics.motion_score == 3 and not bad.metadata
    assert bad.failed_modules == [module.name]
    assert good.quality_metrics.motion_score == 1 and not good.failed_modules


def test_retry_same_object(tmp_path):
    module = FailureProbe({"failure": "raise"})
    p = Pipeline([module])
    p.start()
    item, good = p.process_samples(rows(tmp_path), batch_size=2)
    assert p.stats.avg_motion_score == 2
    module.config["failure"] = "5"
    result = p.process_sample(item)
    assert p.stats.total_samples == 2 and p.stats.avg_motion_score == 3
    assert not result.failed_modules and not result.validation_issues
    p.stop()
    assert p.stats.avg_motion_score == 3 and p.get_run_status()["complete"]


def test_managed_wire_preserves_numeric_error(tmp_path, monkeypatch):
    from io import BytesIO
    from ayase._managed_protocol import dump_sample, read_message, write_message

    item, _ = rows(tmp_path)
    partial = item.model_copy(deep=True)
    partial.quality_metrics.motion_score = float("-inf")
    stream = BytesIO()
    write_message(stream, {"sample": dump_sample(partial)})
    stream.seek(0)
    bridge = ManagedModuleBridge(FailureProbe(), sys.executable, tmp_path)
    monkeypatch.setattr(bridge, "request", lambda *_: read_message(stream))
    assert bridge.process(item) is item
    assert item.quality_metrics.motion_score == 3
    assert item.validation_issues[-1].details["non_finite_count"] == 1


def test_partial_checkpoint(tmp_path):
    from ayase._reporting import CheckpointJournal, recover_report

    p = Pipeline([])
    p.start()
    journal = CheckpointJournal(p, tmp_path / "out.json")
    item = rows(tmp_path)[0]
    item.quality_metrics.motion_score = float("nan")
    p.process_sample(item)
    p.stats.chd_metadata = {"non_finite": [float("inf")]}
    journal(p, 1)
    assert recover_report(journal.path, tmp_path / "partial.json") == 1
    doc = strict(tmp_path / "partial.json")
    assert doc["stats"]["avg_motion_score"] is None
    assert doc["samples"][0]["quality_metrics"]["metric_provenance"] == {}
    assert p.get_run_status()["non_finite_count"] == 1
    p.stop()


def test_failed_finalizer_restores_previous_values(tmp_path):
    class Broken(FailureProbe):
        name = "integrity_broken_finalizer"

        def process(self, item):
            return item

        def post_process(self, samples):
            self.pipeline.stats.fvd = 99
            samples[0].quality_metrics.motion_score = 99
            samples[0].metadata["partial"] = True
            raise ValueError("late error")

    p = Pipeline([Broken()])
    p.start()
    p.stats.fvd = 4
    item = p.process_sample(rows(tmp_path)[0])
    p.stop()
    assert p.stats.avg_motion_score == 3 and p.stats.fvd == 4
    assert not item.metadata and item.failed_modules
    assert len(item.validation_issues) == 1


def test_worker_loop_isolates_failed_position(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    from ayase import _managed_module_worker as worker
    from ayase._managed_protocol import read_message, write_message

    monkeypatch.setattr(worker, "_resolve_class", lambda *_: FailureProbe)
    items = rows(tmp_path)
    bridge = ManagedModuleBridge(FailureProbe(), sys.executable, tmp_path)
    requests, replies = BytesIO(), BytesIO()
    write_message(requests, {"operation": "mount", "payload": {"config": {"failure": "nan"}}})
    write_message(
        requests,
        {
            "operation": "process_batch",
            "payload": {"records": [bridge._record(item) for item in items]},
        },
    )
    requests.seek(0)
    assert worker._serve(SimpleNamespace(module="", qualname=""), requests, replies) == 0
    replies.seek(0)
    assert read_message(replies)["ok"]
    reply = read_message(replies)
    assert reply["ok"]
    bad, good = bridge._apply_reply(items, reply["result"])
    assert bad.failed_modules and bad.quality_metrics.motion_score == 3
    assert bad.validation_issues[-1].details["non_finite_count"] == 1
    assert good.quality_metrics.motion_score == 1 and not good.failed_modules


def test_dataset_writes_during_process(tmp_path):
    class Writer(FailureProbe):
        name = "integrity_stats_writer"

        def process(self, item):
            if item.path.stem == "bad":
                self.pipeline.stats.fvd = 99
                raise RuntimeError("partial dataset write")
            self.pipeline.stats.fvd = float("nan")
            return item

    p = Pipeline([Writer()])
    p.start()
    p.stats.fvd = 4
    p.process_samples(rows(tmp_path), batch_size=2)
    assert p.stats.fvd == 4
    assert p.get_run_status()["non_finite_count"] == 1
    p.stop()
    assert p.stats.fvd == 4


def test_invalid_dataset_checkpoint_requires_replay(tmp_path):
    class DatasetWriter(FailureProbe):
        name = "integrity_checkpoint_writer"

        def process(self, item):
            self.pipeline.add_dataset_metric("fvd", float("nan"))
            return item

    p = Pipeline([DatasetWriter()])
    p.start()
    p.process_sample(rows(tmp_path)[0])
    p.stop()
    p.save_state(tmp_path / "state.json")
    restored = Pipeline([DatasetWriter()])
    restored.load_state(tmp_path / "state.json")
    assert not restored.get_run_status()["complete"]
    assert restored.get_run_status()["non_finite_count"] == 1
    restored.start()
    assert not restored.results
    restored.process_sample(rows(tmp_path)[0])
    restored.stop()
    assert restored.get_run_status()["non_finite_count"] == 1


@pytest.mark.parametrize("failure", ["raise", "nan", "decode"])
def test_failed_feature_batch_is_atomic(tmp_path, failure):
    from ayase.modules.vendi import VendiModule

    class Accumulator(VendiModule):
        name = "batch_rollback_probe_" + failure

        def process_batch(self, items):
            self._feature_cache.extend([2, 3])
            self._reference_cache.extend([4, 5])
            self._processed_count += 2
            items[1].quality_metrics = QualityMetrics(motion_score=8)
            if failure == "raise":
                raise ValueError("partial")
            if failure == "decode":
                self.pipeline._decode_errors[items[0].path] = "DecodeError"
            else:
                items[0].quality_metrics.motion_score = float("nan")
            return items

    module = Accumulator()
    p = Pipeline([module])
    module.pipeline = p
    module._feature_cache.append(1)
    module._processed_count = 7
    batch = p._process_module_batch(module, rows(tmp_path))
    assert all(module.name in item.failed_modules for item in batch)
    assert batch[1].quality_metrics is None
    assert module._feature_cache == [1] and not module._reference_cache
    assert module._processed_count == 7


def test_finalizer_restores_dataset_lineage(tmp_path):
    class Late(FailureProbe):
        name = "late_lineage_probe"

        def process(self, item):
            return item

        def post_process(self, samples):
            self.pipeline.add_dataset_metric("fvd", 99)
            self.pipeline.add_dataset_metric("kvd", float("nan"))
            samples[0].quality_metrics.motion_score = float("nan")

    p = Pipeline([Late()], required_dataset_fields=["fvd"])
    p.start()
    p.process_sample(rows(tmp_path)[0])
    p.stats.fvd = 4
    p._dataset_writers["fvd"] = "previous"
    p._dataset_backends["fvd"] = ("old", "1")
    p.stop()
    assert p.stats.fvd == 4 and p._dataset_writers == {"fvd": "previous"}
    assert p._dataset_backends == {"fvd": ("old", "1")}
    assert p._invalid_dataset_values == 1


def test_empty_metrics_survive_failed_attempt(tmp_path):
    item = rows(tmp_path, seed=False)[0]
    item.quality_metrics = QualityMetrics()
    FailureProbe({"failure": "raise"}).process_batch([item])
    assert item.quality_metrics == QualityMetrics()


@pytest.mark.parametrize("failure", ["raise", "nan", "flag"])
def test_worker_rolls_back_retained_batch(tmp_path, monkeypatch, failure):
    from io import BytesIO
    from types import SimpleNamespace
    from ayase import _managed_module_worker as worker
    from ayase._managed_protocol import read_message, write_message

    retained = []

    class Custom(FailureProbe):
        name = "managed_batch_rollback_" + failure

        def process_batch(self, items):
            retained.extend(items)
            self.pipeline.add_dataset_metric("fvd", float("nan"))
            items[0].metadata["leak"] = True
            if failure == "raise":
                raise ValueError("partial")
            if failure == "flag":
                items[0].failed_modules.append(self.name)
            else:
                items[0].quality_metrics.motion_score = float("nan")
            return items

    monkeypatch.setattr(worker, "_resolve_class", lambda *_: Custom)
    items = rows(tmp_path)
    bridge = ManagedModuleBridge(Custom(), sys.executable, tmp_path)
    bridge.module.pipeline = pipeline = Pipeline([bridge.module])
    requests, replies = BytesIO(), BytesIO()
    write_message(requests, {"operation": "mount", "payload": {"config": {}}})
    records = [bridge._record(item) for item in items]
    write_message(requests, {"operation": "process_batch", "payload": {"records": records}})
    requests.seek(0)
    worker._serve(SimpleNamespace(module="", qualname=""), requests, replies)
    replies.seek(0)
    assert read_message(replies)["ok"]
    result = read_message(replies)["result"]
    assert retained[0].quality_metrics.motion_score == 3 and not retained[0].metadata
    result["dataset_metrics"] = {"fvd": 12}
    bridge._apply_reply(items, result)
    assert pipeline._invalid_dataset_values == 1 and pipeline.stats.fvd is None


def test_worker_stats_commit_after_write(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    from ayase import _managed_module_worker as worker
    from ayase._managed_protocol import read_message, write_message

    class Writer(FailureProbe):
        name = "managed_stats_commit"
        _backend = tmp_path

        def on_execute(self):
            self.pipeline.stats.fvd = 8

    def fail_once(stream, message):
        if message.get("result", {}).get("dataset_metrics", {}).get("fvd") == 8:
            monkeypatch.setattr(worker, "write_message", write_message)
            raise ValueError("transport")
        write_message(stream, message)

    monkeypatch.setattr(worker, "write_message", fail_once)
    monkeypatch.setattr(worker, "_resolve_class", lambda *_: Writer)
    requests, replies = BytesIO(), BytesIO()
    for operation in ("mount", "on_execute", "on_execute"):
        write_message(requests, {"operation": operation, "payload": {"config": {}}})
    requests.seek(0)
    worker._serve(SimpleNamespace(module="", qualname=""), requests, replies)
    replies.seek(0)
    assert read_message(replies)["result"]["backend"] == str(tmp_path)
    assert not read_message(replies)["ok"]
    assert read_message(replies)["result"]["dataset_metrics"]["fvd"] == 8
