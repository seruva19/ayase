"""Portable report attachments, integrity checks and checkpoint durability."""

import hashlib
import importlib.util
import json
import os
import shutil

import pytest

import ayase
from ayase._reporting import CheckpointJournal, read_report, recover_report
from ayase.models import Sample
from ayase.pipeline import Pipeline


def sidecar_api():
    assert importlib.util.find_spec("ayase.sidecar"), "G0.3 contract: ayase.sidecar missing"
    return importlib.import_module("ayase.sidecar")


def test_public_api():
    api = sidecar_api()
    assert api.SIDECAR_SCHEMA_VERSION == 1
    for name in (
        "SidecarRef",
        "SidecarRecord",
        "SidecarWriter",
        "SidecarReader",
        "verify_sidecars",
    ):
        assert getattr(ayase, name, None) is getattr(api, name)


PAYLOAD = {"windows": list(range(1024)), "masks": [[0, 1]], "label": "движение"}


def assert_compact(meta):
    encoded = json.dumps(meta)
    assert '"windows"' not in encoded and '"masks"' not in encoded
    assert len(encoded) < len(json.dumps(PAYLOAD["windows"]))


def attach(pipeline, i=0):
    sample = Sample(path=f"clip{i}.mp4", is_video=True, metadata={"candidate_id": str(i)})
    pipeline.record_sidecar(sample, "physics_iq", PAYLOAD, summary={"frames": 32}, coverage=2 / 3)
    assert "physics_iq" in sample.metadata["sidecar_refs"]
    assert_compact(sample.metadata)
    pipeline.process_sample(sample)
    return sample


def check(report, status="ok", total=1):
    api = sidecar_api()
    result = api.verify_sidecars(report)
    assert result["total"] == len(result["entries"]) == total
    assert result["ok"] is (status == "ok")
    for key, code in zip(
        ("valid", "missing", "corrupt"), ("ok", "missing_sidecar", "corrupt_sidecar")
    ):
        assert result[key] == (total if status == code else 0)
    for entry in result["entries"]:
        assert (entry["status"] if isinstance(entry, dict) else entry.status) == status


def read_one(report, status):
    api = sidecar_api()
    (row,) = read_report(report)["samples"]
    assert row["metadata"]["candidate_id"] == "0"
    ref = api.SidecarRef(**row["metadata"]["sidecar_refs"]["physics_iq"])
    result = api.SidecarReader.read(ref, report.parent)
    assert result.ref == ref and result.status == status
    if status == "ok":
        assert isinstance(result.record, api.SidecarRecord)
        assert result.record.payload == PAYLOAD
    else:
        assert result.record is None
    check(report, status)
    return ref


@pytest.mark.parametrize("compact", [True, False])
def test_append_and_move(tmp_path, compact):
    sidecar_api()
    root = tmp_path / "original"
    root.mkdir()
    report = root / "scores.json"
    pipe = Pipeline([], run_id="run")
    for i in range(2):
        attach(pipe, i)
    pipe.record_dataset_sidecar("aggregate", {"mean": 0.5})
    pipe.export_report(report, compact=compact)
    shutil.move(str(root), str(tmp_path / "moved"))
    report = tmp_path / "moved" / "scores.json"
    data = read_report(report)
    assert (
        data["run_status"]["sidecar_refs"]["aggregate"]["path"] == "scores.sidecars/aggregate.jsonl"
    )
    raw = (report.parent / "scores.sidecars/physics_iq.jsonl").read_bytes()
    canonical = json.dumps(PAYLOAD, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    offset = 0
    assert len(data["samples"]) == 2
    for i, row in enumerate(data["samples"]):
        meta = row["metadata"]
        assert_compact(meta)
        ref = meta["sidecar_refs"]["physics_iq"]
        assert ref["path"] == "scores.sidecars/physics_iq.jsonl"
        assert ref["coverage"] == pytest.approx(2 / 3) and ref["summary"] == {"frames": 32}
        assert ref["offset"] == offset and ref["length"] > 0
        line = raw[offset : offset + ref["length"]]
        assert line.endswith(b"\n") and line.count(b"\n") == 1
        record = json.loads(line)
        assert record["payload"] == PAYLOAD
        assert record["payload_sha256"] == ref["sha256"] == digest
        assert ref["candidate_id"] == str(i) and ref["run_id"] == "run"
        assert ref["schema_version"] == 1 and ref["method"] == "physics_iq"
        for key in ("run_id", "candidate_id", "sample_key", "schema_version", "method"):
            assert record[key] == ref[key]
        offset += ref["length"]
    assert offset == len(raw)
    check(report, total=3)
    (report.parent / "scores.sidecars/aggregate.jsonl").unlink()
    result = sidecar_api().verify_sidecars(report)
    assert not result["ok"] and result["valid"] == 2 and result["missing"] == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_strict_json(tmp_path, value):
    sidecar_api()
    pipe = Pipeline([], sidecar_dir=tmp_path)
    sample = attach(pipe)
    path = tmp_path / "physics_iq.jsonl"
    before = path.read_bytes()
    with pytest.raises(ValueError):
        pipe.record_sidecar(sample, "physics_iq", {"windows": [value]})
    assert path.read_bytes() == before


def test_unsafe_method_cannot_escape(tmp_path):
    sidecar_api()
    pipe = Pipeline([], sidecar_dir=tmp_path / "store")
    try:
        pipe.record_dataset_sidecar("../escape", {"ok": True})
    except ValueError:
        pass
    assert not (tmp_path / "escape.jsonl").exists()


def test_failed_sync_rolls_back(tmp_path, monkeypatch):
    sidecar_api()
    pipe = Pipeline([], sidecar_dir=tmp_path)
    sample = attach(pipe)
    path = tmp_path / "physics_iq.jsonl"
    before = path.read_bytes()

    def fail(fd):
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        with pytest.raises(OSError, match="sync failed"):
            pipe.record_sidecar(sample, "physics_iq", {"second": True})
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "utf8",
        "json",
        "truncate",
        "newline",
        "payload",
        "payload_sha256",
        "sha256",
        "method",
        "schema_version",
        "sample_key",
        "parent",
        "absolute",
        "negative_offset",
        "empty_length",
        "past_end",
    ],
)
def test_independent_read_and_verification(tmp_path, damage):
    sidecar_api()
    report = tmp_path / "report.json"
    pipe = Pipeline([])
    attach(pipe)
    pipe.export_report(report)
    data = read_report(report)
    ref = data["samples"][0]["metadata"]["sidecar_refs"]["physics_iq"]
    path = tmp_path / ref["path"]
    raw = path.read_bytes()
    changes = {
        "parent": ("path", "../outside.jsonl"),
        "absolute": ("path", str(path.resolve())),
        "negative_offset": ("offset", -1),
        "empty_length": ("length", 0),
        "past_end": ("length", len(raw) + 1),
        "sha256": ("sha256", "0" * 64),
    }
    if damage == "missing":
        path.unlink()
    elif damage in changes:
        key, value = changes[damage]
        ref[key] = value
    elif damage in ("utf8", "json", "truncate", "newline"):
        path.write_bytes(
            {
                "utf8": b"\xff" + raw[1:],
                "json": b"!" + raw[1:],
                "truncate": raw[:20],
                "newline": raw[:-1] + b" ",
            }[damage]
        )
    else:
        record = json.loads(raw)
        record[damage] = {"schema_version": 2, "payload": {}, "payload_sha256": "0" * 64}.get(
            damage, "different"
        )
        line = json.dumps(record).encode() + b"\n"
        path.write_bytes(line)
        ref["length"] = len(line)
    report.write_text(json.dumps(data), encoding="utf-8")
    read_one(report, "missing_sidecar" if damage == "missing" else "corrupt_sidecar")


@pytest.mark.parametrize("lost", [False, True])
def test_recover_committed_prefix_in_new_directory(tmp_path, lost, monkeypatch):
    sidecar_api()
    pipe = Pipeline([])
    journal = CheckpointJournal(pipe, tmp_path / "run.json")
    path = tmp_path / "run.sidecars/physics_iq.jsonl"
    synced = []
    fsync = os.fsync

    def trace(fd):
        fsync(fd)
        synced.append(os.fstat(fd).st_size)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", trace)
        attach(pipe)
        journal(pipe, 1)
    # The two flushed byte counts distinguish writes even if Windows reuses a handle.
    sizes = [path.stat().st_size, journal.path.stat().st_size]
    assert all(size in synced for size in sizes)
    assert synced.index(sizes[0]) < synced.index(sizes[1])
    assert json.loads(path.read_bytes())["payload"] == PAYLOAD
    with journal.path.open("ab") as stream:
        stream.write(b'{"key":"uncommitted","sample":{}}\n{"processed":')
    if lost:
        path.unlink()
    else:
        with path.open("ab") as stream:
            stream.write(b'{"payload":')
    report = tmp_path / "new" / "restored.json"
    report.parent.mkdir()
    assert recover_report(journal.path, report) == 1
    ref = read_one(report, "missing_sidecar" if lost else "ok")
    if not lost:
        assert ref.path == "restored.sidecars/physics_iq.jsonl"


@pytest.mark.parametrize("bad", [{"processed": x} for x in (None, True, -1)] + [{"sidecar_refs": None}])
def test_invalid_commit_keeps_previous_prefix(tmp_path, bad):
    pipe = Pipeline([])
    journal = CheckpointJournal(pipe, tmp_path / "run.json")
    attach(pipe)
    journal(pipe, 1)
    with journal.path.open("a", encoding="utf-8") as stream:
        stream.write('{"key":"extra","sample":{}}\n')
        stream.write(json.dumps({"processed": 2, "stats": {}, **bad}) + "\n")
    output = tmp_path / "recovered.json"
    assert recover_report(journal.path, output) == 1
    read_one(output, "ok")


def test_restart_isolates_report_directories(tmp_path):
    pipe = Pipeline([])
    ids = []
    for i in range(2):
        pipe.start()
        attach(pipe)
        pipe.stop()
        report = tmp_path / f"report{i}.json"
        pipe.export_report(report)
        ids.append(read_one(report, "ok").run_id)
    assert ids[0] != ids[1]
    assert len((tmp_path / "report0.sidecars/physics_iq.jsonl").read_bytes().splitlines()) == 1


def test_staged_checkpoint_roundtrip(tmp_path):
    pipe = Pipeline([], run_id="fixed")
    path = tmp_path / "clip.mp4"
    path.touch()
    sample = Sample(path=path, is_video=True)
    pipe.record_sidecar(sample, "trace", {"id": 0})
    pipe.process_sample(sample)
    pipe.record_dataset_sidecar("aggregate", {"mean": 1})
    state = tmp_path / "state.json"
    pipe.save_state(state)
    restored = Pipeline([], run_id="fixed")
    restored.load_state(state)
    restored.start()
    second = tmp_path / "second.mp4"
    second.touch()
    other = Sample(path=second, is_video=True)
    restored.record_sidecar(other, "trace", {"id": 0})
    restored.process_sample(other)
    restored.stop()
    report = tmp_path / "report.json"
    restored.export_report(report)
    check(report, total=3)
    assert "aggregate" in read_report(report)["run_status"]["sidecar_refs"]


@pytest.mark.parametrize("change", [{"run_id": "other"}, {"sha256": "0" * 64}])
def test_staged_offset_alone_cannot_rebind(tmp_path, change):
    writer = ayase.SidecarWriter()
    ref = dict(vars(writer.write("trace", {})), **change)
    writer.export_refs({"trace": ref}, tmp_path / "report.json")
    assert ref["path"] == "trace.jsonl"
