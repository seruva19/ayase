"""Versioned JSONL attachments for sample and dataset reports."""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

SIDECAR_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SidecarRef:
    run_id: str
    sample_key: str
    candidate_id: Optional[str]
    method: str
    schema_version: int
    path: str
    offset: int
    length: int
    sha256: str
    summary: Dict[str, Any] = field(default_factory=dict)
    coverage: Optional[float] = None


@dataclass(frozen=True)
class SidecarRecord:
    schema_version: int
    run_id: str
    sample_key: str
    candidate_id: Optional[str]
    method: str
    payload: Dict[str, Any]
    payload_sha256: str


@dataclass(frozen=True)
class SidecarReadResult:
    status: Literal["ok", "missing_sidecar", "corrupt_sidecar"]
    record: Optional[SidecarRecord]
    ref: SidecarRef
    error: Optional[str] = None


def _native(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if type(value).__module__.startswith("numpy"):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _encode(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_native
    ).encode("utf-8")


def _filename(method: str) -> str:
    if (
        not re.fullmatch(r"[A-Za-z0-9._-]+", method)
        or ".." in method
        or method == "."
        or PureWindowsPath(method).is_reserved()
    ):
        raise ValueError("Unsafe sidecar method")
    return f"{method}.jsonl"


def _resolve(base: Path, relative: str) -> Path:
    parts = relative.split("/")
    if "\\" in relative or ":" in relative or any(p in ("", ".", "..") for p in parts):
        raise ValueError("Unsafe sidecar path")
    base = base.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Sidecar outside base directory")
    return path


def _validate(ref: SidecarRef) -> None:
    if type(ref.schema_version) is not int or ref.schema_version != SIDECAR_SCHEMA_VERSION:
        raise ValueError("Unsupported sidecar version")
    if not isinstance(ref.run_id, str) or not isinstance(ref.sample_key, str):
        raise ValueError("Invalid sidecar identity")
    if ref.candidate_id is not None and not isinstance(ref.candidate_id, str):
        raise ValueError("Invalid candidate ID")
    if not isinstance(ref.summary, dict) or any(
        v is not None and not isinstance(v, (str, int, float, bool)) for v in ref.summary.values()
    ):
        raise ValueError("Sidecar summary must contain only scalars")
    _encode(ref.summary)
    if ref.coverage is not None and (
        type(ref.coverage) not in (int, float) or not 0 <= ref.coverage <= 1
    ):
        raise ValueError("Invalid sidecar coverage")
    if (
        type(ref.offset) is not int
        or type(ref.length) is not int
        or ref.offset < 0
        or ref.length <= 0
    ):
        raise ValueError("Invalid sidecar range")
    if ref.path.split("/")[-1] != _filename(ref.method):
        raise ValueError("Sidecar filename mismatch")


def _append(path: Path, line: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as stream:
        offset = stream.tell()
        start = offset
        # A previous process may have left an uncommitted fragment at EOF.
        if offset:
            stream.seek(offset - 1)
            if stream.read(1) != b"\n":
                line = b"\n" + line
                start += 1
        try:
            if stream.write(line) != len(line):
                raise OSError("Short sidecar write")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.truncate(offset)
            raise
    return start


_SidecarKey = tuple[str, str, int, str]


def _key(data: dict) -> _SidecarKey:
    return data["run_id"], data["path"], data["offset"], data["sha256"]


class SidecarWriter:
    """Append immediately to a directory or stage serialized lines until report binding."""

    def __init__(self, sidecar_dir: Optional[Path] = None, run_id: Optional[str] = None) -> None:
        self.run_id = run_id if run_id is not None else uuid4().hex
        self.directory = Path(sidecar_dir).resolve() if sidecar_dir is not None else None
        self.base_dir = self.directory
        self._staged: Dict[_SidecarKey, bytes] = {}
        self._offsets: Dict[str, int] = {}
        self._bound: Dict[_SidecarKey, int] = {}

    def write(
        self,
        method: str,
        payload: Dict[str, Any],
        *,
        sample_key: str = "__dataset__",
        candidate_id: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
        coverage: Optional[float] = None,
        schema_version: int = SIDECAR_SCHEMA_VERSION,
    ) -> SidecarRef:
        """Return a reference relative to base_dir, provisional until bound if staging."""
        name = _filename(method)
        if not isinstance(payload, dict):
            raise ValueError("Sidecar payload must be an object")
        native = json.loads(json.dumps(payload, allow_nan=False, default=_native))
        digest = hashlib.sha256(_encode(native)).hexdigest()
        record = SidecarRecord(
            schema_version, self.run_id, sample_key, candidate_id, method, native, digest
        )
        line = _encode(vars(record)) + b"\n"
        ref = SidecarRef(
            self.run_id,
            sample_key,
            candidate_id,
            method,
            schema_version,
            name,
            self._offsets.get(name, 0),
            len(line),
            digest,
            json.loads(_encode({} if summary is None else summary)),
            json.loads(_encode(coverage)),
        )
        _validate(ref)
        if self.directory is None:
            self._staged[_key(vars(ref))] = line
            self._offsets[name] = ref.offset + ref.length
            return ref
        offset = _append(_resolve(self.directory, name), line)
        path = name if self.base_dir == self.directory else f"{self.directory.name}/{name}"
        return replace(ref, path=path, offset=offset)

    def staged_records(self, refs):
        """Keep provisional offsets and canonical JSON lines for reusable rows only."""
        if not self._staged:
            return []
        keys = {_key(ref) for ref in refs}
        return [[key[2], line.decode("utf-8")] for key, line in self._staged.items() if key in keys]

    def restore_staged(self, records, refs):
        """Rebuild pending writes, skipping rows discarded during checkpoint validation."""
        wanted = {_key(ref): SidecarRef(**ref) for ref in refs}
        for offset, text in records:
            record = SidecarRecord(**json.loads(text))
            name = _filename(record.method)
            key = (record.run_id, name, offset, record.payload_sha256)
            ref = wanted.get(key)
            if ref is None:
                continue
            _validate(ref)
            line = _encode(vars(record)) + b"\n"
            if (
                len(line) != ref.length
                or record.sample_key != ref.sample_key
                or record.candidate_id != ref.candidate_id
                or record.schema_version != ref.schema_version
                or hashlib.sha256(_encode(record.payload)).hexdigest() != ref.sha256
            ):
                raise ValueError("Invalid staged sidecar")
            self._staged[key] = line
            self._offsets[name] = max(self._offsets.get(name, 0), offset + len(line))

    def bind(self, report: Path) -> None:
        """Flush staged records once, remembering offsets even across a failed retry."""
        if self.directory is None:
            self.directory = _report_dir(report)
            self.base_dir = self.directory.parent
        for key, line in self._staged.items():
            if key not in self._bound:
                self._bound[key] = _append(_resolve(self.directory, key[1]), line)
        self._staged.clear()

    def export_refs(self, refs: dict, report: Path) -> None:
        """Resolve provisional offsets in a serialized copy, leaving samples reusable."""
        if self.directory is None or self._staged:
            self.bind(report)
        assert self.directory is not None and self.base_dir is not None
        for data in refs.values():
            key = _key(data)
            if key in self._bound:
                data["offset"] = self._bound[key]
                if self.base_dir != self.directory:
                    data["path"] = f"{self.directory.name}/{key[1]}"
        if self.directory != _report_dir(report) or self.base_dir == self.directory:
            relocate_refs(refs, self.base_dir, report)


def _report_dir(report: Path) -> Path:
    return _resolve(report.parent, f"{report.stem}.sidecars")


def _read_line(ref: SidecarRef, base: Path) -> bytes:
    _validate(ref)
    path = _resolve(base, ref.path)
    with path.open("rb") as stream:
        if ref.offset + ref.length > os.fstat(stream.fileno()).st_size:
            raise ValueError("Sidecar range exceeds file size")
        if ref.offset:
            stream.seek(ref.offset - 1)
            if stream.read(1) != b"\n":
                raise ValueError("Sidecar offset is not a line boundary")
        line = stream.read(ref.length)
    if len(line) != ref.length or not line.endswith(b"\n") or line.count(b"\n") != 1:
        raise ValueError("Incomplete sidecar line")
    return line


def relocate_refs(refs: dict, base: Path, report: Path) -> None:
    """Append only referenced ranges, excluding any uncommitted tail."""
    target = _report_dir(report)
    for data in refs.values():
        ref = SidecarRef(**data)
        name = _filename(ref.method)
        destination = _resolve(target, name)
        if _resolve(base, ref.path) != destination:
            try:
                line = _read_line(ref, base)
            except FileNotFoundError:
                pass
            except ValueError:
                # Never append a partial record or let it alias an unrelated valid line.
                data["length"] = 0
            else:
                data["offset"] = _append(destination, line)
        data["path"] = f"{target.name}/{name}"


class SidecarReader:
    @staticmethod
    def read(ref: SidecarRef, base_dir: Path) -> SidecarReadResult:
        try:
            line = _read_line(ref, Path(base_dir))
            record = SidecarRecord(**json.loads(line.decode("utf-8")))
            if (
                not isinstance(record.payload, dict)
                or type(record.schema_version) is not int
                or any(
                    getattr(record, key) != getattr(ref, key)
                    for key in ("schema_version", "run_id", "sample_key", "candidate_id", "method")
                )
            ):
                raise ValueError("Sidecar identity mismatch")
            digest = hashlib.sha256(_encode(record.payload)).hexdigest()
            if digest != record.payload_sha256 or digest != ref.sha256:
                raise ValueError("Sidecar digest mismatch")
            return SidecarReadResult("ok", record, ref)
        except FileNotFoundError as exc:
            return SidecarReadResult("missing_sidecar", None, ref, str(exc))
        except (OSError, ValueError, TypeError, AttributeError, RuntimeError, OverflowError) as exc:
            return SidecarReadResult("corrupt_sidecar", None, ref, str(exc))


def verify_sidecars(report_path: Path) -> Dict[str, Any]:
    """Verify attachments independently, without retaining their payloads."""
    from ._reporting import read_report

    path = Path(report_path)
    report = read_report(path)
    entries = []
    containers = [report.get("run_status", {})]
    containers.extend(row.get("metadata") or {} for row in report["samples"])
    for container in containers:
        refs = container.get("sidecar_refs", {})
        if not isinstance(refs, dict):
            entries.append({"status": "corrupt_sidecar", "error": "Invalid sidecar refs"})
            continue
        for method, data in refs.items():
            try:
                ref = SidecarRef(**data)
                if method != ref.method:
                    raise ValueError("Sidecar method mismatch")
                result = SidecarReader.read(ref, path.parent)
                entries.append({"status": result.status, "ref": data, "error": result.error})
            except (TypeError, ValueError) as exc:
                entries.append({"status": "corrupt_sidecar", "ref": data, "error": str(exc)})
    valid = sum(entry["status"] == "ok" for entry in entries)
    missing = sum(entry["status"] == "missing_sidecar" for entry in entries)
    return {
        "ok": valid == len(entries),
        "total": len(entries),
        "valid": valid,
        "missing": missing,
        "corrupt": len(entries) - valid - missing,
        "entries": entries,
    }
