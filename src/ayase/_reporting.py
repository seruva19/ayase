"""Serialize pipeline validation reports in the public export formats."""

import csv
import json
import math
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING

from .in_memory import is_in_memory_path
from .models import SAMPLE_SCALARS, DatasetStats, QualityMetrics, Sample
from .sidecar import relocate_refs

if TYPE_CHECKING:
    from .pipeline import Pipeline


@contextmanager
def atomic_output(path: Path):
    """Replace an existing report only after the entire new file is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temporary = Path(filename)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CheckpointJournal:
    """Append changed records and a durable commit boundary for each interval."""

    def __init__(self, pipeline: "Pipeline", output: Path):
        self.output = output
        self.path = None
        self.pending = {}
        self.dataset_refs = {}
        pipeline._sidecars.bind(output)
        pipeline._checkpoint_changes = self.pending

    def __call__(self, pipeline: "Pipeline", count: int) -> None:
        if not self.pending and self.dataset_refs == pipeline._dataset_sidecars:
            return
        if self.path is None:
            fd, filename = tempfile.mkstemp(
                dir=self.output.parent, prefix=self.output.name + ".", suffix=".partial.jsonl"
            )
            os.close(fd)
            self.path = Path(filename)
        with self.path.open("ab") as stream:
            offset = stream.tell()
            try:
                for key in self.pending:
                    record = {"key": key, "sample": pipeline.dump_sample(pipeline.results[key])}
                    refs = record["sample"].get("metadata", {}).get("sidecar_refs", {})
                    if refs:
                        pipeline._sidecars.export_refs(refs, self.output)
                    stream.write((json.dumps(record, allow_nan=False) + "\n").encode())
                commit = {"processed": count, "stats": pipeline.stats.model_dump()}
                if pipeline._dataset_sidecars:
                    refs = deepcopy(pipeline._dataset_sidecars)
                    pipeline._sidecars.export_refs(refs, self.output)
                    commit["sidecar_refs"] = refs
                stream.write((json.dumps(pipeline._json_safe(commit), allow_nan=False) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.truncate(offset)
                raise
        self.pending.clear()
        self.dataset_refs = deepcopy(pipeline._dataset_sidecars)

    def finish(self, pipeline: "Pipeline") -> None:
        pipeline._checkpoint_changes = None
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def recover_report(journal: Path, output: Path) -> int:
    """Rebuild the last complete interval using file offsets, even after a torn write."""
    from .pipeline import Pipeline

    if journal.resolve() == output.resolve():
        raise ValueError("Recovery output must differ from the journal")
    committed = {}
    pending = {}
    stats = None
    dataset_refs = {}
    with journal.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except ValueError:
                break
            if not isinstance(row, dict):
                break
            if "sample" in row:
                if not isinstance(row.get("key"), str) or not isinstance(row["sample"], dict):
                    break
                pending[row["key"]] = offset
            else:
                if (
                    type(row.get("processed")) is not int
                    or row["processed"] < 0
                    or not isinstance(row.get("stats"), dict)
                    or not isinstance(row.get("sidecar_refs", {}), dict)
                ):
                    break
                dataset_refs = row.get("sidecar_refs", {})
                # Even a committed interval is only a prefix. Legacy journals
                # can contain stale finalizer outputs from an earlier run.
                stats = {
                    key: value
                    for key, value in row["stats"].items()
                    if key in Pipeline._REBUILT_STATS_FIELDS
                }
                committed.update(pending)
                pending.clear()
        if stats is None:
            raise ValueError("Journal has no complete checkpoints")
        with atomic_output(output) as temporary, temporary.open("w", encoding="utf-8") as target:
            status = {"complete": False, "recovered": True}
            if dataset_refs:
                relocate_refs(dataset_refs, journal.parent, output)
                status["sidecar_refs"] = dataset_refs
            target.write('{"run_status":')
            json.dump(status, target, allow_nan=False)
            target.write(',"stats":')
            json.dump(Pipeline._json_safe(stats), target, allow_nan=False)
            target.write(',"samples":[')
            for index, offset in enumerate(committed.values()):
                if index:
                    target.write(",")
                stream.seek(offset)
                sample = Pipeline._json_safe(json.loads(stream.readline())["sample"])
                refs = sample.get("metadata", {}).get("sidecar_refs", {})
                if refs:
                    relocate_refs(refs, journal.parent, output)
                json.dump(sample, target, allow_nan=False)
            target.write("]}")
    return len(committed)


class _Coverage:
    """One observation per required output and input, including inapplicable rows."""

    def __init__(self):
        self.counts = dict(measured=0, missing=0, failed=0, na=0)
        self.reasons = Counter()
        self.backends = Counter()
        self.versions = Counter()

    def add(self, outcome, reason, backend, version):
        self.counts[outcome] += 1
        if reason:
            self.reasons[reason] += 1
        if backend:
            self.backends[backend] += 1
        if version:
            self.versions[str(version)] += 1

    def result(self):
        expected = sum(self.counts.values())
        applicable = expected - self.counts["na"]
        measured = self.counts["measured"]
        status = "complete" if measured == applicable else "incomplete"
        return {
            **self.counts,
            "expected": expected,
            "applicable": applicable,
            "coverage": measured / applicable if applicable else None,
            "status": status if applicable else "empty_applicable",
            "reasons": dict(self.reasons),
            "backend": next(iter(self.backends)) if len(self.backends) == 1 else None,
            "backends": dict(self.backends),
            "backend_versions": dict(self.versions),
            "backend_version": next(iter(self.versions)) if len(self.versions) == 1 else None,
        }


def _inapplicable(sample, inputs):
    inputs = inputs.lower().replace(" ", "")
    media = inputs.replace("image+video", "img/vid").replace("img+vid", "img/vid").split("+")[0]
    if (media in ("video", "vid") and not sample.is_video) or (
        media in ("image", "img") and sample.is_video
    ):
        return "media_type"
    if ("+cap" in inputs or "+text" in inputs) and not (
        sample.caption and sample.caption.text.strip()
    ):
        return "missing_caption"
    if "+ref" in inputs and sample.reference_path is None:
        return "missing_reference"
    return None


def _observation(pipeline, sample, name, field, value, backend, na):
    if name in pipeline.unsupported_modules and (
        sample is None or name in sample.metadata.get("unsupported_modules", {})
    ):
        return "failed", "unsupported_input"
    if na:
        return "na", na
    if name in pipeline._provenance_excluded:
        return "failed", "provenance_excluded"
    if name in pipeline._availability_excluded:
        return "failed", "backend_unavailable"
    if name in pipeline.module_failures:
        detail = pipeline.module_failures[name]
        return (
            "failed",
            "backend_unavailable" if "mount" in detail or "unavailable" in detail else "exception",
        )
    if (
        sample is None
        and name
        and any(name in row.failed_modules for row in pipeline.results.values())
    ):
        return "failed", "failed_input"
    if sample is not None and name in sample.failed_modules:
        for issue in sample.validation_issues:
            details = issue.details or {}
            if details.get("module") == name:
                if details.get("non_finite_count"):
                    return "failed", "non_finite"
                if "boolean is not a numeric" in issue.message:
                    return "failed", "boolean"
                if "decode" in issue.message.lower():
                    return "failed", "decode_error"
        return "failed", "exception"
    wanted = pipeline.requirements.required_backends.get(name)
    if wanted and backend != wanted:
        return "failed", "backend_mismatch" if backend else "backend_unavailable"
    if sample is None and field in pipeline._invalid_stats_fields:
        return "failed", "non_finite"
    if field is None:  # Standalone backend constraint
        return "measured", None
    if value is None:
        if sample is not None and not is_in_memory_path(sample.path) and not sample.path.is_file():
            return "missing", "missing_file"
        if sample is not None and sample.path in pipeline._decode_misses:
            return "failed", "decode_error"
        return "missing", "missing_value"
    if isinstance(value, bool):
        return "failed", "boolean"
    if not isinstance(value, Real):
        return "failed", "non_numeric"
    if not (isinstance(value, Integral) or math.isfinite(value)):
        return "failed", "non_finite"
    return "measured", None


def output_coverage(pipeline):
    req = pipeline.requirements
    modules = {m.name: m for m in pipeline.modules}
    inputs = {}
    groups = {"fields": {}, "dataset_fields": {}, "modules": {}}
    constrained = {}
    violations = []
    if not pipeline.results:
        violations.append("empty_inputs")
    if pipeline._duplicate_inputs:
        violations.append("duplicate_inputs")
    if pipeline._incomplete_cohort:
        violations.append("incomplete_cohort")
    if not pipeline._start_needs_reset:
        violations.append("pending_finalization")

    def applicability(name, sample):
        if name not in inputs:
            module = modules[name]
            inputs[name] = module.input_type or module.infer_input_type()
        return _inapplicable(sample, inputs[name])

    def record(group, field, sample, name, value):
        module = modules.get(name)
        backend = getattr(module, "_backend", None)
        if backend:
            backend = str(backend)
        version = getattr(module, "backend_version", None) or getattr(
            module, "_backend_version", None
        )
        na = None
        if sample is not None:
            version = pipeline._backend_versions.get((sample.path, name), version)
            metrics = sample.quality_metrics
            backend = metrics.metric_backends.get(name) if metrics else None
            if module is not None:
                na = applicability(name, sample)
        else:
            backend, version = pipeline._dataset_backends.get(field, (backend, version))
        if constrained.get(field) and name not in constrained[field]:
            outcome = ("failed", "wrong_provider")
        else:
            outcome = _observation(pipeline, sample, name, field, value, backend, na)
        if field is not None:
            groups[group][field].add(*outcome, backend, version)
        if name:
            if name not in groups["modules"]:
                groups["modules"][name] = _Coverage()
            groups["modules"][name].add(*outcome, backend, version)

    for group, fields, key in (
        ("fields", req.required_fields, "output_fields"),
        ("dataset_fields", req.required_dataset_fields, "dataset_output_fields"),
    ):
        for field in fields:
            groups[group][field] = _Coverage()
            owners = [
                name
                for name, meta in pipeline._output_metadata.items()
                if field in meta.get(key, ())
            ]
            constrained[field] = [name for name in owners if name in req.required_backends]
            candidates = constrained[field] or owners
            owner = candidates[0] if candidates else None
            if owner and not pipeline.results:
                groups["modules"].setdefault(owner, _Coverage())
            if group == "dataset_fields":
                owner = pipeline._dataset_writers.get(field, owner)
                record(group, field, None, owner, getattr(pipeline.stats, field))
                continue
            for sample in pipeline.results.values():
                writer = pipeline._output_writers.get((sample.path, field))
                if writer is None and len(candidates) > 1:
                    # Missing outputs are applicable if any eligible producer can run.
                    for candidate in candidates:
                        if not applicability(candidate, sample):
                            writer = candidate
                            break
                writer = writer or owner
                record(group, field, sample, writer, getattr(sample.quality_metrics, field, None))

    for name in req.required_backends:
        if name not in groups["modules"]:
            groups["modules"][name] = _Coverage()
            for sample in pipeline.results.values():
                record("modules", None, sample, name, None)

    coverage = {}
    for group, counters in groups.items():
        coverage[group] = {key: counter.result() for key, counter in counters.items()}
        for key, result in coverage[group].items():
            if result["status"] != "complete":
                violations.append(f"{group}.{key}:{result['status']}")
    return {
        "requirements": req.model_dump(),
        "coverage": coverage,
        "violations": violations,
        "required_outputs_satisfied": not violations,
    }


def metric_columns(pipeline):
    """Use the declared outputs and the final values, including late dynamic writes."""
    fields = set(pipeline.requirements.required_fields)
    for meta in pipeline._output_metadata.values():
        fields.update(meta.get("output_fields", ()))
    for sample in pipeline.results.values():
        if sample.quality_metrics is not None:
            fields.update(k for k, v in vars(sample.quality_metrics).items() if v is not None)
    return {
        pipeline._legacy_output_aliases.get(name, name): name
        for name in sorted(fields & SAMPLE_SCALARS)
    }


def metric_cells(sample, columns):
    for name in columns.values():
        value = getattr(sample.quality_metrics, name, None)
        yield (
            str(value)
            if isinstance(value, Real)
            and not isinstance(value, bool)
            and (isinstance(value, Integral) or math.isfinite(value))
            else ""
        )


def write_csv(pipeline, stream):
    columns = metric_columns(pipeline)
    writer = csv.writer(stream)
    writer.writerow(["Path", "Valid", "Issues", "Recommendations", *columns])
    for sample in pipeline.results.values():
        issues = "; ".join(i.message for i in sample.validation_issues)
        recs = "; ".join(i.recommendation for i in sample.validation_issues if i.recommendation)
        writer.writerow(
            [str(sample.path), sample.is_valid, issues, recs, *metric_cells(sample, columns)]
        )


def _sparse(data, model):
    # Only omit schema defaults. Nested user metadata and positional arrays are opaque.
    return {
        k: v
        for k, v in data.items()
        if v is not None
        and not (
            isinstance(v, (list, dict))
            and not v
            and k in model.model_fields
            and model.model_fields[k].default_factory in (list, dict)
        )
    }


def write_json(pipeline, stream, compact=False, *, report=None):
    stats = pipeline._json_safe(pipeline.stats.model_dump())
    header = {
        "run_status": pipeline._json_safe(pipeline.get_run_status()),
        "stats": _sparse(stats, DatasetStats) if compact else stats,
        "metric_columns": list(metric_columns(pipeline)),
    }
    if report is not None and "sidecar_refs" in header["run_status"]:
        pipeline._sidecars.export_refs(header["run_status"]["sidecar_refs"], report)
    if compact:
        header.update(report_schema_version=1, report_format="compact")
        if pipeline._legacy_lip_sync_protocol:
            header["lip_sync_protocol"] = pipeline._legacy_lip_sync_protocol
    stream.write(json.dumps(header, allow_nan=False)[:-1])
    stream.write(',"samples":[')
    for index, sample in enumerate(pipeline.results.values()):
        if index:
            stream.write(",")
        row = pipeline.dump_sample(sample)
        refs = row.get("metadata", {}).get("sidecar_refs", {})
        if report is not None and refs:
            pipeline._sidecars.export_refs(refs, report)
        if compact:
            row = _sparse(row, Sample)
            if "quality_metrics" in row:
                row["quality_metrics"] = _sparse(row["quality_metrics"], QualityMetrics)
        json.dump(row, stream, allow_nan=False)
    stream.write("]}")


def read_report(path):
    """Expand versioned compact rows to the same dictionaries as full JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("report_format") == "compact":
        if data.get("report_schema_version") != 1:
            raise ValueError("Unsupported compact report version")
        data["stats"] = {**DatasetStats.model_construct().model_dump(), **data["stats"]}
        defaults = Sample.model_construct().canonical_model_dump()
        from .models import move_lip_sync_legacy_aliases

        metrics = move_lip_sync_legacy_aliases(
            QualityMetrics().canonical_model_dump(), data.get("lip_sync_protocol")
        )
        for index, row in enumerate(data["samples"]):
            if "quality_metrics" in row:
                row["quality_metrics"] = {
                    **metrics,
                    "metric_backends": {},
                    "metric_provenance": {},
                    **row["quality_metrics"],
                }
            data["samples"][index] = {**deepcopy(defaults), **row}
    return data


def export_report(
    pipeline: "Pipeline", path: Path, format: str = "json", *, compact: bool = False
) -> None:
    """Export a detailed validation report.

    Args:
        path: Output file path
        format: 'json', 'csv', or 'html'
    """
    if format not in {"json", "csv", "html"}:
        raise ValueError(f"Unsupported report format: {format!r}")
    with atomic_output(Path(path)) as temporary:
        _write_report(pipeline, temporary, format, compact, Path(path))


def _write_report(pipeline: "Pipeline", path: Path, format: str, compact: bool, report: Path) -> None:
    if format == "json":
        with path.open("w", encoding="utf-8") as f:
            write_json(pipeline, f, compact, report=report)
    elif format == "csv":
        with path.open("w", encoding="utf-8", newline="") as f:
            write_csv(pipeline, f)
    elif format == "html":
        # Simple HTML report
        html = [
            "<html><head><title>Ayase Validation Report</title>",
            "<style>body{font-family:sans-serif} .error{color:red} .warn{color:orange}</style>",
            "</head><body>",
            f"<h1>Validation Report</h1>",
            f"<p>Total: {pipeline.stats.total_samples} | Valid: {pipeline.stats.valid_samples} | Invalid: {pipeline.stats.invalid_samples}</p>",
            "<table border='1'><tr><th>Path</th><th>Status</th><th>Issues</th><th>Recommendations</th></tr>",
        ]

        from html import escape as _esc

        for s in pipeline.results.values():
            status_color = "green" if s.is_valid else "red"
            issues_html = (
                "<ul>"
                + "".join([f"<li>{_esc(i.message)}</li>" for i in s.validation_issues])
                + "</ul>"
            )
            recs_html = (
                "<ul>"
                + "".join(
                    [
                        f"<li>{_esc(i.recommendation)}</li>"
                        for i in s.validation_issues
                        if i.recommendation
                    ]
                )
                + "</ul>"
            )

            html.append(
                f"<tr><td>{_esc(s.path.name)}</td><td style='color:{status_color}'>{s.is_valid}</td><td>{issues_html}</td><td>{recs_html}</td></tr>"
            )

        html.append("</table></body></html>")

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(html))
