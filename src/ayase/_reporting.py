"""Serialize pipeline validation reports in the public export formats."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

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
        pipeline._checkpoint_changes = self.pending

    def __call__(self, pipeline: "Pipeline", count: int) -> None:
        if not self.pending:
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
                    stream.write((json.dumps(record, default=str) + "\n").encode())
                commit = {"processed": count, "stats": pipeline.stats.model_dump(mode="json")}
                stream.write((json.dumps(commit) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.truncate(offset)
                raise
        self.pending.clear()

    def finish(self, pipeline: "Pipeline") -> None:
        pipeline._checkpoint_changes = None
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def recover_report(journal: Path, output: Path) -> int:
    """Rebuild the last complete interval using file offsets, even after a torn write."""
    if journal.resolve() == output.resolve():
        raise ValueError("Recovery output must differ from the journal")
    committed = {}
    pending = {}
    stats = None
    with journal.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if "sample" in row:
                pending[row["key"]] = offset
            else:
                stats = row["stats"]
                committed.update(pending)
                pending.clear()
        if stats is None:
            raise ValueError("Journal has no complete checkpoints")
        with atomic_output(output) as temporary, temporary.open("w", encoding="utf-8") as target:
            target.write('{"run_status":{"complete":false,"recovered":true},"stats":')
            json.dump(stats, target)
            target.write(',"samples":[')
            for index, offset in enumerate(committed.values()):
                if index:
                    target.write(",")
                stream.seek(offset)
                json.dump(json.loads(stream.readline())["sample"], target)
            target.write("]}")
    return len(committed)


def export_report(pipeline: "Pipeline", path: Path, format: str = "json") -> None:
    """Export a detailed validation report.

    Args:
        path: Output file path
        format: 'json', 'csv', or 'html'
    """
    if format not in {"json", "csv", "html"}:
        raise ValueError(f"Unsupported report format: {format!r}")
    with atomic_output(Path(path)) as temporary:
        _write_report(pipeline, temporary, format)


def _write_report(pipeline: "Pipeline", path: Path, format: str) -> None:
    if format == "json":
        with path.open("w", encoding="utf-8") as f:
            f.write('{"run_status":')
            json.dump(pipeline.get_run_status(), f, default=str)
            f.write(',"stats":')
            json.dump(pipeline.stats.model_dump(), f, default=str)
            f.write(',"samples":[')
            for index, sample in enumerate(pipeline.results.values()):
                if index:
                    f.write(",")
                json.dump(pipeline.dump_sample(sample), f, default=str)
            f.write("]}")

    elif format == "csv":
        import csv

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            # Header
            writer.writerow(["Path", "Valid", "Issues", "Recommendations", "Technical Score"])

            for s in pipeline.results.values():
                issues_str = "; ".join([i.message for i in s.validation_issues])
                recs_str = "; ".join(
                    [i.recommendation for i in s.validation_issues if i.recommendation]
                )
                score = (
                    s.quality_metrics.canonical_model_dump().get("technical_score")
                    if s.quality_metrics
                    else None
                ) or 0.0

                writer.writerow([str(s.path), s.is_valid, issues_str, recs_str, f"{score:.2f}"])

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
