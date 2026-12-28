"""CLI interface for Ayase using Typer."""

import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import re
from typing import Optional, Iterable, List, Dict, Any

import typer
from rich.console import Console
from rich.table import Table
from typing_extensions import Annotated

from . import __version__
from .config import AyaseConfig
from ._reporting import (
    CheckpointJournal, atomic_output, metric_cells, metric_columns, write_csv, write_json,
)
from .pipeline import (
    Pipeline,
    ModuleRegistry,
    PipelineModule,
    ModuleInitializationError,
    instantiate_module_requests,
)
from .runtime import opt_in_all_provenance, runtime_module_config
from .scanner import DatasetScanner, _ScanCache, scan_dataset, sample_from_path
from .models import Sample

app = typer.Typer(
    name="ayase",
    help="Modular media quality metrics toolkit",
    no_args_is_help=True,
)
console = Console()
diagnostics = Console(stderr=True)

# Metrics where a LOWER value means BETTER quality (distances / error / severity).
# Used to warn when someone filters these with --min-score (which would keep the
# worst samples) and hint them toward --max-score instead.
LOWER_IS_BETTER_METRICS = frozenset(
    {
        "niqe",
        "brisque",
        "lpips",
        "image_lpips",
        "i2v_lpips_winmed",
        "dists",
        "gmsd",
        "deepwsd",
        "piqe",
        "ilniqe",
        "pi_score",
        "pieapp",
        "nlpd",
        "mad",
        "butteraugli",
        "flip_score",
        "dreamsim",
        "ciede2000",
        "delta_ictcp",
        "strred",
        "cambi",
        "banding_severity",
        "codec_artifacts",
        "flicker_score",
        "judder_score",
        "stutter_score",
        "face_landmark_jitter",
        "identity_loss",
        "ocr_cer",
        "ocr_wer",
        "ocr_fidelity",
        "ocr_score",
        "mcd_score",
        "logmel_rmse_db",
        "warping_error",
    }
)


def _discover_all_modules(config: AyaseConfig) -> None:
    plugin_paths = []
    if config and getattr(config, "pipeline", None):
        plugin_paths = config.pipeline.plugin_folders
    ModuleRegistry.discover_modules(plugin_paths=plugin_paths)


def _print_readiness() -> None:
    readiness = ModuleRegistry.readiness_report()
    if not readiness:
        return
    table = Table(title="Module Readiness")
    table.add_column("Module")
    table.add_column("Status")
    table.add_column("Error")
    for name, info in sorted(readiness.items()):
        status = "READY" if info.get("status") == "ready" else "MISSING"
        error = info.get("error") or ""
        table.add_row(name, status, error)
    console.print(table)


def _select_modules(quick: bool, deep: bool, config: AyaseConfig) -> List[str]:
    _discover_all_modules(config)
    all_modules = list(ModuleRegistry.list_modules().keys())
    if deep:
        return sorted(ModuleRegistry.list_modules(include_external_backends=False))
    if quick:
        return [name for name in ["metadata", "basic_quality"] if name in all_modules]
    if config.pipeline.modules:
        return [name for name in config.pipeline.modules if ModuleRegistry.get_module(name)]
    # Default "balanced" set
    preferred = [
        "metadata",
        "basic_quality",
        "structural",
        "motion",
        "text_detection",
        "watermark_classifier",
        "aesthetic_scoring",
        "video_text_matching",
    ]
    return [name for name in preferred if name in all_modules]


def _parse_pipeline_str(pipeline_str: str, config: AyaseConfig) -> List[PipelineModule]:
    """Parse a pipeline string like 'metadata,motion{sample_rate=10}'."""
    ModuleRegistry.prepare_named_lookup(config.pipeline.plugin_folders)
    requests: List[tuple[str, Dict[str, Any]]] = []

    if not pipeline_str.strip():
        console.print("[red]Pipeline must contain at least one module.[/red]")
        raise typer.Exit(code=1)

    # Simple regex to split by comma but ignore commas inside curly braces
    parts = re.split(r",(?![^{]*})", pipeline_str)

    for part in parts:
        part = part.strip()
        if not part:
            continue

        params = {}
        if "{" in part and part.endswith("}"):
            name, param_str = part[:-1].split("{", 1)
            name = name.strip()
            # Parse params: key=value
            for pair in param_str.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    k = k.strip()
                    v = v.strip()
                    # Try to convert to int/float/bool
                    if v.lower() == "true":
                        v = True
                    elif v.lower() == "false":
                        v = False
                    else:
                        try:
                            if "." in v:
                                v = float(v)
                            else:
                                v = int(v)
                        except ValueError:
                            pass
                    params[k] = v
        else:
            name = part

        module_cls = ModuleRegistry.get_module(name)
        if module_cls:
            try:
                for key, value in runtime_module_config(config).items():
                    params.setdefault(key, value)
                # A pipeline string is an explicit module choice, which is the
                # provenance opt-in: adapted/own modules named here may run.
                opt_in_all_provenance(params)
                requests.append((name, params))
            except Exception as e:
                console.print(f"[red]Error initializing module '{name}': {e}[/red]")
                raise typer.Exit(code=1)
        else:
            console.print(f"[red]Unknown module: {name}[/red]")
            raise typer.Exit(code=1)

    if not requests:
        console.print("[red]Pipeline must contain at least one module.[/red]")
        raise typer.Exit(code=1)
    try:
        return instantiate_module_requests(requests)
    except ModuleInitializationError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]Error resolving pipeline modules: {e}[/red]")
        raise typer.Exit(code=1)


def _pipeline_sample_batch_size(pipeline: Pipeline) -> int:
    """Return the configured dataset sample batch size for a pipeline."""
    batch_size = 1
    for module in pipeline.modules:
        try:
            batch_size = max(batch_size, int(module.config.get("sample_batch_size", 1)))
        except (TypeError, ValueError):
            continue
    return batch_size


def _process_samples(
    pipeline: Pipeline,
    samples: Iterable[Sample],
    *,
    checkpoint_every: int = 0,
    checkpoint_fn=None,
) -> int:
    processed_count = 0
    checkpoint_enabled = checkpoint_every > 0 and checkpoint_fn is not None
    # Threshold-crossing checkpoints: with a dataset sample_batch_size B > 1,
    # ``processed_count`` advances in steps of B and can skip exact multiples of
    # ``checkpoint_every`` entirely (e.g. B=7, every=100 would first hit an exact
    # multiple only at 700). Fire whenever we cross the next threshold instead.
    next_checkpoint = checkpoint_every
    last_written = 0

    def _maybe_checkpoint(force: bool = False) -> None:
        nonlocal next_checkpoint, last_written
        if not checkpoint_enabled:
            return
        if not force and processed_count < next_checkpoint:
            return
        if processed_count == last_written:
            return
        try:
            checkpoint_fn(pipeline, processed_count)
            last_written = processed_count
        except Exception as e:
            console.print(f"[yellow]checkpoint write failed at {processed_count}: {e}[/yellow]")
        next_checkpoint = ((processed_count // checkpoint_every) + 1) * checkpoint_every

    batch_size = _pipeline_sample_batch_size(pipeline)
    if (
        getattr(pipeline, "prefetch_workers", 0) > 0
        or getattr(pipeline, "execution_mode", "sample_first") == "staged"
    ):
        for processed in pipeline.iter_processed_batches(samples, batch_size=batch_size):
            processed_count += len(processed)
            if getattr(pipeline, "_cohort_complete", True):
                _maybe_checkpoint()
        _maybe_checkpoint(force=True)
        return processed_count

    if batch_size > 1:
        batch = []
        for sample in samples:
            batch.append(sample)
            if len(batch) < batch_size:
                continue
            processed = pipeline.process_samples(batch, batch_size=batch_size)
            processed_count += len(processed)
            batch = []
            _maybe_checkpoint()
        if batch:
            processed = pipeline.process_samples(batch, batch_size=batch_size)
            processed_count += len(processed)
        # Persist the final tail (leftover batch or any samples since the last
        # threshold crossing) so a crash after the last periodic write is safe.
        _maybe_checkpoint(force=True)
        return processed_count

    for sample in samples:
        pipeline.process_sample(sample)
        processed_count += 1
        _maybe_checkpoint()
    _maybe_checkpoint(force=True)
    return processed_count


def _run_pipeline(
    pipeline: Pipeline,
    samples: Iterable[Sample],
    *,
    checkpoint_every: int = 0,
    checkpoint_fn=None,
) -> int:
    """Run a pipeline over samples and always dispose mounted modules."""
    started = False
    try:
        pipeline.start()
        started = True
        return _process_samples(
            pipeline,
            samples,
            checkpoint_every=checkpoint_every,
            checkpoint_fn=checkpoint_fn,
        )
    finally:
        if started:
            pipeline.stop()


def _iter_dataset_samples(
    dataset_path: Path,
    *,
    include_videos: bool = True,
    include_images: bool = True,
    recursive: bool = True,
    parallel_jobs: int = 1,
    _cache: Optional[_ScanCache] = None,
) -> Iterable[Sample]:
    scanner = DatasetScanner(
        dataset_path=dataset_path,
        include_videos=include_videos,
        include_images=include_images,
        recursive=recursive,
        parallel_jobs=parallel_jobs,
    )
    return scanner.scan(_cache=_cache)


def _iter_input_samples(
    paths: Iterable[Path], *, recursive: bool, parallel_jobs: int = 1, include_missing: bool = False
) -> Iterable[Sample]:
    cache: _ScanCache = {}
    for path in paths:
        if path.is_dir():
            yield from _iter_dataset_samples(
                path,
                include_videos=True,
                include_images=True,
                recursive=recursive,
                parallel_jobs=parallel_jobs,
                _cache=cache,
            )
            continue

        sample = sample_from_path(path, _cache=cache)
        if sample is None:
            if include_missing and not path.exists():
                from .scanner import VIDEO_EXTENSIONS

                yield Sample(path=path, is_video=path.suffix.lower() in VIDEO_EXTENSIONS)
                continue
            diagnostics.print(f"[red]Unsupported file type: {path}[/red]")
            continue
        yield sample


def _write_markdown_report(pipeline: Pipeline) -> str:
    stats = pipeline.stats
    lines = [
        "# Ayase Report",
        "",
        f"- Total samples: {stats.total_samples}",
        f"- Valid samples: {stats.valid_samples}",
        f"- Invalid samples: {stats.invalid_samples}",
        "",
    ]
    columns = metric_columns(pipeline)
    if columns:
        lines.extend(["## Metrics", "", "| Path | " + " | ".join(columns) + " |",
                      "| --- |" + " --- |" * len(columns)])
        for row in pipeline.results.values():
            cells = " | ".join(cell or "NA" for cell in metric_cells(row, columns))
            lines.append(f"| {row.path} | {cells} |")
        lines.append("")
    lines.extend(["## Issues", ""])
    for sample in pipeline.results.values():
        if not sample.validation_issues:
            continue
        lines.append(f"### {sample.path}")
        for issue in sample.validation_issues:
            lines.append(f"- {issue.severity.value.upper()}: {issue.message}")
        lines.append("")
    return "\n".join(lines).strip()


def _export_artifacts(pipeline: Pipeline, config: AyaseConfig, label: str, *, compact: bool = False) -> Optional[Path]:
    output_dir = Path(config.output.artifacts_dir) if config and config.output else Path("reports")
    fmt = (config.output.artifacts_format if config and config.output else None) or "json"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"ayase_{label}_{timestamp}.{fmt}"
        pipeline.export_report(output_path, format=fmt, compact=compact)
        diagnostics.print(f"[green]Artifact saved:[/green] {output_path}")
        return output_path
    except Exception as e:
        diagnostics.print(f"[yellow]Artifact export failed: {e}[/yellow]")
        return None


def _instantiate_modules(
    module_names: List[str],
    config: AyaseConfig,
    *,
    allow_empty: bool = False,
    provenance_opt_in: bool = False,
) -> List[PipelineModule]:
    """Instantiate every requested module, failing rather than silently omitting one."""
    requests: List[tuple[str, Dict[str, Any]]] = []
    if not module_names and not allow_empty:
        console.print("[red]At least one module must be specified.[/red]")
        raise typer.Exit(code=1)
    for name in module_names:
        module_cls = ModuleRegistry.get_module(name)
        if not module_cls:
            console.print(f"[red]Unknown module: {name}[/red]")
            raise typer.Exit(code=1)
        params = runtime_module_config(config)
        if provenance_opt_in:
            params = opt_in_all_provenance(params)
        try:
            requests.append((name, params))
        except Exception as e:
            console.print(f"[red]Error initializing module '{name}': {e}[/red]")
            raise typer.Exit(code=1)
    try:
        return instantiate_module_requests(requests)
    except ModuleInitializationError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]Error resolving modules: {e}[/red]")
        raise typer.Exit(code=1)


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"[bold]Ayase[/bold] version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-V", callback=version_callback, is_eager=True),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose output")] = False,
) -> None:
    """Ayase - Modular media quality metrics toolkit."""
    if verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s: %(message)s")
        diagnostics.print("[dim]Verbose mode enabled[/dim]")


@app.command("compare")
def compare_models(
    comparisons: Annotated[Path, typer.Argument(help="JSON array or .jsonl comparison rows")],
    output: Annotated[Optional[Path], typer.Option("--output", "-o")] = None,
    draws: Annotated[int, typer.Option("--draws", min=0)] = 1000,
    seed: Annotated[int, typer.Option("--seed", min=0)] = 0,
) -> None:
    """Rank models by pairwise judgments and bootstrap intervals by prompt."""
    from .pairwise import compare

    try:
        content = comparisons.read_text(encoding="utf-8-sig")
        if comparisons.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            rows = json.loads(content)
        if not isinstance(rows, list):
            raise ValueError("expected a JSON array or a .jsonl file")
        report = compare(rows, draws=draws, seed=seed)
        document = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if output is None:
            typer.echo(document, nl=False)
        else:
            output.write_text(document, encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("help")
def metric_help(
    name: Annotated[
        Optional[str],
        typer.Argument(help="Metric field or module name, for example rqvqa_score or rqvqa"),
    ] = None,
) -> None:
    """List every available metric or show complete help for one metric/module."""
    config = AyaseConfig.load()
    _discover_all_modules(config)

    from .metric_catalog import build_metric_catalog, render_metric_help

    index = build_metric_catalog(detailed=False)
    if not name:
        render_metric_help(console, index)
        return

    module = index.module(name)
    if module is not None:
        catalog = build_metric_catalog([module.name], detailed=True)
    else:
        providers = index.metric(name)
        if providers:
            catalog = build_metric_catalog([owner.name for owner, _ in providers], detailed=True)
        else:
            catalog = index
    if not render_metric_help(console, catalog, name):
        raise typer.Exit(code=2)


def _configured_pipeline(modules, config, fields, dataset_fields, backends):
    constraints = {}
    for pair in backends or ():
        key, _, value = pair.partition("=")
        if not key or not value or key in constraints:
            raise typer.BadParameter("Expected distinct MODULE=BACKEND options")
        constraints[key] = value
    try:
        requirements = config.pipeline.merged(fields, dataset_fields, constraints)
        return Pipeline(
            modules, execution_mode=config.general.execution_mode, **requirements.model_dump()
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _check_outputs(pipeline):
    if pipeline.requirements.enabled:
        status = pipeline.get_run_status()
        if not status["required_outputs_satisfied"]:
            diagnostics.print("Required outputs incomplete: " + ", ".join(status["violations"]))
            raise typer.Exit(code=2)


@app.command()
def scan(
    dataset_path: Annotated[
        Optional[Path], typer.Argument(help="Path to dataset directory")
    ] = None,
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output report file (default: stdout)")
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Report format: json|csv|markdown|html"),
    ] = "markdown",
    pipeline: Annotated[
        Optional[str],
        typer.Option(
            "--pipeline",
            "-p",
            help="Explicit pipeline modules (e.g. 'metadata,motion{sample_rate=10}')",
        ),
    ] = None,
    modules_flag: Annotated[
        Optional[str],
        typer.Option(
            "--modules",
            help="Comma-separated module names (e.g. 'metadata,basic_quality,motion')",
        ),
    ] = None,
    jobs: Annotated[
        Optional[int],
        typer.Option(
            "--jobs", "-j", help="Parallel sidecar reads and job hint for capable backends"
        ),
    ] = None,
    quick: Annotated[
        bool,
        typer.Option("--quick", help="Quick scan (skip quality metrics)"),
    ] = False,
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Deep scan (all quality metrics, slower)"),
    ] = False,
    allow_provenance: Annotated[
        Optional[str],
        typer.Option(
            "--allow-provenance",
            help="Comma-separated extra provenance classes to run "
            "(adapted,own). Default runs published+utility only.",
        ),
    ] = None,
    required_field: Annotated[Optional[List[str]], typer.Option("--required-field")] = None,
    required_dataset_field: Annotated[
        Optional[List[str]], typer.Option("--required-dataset-field")
    ] = None,
    required_backend: Annotated[
        Optional[List[str]], typer.Option("--required-backend", help="MODULE=BACKEND")
    ] = None,
    compact_report: Annotated[bool, typer.Option("--compact-report")] = False,
) -> None:
    """Scan a dataset and generate a quality metrics report."""
    if format not in {"json", "csv", "markdown", "html"}:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(code=1)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)

    is_quiet = format in {"json", "csv"} and output is None

    if not is_quiet:
        console.print(f"[bold blue]Scanning dataset:[/bold blue] {dataset_path}")
        console.print(f"[bold]Output format:[/bold] {format}")

        if jobs:
            console.print(f"[bold]Parallel jobs:[/bold] {jobs}")
        if quick:
            console.print("[yellow]Quick scan mode enabled[/yellow]")
        if deep:
            console.print("[cyan]Deep scan mode enabled[/cyan]")

    config = AyaseConfig.load()
    if jobs is not None:
        config.general.parallel_jobs = jobs
    if allow_provenance:
        config.pipeline.allow_provenance = [
            c.strip() for c in allow_provenance.split(",") if c.strip()
        ]
    if dataset_path is None:
        dataset_path = config.pipeline.dataset_path
    if dataset_path is None:
        console.print("[red]Dataset path is required.[/red]")
        raise typer.Exit(code=1)

    if pipeline is not None:
        modules = _parse_pipeline_str(pipeline, config)
    elif modules_flag is not None:
        ModuleRegistry.prepare_named_lookup(config.pipeline.plugin_folders)
        module_names = [n.strip() for n in modules_flag.split(",") if n.strip()]
        modules = _instantiate_modules(module_names, config, provenance_opt_in=True)
    else:
        module_names = _select_modules(quick, deep, config)
        # A module list in the user's config file is an explicit choice (opt-in);
        # quick/deep/the balanced default stay provenance-gated.
        opt_in = bool(config.pipeline.modules) and not quick and not deep
        modules = _instantiate_modules(
            module_names, config, allow_empty=True, provenance_opt_in=opt_in
        )

    p = _configured_pipeline(modules, config, required_field, required_dataset_field, required_backend)
    samples = _iter_dataset_samples(dataset_path, parallel_jobs=config.general.parallel_jobs)
    _run_pipeline(p, samples)

    if format == "markdown":
        report = _write_markdown_report(p)
        if output:
            with atomic_output(output) as temporary:
                temporary.write_text(report, encoding="utf-8")
        else:
            console.print(report)
    elif output:
        p.export_report(output, format=format, compact=compact_report)
    else:
        if format == "json":
            write_json(p, sys.stdout, compact_report)
        elif format == "csv":
            write_csv(p, sys.stdout)
        elif format == "html":
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as tmp:
                tmp_path = Path(tmp.name)
            try:
                p.export_report(tmp_path, format="html")
                console.print(tmp_path.read_text(encoding="utf-8"))
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            console.print(f"[red]Unknown format: {format}[/red]")
            raise typer.Exit(code=1)

    _check_outputs(p)


@app.command()
def recover(
    journal: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
) -> None:
    """Recover a partial JSON report from an interrupted run's JSONL journal."""
    from ._reporting import recover_report

    try:
        count = recover_report(journal, output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        console.print(f"[red]Cannot recover report: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"Recovered {count} samples to {output}")


@app.command()
def run(
    paths: Annotated[List[Path], typer.Argument(help="Paths to files or directories")],
    pipeline: Annotated[
        str,
        typer.Option(
            "--pipeline",
            "-p",
            help="Pipeline configuration (e.g. 'metadata,motion{sample_rate=10}')",
        ),
    ],
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: json|csv|markdown"),
    ] = "json",
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Output file")] = None,
    recursive: Annotated[
        bool,
        typer.Option("--recursive/--no-recursive", help="Scan directories recursively"),
    ] = True,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every",
            help="Append partial results to a sibling JSONL journal every N samples until JSON export.",
        ),
    ] = 0,
    allow_provenance: Annotated[
        Optional[str],
        typer.Option(
            "--allow-provenance",
            help="Comma-separated extra provenance classes to run "
            "(adapted,own). Default runs published+utility only.",
        ),
    ] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with code 2 after exporting an incomplete run.")
    ] = False,
    required_field: Annotated[Optional[List[str]], typer.Option("--required-field")] = None,
    required_dataset_field: Annotated[
        Optional[List[str]], typer.Option("--required-dataset-field")
    ] = None,
    required_backend: Annotated[
        Optional[List[str]], typer.Option("--required-backend", help="MODULE=BACKEND")
    ] = None,
    compact_report: Annotated[bool, typer.Option("--compact-report")] = False,
) -> None:
    """Run a specific quality assessment pipeline on target paths."""
    if format not in {"json", "csv", "markdown"}:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(code=1)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)

    config = AyaseConfig.load()
    if allow_provenance:
        config.pipeline.allow_provenance = [
            c.strip() for c in allow_provenance.split(",") if c.strip()
        ]
    modules = _parse_pipeline_str(pipeline, config)
    p = _configured_pipeline(modules, config, required_field, required_dataset_field, required_backend)

    journal = None
    checkpoint_fn = None
    if checkpoint_every > 0 and format == "json" and output is not None:
        p.staged_cohort_size = min(p.staged_cohort_size, checkpoint_every)
        journal = CheckpointJournal(p, output)

        def _write_checkpoint(pipeline: Pipeline, count: int) -> None:
            if journal.pending:
                journal(pipeline, count)
                console.print(f"[dim]checkpoint: {count} samples journaled to {journal.path}[/dim]")

        checkpoint_fn = _write_checkpoint

    processed_count = _run_pipeline(
        p,
        _iter_input_samples(
            paths, recursive=recursive, parallel_jobs=config.general.parallel_jobs,
            include_missing=p.requirements.enabled,
        ),
        checkpoint_every=checkpoint_every,
        checkpoint_fn=checkpoint_fn,
    )
    if processed_count == 0 and not p.requirements.enabled:
        console.print("[yellow]No valid files found to process.[/yellow]")
        raise typer.Exit(code=0)

    if format == "json":
        if output:
            p.export_report(output, format="json", compact=compact_report)
            if journal is not None:
                journal.finish(p)
        else:
            write_json(p, sys.stdout, compact_report)
    elif format == "markdown":
        report = _write_markdown_report(p)
        if output:
            with atomic_output(output) as temporary:
                temporary.write_text(report, encoding="utf-8")
        else:
            console.print(report)
    elif format == "csv":
        if output:
            p.export_report(output, format="csv")
        else:
            write_csv(p, sys.stdout)
    else:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(code=1)

    # Persist a standalone report using the configured artifact directory and format.
    if compact_report:
        _export_artifacts(p, config, "run", compact=True)
    else:
        _export_artifacts(p, config, "run")
    _check_outputs(p)
    if strict and not p.get_run_status()["complete"]:
        raise typer.Exit(code=2)


@app.command()
def filter(
    dataset_path: Annotated[Path, typer.Argument(help="Path to dataset directory")],
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output directory")
    ] = None,
    min_score: Annotated[
        Optional[float],
        typer.Option(
            "--min-score", help="Keep samples with metric >= this (higher-is-better metrics)"
        ),
    ] = None,
    max_score: Annotated[
        Optional[float],
        typer.Option(
            "--max-score",
            help="Keep samples with metric <= this (lower-is-better metrics, e.g. niqe/brisque/lpips)",
        ),
    ] = None,
    metric: Annotated[
        str,
        typer.Option("--metric", help="Metric to filter by (default: blur_score)"),
    ] = "blur_score",
    mode: Annotated[
        str,
        typer.Option("--mode", help="Filter mode: symlink|copy|list"),
    ] = "list",
    aspect_ratio: Annotated[
        Optional[str],
        typer.Option("--aspect-ratio", help="Filter by aspect ratio (e.g., 16:9)"),
    ] = None,
    resolution: Annotated[
        Optional[str],
        typer.Option("--resolution", help="Filter by resolution (e.g., 1280x720)"),
    ] = None,
) -> None:
    """Filter dataset based on quality metrics."""
    # Validate --mode up front, before running the (expensive) pipeline or
    # creating any output directories.
    valid_modes = {"list", "copy", "symlink"}
    if mode not in valid_modes:
        console.print(
            f"[red]Unknown mode: {mode}. Expected one of: {', '.join(sorted(valid_modes))}.[/red]"
        )
        raise typer.Exit(code=1)

    console.print(f"[bold magenta]Filtering dataset:[/bold magenta] {dataset_path}")
    if output is not None:
        console.print(f"[bold]Output:[/bold] {output}")
    console.print(f"[bold]Mode:[/bold] {mode}")

    if min_score is not None:
        console.print(f"[bold]Minimum {metric}:[/bold] {min_score}")
    if max_score is not None:
        console.print(f"[bold]Maximum {metric}:[/bold] {max_score}")
    if aspect_ratio:
        console.print(f"[bold]Aspect ratio:[/bold] {aspect_ratio}")
    if resolution:
        console.print(f"[bold]Resolution:[/bold] {resolution}")

    if min_score is not None and metric in LOWER_IS_BETTER_METRICS:
        console.print(
            f"[yellow]Note: '{metric}' is a lower-is-better metric; --min-score keeps the "
            f"worst samples. Did you mean --max-score?[/yellow]"
        )

    config = AyaseConfig.load()
    module_names = _select_modules(quick=False, deep=False, config=config)
    modules = _instantiate_modules(module_names, config, allow_empty=True)
    pipeline = Pipeline(modules, execution_mode=config.general.execution_mode)

    samples = _iter_dataset_samples(dataset_path, parallel_jobs=config.general.parallel_jobs)
    _run_pipeline(pipeline, samples)

    target_ar = None
    if aspect_ratio:
        try:
            w, h = aspect_ratio.split(":")
            target_ar = float(w) / float(h)
        except Exception:
            console.print("[red]Invalid aspect ratio format; expected W:H[/red]")
            raise typer.Exit(code=1)

    target_res = None
    if resolution:
        try:
            w, h = resolution.lower().split("x")
            target_res = (int(w), int(h))
        except Exception:
            console.print("[red]Invalid resolution format; expected WxH[/red]")
            raise typer.Exit(code=1)

    score_filter = min_score is not None or max_score is not None
    skipped_missing = 0
    skipped_ar = 0
    skipped_res = 0
    candidates = []
    for sample in pipeline.results.values():
        if score_filter:
            # A missing metric is excluded (not treated as 0.0) and reported,
            # so it never silently passes or fails a score threshold.
            score = (
                sample.quality_metrics.model_dump().get(metric) if sample.quality_metrics else None
            )
            if score is None:
                skipped_missing += 1
                continue
            if min_score is not None and score < min_score:
                continue
            if max_score is not None and score > max_score:
                continue
        if target_ar is not None:
            if sample.aspect_ratio is None:
                skipped_ar += 1
                continue
            if abs(sample.aspect_ratio - target_ar) > 0.01:
                continue
        if target_res is not None:
            if sample.width is None or sample.height is None:
                skipped_res += 1
                continue
            if (sample.width, sample.height) != target_res:
                continue
        candidates.append(sample)

    if skipped_missing:
        console.print(
            f"[yellow]{skipped_missing} samples skipped: metric '{metric}' missing[/yellow]"
        )
    if skipped_ar:
        console.print(f"[yellow]{skipped_ar} samples skipped: aspect ratio unknown[/yellow]")
    if skipped_res:
        console.print(f"[yellow]{skipped_res} samples skipped: resolution unknown[/yellow]")

    if mode == "list":
        for sample in candidates:
            console.print(str(sample.path))
        return

    if not output:
        console.print("[red]Output directory required for copy/symlink modes.[/red]")
        raise typer.Exit(code=1)

    output.mkdir(parents=True, exist_ok=True)
    dataset_root = dataset_path.resolve()
    for sample in candidates:
        # Mirror the dataset-relative directory structure so duplicate basenames
        # living in different subdirectories don't overwrite one another.
        try:
            rel = sample.path.resolve().relative_to(dataset_root)
        except ValueError:
            rel = Path(sample.path.name)
        dest = output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(sample.path, dest)
        else:  # symlink (mode already validated above)
            try:
                os.symlink(sample.path.resolve(), dest)
            except OSError:
                shutil.copy2(sample.path, dest)


@app.command()
def stats(
    dataset_path: Annotated[Path, typer.Argument(help="Path to dataset directory")],
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: text|json|html"),
    ] = "text",
    chart: Annotated[
        bool,
        typer.Option("--chart", help="Generate charts (requires HTML format)"),
    ] = False,
) -> None:
    """Generate statistics and distribution analysis."""
    if format not in {"text", "json", "html"}:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]Generating statistics for:[/bold cyan] {dataset_path}")
    console.print(f"[bold]Format:[/bold] {format}")

    if chart:
        console.print("[bold]Charts enabled[/bold]")

    config = AyaseConfig.load()
    module_names = _select_modules(quick=True, deep=False, config=config)
    modules = _instantiate_modules(module_names, config, allow_empty=True)
    pipeline = Pipeline(modules, execution_mode=config.general.execution_mode)
    samples = _iter_dataset_samples(dataset_path, parallel_jobs=config.general.parallel_jobs)
    _run_pipeline(pipeline, samples)

    if format == "json":
        console.print_json(data=pipeline.stats.model_dump())
        return
    if format == "html":
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as tmp:
            tmp_path = Path(tmp.name)
        try:
            pipeline.export_report(tmp_path, format="html")
            console.print(tmp_path.read_text(encoding="utf-8"))
        finally:
            tmp_path.unlink(missing_ok=True)
        return
    if format != "text":
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(code=1)

    stats = pipeline.stats
    console.print(f"Total samples: {stats.total_samples}")
    console.print(f"Valid samples: {stats.valid_samples}")
    console.print(f"Invalid samples: {stats.invalid_samples}")


# Modules subcommand
modules_app = typer.Typer(help="Inspect available pipeline modules and plugins")
app.add_typer(modules_app, name="modules")


@modules_app.command("list")
def modules_list(
    provenance: Annotated[
        Optional[str],
        typer.Option(
            "--provenance",
            help="Only show modules having at least one output field of this "
            "provenance class (published|adapted|own|utility).",
        ),
    ] = None,
) -> None:
    """List all discovered pipeline modules (built-in + plugins)."""
    config = AyaseConfig.load()
    _discover_all_modules(config)
    all_modules = ModuleRegistry.list_modules()

    if not all_modules:
        console.print("[yellow]No modules discovered.[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="Available Modules")
    table.add_column("Name", style="cyan")
    table.add_column("Provenance", style="magenta")
    table.add_column("Readiness", style="yellow")
    table.add_column("Availability", style="yellow")
    table.add_column("Description", style="white")
    shown = 0
    for name in sorted(all_modules):
        prov_map: Dict[str, str] = {}
        cls = ModuleRegistry.get_module(name)
        if cls is not None:
            try:
                prov_map = cls.field_provenance()
            except Exception:
                prov_map = {}
        classes = sorted(set(prov_map.values()))
        if not classes and isinstance(getattr(cls, "provenance", None), str):
            classes = [cls.provenance]
        prov_label = ",".join(classes) if classes else "—"
        if provenance and provenance not in classes:
            continue
        availability = (
            "external backend required"
            if cls is not None and cls.resolved_implementation_status() == "unimplemented"
            else "check dependencies"
        )
        readiness = cls.resolved_implementation_status() if cls is not None else "unknown"
        table.add_row(name, prov_label, readiness, availability, all_modules[name])
        shown += 1
    console.print(table)
    if provenance:
        console.print(
            f"\n[dim]{shown} of {len(all_modules)} module(s) "
            f"with provenance '{provenance}'[/dim]"
        )
    else:
        console.print(f"\n[dim]{len(all_modules)} module(s) total[/dim]")


@modules_app.command("check")
def modules_check() -> None:
    """Verify import/readiness using discovery and declared package requirements."""
    config = AyaseConfig.load()
    _discover_all_modules(config)
    all_modules = ModuleRegistry.list_modules()
    readiness = ModuleRegistry.readiness_report()

    if not all_modules and not readiness:
        console.print("[yellow]No modules discovered.[/yellow]")
        raise typer.Exit(code=0)

    errors = 0
    for name, info in sorted(readiness.items()):
        if info.get("status") != "ready":
            error = info.get("error") or "import failed"
            console.print(f"  [red]FAIL[/red] {name}: {error}")
            errors += 1

    for name in sorted(all_modules):
        cls = ModuleRegistry.get_module(name)
        module = None
        try:
            module = cls(config=runtime_module_config(config))
            missing = module._check_required_packages()
            if missing:
                console.print(
                    f"  [red]FAIL[/red] {name}: missing declared packages: {', '.join(missing)}"
                )
                errors += 1
                continue
            module.on_mount()
            if not getattr(module, "_mounted", False):
                console.print(f"  [red]FAIL[/red] {name}: module did not mount successfully")
                errors += 1
                continue
            console.print(f"  [green]OK[/green]  {name}")
        except Exception as e:
            console.print(f"  [red]FAIL[/red] {name}: {e}")
            errors += 1
        finally:
            if module is not None:
                try:
                    module.on_dispose()
                except Exception as e:
                    console.print(f"  [red]FAIL[/red] {name}: cleanup failed: {e}")
                    errors += 1

    if errors:
        console.print(f"\n[red]{errors} module(s) failed to load.[/red]")
        raise typer.Exit(code=1)
    console.print(f"\n[green]All {len(all_modules)} module(s) loaded successfully.[/green]")


@modules_app.command("docs")
def modules_docs(
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output file (default: METRICS.md)")
    ] = None,
    run_tests: Annotated[
        bool, typer.Option("--run-tests/--no-tests", help="Run tests and show pass/fail status")
    ] = True,
    module_index: Annotated[
        Optional[Path], typer.Option("--module-index", help="Write the packaged lookup index")
    ] = None,
) -> None:
    """Generate METRICS.md with charts, test status, and version info.

    Single command to regenerate everything:
        ayase modules docs -o METRICS.md --run-tests

    Discovery is intentionally limited to modules shipped with ayase —
    user-local plugin folders are skipped so the published doc reflects
    the package contents, not whichever experiments live in `plugins/`.
    """
    ModuleRegistry.discover_modules()

    from .metrics_doc import generate_metrics_doc

    if run_tests:
        console.print("[cyan]Running tests to collect status...[/cyan]")
    content = generate_metrics_doc(run_tests=run_tests)

    if output:
        output.write_text(content, encoding="utf-8")
        console.print(f"[green]Written to {output}[/green]")
        # List generated charts
        docs_dir = Path("docs")
        if docs_dir.exists():
            charts = [f for f in docs_dir.iterdir() if f.suffix == ".png"]
            if charts:
                console.print(f"[green]Generated {len(charts)} charts in docs/[/green]")
    else:
        print(content)
    if module_index is not None:
        from ._module_index import write_module_index

        write_module_index(module_index)
        console.print(f"[green]Written module index to {module_index}[/green]")


@modules_app.command("models")
def modules_models(
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output file (default: stdout)")
    ] = None,
    fetch_licenses: Annotated[
        bool,
        typer.Option(
            "--fetch-licenses/--no-fetch-licenses",
            help="Query HuggingFace API for license/download metadata",
        ),
    ] = True,
) -> None:
    """Generate MODELS.md catalog of all ML models and weights.

    Limited to packaged modules; local plugin folders are ignored so the
    published catalog reflects what ships with ayase.
    """
    ModuleRegistry.discover_modules()

    from .models_doc import generate_models_doc

    content = generate_models_doc(fetch_licenses=fetch_licenses)

    if output:
        output.write_text(content, encoding="utf-8")
        console.print(f"[green]Written to {output}[/green]")
    else:
        print(content)


@modules_app.command("sync-readme")
def modules_sync_readme(
    readme: Annotated[Path, typer.Option("--readme", "-r", help="README.md path")] = Path(
        "README.md"
    ),
) -> None:
    """Update module/field counts in README.md to match reality.

    Counts only packaged modules (skips user plugin folders) so README
    matches METRICS.md / MODELS.md.
    """
    if not readme.exists():
        console.print(f"[red]{readme} not found[/red]")
        raise typer.Exit(code=1)

    from .release import sync_readme_counts

    result = sync_readme_counts(readme)
    if result.changed:
        console.print(
            f"[green]Updated README.md: {result.modules} modules, "
            f"{result.metrics} metrics, {result.categories} categories[/green]"
        )
    else:
        console.print(
            f"[green]README.md already up to date "
            f"({result.modules} modules, {result.metrics} metrics, "
            f"{result.categories} categories)[/green]"
        )


# Release subcommand
release_app = typer.Typer(help="Prepare versioned releases")
app.add_typer(release_app, name="release")


@release_app.command("prepare")
def release_prepare(
    version: Annotated[str, typer.Argument(help="Release version, e.g. 0.1.53")],
    release_date: Annotated[
        Optional[str],
        typer.Option("--date", help="Release date for CHANGELOG.md (YYYY-MM-DD)"),
    ] = None,
    regenerate_docs: Annotated[
        bool,
        typer.Option(
            "--docs/--no-docs", help="Regenerate METRICS.md, MODELS.md, and README counts"
        ),
    ] = True,
    run_doc_tests: Annotated[
        bool,
        typer.Option("--run-tests/--no-tests", help="Collect live test status in METRICS.md"),
    ] = False,
    fetch_licenses: Annotated[
        bool,
        typer.Option(
            "--fetch-licenses/--no-fetch-licenses", help="Query HF metadata for MODELS.md"
        ),
    ] = False,
) -> None:
    """Bump version, promote CHANGELOG.md, and refresh generated release docs."""

    from .release import prepare_release

    try:
        result = prepare_release(
            version,
            root=Path("."),
            release_date=release_date,
            regenerate_docs=regenerate_docs,
            run_doc_tests=run_doc_tests,
            fetch_licenses=fetch_licenses,
        )
    except Exception as e:
        console.print(f"[red]Release preparation failed: {e}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Prepared release {result.version}[/green]")
    console.print(
        "Updated: "
        f"pyproject.toml={result.pyproject_changed}, "
        f"src/ayase/__init__.py={result.init_changed}, "
        f"CHANGELOG.md={result.changelog_changed}"
    )
    if result.metrics_written:
        console.print("[green]Written METRICS.md[/green]")
    if result.models_written:
        console.print("[green]Written MODELS.md[/green]")
    if result.readme:
        console.print(
            f"[green]README counts: {result.readme.modules} modules, "
            f"{result.readme.metrics} metrics, {result.readme.categories} categories[/green]"
        )


# Config subcommand
config_app = typer.Typer(help="Manage configuration")
app.add_typer(config_app, name="config")


@config_app.command("init")
def config_init() -> None:
    """Initialize default config."""
    console.print("[bold]Initializing default config...[/bold]")
    config = AyaseConfig.load()
    path = Path("ayase.toml")
    if path.exists():
        console.print("[yellow]ayase.toml already exists; not overwriting.[/yellow]")
        return
    config.save(path)
    console.print(f"[green]Wrote default config to {path}[/green]")


@config_app.command("show")
def config_show() -> None:
    """Show current config."""
    console.print("[bold]Current configuration:[/bold]")
    config = AyaseConfig.load()
    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    for key, value in config.model_dump().items():
        table.add_row(str(key), json.dumps(value, default=str))
    console.print(table)


@config_app.command("edit")
def config_edit() -> None:
    """Edit config in $EDITOR."""
    path = Path("ayase.toml")
    if not path.exists():
        AyaseConfig.load().save(path)
    editor = os.environ.get("EDITOR")
    if not editor:
        editor = "notepad" if os.name == "nt" else "vi"
    console.print(f"[bold]Opening config in editor ({editor})...[/bold]")
    subprocess.run([editor, str(path)])


@config_app.command("validate")
def config_validate() -> None:
    """Validate config file."""
    console.print("[bold green]Validating config file...[/bold green]")
    try:
        AyaseConfig.load()
        console.print("[green]Configuration is valid.[/green]")
    except Exception as e:
        console.print(f"[red]Configuration invalid: {e}[/red]")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
