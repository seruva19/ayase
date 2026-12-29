"""Subprocess worker for managed metric modules.

This module is an internal entry point. Protocol data travels through binary pipes. The worker sends backend output
to the log stream before importing the target module.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import traceback
from copy import deepcopy
from itertools import chain
from typing import Any, BinaryIO, Dict, Iterator, List, Mapping, MutableMapping, Optional
from weakref import WeakValueDictionary

from ayase._managed_protocol import dump_sample, read_message, write_message
from ayase.models import QualityMetrics, Sample, observe_metric_writes
from ayase.pipeline import Pipeline, PipelineModule, _Attempt


def _resolve_class(module_name: str, qualname: str) -> type:
    value: Any = importlib.import_module(module_name)
    for component in qualname.split("."):
        value = getattr(value, component)
    if not isinstance(value, type):
        raise TypeError(f"Managed module target is not a class: {module_name}.{qualname}")
    return value


def _copy_sample(target: Sample, document: Mapping[str, Any]) -> Sample:
    updated = Sample.model_validate(document)
    for field in Sample.model_fields:
        setattr(target, field, deepcopy(getattr(updated, field)))
    return target


def _samples(
    records: List[Dict[str, Any]], identities: MutableMapping[str, Sample]
) -> List[Sample]:
    samples: List[Sample] = []
    for record in records:
        token = str(record["token"])
        sample = identities.get(token)
        if sample is None:
            sample = Sample.model_validate(record["sample"])
            identities[token] = sample
        else:
            _copy_sample(sample, record["sample"])
        samples.append(sample)
    return samples


def _dump_samples(samples: List[Sample]) -> List[Dict[str, Any]]:
    return [dump_sample(sample) for sample in samples]


def _dataset_metrics(pipeline: Pipeline, before: Mapping[str, Any]) -> Dict[str, Any]:
    after = pipeline.stats.model_dump(mode="json")
    return {
        key: value
        for key, value in after.items()
        if before.get(key) != value and key not in {"metric_provenance", "metric_backends"}
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--qualname", required=True)
    args = parser.parse_args()

    with (
        os.fdopen(os.dup(sys.stdin.fileno()), "rb") as requests,
        os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies,
        open(os.devnull, "rb") as null_input,
    ):
        os.dup2(null_input.fileno(), sys.stdin.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        if os.name == "nt":
            # Windows subprocesses can inherit Win32 handles independently of CRT fds.
            import ctypes
            import msvcrt
            from ctypes.wintypes import HANDLE

            kernel = ctypes.windll.kernel32
            kernel.SetStdHandle(-10, HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno())))
            kernel.SetStdHandle(-11, HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno())))
        return _serve(args, requests, replies)


def _requests(stream: BinaryIO) -> Iterator[Dict[str, Any]]:
    while True:
        try:
            yield read_message(stream)
        except EOFError:
            return


def _serve(args: argparse.Namespace, requests: BinaryIO, replies: BinaryIO) -> int:
    messages = _requests(requests)
    first = next(messages, None)
    if first is None:
        return 0
    if first.get("operation") != "mount":
        raise ValueError("Managed worker expects mount as its first operation")
    config = dict(first["payload"]["config"])
    config["_ayase_managed_worker"] = True
    module_class = _resolve_class(args.module, args.qualname)
    module = module_class(config)
    pipeline = Pipeline([module])
    module.pipeline = pipeline
    pending_sidecars: list[Dict[str, Any]] = []
    identities: MutableMapping[str, Sample] = WeakValueDictionary()
    active_tokens: Dict[int, str] = {}

    def _resolve_token(sample: Sample) -> Optional[str]:
        tok = active_tokens.get(id(sample))
        if tok is not None:
            return tok
        for existing_tok, existing_sample in list(identities.items()):
            if existing_sample is sample:
                return existing_tok
        return None

    def _normalize_json(value: Any) -> Any:
        import json
        from ayase.sidecar import _native

        return json.loads(json.dumps(value, allow_nan=False, default=_native))

    def _worker_record_sidecar(
        sample: Sample,
        method: str,
        payload: Dict[str, Any],
        *,
        summary: Optional[Dict[str, Any]] = None,
        coverage: Optional[float] = None,
        schema_version: int = 1,
    ) -> Any:
        from ayase.sidecar import SidecarRef

        if not isinstance(payload, dict):
            raise ValueError("Sidecar payload must be an object")
        native_payload = _normalize_json(payload)
        native_summary = _normalize_json(summary) if summary is not None else None
        native_coverage = _normalize_json(coverage) if coverage is not None else None
        pending_sidecars.append(
            {
                "dataset": False,
                "token": _resolve_token(sample),
                "sample_path": str(sample.path),
                "method": method,
                "payload": native_payload,
                "summary": native_summary,
                "coverage": native_coverage,
                "schema_version": schema_version,
            }
        )
        return SidecarRef(
            run_id="managed-worker",
            sample_key=str(sample.path),
            candidate_id=(
                str(sample.metadata["candidate_id"])
                if sample.metadata.get("candidate_id") is not None
                else None
            ),
            method=method,
            schema_version=schema_version,
            path=f"{method}.jsonl",
            offset=0,
            length=0,
            sha256="",
            summary=dict(native_summary or {}),
            coverage=native_coverage,
        )

    def _worker_record_dataset_sidecar(
        method: str,
        payload: Dict[str, Any],
        *,
        summary: Optional[Dict[str, Any]] = None,
        coverage: Optional[float] = None,
        schema_version: int = 1,
    ) -> Any:
        from ayase.sidecar import SidecarRef

        if not isinstance(payload, dict):
            raise ValueError("Sidecar payload must be an object")
        native_payload = _normalize_json(payload)
        native_summary = _normalize_json(summary) if summary is not None else None
        native_coverage = _normalize_json(coverage) if coverage is not None else None
        pending_sidecars.append(
            {
                "dataset": True,
                "method": method,
                "payload": native_payload,
                "summary": native_summary,
                "coverage": native_coverage,
                "schema_version": schema_version,
            }
        )
        return SidecarRef(
            run_id="managed-worker",
            sample_key="",
            candidate_id=None,
            method=method,
            schema_version=schema_version,
            path=f"{method}.jsonl",
            offset=0,
            length=0,
            sha256="",
            summary=dict(native_summary or {}),
            coverage=native_coverage,
        )

    pipeline.record_sidecar = _worker_record_sidecar  # type: ignore[method-assign]
    pipeline.record_dataset_sidecar = _worker_record_dataset_sidecar  # type: ignore[method-assign]
    reported_stats = pipeline.stats.model_dump(mode="json")

    for request in chain((first,), messages):
        stats_before = pipeline.stats.model_copy(deep=True)
        pipeline._invalid_dataset_values = 0
        pending_sidecars.clear()
        active_tokens.clear()
        try:
            operation = request["operation"]
            payload = request.get("payload", {})
            if operation == "mount":
                module.on_mount()
                backend = getattr(module, "_backend", "not-declared")
                if backend is not None and not isinstance(backend, bool):
                    backend = str(backend)
                ml_available = getattr(module, "_ml_available", "not-declared")
                unavailable = backend in {None, "unavailable"} or ml_available is False
                result: Dict[str, Any] = {
                    "mounted": bool(module._mounted) and not unavailable,
                    "backend": backend,
                    "ml_available": ml_available,
                }
            elif operation == "on_execute":
                module.on_execute()
                result = {}
            elif operation == "process":
                record = payload["record"]
                sample = _samples([record], identities)[0]
                active_tokens[id(sample)] = str(record["token"])
                written: Dict[int, set[str]] = {}
                with observe_metric_writes(
                    lambda metrics, field: written.setdefault(id(metrics), set()).add(field)
                ):
                    processed = _Attempt(sample, pipeline._metric_state(sample)).run(module)
                identities[str(record["token"])] = processed
                active_tokens[id(processed)] = str(record["token"])
                result = {
                    "sample": dump_sample(processed),
                    "written_fields": sorted(
                        written.get(id(processed.quality_metrics), set())
                        if isinstance(processed.quality_metrics, QualityMetrics)
                        else ()
                    ),
                }
            elif operation == "process_batch":
                records = payload["records"]
                written = {}
                with observe_metric_writes(
                    lambda metrics, field: written.setdefault(id(metrics), set()).add(field)
                ):
                    samples = _samples(records, identities)
                    for record, row in zip(records, samples):
                        active_tokens[id(row)] = str(record["token"])
                    if type(module).process_batch is PipelineModule.process_batch:
                        processed_samples = module.process_batch(list(samples))
                    else:
                        pipeline._decode_errors.clear()
                        processed_samples = list(samples)
                        attempts = {
                            i: _Attempt(row, pipeline._metric_state(row))
                            for i, row in enumerate(samples)
                        }
                        pipeline._run_custom_batch(module, attempts, processed_samples)
                        del attempts
                for record, sample in zip(records, processed_samples):
                    identities[str(record["token"])] = sample
                    active_tokens[id(sample)] = str(record["token"])
                result = {
                    "samples": _dump_samples(processed_samples),
                    "written_fields": [
                        (
                            sorted(written.get(id(sample.quality_metrics), set()))
                            if isinstance(sample.quality_metrics, QualityMetrics)
                            else []
                        )
                        for sample in processed_samples
                    ],
                }
            elif operation == "post_process":
                records = payload["records"]
                samples = _samples(records, identities)
                for record, row in zip(records, samples):
                    active_tokens[id(row)] = str(record["token"])
                written = {}
                with observe_metric_writes(
                    lambda metrics, field: written.setdefault(id(metrics), set()).add(field)
                ):
                    module.post_process(samples)
                result = {
                    "samples": _dump_samples(samples),
                    "written_fields": [
                        (
                            sorted(written.get(id(sample.quality_metrics), set()))
                            if isinstance(sample.quality_metrics, QualityMetrics)
                            else []
                        )
                        for sample in samples
                    ],
                }
            elif operation == "retained":
                result = {"tokens": list(identities)}
            elif operation == "on_dispose":
                records = payload.get("records", [])
                retained = _samples(records, identities)
                for record, row in zip(records, retained):
                    active_tokens[id(row)] = str(record["token"])
                written = {}
                with observe_metric_writes(
                    lambda metrics, field: written.setdefault(id(metrics), set()).add(field)
                ):
                    module.on_dispose()
                changed = {}
                for record, item in zip(records, retained):
                    document = dump_sample(item)
                    fields = sorted(written.get(id(item.quality_metrics), ()))
                    if fields or document != record["sample"]:
                        changed[record["token"]] = {"sample": document, "fields": fields}
                result = {"changed": changed}
            else:
                raise ValueError(f"Unknown managed worker operation: {operation}")
            if operation == "on_dispose" and config.get("profile_resources"):
                from ayase._profiling import process_peaks

                result["process_peaks"] = process_peaks()
            pipeline._sanitize_stats(stats_before)
            if pipeline._invalid_dataset_values:
                result["invalid_dataset_values"] = pipeline._invalid_dataset_values
            if pending_sidecars:
                result["sidecars"] = list(pending_sidecars)
            result["dataset_metrics"] = _dataset_metrics(pipeline, reported_stats)
            next_stats = pipeline.stats.model_dump(mode="json")
            write_message(replies, {"ok": True, "result": result})
            reported_stats = next_stats
            if operation == "on_dispose":
                return 0
        except Exception as exc:
            pipeline.stats = stats_before
            write_message(
                replies,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        finally:
            # Loop locals must not keep the last batch or post-process cohort alive.
            sample = processed = samples = processed_samples = records = record = None
            row = retained = item = None
            active_tokens.clear()
            result = {}
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
