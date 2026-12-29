"""Bridge pipeline modules into dependency-isolated persistent workers."""

from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import re
import subprocess
import sys
import types
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import nullcontext, suppress
from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ._managed_protocol import dump_sample, read_message, write_message
from .managed_runtime import _terminate_tree, ensure_managed_environment
from .models import Sample

logger = logging.getLogger(__name__)

_CORE_REQUIREMENTS = (
    "pydantic>=2.5,<3",
    "pydantic-settings>=2.1,<3",
    "numpy>=1.24,<2",
    "opencv-python>=4.9,<4.12",
    "pillow>=10.2,<13",
    "rich>=13.7,<15",
    "tqdm>=4.66,<5",
    "tomli>=2,<3;python_version<'3.11'",
    "tomli-w>=1,<2",
)
_SETUP_TIMEOUT = 7200.0
_DEFAULT_OPERATION_TIMEOUT = 1800.0
_METHODS = ("process", "process_batch", "post_process", "on_execute", "on_dispose")
_WORKER_BOOTSTRAP = """\
import importlib.util
import runpy
import sys
from pathlib import Path

package = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location(
    "ayase", package / "__init__.py", submodule_search_locations=[str(package)]
)
ayase = importlib.util.module_from_spec(spec)
sys.modules["ayase"] = ayase
spec.loader.exec_module(ayase)
runpy.run_module("ayase._managed_module_worker", run_name="__main__", alter_sys=True)
"""


def _dependency_for(name: str) -> Any:
    try:
        from .backend_dependencies import get_backend_dependency
    except ImportError:
        return None
    return get_backend_dependency(name)


def _managed_requirements(dependency: Any) -> Sequence[str]:
    from .backend_dependencies import managed_requirements

    return _requirements_with_core(managed_requirements(dependency))


def _managed_pip_options(dependency: Any) -> Sequence[str]:
    from .backend_dependencies import managed_pip_options

    return tuple(str(item) for item in managed_pip_options(dependency))


def _creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", requirement)
    return match.group(1).lower().replace("_", "-") if match else requirement


def _requirements_with_core(requirements: Sequence[str]) -> Sequence[str]:
    declared = {_requirement_name(item) for item in requirements}
    if "opencv-python-headless" in declared:
        declared.add("opencv-python")
    core = [item for item in _CORE_REQUIREMENTS if _requirement_name(item) not in declared]
    return (*core, *requirements)


def _copy_sample(
    target: Sample, updated: Sample, written_fields: Sequence[str] = ()
) -> Sample:
    for field in Sample.model_fields:
        setattr(target, field, deepcopy(getattr(updated, field)))
    if target.quality_metrics is not None:
        for field in written_fields:
            if field in type(target.quality_metrics).model_fields:
                setattr(target.quality_metrics, field, getattr(target.quality_metrics, field))
    return target


def _json_value(value: Any, location: str = "config") -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _json_value(value.value, location)
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{location}[]") for item in value]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"Managed module {location} contains a non-string mapping key")
        return {key: _json_value(item, f"{location}.{key}") for key, item in value.items()}
    raise TypeError(
        f"Managed module {location} contains unsupported {type(value).__name__}; "
        "use JSON values, pathlib.Path, or Enum"
    )


def _worker_environment(module: Any, interpreter: Path) -> Dict[str, str]:
    environment = os.environ.copy()
    if environment.get("MPLBACKEND") == "module://matplotlib_inline.backend_inline":
        environment["MPLBACKEND"] = "Agg"
    cache_root = Path(module.config.get("models_dir", "models")).resolve() / ".ayase" / "cache"
    environment["HF_HOME"] = str(cache_root / "huggingface")
    environment["TORCH_HOME"] = str(cache_root / "torch")
    Path(environment["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(environment["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)

    conda_prefix = interpreter.parent if os.name == "nt" else interpreter.parent.parent
    if (conda_prefix / "conda-meta").is_dir():
        environment["CONDA_PREFIX"] = str(conda_prefix)
        native_paths = [conda_prefix / "Library" / "bin", conda_prefix / "Scripts", conda_prefix]
        if os.name != "nt":
            native_paths = [conda_prefix / "bin"]
        environment["PATH"] = os.pathsep.join(
            [*(str(path) for path in native_paths), environment.get("PATH", "")]
        )
    return environment


class ManagedModuleBridge:
    """Own one persistent isolated worker and proxy a module's lifecycle to it."""

    def __init__(self, module: Any, interpreter: Path, runtime_root: Path) -> None:
        self.module = module
        self.interpreter = interpreter
        self.runtime_root = runtime_root
        self.timeout = float(
            module.config.get("managed_operation_timeout", _DEFAULT_OPERATION_TIMEOUT)
        )
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("managed_operation_timeout must be finite and positive")
        self._originals: Dict[str, Callable[..., Any]] = {
            name: getattr(module, name) for name in _METHODS
        }
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._transport: Optional[ThreadPoolExecutor] = None
        self._log_stream: Any = None
        self.backend_identity: Optional[str] = None

    def start(self) -> None:
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        config = dict(self.module.config)
        config["_ayase_managed_worker"] = True
        config_payload = _json_value(config)
        log_path = self.runtime_root / "worker.log"
        self._log_stream = log_path.open("a", encoding="utf-8")
        environment = _worker_environment(self.module, self.interpreter)
        command = [
            str(self.interpreter),
            # Import the installed Ayase package without exposing its sibling packages.
            "-c",
            _WORKER_BOOTSTRAP,
            str(_package_root() / "ayase"),
            "--module",
            type(self.module).__module__,
            "--qualname",
            type(self.module).__qualname__,
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log_stream,
                env=environment,
                creationflags=_creation_flags(),
                start_new_session=os.name != "nt",
            )
            self._transport = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ayase-worker")
            response = self.request("mount", {"config": config_payload}, timeout=_SETUP_TIMEOUT)
            if not response.get("mounted"):
                raise RuntimeError(
                    f"Managed worker did not make module {self.module.name} available "
                    f"(backend={response.get('backend')!r}, "
                    f"ml_available={response.get('ml_available')!r})"
                )
        except BaseException:
            self._close_worker()
            raise
        backend = response.get("backend")
        self.backend_identity = str(backend) if backend else None
        self._forward_dataset_metrics(response)
        self._bind_proxies()

    def _bind_proxies(self) -> None:
        from .pipeline import PipelineModule

        self.module.process = types.MethodType(
            lambda _module, sample: self.process(sample), self.module
        )
        self.module.process_batch = types.MethodType(
            lambda _module, samples: self.process_batch(samples), self.module
        )
        if type(self.module).post_process is not PipelineModule.post_process:
            self.module.post_process = types.MethodType(
                lambda _module, samples: self.post_process(samples), self.module
            )
        self.module.on_execute = types.MethodType(lambda _module: self.on_execute(), self.module)
        self.module.on_dispose = types.MethodType(lambda _module: self.dispose(), self.module)

    def request(
        self, operation: str, payload: Mapping[str, Any], *, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        process, transport = self._process, self._transport
        if process is None or transport is None or process.poll() is not None:
            raise RuntimeError("Managed module worker is not running")
        profile = getattr(self.module.pipeline, "_profile", None)
        measurement = (
            profile.measure(f"rpc.{self.module.name}.{operation}") if profile else nullcontext()
        )
        try:
            with measurement:
                future = transport.submit(
                    self._exchange, process, {"operation": operation, "payload": payload}
                )
                response = future.result(timeout=self.timeout if timeout is None else timeout)
        except FutureTimeout as exc:
            self._close_worker()
            raise TimeoutError(
                f"Managed worker operation {operation!r} timed out for {self.module.name}"
            ) from exc
        except (EOFError, OSError, ValueError) as exc:
            self._close_worker()
            raise RuntimeError(
                f"Managed worker transport failed for {self.module.name}: {exc}; "
                f"log: {self.runtime_root / 'worker.log'}"
            ) from exc
        except KeyboardInterrupt:
            self._close_worker()
            raise
        if not response.get("ok"):
            raise RuntimeError(
                f"Managed worker {operation!r} failed for {self.module.name}: "
                f"{response.get('error')}\n{response.get('traceback', '')}"
            )
        result = dict(response.get("result", {}))
        if profile and "process_peaks" in result:
            profile.workers[self.module.name] = result["process_peaks"]
        return result

    @staticmethod
    def _exchange(
        process: subprocess.Popen[bytes], message: Mapping[str, Any]
    ) -> Dict[str, Any]:
        assert process.stdin is not None and process.stdout is not None
        write_message(process.stdin, message)
        return read_message(process.stdout)

    def _record_sample_error(self, sample: Sample, operation: str, exc: Exception) -> Sample:
        from .pipeline import Pipeline

        detail = f"managed backend {operation} failed: {type(exc).__name__}: {exc}"
        logger.error("Module %s %s", self.module.name, detail)
        Pipeline._register_module_failure(sample, self.module.name, detail)
        return sample

    @staticmethod
    def _record(sample: Sample) -> Dict[str, Any]:
        return {"token": str(id(sample)), "sample": dump_sample(sample)}

    def _forward_dataset_metrics(self, result: Mapping[str, Any]) -> None:
        pipeline = self.module.pipeline
        if pipeline is not None:
            invalid = result.get("invalid_dataset_values", 0)
            if invalid:
                pipeline._invalid_dataset_values += invalid
                logger.warning("Rejected %d non-finite dataset values from %s", invalid, self.module.name)
            previous = getattr(pipeline, "_active_dataset_module", None)
            pipeline._active_dataset_module = self.module
            try:
                for name, value in result.get("dataset_metrics", {}).items():
                    pipeline.add_dataset_metric(name, value)
            finally:
                pipeline._active_dataset_module = previous

    def _apply_reply(
        self, samples: List[Sample], result: Mapping[str, Any], *, single: bool = False
    ) -> List[Sample]:
        from .pipeline import Pipeline, _Attempt, _non_finite_count

        if result.get("ok") is False or result.get("error") or result.get("failed"):
            raise RuntimeError(result.get("error") or "managed operation failed")
        documents = [result["sample"]] if single else result["samples"]
        written = [result.get("written_fields", [])] if single else result.get(
            "written_fields", [[] for _ in samples]
        )
        if not isinstance(documents, list) or len(documents) != len(samples) or len(written) != len(samples):
            raise RuntimeError("managed worker returned a different batch size")
        # Validate the entire response before changing any host-owned object.
        invalid_counts = [
            doc.get("_non_finite_count") or _non_finite_count(doc.get("quality_metrics"))
            for doc in documents
        ]
        updates = [
            Sample.model_validate({**doc, "quality_metrics": None} if invalid else doc)
            for doc, invalid in zip(documents, invalid_counts)
        ]
        if any(item.path != target.path for item, target in zip(updates, samples)) or any(
            not isinstance(fields, list) or not all(isinstance(f, str) for f in fields)
            for fields in written
        ):
            raise RuntimeError("invalid managed worker positions or fields")
        success = True
        committed_by_token: Dict[str, Sample] = {}
        failed_tokens: set[str] = set()
        for target, item, doc, fields, invalid in zip(
            samples, updates, documents, written, invalid_counts
        ):
            tok = str(id(target))
            if invalid:
                Pipeline._register_module_failure(
                    target, self.module.name, f"non-finite metric values ({invalid})",
                    non_finite=invalid,
                )
                failed_tokens.add(tok)
                success = False
                continue
            attempt = _Attempt(target, Pipeline._metric_state(target))
            error = str(doc.get("error") or "")
            if doc.get("ok") is False or doc.get("failed"):
                error = error or "managed position failed"
            committed = attempt.finish(self.module, item, error)
            if committed is item:
                _copy_sample(target, item, fields)
                committed_by_token[tok] = target
            else:
                failed_tokens.add(tok)
                success = False
        if success:
            self._forward_dataset_metrics(result)
        elif self.module.pipeline is not None:
            self.module.pipeline._invalid_dataset_values += result.get("invalid_dataset_values", 0)
        extra_targets = result.get("_extra_sidecar_targets")
        if isinstance(extra_targets, Mapping):
            for tok, target in extra_targets.items():
                if tok not in failed_tokens:
                    committed_by_token.setdefault(tok, target)
        self._forward_sidecars(committed_by_token, result, allow_dataset=success)
        return samples

    def _forward_sidecars(
        self,
        samples_by_token: Mapping[str, Sample] | List[Sample],
        result: Mapping[str, Any],
        *,
        allow_dataset: bool = True,
    ) -> None:
        pipeline = self.module.pipeline
        entries = result.get("sidecars")
        if pipeline is None or not entries:
            return
        token_map: Mapping[str, Sample] = (
            samples_by_token
            if isinstance(samples_by_token, Mapping)
            else {str(id(s)): s for s in samples_by_token}
        )
        buckets: Dict[str, List[Sample]] = {}
        for sample in token_map.values():
            buckets.setdefault(str(sample.path), []).append(sample)
        offsets: Dict[str, int] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            method = str(entry.get("method") or self.module.name)
            payload = entry.get("payload")
            if not isinstance(payload, dict):
                continue
            summary = entry.get("summary")
            coverage = entry.get("coverage")
            schema_version = int(entry.get("schema_version", 1))
            if entry.get("dataset"):
                if allow_dataset:
                    pipeline.record_dataset_sidecar(
                        method,
                        payload,
                        summary=summary,
                        coverage=coverage,
                        schema_version=schema_version,
                    )
                continue
            target: Optional[Sample] = None
            if "token" in entry and entry["token"] is not None:
                target = token_map.get(str(entry["token"]))
            else:
                key = str(entry.get("sample_path", ""))
                candidates = buckets.get(key)
                if candidates:
                    idx = offsets.get(key, 0)
                    target = candidates[min(idx, len(candidates) - 1)]
                    offsets[key] = idx + 1
            if target is None:
                continue
            pipeline.record_sidecar(
                target,
                method,
                payload,
                summary=summary,
                coverage=coverage,
                schema_version=schema_version,
            )

    def process(self, sample: Sample) -> Sample:
        try:
            result = self.request("process", {"record": self._record(sample)})
            return self._apply_reply([sample], result, single=True)[0]
        except Exception as exc:
            return self._record_sample_error(sample, "process", exc)

    def process_batch(self, samples: List[Sample]) -> List[Sample]:
        try:
            result = self.request(
                "process_batch", {"records": [self._record(sample) for sample in samples]}
            )
            return self._apply_reply(samples, result)
        except Exception as exc:
            return [self._record_sample_error(sample, "process_batch", exc) for sample in samples]

    def on_execute(self) -> None:
        result = self.request("on_execute", {})
        self._forward_dataset_metrics(result)

    def post_process(self, samples: List[Sample]) -> None:
        result = self.request(
            "post_process", {"records": [self._record(sample) for sample in samples]}
        )
        self._apply_reply(samples, result)

    def _close_worker(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            _terminate_tree(process)
        if self._transport is not None:
            self._transport.shutdown(cancel_futures=True)
            self._transport = None
        if process is not None:
            if process.stdin is not None:
                with suppress(OSError):
                    process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None

    def dispose(self) -> None:
        try:
            if self._process is not None:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"Managed worker for {self.module.name} exited before disposal"
                    )
                from .pipeline import PipelineModule

                targets = {}
                if type(self.module).on_dispose is not PipelineModule.on_dispose or (
                    type(self.module).teardown is not PipelineModule.teardown
                ):
                    # Only synchronize samples actually held by a stateful module.
                    retained = set(self.request("retained", {})["tokens"])
                    if retained and self.module.pipeline is not None:
                        targets = {
                            str(id(s)): s
                            for s in self.module.pipeline.results.values()
                            if str(id(s)) in retained
                        }
                result = self.request(
                    "on_dispose", {"records": [self._record(s) for s in targets.values()]}
                )
                changes = result.get("changed", {})
                self._apply_reply([targets[token] for token in changes], {
                    **result,
                    "samples": [update["sample"] for update in changes.values()],
                    "written_fields": [update["fields"] for update in changes.values()],
                    "_extra_sidecar_targets": targets,
                })
                self._process.wait(timeout=10)
        finally:
            self._close_worker()
            for name, method in self._originals.items():
                setattr(self.module, name, method)
            self.module._managed_bridge = None
            self.module._mounted = False


def attach_managed_backend(module: Any) -> bool:
    """Attach an isolated worker when the module has a backend dependency spec.

    Returns ``False`` when the module is unregistered, already inside a worker, or
    running in test mode. Provisioning and worker startup failures raise visibly.
    """

    if (
        module.test_mode
        or module.config.get("_ayase_managed_worker")
        or module.config.get("managed_runtime") is False
        or any(
            module.config.get(key) is not None
            for key in getattr(module, "borrowed_config_keys", ())
        )
    ):
        return False
    dependency = _dependency_for(module.name)
    if dependency is None:
        return False
    conditions = tuple(getattr(dependency, "config_conditions", ()))
    if any(
        str(module.config.get(key)) not in ((expected,) if isinstance(expected, str) else expected)
        for key, expected in conditions
    ):
        return False
    unsupported_reason = getattr(dependency, "unsupported_reason", None)
    if unsupported_reason:
        logger.warning(
            "Automatic isolated backend is unavailable for %s: %s; trying the configured host backend",
            module.name,
            unsupported_reason,
        )
        return False
    platform_reasons = dict(getattr(dependency, "unsupported_platforms", ()))
    platform_keys = {sys.platform}
    if os.name == "nt":
        platform_keys.add("win-64")
    elif sys.platform.startswith("linux"):
        platform_keys.add("linux-64")
    unsupported_platform = next((key for key in platform_keys if key in platform_reasons), None)
    if unsupported_platform is not None:
        logger.warning(
            "Automatic isolated backend is unavailable for %s on %s: %s; "
            "trying the configured host backend",
            module.name,
            unsupported_platform,
            platform_reasons[unsupported_platform],
        )
        return False
    existing = getattr(module, "_managed_bridge", None)
    if existing is not None:
        return True

    models_dir = Path(module.config.get("models_dir", "models")).expanduser().resolve()
    requirements = _managed_requirements(dependency)
    pip_options = tuple(_managed_pip_options(dependency))
    conda_packages = tuple(getattr(dependency, "conda_packages", ()))
    no_deps_requirements = tuple(getattr(dependency, "no_deps_requirements", ()))
    environment_key = hashlib.sha256(
        json.dumps(
            {
                "requirements": list(requirements),
                "python": dependency.python_version,
                "pip_options": list(pip_options),
                "conda_packages": list(conda_packages),
                "no_deps_requirements": list(no_deps_requirements),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    core_sources = [
        str(path)
        for path in (
            __file__,
            Path(__file__).with_name("_managed_module_worker.py"),
            Path(__file__).with_name("_managed_protocol.py"),
            Path(__file__).with_name("models.py"),
            Path(__file__).with_name("pipeline.py"),
            Path(__file__).with_name("modules"),
        )
    ]
    if conda_packages:
        if no_deps_requirements:
            raise ValueError("no-deps requirements are not supported by native environments")
        from .managed_native import ensure_managed_native_environment

        interpreter = ensure_managed_native_environment(
            f"backend-{environment_key}",
            conda_packages,
            models_dir,
            python_version=dependency.python_version,
            pip_requirements=requirements,
            pip_options=pip_options,
        )
    else:
        interpreter = ensure_managed_environment(
            f"backend-{environment_key}",
            requirements,
            models_dir,
            python_version=dependency.python_version,
            pip_options=pip_options,
            no_deps_requirements=no_deps_requirements,
            source_roots=(*core_sources, *tuple(getattr(dependency, "source_roots", ()))),
        )
    safe_module_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", module.name).strip(".-")
    runtime_root = (
        models_dir / ".ayase" / "workers" / safe_module_name / f"{os.getpid()}-{uuid.uuid4().hex}"
    )
    bridge = ManagedModuleBridge(module, interpreter, runtime_root)
    module._managed_bridge = bridge
    try:
        bridge.start()
    except Exception:
        module._managed_bridge = None
        bridge.dispose()
        raise
    module._mounted = True
    backend_identity = getattr(bridge, "backend_identity", None)
    module._backend = f"managed:{backend_identity}" if backend_identity else "managed:unknown"
    if hasattr(module, "_ml_available"):
        module._ml_available = True
    return True
