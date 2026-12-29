"""Checkpoint I/O for the public Pipeline state API."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .models import DatasetStats, Sample
from .sidecar import SidecarWriter

if TYPE_CHECKING:
    from .pipeline import Pipeline

logger = logging.getLogger("ayase.pipeline")
SCHEMA_VERSION = 1


def _sidecar_refs(samples, dataset):
    yield from dataset.values()
    for sample in samples:
        yield from sample.metadata.get("sidecar_refs", {}).values()


def save_state(pipeline: "Pipeline", path: Path) -> None:
    """Save current pipeline state to disk for resume."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        paths = list(dict.fromkeys([*pipeline._cohort_paths, *pipeline.results]))
        reusable = {}
        for key, sample in pipeline.results.items():
            manifest = pipeline._result_manifests.get(key)
            if (
                manifest is not None
                and key in pipeline._result_signatures
                and pipeline._sample_matches_manifest(manifest)
            ):
                reusable[key] = sample
            else:
                logger.warning("Skipping unverified checkpoint row for %s", key)
        processed = [i for i, key in enumerate(paths) if key in reusable]
        reusable_paths = {sample.path for sample in reusable.values()}

        def lineage(mapping):
            rows = {}
            for (media, name), value in mapping.items():
                if media in reusable_paths:
                    rows.setdefault(str(media), {})[name] = value
            return rows

        data = {
            "output_writers": lineage(pipeline._output_writers),
            "backend_versions": lineage(pipeline._backend_versions),
            "dataset_writers": pipeline._dataset_writers,
            "dataset_backends": pipeline._dataset_backends,
            "schema_version": SCHEMA_VERSION,
            "cohort": {"paths": paths, "processed": processed},
            "complete": (
                pipeline._start_needs_reset
                and len(processed) == len(paths)
                and pipeline.get_run_status()["complete"]
            ),
            "pipeline_fingerprint": pipeline._pipeline_fingerprint(),
            "results": {k: pipeline._dump_sample_state(k, v) for k, v in reusable.items()},
            "stats": pipeline.stats.model_dump(),
            "invalid_dataset_values": pipeline._invalid_dataset_values,
            "cache_manifest": {k: pipeline._result_manifests[k] for k in reusable},
            "cache_signatures": {k: pipeline._result_signatures[k] for k in reusable},
        }
        if pipeline._dataset_sidecars:
            data["dataset_sidecars"] = pipeline._dataset_sidecars
        staged = pipeline._sidecars.staged_records(
            _sidecar_refs(reusable.values(), pipeline._dataset_sidecars)
        )
        if staged:
            data["staged_sidecars"] = staged
        tmp_fd = tmp_path = None
        try:
            tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                tmp_fd = None  # The file object now owns the descriptor.
                # default=str is a final backstop for any stray non-JSON
                # value elsewhere so one bad value can't sink the save.
                json.dump(pipeline._json_safe(data), f, indent=2, default=str, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            if tmp_fd is not None:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass  # fdopen may already have closed it.
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)
            raise
        logger.info(f"State saved to {path}")
    except Exception as e:
        logger.error(f"Failed to save state: {e}")


def load_state(pipeline: "Pipeline", path: Path) -> None:
    """Load pipeline state from disk."""
    if not path.exists():
        return

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        results_data = data.get("results", {})
        # A legacy snapshot still identifies the prefix that must be replayed.
        paths = list(results_data)
        if data.get("schema_version") == SCHEMA_VERSION:
            cohort = data["cohort"]
            paths = cohort["paths"]
            if (
                not isinstance(paths, list)
                or not all(isinstance(key, str) for key in paths)
                or len(set(paths)) != len(paths)
                or not results_data.keys() <= set(paths)
                or cohort["processed"] != [i for i, key in enumerate(paths) if key in results_data]
            ):
                raise ValueError("Invalid checkpoint cohort")
        saved_fingerprint = data.get("pipeline_fingerprint")
        current_fingerprint = pipeline._pipeline_fingerprint()
        invalid_dataset_values = int(data.get("invalid_dataset_values", 0))
        saved_stats = None
        if "stats" in data:
            saved_stats = DatasetStats.model_validate(data["stats"])
    except Exception as e:
        logger.error(f"Failed to load state: {e}")
        return

    writer = SidecarWriter(pipeline._configured_sidecar_dir, pipeline._configured_run_id)
    # Arbitrary hook closures have no stable, serializable identity.
    if (
        data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION
        or pipeline._hooks
        or saved_fingerprint != current_fingerprint
    ):
        pipeline._clear_loaded_state()
        pipeline._sidecars = writer
        pipeline._dataset_sidecars = {}
        pipeline._cohort_paths = dict.fromkeys(paths)
        pipeline._start_needs_reset = False
        logger.info("Skipping state file with incompatible pipeline fingerprint: %s", path)
        return

    previous_keys = pipeline._result_keys
    previous_writers = pipeline._output_writers, pipeline._dataset_writers
    previous_backends = pipeline._backend_versions, pipeline._dataset_backends
    previous_paths = pipeline._cohort_paths
    previous_incomplete = pipeline._incomplete_cohort
    previous_results = pipeline.results
    previous_signatures = pipeline._result_signatures
    previous_manifests = pipeline._result_manifests
    previous_stats = pipeline.stats.model_copy(deep=True)
    previous_invalid = pipeline._invalid_dataset_values
    previous_metric_sums = pipeline._metric_sums
    previous_metric_counts = dict(pipeline._metric_counts)
    previous_start_needs_reset = pipeline._start_needs_reset
    previous_restored_checkpoint = pipeline._restored_checkpoint
    pipeline._clear_loaded_state()
    pipeline._start_needs_reset = False
    try:
        pipeline._invalid_dataset_values = invalid_dataset_values
        pipeline._cohort_paths = dict.fromkeys(paths)
        pipeline._result_keys = {Path(os.path.abspath(k)): k for k in paths}
        manifests = data.get("cache_manifest", {})
        signatures = data.get("cache_signatures", {})
        partial_restore = len(results_data) != len(paths)

        if "results" in data:
            for k, v in results_data.items():
                try:
                    context = (
                        {"lip_sync_protocol": pipeline._legacy_lip_sync_protocol}
                        if pipeline._legacy_lip_sync_protocol is not None
                        else None
                    )
                    sample = Sample.model_validate(
                        pipeline._sanitize_cached_sample(k, v), context=context
                    )
                    if (
                        sample.quality_metrics is not None
                        and pipeline._legacy_lip_sync_protocol is not None
                    ):
                        sample.quality_metrics.method_set_lip_sync_legacy_protocol(
                            pipeline._legacy_lip_sync_protocol
                        )
                    manifest = manifests.get(k) if isinstance(manifests, dict) else None
                    if (
                        not isinstance(manifest, dict)
                        or not pipeline._sample_matches_manifest(manifest)
                        or manifest["media"]["path"] != k
                    ):
                        logger.info("Skipping stale cache for %s (state manifest changed)", k)
                        partial_restore = True
                        continue
                    signature = signatures.get(k) if isinstance(signatures, dict) else None
                    if (
                        isinstance(signature, list)
                        and len(signature) == 2
                        and signature[0] == "sample"
                        and isinstance(signature[1], str)
                        and len(signature[1]) == 64
                    ):
                        pipeline._result_signatures[k] = tuple(signature)
                    elif "schema_version" in data:
                        partial_restore = True
                        continue
                    # Legacy output can be inspected but cannot identify its original input.
                    pipeline._sanitize_input(sample)
                    pipeline.results[k] = sample
                    pipeline._result_manifests[k] = manifest
                    pipeline._apply_sample_stats(sample, 1)
                    for name, mapping in (
                        ("output_writers", pipeline._output_writers),
                        ("backend_versions", pipeline._backend_versions),
                    ):
                        for field, value in data.get(name, {}).get(str(sample.path), {}).items():
                            mapping[sample.path, field] = value
                except Exception as e:
                    partial_restore = True
                    logger.warning(f"Failed to load sample {k}: {e}")

        dataset_refs = {}
        if (
            saved_stats is not None
            and all(m.cohort_policy == "independent" for m in pipeline.modules)
            and not partial_restore
            and len(pipeline.results) == len(results_data)
        ):
            pipeline._restore_saved_stats(saved_stats)
            pipeline._dataset_writers = dict(data.get("dataset_writers", {}))
            pipeline._dataset_backends = {
                name: (backend, version)
                for name, (backend, version) in data.get("dataset_backends", {}).items()
            }
            pipeline._sanitize_stats()
            dataset_refs = dict(data.get("dataset_sidecars", {}))

        if data.get("staged_sidecars"):
            writer.restore_staged(
                data["staged_sidecars"], _sidecar_refs(pipeline.results.values(), dataset_refs)
            )
        pipeline._sidecars = writer
        pipeline._dataset_sidecars = dataset_refs
        pipeline._restored_checkpoint = bool(pipeline.results)
        logger.info(f"State loaded from {path}")
    except Exception as e:
        pipeline._result_keys = previous_keys
        pipeline._output_writers, pipeline._dataset_writers = previous_writers
        pipeline._backend_versions, pipeline._dataset_backends = previous_backends
        pipeline._cohort_paths = previous_paths
        pipeline._incomplete_cohort = previous_incomplete
        pipeline.results = previous_results
        pipeline._result_signatures = previous_signatures
        pipeline._result_manifests = previous_manifests
        pipeline.stats = previous_stats
        pipeline._invalid_dataset_values = previous_invalid
        pipeline._metric_counts = previous_metric_counts
        pipeline._metric_sums = previous_metric_sums
        pipeline._start_needs_reset = previous_start_needs_reset
        pipeline._restored_checkpoint = previous_restored_checkpoint
        logger.error(f"Failed to load state: {e}")
