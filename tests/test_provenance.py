"""Provenance contract tests.

Ayase metrics must correspond to a published definition, standard, or
official implementation.  Every packaged module declares a ``provenance``
field map ("published" | "adapted" | "own" | "utility") plus ``sources`` and
``deviations``; these tests keep the declarations honest:

* classes are one of the four allowed values and keys name real fields;
* an ``own`` field must not use a published metric name
  (``published_names.txt``);
* ``adapted`` fields must say how they deviate (``deviations``);
* ``published``/``adapted`` fields must cite their source (``sources``);
* the pipeline excludes own/adapted-only modules unless
  ``allow_provenance`` opts in, while utility side-channels keep service
  modules enabled;
* ``QualityMetrics.metric_provenance`` is stamped per written field and
  excluded from metric counts.
"""

import pytest

from ayase.models import DatasetStats, QualityMetrics, Sample
from ayase.pipeline import ModuleRegistry, Pipeline, PipelineModule

VALID_CLASSES = {"published", "adapted", "own", "utility"}
PUBLISHED_NAMES_PATH = (
    __import__("pathlib").Path(__file__).resolve().parent.parent
    / "src"
    / "ayase"
    / "published_names.txt"
)


@pytest.fixture(scope="module")
def registry():
    ModuleRegistry.discover_modules()
    return ModuleRegistry.list_modules()


@pytest.fixture(scope="module")
def all_field_names():
    return (
        set(QualityMetrics.model_fields) | set(Sample.model_fields) | set(DatasetStats.model_fields)
    )


@pytest.fixture(scope="module")
def published_names():
    return {
        line.strip()
        for line in PUBLISHED_NAMES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def _is_packaged(cls) -> bool:
    """Only modules shipped under ``src/ayase/modules/`` are audited — test
    fixtures and external plugins are not required to declare provenance."""
    try:
        import inspect

        path = inspect.getfile(cls).replace("\\", "/")
    except (TypeError, OSError):
        return False
    return "/ayase/modules/" in path


def _classes(registry):
    out = {}
    for name in registry:
        cls = ModuleRegistry.get_module(name)
        if cls is None or not _is_packaged(cls):
            continue
        try:
            prov = cls.field_provenance()
        except Exception:
            prov = {}
        if not prov and isinstance(getattr(cls, "provenance", None), str):
            prov = {"<module>": cls.provenance}
        out[name] = (cls, prov)
    return out


def test_every_module_declares_provenance(registry):
    missing = []
    for name in registry:
        cls = ModuleRegistry.get_module(name)
        if cls is None or not _is_packaged(cls):
            continue
        prov = getattr(cls, "provenance", None)
        if not prov:
            missing.append(name)
    assert not missing, f"modules without provenance: {missing}"


def test_provenance_classes_valid(registry):
    for name, (cls, prov) in _classes(registry).items():
        for field, value in prov.items():
            assert value in VALID_CLASSES, f"{name}.{field}: unknown provenance class {value!r}"


def test_provenance_keys_are_real_fields(registry, all_field_names):
    for name, (cls, prov) in _classes(registry).items():
        for field in prov:
            assert (
                field == "<module>" or field in all_field_names
            ), f"{name}: provenance key {field!r} is not a declared field"


def test_every_inferred_output_has_provenance(registry):
    missing = []
    for name, (cls, prov) in _classes(registry).items():
        meta = cls.get_metadata()
        outputs = set(meta["output_fields"]) | set(meta["dataset_output_fields"])
        missing.extend(f"{name}.{field}" for field in sorted(outputs - set(prov)))
    assert not missing, f"output fields without provenance: {missing}"


def test_own_fields_do_not_use_published_names(registry, published_names):
    offenders = set()
    for name, (cls, prov) in _classes(registry).items():
        for field, value in prov.items():
            if value == "own" and field in published_names:
                offenders.add(f"{name}.{field}")
    assert not offenders, (
        "own-class fields must not use published metric names: " f"{sorted(offenders)}"
    )


def test_lip_sync_verse_fields_declare_the_bundled_preprocessing_as_adapted():
    """The released VERSE path has its own canonical fields and metadata."""
    from ayase.modules.lip_sync import LipSyncModule, LipSyncVerseModule

    metadata = LipSyncVerseModule.get_metadata()
    expected = {"lse_c_verse": "adapted", "lse_d_verse": "adapted"}
    assert LipSyncVerseModule.field_provenance() == expected
    assert metadata["provenance"] == expected
    assert LipSyncModule.get_metadata() == metadata
    for field in expected:
        assert "SyncNet" in metadata["sources"][field]
        assert "VERSE" in metadata["sources"][field]
        assert metadata["deviations"][field]


def test_lip_sync_syncnet_fields_declare_track_aggregation_as_adapted():
    """The opt-in SyncNet path states its source and multi-track mean deviation."""
    from ayase.modules.lip_sync import LipSyncSyncNetModule

    metadata = LipSyncSyncNetModule.get_metadata()
    expected = {"lse_c_syncnet": "adapted", "lse_d_syncnet": "adapted"}
    assert LipSyncSyncNetModule.field_provenance() == expected
    assert metadata["provenance"] == expected
    for field in expected:
        assert "https://github.com/joonson/syncnet_python" in metadata["sources"][field]
        deviation = metadata["deviations"][field].lower()
        assert "mean" in deviation
        assert "track" in deviation


def test_lip_sync_requires_explicit_adapted_opt_in():
    """Default published-only execution cannot silently emit the adapted LSE fields."""
    from ayase.modules.lip_sync import LipSyncVerseModule

    default_module = LipSyncVerseModule()
    default_pipeline = Pipeline([default_module])
    assert default_pipeline._provenance_excluded[default_module.name] == "adapted"

    opted_in_module = LipSyncVerseModule()
    opted_in_pipeline = Pipeline([opted_in_module], allow_provenance=["adapted"])
    assert opted_in_module.name not in opted_in_pipeline._provenance_excluded
    assert "adapted" in opted_in_pipeline._module_allowed_provenance[id(opted_in_module)]


def test_adapted_fields_have_deviations(registry):
    missing = []
    for name in registry:
        cls = ModuleRegistry.get_module(name)
        if cls is None or not _is_packaged(cls):
            continue
        prov = cls.field_provenance()
        dev = cls._resolve_field_map("deviations", list(prov))
        for field, value in prov.items():
            if value == "adapted" and not dev.get(field):
                missing.append(f"{name}.{field}")
    assert not missing, f"adapted fields without deviations: {missing}"


def test_published_and_adapted_fields_have_sources(registry):
    missing = []
    for name in registry:
        cls = ModuleRegistry.get_module(name)
        if cls is None or not _is_packaged(cls):
            continue
        prov = cls.field_provenance()
        src = cls._resolve_field_map("sources", list(prov))
        for field, value in prov.items():
            if value in ("published", "adapted") and not src.get(field):
                missing.append(f"{name}.{field}")
    assert not missing, f"published/adapted fields without sources: {missing}"


def test_published_and_adapted_sources_are_traceable(registry):
    untraceable = []
    for name, (cls, prov) in _classes(registry).items():
        src = cls._resolve_field_map("sources", list(prov))
        for field, value in prov.items():
            source = str(src.get(field, "")).lower()
            if value in ("published", "adapted") and not (
                "http://" in source or "https://" in source or "doi:" in source
            ):
                untraceable.append(f"{name}.{field}")
    assert not untraceable, "published/adapted sources need a URL or DOI: " f"{untraceable}"


def test_metadata_exposes_provenance(registry):
    for name in ("vmaf", "fvd", "facesim", "object_detection"):
        cls = ModuleRegistry.get_module(name)
        if cls is None:
            continue
        meta = cls.get_metadata()
        assert "provenance" in meta and meta["provenance"], name
        assert "sources" in meta
        assert "deviations" in meta


class _OwnModule(PipelineModule):
    name = "test_own_only"
    description = "test"
    provenance = {"test_own_score": "own"}

    def process(self, sample):
        return sample


class _PublishedModule(PipelineModule):
    name = "test_published_only"
    description = "test"
    provenance = "published"

    def process(self, sample):
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.vmaf = 50.0
        return sample


class _SiblingVmafModule(PipelineModule):
    name = "test_sibling_vmaf"
    provenance = "published"
    sources = {"vmaf": "https://github.com/Netflix/vmaf"}

    def process(self, sample):
        sample.quality_metrics.vmaf = 50.0
        return sample


class _SiblingBrisqueModule(PipelineModule):
    name = "test_sibling_brisque"
    provenance = "published"
    sources = {"brisque": "https://live.ece.utexas.edu/research/quality/BRISQUE_release.zip"}

    def process(self, sample):
        sample.quality_metrics.brisque = 25.0
        return sample


class _UtilitySideChannel(PipelineModule):
    name = "test_utility_side_channel"
    description = "test"
    provenance = {"test_own_score": "own", "detections": "utility"}

    def process(self, sample):
        return sample


class _MixedModule(PipelineModule):
    name = "test_mixed"
    description = "test"
    provenance = {"vmaf": "published", "brisque": "own"}

    def process(self, sample):
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.vmaf = 50.0
        sample.quality_metrics.brisque = 25.0
        return sample


class _MixedDatasetModule(PipelineModule):
    name = "test_mixed_dataset"
    description = "test"
    provenance = {"fvd": "published", "msswd": "own"}

    def process(self, sample):
        return sample


class _SameValueModule(PipelineModule):
    name = "test_same_value"
    provenance = {"vmaf": "published"}

    def process(self, sample):
        sample.quality_metrics.vmaf = 50.0
        return sample


class _NoWritePublishedModule(PipelineModule):
    name = "test_no_write_published"
    provenance = {"vmaf": "published"}

    def process(self, sample):
        return sample


class _ClearValueModule(PipelineModule):
    name = "test_clear_value"
    provenance = {"vmaf": "published"}

    def process(self, sample):
        sample.quality_metrics.vmaf = None
        return sample


class _ExternalBackendModule(PipelineModule):
    name = "test_external_backend"
    provenance = {"vmaf": "published"}
    requires_external_backend = True

    def process(self, sample):
        raise AssertionError("external-backend module must not execute")


class _AvailableExternalBackendModule(_ExternalBackendModule):
    name = "test_available_external_backend"

    def setup(self):
        self._backend = "custom"

    def process(self, sample):
        sample.quality_metrics = QualityMetrics(vmaf=33.0)
        return sample


class _FailingWriterModule(PipelineModule):
    name = "test_failing_writer"
    provenance = {"vmaf": "published"}

    def process(self, sample):
        sample.quality_metrics.vmaf = 99.0
        raise RuntimeError("failed after write")


class _FinalFailureBatchWriterModule(_FailingWriterModule):
    name = "test_failing_batch_writer"

    def process_batch(self, samples):
        for sample in samples:
            sample.quality_metrics.vmaf = 99.0
        raise RuntimeError("batch failed after write")


class _DeferredSampleWriter(PipelineModule):
    name = "test_deferred_sample_writer"
    provenance = {"vmaf": "adapted", "palate_metadata": "utility"}

    def __init__(self, phase="post", value=75.0, fail=False):
        super().__init__()
        self.phase = phase
        self.value = value
        self.fail = fail
        self.samples = []
        self._backend = "fixture"

    def process(self, sample):
        self.samples.append(sample)
        return sample

    def _write(self, samples):
        for sample in samples:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.vmaf = self.value
            sample.quality_metrics.metric_provenance.pop("vmaf", None)
        if self.fail:
            raise RuntimeError("failed after deferred write")

    def post_process(self, samples):
        if self.phase == "post":
            self._write(samples)

    def on_dispose(self):
        if self.phase == "dispose":
            self._write(self.samples)
        super().on_dispose()


class _LegacyDeferredWriter(_DeferredSampleWriter):
    name = "test_legacy_deferred_writer"
    on_dispose = PipelineModule.on_dispose

    def teardown(self):
        self._write(self.samples)


@pytest.mark.parametrize("phase", ["post", "dispose", "teardown"])
@pytest.mark.parametrize("allow_adapted", [False, True])
def test_deferred_sample_writes_obey_provenance_policy(tmp_path, phase, allow_adapted):
    cls = _LegacyDeferredWriter if phase == "teardown" else _DeferredSampleWriter
    module = cls(phase=phase)
    module._mounted = True
    pipeline = Pipeline([module], allow_provenance=["adapted"] if allow_adapted else None)
    sample = Sample(path=tmp_path / "deferred.png", is_video=False)
    assert pipeline.process_sample(sample) is sample
    pipeline.stop()
    if allow_adapted:
        assert sample.quality_metrics.vmaf == 75.0
        assert sample.quality_metrics.metric_provenance["vmaf"] == "adapted"
    else:
        assert sample.quality_metrics.vmaf is None
        assert "vmaf" not in sample.quality_metrics.metric_provenance


@pytest.mark.parametrize("phase", ["post", "dispose", "teardown"])
def test_rejected_deferred_write_restores_prior_value_and_lineage(tmp_path, phase):
    cls = _LegacyDeferredWriter if phase == "teardown" else _DeferredSampleWriter
    module = cls(phase=phase)
    module._mounted = True
    pipeline = Pipeline([module])
    sample = Sample(
        path=tmp_path / "prior.png",
        is_video=False,
        quality_metrics=QualityMetrics(
            vmaf=50.0, brisque=12.0, metric_provenance={"vmaf": "published", "brisque": "published"}
        ),
    )
    pipeline.process_sample(sample)
    pipeline.stop()
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.brisque == 12.0
    assert sample.quality_metrics.metric_provenance == {"vmaf": "published", "brisque": "published"}


def test_same_value_deferred_write_gets_new_lineage(tmp_path):
    module = _DeferredSampleWriter(value=50.0)
    module._mounted = True
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    sample = Sample(
        path=tmp_path / "same.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0, metric_provenance={"vmaf": "published"}),
    )
    pipeline.process_sample(sample)
    pipeline.stop()
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.metric_provenance["vmaf"] == "adapted"


@pytest.mark.parametrize("phase", ["post", "dispose", "teardown"])
def test_failed_deferred_write_rolls_back_to_prior_metric(tmp_path, phase):
    cls = _LegacyDeferredWriter if phase == "teardown" else _DeferredSampleWriter
    module = cls(phase=phase, fail=True)
    module._mounted = True
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    sample = Sample(
        path=tmp_path / "failure.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0, metric_provenance={"vmaf": "published"}),
    )
    pipeline.process_sample(sample)
    pipeline.stop()
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.metric_provenance["vmaf"] == "published"
    assert module.name in sample.failed_modules


@pytest.mark.parametrize("phase", ["post", "dispose", "teardown"])
@pytest.mark.parametrize("allow_adapted", [False, True])
def test_replaced_same_value_deferred_metric_preserves_lineage(
    tmp_path, monkeypatch, phase, allow_adapted
):
    cls = _LegacyDeferredWriter if phase == "teardown" else _DeferredSampleWriter
    module = cls(phase=phase)
    module._mounted = True

    def replace_metrics(samples):
        for sample in samples:
            sample.quality_metrics = QualityMetrics(vmaf=50.0)

    monkeypatch.setattr(module, "_write", replace_metrics)
    pipeline = Pipeline([module], allow_provenance=["adapted"] if allow_adapted else None)
    sample = Sample(
        path=tmp_path / "replacement.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0, metric_provenance={"vmaf": "published"}),
    )
    pipeline.process_sample(sample)
    pipeline.stop()
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.metric_provenance["vmaf"] == (
        "adapted" if allow_adapted else "published"
    )


@pytest.mark.parametrize("phase", ["post", "dispose", "teardown"])
def test_failed_deferred_callback_restores_removed_metrics(tmp_path, monkeypatch, phase):
    cls = _LegacyDeferredWriter if phase == "teardown" else _DeferredSampleWriter
    module = cls(phase=phase)
    module._mounted = True

    def remove_metrics_then_fail(samples):
        for sample in samples:
            sample.quality_metrics = None
        raise RuntimeError("failed after removing metrics")

    monkeypatch.setattr(module, "_write", remove_metrics_then_fail)
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    sample = Sample(
        path=tmp_path / "removed.png",
        is_video=False,
        quality_metrics=QualityMetrics(
            vmaf=50.0,
            brisque=12.0,
            metric_provenance={"vmaf": "published", "brisque": "published"},
        ),
    )
    pipeline.process_sample(sample)
    pipeline.stop()
    assert sample.quality_metrics is not None
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.brisque == 12.0
    assert sample.quality_metrics.metric_provenance == {
        "vmaf": "published",
        "brisque": "published",
    }
    assert module.name in sample.failed_modules


def test_default_pipeline_excludes_own_and_adapted():
    p = Pipeline([_OwnModule(), _PublishedModule()])
    assert "test_own_only" in p._provenance_excluded
    assert "test_published_only" not in p._provenance_excluded


def test_provenance_exclusion_marks_requested_coverage_incomplete():
    p = Pipeline([_OwnModule(), _PublishedModule()])
    status = p.get_run_status()
    assert status["complete"] is False
    assert status["provenance_excluded"] == {"test_own_only": "own"}
    assert status["requested_modules"] == ["test_own_only", "test_published_only"]
    assert status["mounted_modules"] == ["test_published_only"]

    opted_in = Pipeline([_OwnModule(), _PublishedModule()], allow_provenance=["own"])
    assert opted_in.get_run_status()["complete"] is True


def test_allow_provenance_override():
    p = Pipeline([_OwnModule()], allow_provenance=["own"])
    assert not p._provenance_excluded
    p = Pipeline([_OwnModule()], allow_provenance="own")
    assert not p._provenance_excluded


def test_utility_side_channel_keeps_module_enabled():
    p = Pipeline([_UtilitySideChannel()])
    assert not p._provenance_excluded


def test_per_module_config_allow_provenance():
    m = _OwnModule(config={"allow_provenance": ["own"]})
    p = Pipeline([m])
    assert not p._provenance_excluded


def test_per_module_opt_in_does_not_enable_other_modules():
    opted_in = _OwnModule(config={"allow_provenance": ["own"]})
    other = _OwnModule()
    other.name = "test_other_own"
    p = Pipeline([opted_in, other])
    assert "test_own_only" not in p._provenance_excluded
    assert "test_other_own" in p._provenance_excluded


def test_unknown_provenance_class_rejected():
    with pytest.raises(ValueError, match="Unknown provenance classes"):
        Pipeline([_PublishedModule()], allow_provenance=["publshed"])


def test_metric_provenance_stamped(tmp_path):
    p = Pipeline([_PublishedModule()])
    p.start()  # mounts modules; process_sample skips unmounted ones
    try:
        sample = Sample(path=tmp_path / "x.png", is_video=False)
        out = p.process_sample(sample)
    finally:
        p.stop()
    assert out.quality_metrics.metric_provenance.get("vmaf") == "published"
    # bookkeeping field is not itself counted as a metric
    assert "metric_provenance" not in out.quality_metrics.non_null_metrics()
    assert (
        "metric_provenance" not in out.quality_metrics.metric_count_fields()
        if hasattr(out.quality_metrics, "metric_count_fields")
        else True
    )


def test_metric_provenance_not_in_non_null():
    qm = QualityMetrics(vmaf=50.0)
    qm.metric_provenance["vmaf"] = "published"
    metrics = qm.non_null_metrics()
    assert "vmaf" in metrics
    assert "metric_provenance" not in metrics


def test_unwritten_existing_field_is_not_stamped(tmp_path):
    p = Pipeline([_PublishedModule()])
    sample = Sample(
        path=tmp_path / "x.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0),
    )
    before = p._metric_state(sample)
    p._persist_provenance(sample, _PublishedModule(), before)
    assert "vmaf" not in sample.quality_metrics.metric_provenance


def test_mixed_module_drops_disallowed_fields(tmp_path):
    module = _MixedModule()
    p = Pipeline([module])
    module._mounted = True
    sample = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert sample.quality_metrics.vmaf == 50.0
    assert sample.quality_metrics.brisque is None
    assert sample.quality_metrics.metric_provenance == {"vmaf": "published"}


def test_mixed_dataset_module_drops_disallowed_fields():
    module = _MixedDatasetModule()
    p = Pipeline([module])
    p._active_dataset_module = module
    try:
        p.add_dataset_metric("fvd", 1.0)
        p.add_dataset_metric("msswd", 2.0)
    finally:
        p._active_dataset_module = None
    assert p.stats.fvd == 1.0
    assert p.stats.msswd is None
    assert p.stats.metric_provenance == {"fvd": "published"}


def test_same_value_assignment_updates_provenance(tmp_path):
    module = _SameValueModule()
    module._mounted = True
    p = Pipeline([module])
    sample = Sample(
        path=tmp_path / "x.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0, metric_provenance={"vmaf": "adapted"}),
    )
    out = p.process_sample(sample)
    assert out.quality_metrics.metric_provenance["vmaf"] == "published"


def test_clearing_value_clears_stale_provenance(tmp_path):
    module = _ClearValueModule()
    module._mounted = True
    p = Pipeline([module])
    sample = Sample(
        path=tmp_path / "x.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=50.0, metric_provenance={"vmaf": "published"}),
    )
    out = p.process_sample(sample)
    assert out.quality_metrics.vmaf is None
    assert "vmaf" not in out.quality_metrics.metric_provenance


def test_before_hook_write_is_not_attributed_to_module(tmp_path):
    module = _NoWritePublishedModule()
    module._mounted = True
    p = Pipeline([module])

    def before(sample):
        sample.quality_metrics = QualityMetrics(vmaf=12.0)
        return sample

    p.add_hook(module.name, before=before)
    out = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert out.quality_metrics.vmaf == 12.0
    assert "vmaf" not in out.quality_metrics.metric_provenance


def test_external_backend_module_is_unavailable_not_complete(tmp_path):
    module = _ExternalBackendModule()
    p = Pipeline([module])
    p.start()
    out = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert out.quality_metrics is None
    status = p.get_run_status()
    assert status["complete"] is False
    assert status["availability_excluded"] == {
        "test_external_backend": "external_backend_unavailable"
    }


def test_configured_external_backend_can_run(tmp_path):
    module = _AvailableExternalBackendModule()
    module.setup()
    p = Pipeline([module])
    p.start()
    out = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert out.quality_metrics.vmaf == 33.0
    assert p.get_run_status()["complete"] is True


def test_metadata_cache_invalidates_declared_fields():
    original = _PublishedModule.description
    first = _PublishedModule.get_metadata()
    try:
        _PublishedModule.description = "changed description"
        second = _PublishedModule.get_metadata()
    finally:
        _PublishedModule.description = original
    assert first["description"] != second["description"]


def test_metadata_output_inference_does_not_leak_sibling_class_fields():
    assert set(_SiblingVmafModule.get_metadata()["output_fields"]) == {"vmaf"}
    assert set(_SiblingBrisqueModule.get_metadata()["output_fields"]) == {"brisque"}


def test_clap_variant_metadata_owns_only_its_metric_field():
    from ayase.modules.clap_score import (
        GenericCLAPScoreModule,
        LAIONCLAPScoreModule,
        MSCLAPScoreModule,
    )

    for cls in (LAIONCLAPScoreModule, MSCLAPScoreModule, GenericCLAPScoreModule):
        expected = {cls.metric_field_name}
        metadata = cls.get_metadata()
        assert set(metadata["output_fields"]) == expected
        assert set(metadata["provenance"]) == expected
        assert set(metadata["sources"]) == expected


@pytest.mark.parametrize(
    ("module_path", "class_name", "field"),
    [
        ("ayase.modules.flip_metric", "FLIPCompatModule", "flip_score"),
        ("ayase.modules.mad_metric", "MADCompatModule", "mad"),
        ("ayase.modules.nlpd_metric", "NLPDCompatModule", "nlpd"),
        ("ayase.modules.pi_metric", "PICompatModule", "pi_score"),
        ("ayase.modules.unique_iqa", "UNIQUECompatModule", "unique_score"),
    ],
)
def test_compat_metadata_inherits_real_output_without_sibling_leakage(
    module_path, class_name, field
):
    module = __import__(module_path, fromlist=[class_name])
    metadata = getattr(module, class_name).get_metadata()
    assert set(metadata["output_fields"]) == {field}
    assert set(metadata["provenance"]) == {field}
    assert set(metadata["sources"]) == {field}


def test_failed_writer_restores_value_and_provenance(tmp_path):
    module = _FailingWriterModule()
    module._mounted = True
    p = Pipeline([module])
    sample = Sample(
        path=tmp_path / "x.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=12.0, metric_provenance={"vmaf": "adapted"}),
    )
    out = p.process_sample(sample)
    assert out.quality_metrics.vmaf == 12.0
    assert out.quality_metrics.metric_provenance["vmaf"] == "adapted"


def test_failed_batch_writer_restores_value_and_provenance(tmp_path):
    module = _FinalFailureBatchWriterModule()
    module._mounted = True
    p = Pipeline([module])
    sample = Sample(
        path=tmp_path / "x.png",
        is_video=False,
        quality_metrics=QualityMetrics(vmaf=12.0, metric_provenance={"vmaf": "adapted"}),
    )
    out = p._process_module_batch(module, [sample])[0]
    assert out.quality_metrics.vmaf == 12.0
    assert out.quality_metrics.metric_provenance["vmaf"] == "adapted"


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("after_hook", [False, True])
def test_metric_snapshot_count(tmp_path, monkeypatch, batch, after_hook):
    module = _PublishedModule()
    module._mounted = True
    pipeline = Pipeline([module])
    hooks = {"before": lambda sample: sample}
    if after_hook:
        hooks["after"] = lambda sample: sample
    pipeline.add_hook(module.name, **hooks)
    samples = []
    metric_state = pipeline._metric_state

    def snapshot(sample):
        samples.append(sample)
        return metric_state(sample)

    monkeypatch.setattr(pipeline, "_metric_state", snapshot)
    sample = Sample(path=tmp_path / "x.png", is_video=False)
    if batch:
        result, = pipeline._process_module_batch(module, [sample])
    else:
        result = pipeline.process_sample(sample)

    assert len(samples) == (2 if after_hook else 1)
    assert result.quality_metrics.vmaf == 50.0
    assert result.quality_metrics.metric_provenance["vmaf"] == "published"


@pytest.mark.parametrize("seed", [False, True])
def test_single_without_hook_rejects_nonfinite_write(tmp_path, seed):
    class NonFiniteModule(_PublishedModule):
        name = f"test_nonfinite_provenance_{seed}"
        provenance = {"vmaf": "published"}

        def process(self, sample):
            sample.quality_metrics = QualityMetrics(vmaf=float("nan"))
            return sample

    module = NonFiniteModule()
    module._mounted = True
    sample = Sample(path=tmp_path / "x.png", is_video=False,
                    quality_metrics=QualityMetrics() if seed else None)
    result = Pipeline([module]).process_sample(sample)
    assert result.failed_modules == [module.name]
    if seed:
        assert result.quality_metrics.vmaf is None
        assert "vmaf" not in result.quality_metrics.metric_provenance
    else:
        assert result.quality_metrics is None


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("hook_score", [12.0, 50.0, 75.0])
def test_audited_metric_snapshot_matches_full_baseline(tmp_path, monkeypatch, batch, hook_score):
    import json

    from ayase.modules.psnr99 import PSNR99Module

    path = tmp_path / "image.png"
    path.touch()
    module = PSNR99Module()
    module._mounted = True
    monkeypatch.setattr(module, "compute_reference_score", lambda *_: 50.0)

    def run(force_full):
        pipeline = Pipeline([module], allow_provenance=["adapted"])
        sample = Sample(
            path=path,
            reference_path=path,
            is_video=False,
            quality_metrics=QualityMetrics(
                psnr99=12.0, vmaf=25.0, metric_provenance={"psnr99": "published"}
            ),
        )
        assert set(pipeline._module_metric_state(sample, module, batch=batch)) == {
            "psnr99", "metric_provenance"
        }
        if force_full:
            monkeypatch.setattr(
                pipeline, "_module_metric_state",
                lambda sample, module, **kwargs: pipeline._metric_state(sample),
            )

        def after(processed):
            replacement = processed.model_copy(deep=True)
            replacement.quality_metrics.psnr99 = hook_score
            return replacement

        pipeline.add_hook(module.name, after=after)
        if batch:
            (result,) = pipeline._process_module_batch(module, [sample])
        else:
            result = pipeline.process_sample(sample)
        assert result is not sample
        lineage = {12.0: "published", 50.0: "adapted", 75.0: None}
        assert result.quality_metrics.metric_provenance.get("psnr99") == lineage[hook_score]
        return json.dumps(result.canonical_model_dump(mode="json"), sort_keys=True)

    assert run(False) == run(True)


def test_selective_rollback_restores_missing_metrics(tmp_path):
    from ayase.modules.psnr99 import PSNR99Module

    module = PSNR99Module()
    pipeline = Pipeline([module], allow_provenance=["adapted"])
    sample = Sample(
        path=tmp_path / "image.png",
        is_video=False,
        quality_metrics=QualityMetrics(
            psnr99=12.0, vmaf=25.0, metric_provenance={"psnr99": "published"}
        ),
    )
    full_baseline = pipeline._metric_state(sample)
    baseline = pipeline._module_metric_state(sample, module)
    sample.quality_metrics.psnr99 = 50.0
    sample.quality_metrics = None
    pipeline._restore_metric_state(sample, module, baseline)
    assert sample.quality_metrics.canonical_model_dump() == full_baseline


def test_external_module_container_writes_roll_back(tmp_path):
    from pydantic import Field

    class PluginMetrics(QualityMetrics):
        list_result: list[int] = Field(default_factory=list)
        dict_result: dict[str, int] = Field(default_factory=dict)

    class ContainerWriter(PipelineModule):
        name = "test_snapshot_container_writer"
        provenance = {"list_result": "utility", "dict_result": "utility"}

        def process(self, sample):
            sample.quality_metrics.list_result.append(2)
            sample.quality_metrics.dict_result["value"] = 2
            raise RuntimeError("container mutation")

    module = ContainerWriter()
    module._mounted = True
    pipeline = Pipeline([module])
    sample = Sample(
        path=tmp_path / "image.png",
        is_video=False,
        quality_metrics=PluginMetrics(list_result=[1], dict_result={"value": 1}),
    )
    baseline = sample.quality_metrics.canonical_model_dump()
    result = pipeline.process_sample(sample)
    assert module.name in result.failed_modules
    assert result.quality_metrics.canonical_model_dump() == baseline


@pytest.mark.parametrize(("protocol", "suffix"), [("verse_bench", "verse"), ("wav2lip", "syncnet")])
def test_legacy_lip_sync_snapshot_tracks_canonical_writes(tmp_path, protocol, suffix):
    confidence = f"lse_c_{suffix}"
    distance = f"lse_d_{suffix}"

    class LegacyWriter(PipelineModule):
        name = f"test_snapshot_legacy_writer_{suffix}"
        provenance = {confidence: "utility", distance: "utility"}

        def process(self, sample):
            sample.quality_metrics.lse_c = 8.0
            sample.quality_metrics.lse_d = 4.0
            return sample

    module = LegacyWriter()
    module._mounted = True
    pipeline = Pipeline([module])
    metrics = QualityMetrics(
        **{confidence: 8.0, distance: 4.0},
        metric_provenance={confidence: "adapted", distance: "adapted"},
    )
    metrics.set_lip_sync_legacy_protocol(protocol)
    result = pipeline.process_sample(
        Sample(path=tmp_path / "video.mp4", is_video=True, quality_metrics=metrics)
    )
    assert result.quality_metrics.metric_provenance == {confidence: "utility", distance: "utility"}


def test_after_hook_failure_keeps_successful_lineage(tmp_path):
    module = _PublishedModule()
    module._mounted = True
    p = Pipeline([module])

    def after(sample):
        raise RuntimeError("after failed")

    p.add_hook(module.name, after=after)
    out = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert out.quality_metrics.vmaf == 50.0
    assert out.quality_metrics.metric_provenance["vmaf"] == "published"


def test_after_hook_metric_is_not_attributed_to_module(tmp_path):
    module = _NoWritePublishedModule()
    module._mounted = True
    p = Pipeline([module])

    def after(sample):
        sample.quality_metrics = QualityMetrics(vmaf=12.0)
        return sample

    p.add_hook(module.name, after=after)
    out = p.process_sample(Sample(path=tmp_path / "x.png", is_video=False))
    assert out.quality_metrics.vmaf == 12.0
    assert "vmaf" not in out.quality_metrics.metric_provenance


def test_batch_after_hook_failure_keeps_successful_lineage(tmp_path):
    module = _PublishedModule()
    module._mounted = True
    p = Pipeline([module])

    def after(sample):
        raise RuntimeError("after failed")

    p.add_hook(module.name, after=after)
    sample = Sample(path=tmp_path / "x.png", is_video=False)
    out = p._process_module_batch(module, [sample])[0]
    assert out.quality_metrics.vmaf == 50.0
    assert out.quality_metrics.metric_provenance["vmaf"] == "published"


def test_batch_after_hook_metric_is_not_attributed_to_module(tmp_path):
    module = _NoWritePublishedModule()
    module._mounted = True
    p = Pipeline([module])

    def after(sample):
        sample.quality_metrics = QualityMetrics(vmaf=12.0)
        return sample

    p.add_hook(module.name, after=after)
    sample = Sample(path=tmp_path / "x.png", is_video=False)
    out = p._process_module_batch(module, [sample])[0]
    assert out.quality_metrics.vmaf == 12.0
    assert "vmaf" not in out.quality_metrics.metric_provenance
