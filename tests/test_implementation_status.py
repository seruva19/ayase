from rich.console import Console

from ayase.metric_catalog import build_metric_catalog, render_metric_help
from ayase.metrics_doc import compute_external_backend_partition
from ayase.models import Sample
from ayase.pipeline import ModuleRegistry, Pipeline, PipelineModule


class _ImplementedModule(PipelineModule):
    name = "_status_implemented"
    description = "Implemented test module"
    implementation_notes = "Uses the production path."

    def process(self, sample):
        return sample


class _ApproximateModule(PipelineModule):
    name = "_status_approximate"
    description = "Approximate test module"
    implementation_status = "approximate"
    implementation_notes = "Uses a documented approximation."

    def process(self, sample):
        return sample


class _ExplicitUnimplementedModule(PipelineModule):
    name = "_status_unimplemented"
    description = "Unimplemented test module"
    implementation_status = "unimplemented"

    def process(self, sample):
        return sample


class _LegacyExternalModule(PipelineModule):
    name = "_status_legacy_external"
    description = "Legacy external test module"
    requires_external_backend = True

    def process(self, sample):
        return sample


class _InvalidStatusModule(PipelineModule):
    description = "Invalid status test module"
    implementation_status = "partial"

    def process(self, sample):
        return sample


def test_status_resolution_preserves_legacy_external_behavior():
    assert _ImplementedModule.resolved_implementation_status() == "implemented"
    assert _ApproximateModule.resolved_implementation_status() == "approximate"
    assert _ExplicitUnimplementedModule.resolved_implementation_status() == "unimplemented"
    assert _LegacyExternalModule.resolved_implementation_status() == "unimplemented"


def test_invalid_status_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="Invalid implementation_status"):
        _InvalidStatusModule.resolved_implementation_status()


def test_packaged_modules_have_explicit_source_review_and_readiness():
    ModuleRegistry.discover_modules()
    packaged = [
        cls for cls in ModuleRegistry._modules.values()
        if cls.__module__.startswith("ayase.modules.")
    ]
    assert packaged
    for cls in packaged:
        assert cls.__dict__.get("implementation_status") in {
            "implemented", "approximate", "unimplemented"
        }, cls.name
        assert cls.__dict__.get("implementation_notes"), cls.name
        review = cls.__dict__.get("implementation_review", "")
        assert isinstance(review, str) and review.strip(), cls.name
        lowered = review.lower()
        assert any(
            token in lowered
            for token in (
                "validated",
                "unvalidated",
                "verified",
                "not implemented",
                "pretrained",
                "synthetic",
            )
        ), f"{cls.name}: review must state validation status: {review!r}"


def test_partial_module_statuses_and_counts_are_field_specific():
    from ayase.modules.basic import BasicQualityModule
    from ayase.modules.chronomagic import ChronoMagicModule

    assert BasicQualityModule.resolved_metric_status("brightness") == "implemented"
    assert BasicQualityModule.resolved_metric_status("vqa_t_score") == "unimplemented"
    assert ChronoMagicModule.resolved_implementation_status() == "approximate"
    assert ChronoMagicModule.resolved_metric_status("chronomagic_ch_score") == "implemented"
    assert ChronoMagicModule.resolved_metric_status("chronomagic_mt_score") == "unimplemented"
    modules, fields = compute_external_backend_partition(["basic_quality", "chronomagic"])
    assert not modules
    assert fields == {"vqa_t_score", "chronomagic_mt_score"}
    for detailed in (False, True):
        catalog = build_metric_catalog(["chronomagic"], detailed=detailed)
        statuses = {m.name: m.implementation_status for m in catalog.modules[0].metrics}
        assert statuses["chronomagic_ch_score"] == "implemented"
        assert statuses["chronomagic_mt_score"] == "unimplemented"


def test_metadata_contains_resolved_status_notes_and_cache_tracks_them():
    first = _ApproximateModule.get_metadata()
    assert first["implementation_status"] == "approximate"
    assert first["implementation_notes"] == "Uses a documented approximation."

    original = _ApproximateModule.implementation_notes
    try:
        _ApproximateModule.implementation_notes = "Updated readiness note."
        assert _ApproximateModule.get_metadata()["implementation_notes"] == (
            "Updated readiness note."
        )
    finally:
        _ApproximateModule.implementation_notes = original


def test_fast_and_detailed_catalog_agree_and_help_renders_readiness():
    names = [_ApproximateModule.name, _LegacyExternalModule.name]
    fast = build_metric_catalog(names, detailed=False)
    detailed = build_metric_catalog(names, detailed=True)
    assert [(m.name, m.implementation_status) for m in fast.modules] == [
        (m.name, m.implementation_status) for m in detailed.modules
    ]

    console = Console(record=True, width=120)
    assert render_metric_help(console, detailed, _ApproximateModule.name)
    output = console.export_text()
    assert "Readiness" in output
    assert "approximate" in output
    assert "Uses a documented approximation." in output


def test_unimplemented_is_excluded_but_approximate_is_delivered():
    names = {
        _ImplementedModule.name,
        _ApproximateModule.name,
        _ExplicitUnimplementedModule.name,
        _LegacyExternalModule.name,
    }
    unimplemented, _ = compute_external_backend_partition(names)
    assert unimplemented == {
        _ExplicitUnimplementedModule.name,
        _LegacyExternalModule.name,
    }

    delivered = ModuleRegistry.list_modules(include_external_backends=False)
    assert _ImplementedModule.name in delivered
    assert _ApproximateModule.name in delivered
    assert _ExplicitUnimplementedModule.name not in delivered
    assert _LegacyExternalModule.name not in delivered


def test_modules_list_shows_readiness_separately_from_provenance(monkeypatch):
    from typer.testing import CliRunner
    from ayase import cli

    classes = [_ImplementedModule, _ApproximateModule, _ExplicitUnimplementedModule]
    monkeypatch.setattr(cli, "_discover_all_modules", lambda config: None)
    monkeypatch.setattr(
        ModuleRegistry, "list_modules", lambda **kwargs: {cls.name: cls.description for cls in classes}
    )
    result = CliRunner().invoke(cli.app, ["modules", "list"], env={"COLUMNS": "240"})
    assert result.exit_code == 0, result.output
    assert "Readiness" in result.output
    assert "Provenance" in result.output
    assert "approximate" in result.output
    assert "unimplemented" in result.output


def test_explicit_unimplemented_never_mounts_or_processes(tmp_path):
    class NeverMountModule(PipelineModule):
        name = "_status_never_mount"
        description = "Must remain inert"
        implementation_status = "unimplemented"

        def setup(self):
            raise AssertionError("setup must not be called")

        def process(self, sample):
            raise AssertionError("process must not be called")

    module = NeverMountModule()
    pipeline = Pipeline([module])
    pipeline.start()
    sample = Sample(path=tmp_path / "sample.png", is_video=False)
    assert pipeline.process_sample(sample) is sample
    assert sample.quality_metrics is None
    assert module._mounted is False
    assert pipeline.get_run_status()["availability_excluded"] == {
        module.name: "implementation_unavailable"
    }


def test_unimplemented_expert_wrapper_can_run_only_with_real_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(PipelineModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    class ExpertWrapper(PipelineModule):
        name = "_status_expert_wrapper"
        description = "Expert-provided real backend"
        implementation_status = "unimplemented"
        supports_expert_backend = True

        def setup(self):
            self._backend = self.config.get("provided_backend")

        def process(self, sample):
            self.executed = True
            return sample

    for available in (False, True):
        module = ExpertWrapper({"provided_backend": "real_backend" if available else None})
        pipeline = Pipeline([module])
        pipeline.start()
        sample = Sample(path=tmp_path / "sample.png", is_video=False)
        assert pipeline.process_sample(sample) is sample
        assert getattr(module, "executed", False) is available
        assert (module.name in pipeline._availability_excluded) is not available
        assert module.resolved_implementation_status() == "unimplemented"


def test_avqt_existing_expert_cli_still_scores_through_pipeline(tmp_path, monkeypatch):
    import subprocess
    from ayase.modules.avqt import AVQTModule

    monkeypatch.setattr(PipelineModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    candidate = tmp_path / "candidate.png"
    reference = tmp_path / "reference.png"
    candidate.touch()
    reference.touch()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        output = "AVQT version 1" if command == ["avqt", "--version"] else "AVQT score: 4.25"
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr("ayase.modules.avqt.subprocess.run", run)
    module = AVQTModule()
    pipeline = Pipeline([module])
    pipeline.start()
    sample = Sample(path=candidate, reference_path=reference, is_video=False)
    assert pipeline.process_sample(sample) is sample
    assert sample.quality_metrics.avqt_score == 4.25
    assert calls == [
        ["avqt", "--version"],
        ["avqt", "-r", str(reference), "-t", str(candidate)],
    ]
    assert module.resolved_implementation_status() == "unimplemented"
