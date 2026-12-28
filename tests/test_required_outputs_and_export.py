import csv
import io
import json

import pytest
from PIL import Image
from typer.testing import CliRunner

from ayase.cli import app
from ayase.models import CaptionMetadata, QualityMetrics, Sample
from ayase.pipeline import AyasePipeline, Pipeline, PipelineModule
from ayase.profile import PipelineProfile, instantiate_profile_modules


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = PipelineModule._global_test_mode
    PipelineModule.set_test_mode(True)
    yield
    PipelineModule.set_test_mode(old)


def invoke(paths, *options, module="basic_quality"):
    return CliRunner().invoke(app, ["run", *map(str, paths), "-p", module, *options])


def test_broken_video(tmp_path):
    path = tmp_path / "bad.mp4"
    path.write_bytes(b"x" * 26)
    assert invoke([path], "--strict").exit_code == 0
    result = invoke([path], "--required-field", "brightness", "-o", "bad.json")
    assert result.exit_code == 2
    status = json.loads((tmp_path / "bad.json").read_text())["run_status"]
    assert not status["complete"] and not status["required_outputs_satisfied"]
    field = status["coverage"]["fields"]["brightness"]
    assert field["applicable"] == 1 and field["measured"] == 0 and field["reasons"]


@pytest.mark.parametrize(
    "key,field",
    [
        ("required_fields", "unknown"),
        ("required_dataset_fields", "unknown"),
        ("required_fields", "metric_backends"),
        ("required_dataset_fields", "size_distribution"),
    ],
)
def test_validation(key, field):
    with pytest.raises(ValueError, match=field):
        PipelineProfile(**{key: [field]})
    with pytest.raises(ValueError, match=field):
        Pipeline([], **{key: [field]})


class Probe(PipelineModule):
    name = "output_probe"
    input_type = "img/vid"
    metric_info = {"brightness": "mean"}
    _backend = "local"
    backend_version = "1"

    def process(self, sample):
        if sample.path.stem == "error":
            raise RuntimeError("bad row")
        sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.brightness = {
            "true": True,
            "false": False,
            "missing": None,
            "nan": float("nan"),
        }.get(sample.path.stem, 0.0)
        return sample


@pytest.mark.parametrize(
    "names,options,reason",
    [
        ([], [], "empty"),
        (["ok"], ["--required-backend", "output_probe=other"], "backend_mismatch"),
        (["ok", "error"], [], "exception"),
        (["ok", "ok"], [], "duplicate"),
        (["ok"], ["--required-dataset-field", "fvd"], "fvd"),
        (["true"], [], "boolean"),
        (["false"], [], "boolean"),
        (["nan"], [], "non_finite"),
        (["ok"], ["--required-backend", "output_probe=local"], None),
    ],
)
def test_cli_matrix(tmp_path, monkeypatch, names, options, reason):
    monkeypatch.setattr("ayase.cli._parse_pipeline_str", lambda *args: [Probe()])
    paths = [tmp_path / (name + ".png") for name in names]
    for path in paths:
        path.touch()
    result = invoke(
        paths or [tmp_path],
        "--required-field",
        "brightness",
        *options,
        "--compact-report",
        "-o",
        "out.json",
    )
    assert result.exit_code == (2 if reason else 0), result.output
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["report_format"] == "compact"
    status = report["run_status"]
    assert status["required_outputs_satisfied"] is (reason is None)
    if reason:
        assert reason in json.dumps(status)
    if "ok" in names:
        assert report["samples"][0]["quality_metrics"]["brightness"] == 0
    if reason is None:
        field = status["coverage"]["fields"]["brightness"]
        assert field["measured"] == 1 and field["coverage"] == 1.0
        assert status["coverage"]["modules"]["output_probe"]["backend_version"] == "1"


def test_profile_propagation():
    profile = PipelineProfile(modules=["basic_quality"], required_fields=["brightness"])
    for pipeline in (
        Pipeline(instantiate_profile_modules(profile)),
        AyasePipeline(profile=profile).pipeline,
    ):
        pipeline.start()
        pipeline.stop()
        assert pipeline.get_run_status()["required_outputs_satisfied"] is False


def test_mixed_inputs(tmp_path):
    class Mixed(Probe):
        name = "mixed_outputs"
        input_type = "vid +cap +ref"

        def process(self, sample):
            if sample.is_video and sample.caption and sample.reference_path:
                return super().process(sample)
            return sample

    for size in (3, 4):
        pipeline = Pipeline([Mixed()], required_fields=["brightness"])
        pipeline.start()
        for i in range(size):
            path = tmp_path / str(i)
            path.touch()
            pipeline.process_sample(
                Sample(
                    path=path,
                    is_video=i != 0,
                    reference_path=path if i != 2 else None,
                    caption=CaptionMetadata(text="a", length=1) if i != 1 else None,
                )
            )
        pipeline.stop()
        status = pipeline.get_run_status()
        field = status["coverage"]["fields"]["brightness"]
        assert field["na"] == 3 and field["applicable"] == size - 3
        assert status["required_outputs_satisfied"] is (size == 4)
        if size == 3:
            assert field["status"] == "empty_applicable" and field["coverage"] is None


def test_late_values_and_roundtrip(tmp_path):
    class Late(Probe):
        name = "late_outputs"

        def post_process(self, samples):
            for row in samples:
                row.quality_metrics.brightness = 42.0

        def on_dispose(self):
            self.pipeline.add_dataset_metric("fvd", 0.0)

    pipeline = Pipeline([Late()], required_fields=["brightness"], required_dataset_fields=["fvd"])
    pipeline.start()
    for name in ("z", "a"):
        path = tmp_path / name
        path.touch()
        pipeline.process_sample(Sample(path=path, is_video=False, metadata={"x": float("nan")}))
    pipeline.stop()
    assert pipeline.get_run_status()["required_outputs_satisfied"]
    from ayase._reporting import read_report

    full, small = tmp_path / "full.json", tmp_path / "small.json"
    pipeline.export_report(full)
    pipeline.export_report(small, compact=True)
    raw = json.loads(small.read_text(), parse_constant=pytest.fail)
    assert raw["report_schema_version"] == 1 and raw["report_format"] == "compact"
    assert "contrast" not in raw["samples"][0]["quality_metrics"]
    assert read_report(full)["samples"] == read_report(small)["samples"]
    assert [row["path"] for row in raw["samples"]] == list(pipeline.results)
    assert [row["quality_metrics"]["brightness"] for row in raw["samples"]] == [42, 42]
    assert raw["stats"]["fvd"] == 0


def test_shared_columns(tmp_path):
    paths = [tmp_path / "black.bmp", tmp_path / "bad.bmp"]
    Image.new("RGB", (16, 16)).save(paths[0])
    paths[1].touch()
    for fmt in ("csv", "json", "markdown"):
        assert invoke(paths, "-f", fmt, "-o", "file." + fmt).exit_code == 0
    data = json.loads((tmp_path / "file.json").read_text())
    with (tmp_path / "file.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert "Technical Score" not in reader.fieldnames
    assert reader.fieldnames[4:] == data["metric_columns"]
    assert float(rows[0]["brightness"]) == 0 and rows[1]["brightness"] == ""
    assert list(csv.DictReader(io.StringIO(invoke(paths, "-f", "csv").stdout))) == rows
    summary = (tmp_path / "file.markdown").read_text()
    assert all(field in summary for field in data["metric_columns"])


def test_per_row_backend_and_version(tmp_path):
    class Switching(Probe):
        name = "switching_probe"

        def process(self, sample):
            self._backend = sample.path.stem
            self.backend_version = "2" if self._backend == "other" else "1"
            return super().process(sample)

    pipeline = Pipeline(
        [Switching()],
        required_fields=["brightness"],
        required_backends={"switching_probe": "local"},
    )
    pipeline.start()
    rows = [Sample(path=tmp_path / name, is_video=False) for name in ("other", "local")]
    pipeline.process_samples(rows, batch_size=2)
    pipeline.stop()
    field = pipeline.get_run_status()["coverage"]["fields"]["brightness"]
    assert field["measured"] == field["failed"] == 1
    assert field["backends"] == {"local": 1, "other": 1}
    assert field["backend_versions"] == {"1": 1, "2": 1}


def test_missing_path_and_config(tmp_path):
    (tmp_path / "ayase.toml").write_text('[pipeline]\nrequired_fields=["brightness"]\n')
    good = tmp_path / "ok.bmp"
    Image.new("RGB", (16, 16)).save(good)
    result = invoke([good, tmp_path / "absent.bmp"], "-o", "result.json")
    assert result.exit_code == 2
    data = json.loads((tmp_path / "result.json").read_text())
    field = data["run_status"]["coverage"]["fields"]["brightness"]
    assert field["measured"] == field["missing"] == 1
    assert field["reasons"] == {"missing_file": 1}


def test_duplicate_identifier(tmp_path):
    pipeline = Pipeline([Probe()], required_fields=["brightness"])
    pipeline.start()
    for name in ("a", "b"):
        pipeline.process_sample(Sample(path=tmp_path / name, is_video=False, metadata={"id": 5}))
    pipeline.stop()
    status = pipeline.get_run_status()
    assert not status["required_outputs_satisfied"] and status["duplicate_inputs"] == 1


@pytest.mark.parametrize("value", [False, True])
def test_invalid_dataset_value(tmp_path, value):
    pipeline = Pipeline([], required_dataset_fields=["fvd"])
    pipeline.start()
    pipeline.process_sample(Sample(path=tmp_path / "a", is_video=False))
    pipeline.add_dataset_metric("fvd", value)
    pipeline.stop()
    status = pipeline.get_run_status()
    assert not status["required_outputs_satisfied"]
    assert status["coverage"]["dataset_fields"]["fvd"]["reasons"] == {"boolean": 1}


def test_required_provider_must_write_output(tmp_path):
    class Empty(Probe):
        name = "empty_probe"

        def process(self, sample):
            return sample

    pipeline = Pipeline(
        [Empty(), Probe()],
        required_fields=["brightness"],
        required_backends={"empty_probe": "local"},
    )
    pipeline.start()
    pipeline.process_sample(Sample(path=tmp_path / "a", is_video=False))
    pipeline.stop()
    status = pipeline.get_run_status()
    assert not status["required_outputs_satisfied"]
    assert status["coverage"]["fields"]["brightness"]["reasons"] == {"wrong_provider": 1}


def test_scan_compact_and_dataset_only(tmp_path):
    Image.new("RGB", (16, 16)).save(tmp_path / "black.bmp")
    result = CliRunner().invoke(
        app,
        [
            "scan",
            str(tmp_path),
            "--modules",
            "basic_quality",
            "-f",
            "json",
            "--required-dataset-field",
            "fvd",
            "--compact-report",
        ],
    )
    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["report_format"] == "compact"
    assert data["run_status"]["coverage"]["dataset_fields"]["fvd"]["missing"] == 1


def test_empty_containers_and_zero_roundtrip(tmp_path):
    from ayase._reporting import read_report

    pipeline = Pipeline([])
    pipeline.start()
    pipeline.process_sample(
        Sample(
            path=tmp_path / "row",
            is_video=False,
            embedding=[],
            quality_metrics=QualityMetrics(brightness=0),
        )
    )
    pipeline.stop()
    pipeline.export_report(tmp_path / "full.json")
    pipeline.export_report(tmp_path / "small.json", compact=True)
    full = read_report(tmp_path / "full.json")
    small = read_report(tmp_path / "small.json")
    assert small["samples"] == full["samples"]
    assert small["stats"] == full["stats"]


def test_dataset_backend_survives_dispose_and_resume(tmp_path):
    class Dataset(Probe):
        name = "dataset_backend_probe"
        metric_info = {"fvd": "distance"}

        def on_dispose(self):
            if self.pipeline.stats.fvd is None:
                self.pipeline.add_dataset_metric("fvd", 3)
            self._backend = self.backend_version = None

    def make():
        return Pipeline([Dataset()], required_dataset_fields=["fvd"],
                        required_backends={Dataset.name: "local"})

    path = tmp_path / "row"
    path.touch()
    p = make()
    p.start()
    p.process_sample(Sample(path=path, is_video=False))
    p.stop()
    field = p.get_run_status()["coverage"]["dataset_fields"]["fvd"]
    assert field["measured"] == 1 and field["backend_versions"] == {"1": 1}
    state = tmp_path / "state.json"
    p.save_state(state)
    restored = make()
    restored.load_state(state)
    restored.start()
    assert restored._dataset_writers == {"fvd": Dataset.name}
    restored.stop()
    assert restored.get_run_status()["coverage"]["dataset_fields"]["fvd"] == field


def test_resume_preserves_wrong_provider_and_version(tmp_path):
    class Other(Probe):
        name = "second_provider"

        def process(self, sample):
            self.backend_version = "saved"
            return super().process(sample)

    def make():
        return Pipeline([Probe(), Other()], required_fields=["brightness"],
                        required_backends={Probe.name: "local"})

    path = tmp_path / "image.bmp"
    path.touch()
    p = make()
    p.start()
    p.process_sample(Sample(path=path, is_video=False))
    p.stop()
    state = tmp_path / "state.json"
    p.save_state(state)
    resumed = make()
    resumed.load_state(state)
    resumed.start()
    assert resumed.results
    resumed.process_sample(Sample(path=path, is_video=False))
    resumed.stop()
    field = resumed.get_run_status()["coverage"]["fields"]["brightness"]
    assert field["reasons"] == {"wrong_provider": 1}
    assert field["backend_versions"] == {"saved": 1}


def test_large_integral_coverage(tmp_path):
    p = Pipeline([Probe()], required_fields=["brightness"])
    p.start()
    item = p.process_sample(Sample(path=tmp_path / "a", is_video=False))
    item.quality_metrics.brightness = item.quality_metrics.motion_score = 10**400
    p.stop()
    assert p.get_run_status()["coverage"]["fields"]["brightness"]["measured"] == 1
    p.export_report(tmp_path / "large.json")
    assert json.loads((tmp_path / "large.json").read_text())["samples"][0]["quality_metrics"]["brightness"] == 10**400


def test_cli_report_preserves_documentation_charts(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    charts = [docs / f"chart_{name}.png" for name in ("backends", "packages")]
    for path in charts:
        path.write_bytes(b"existing chart")
    image = tmp_path / "a.bmp"
    Image.new("RGB", (16, 16)).save(image)
    assert invoke([image], "-o", "result.json").exit_code == 0
    assert all(path.read_bytes() == b"existing chart" for path in charts)
