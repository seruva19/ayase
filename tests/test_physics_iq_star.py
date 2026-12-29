"""Motion-only Physics-IQ, temporal eligibility and cohort normalization."""

import cv2
import numpy as np
import pytest

from ayase.in_memory import InMemoryMedia
from ayase.models import DatasetStats, QualityMetrics, Sample, ValidationSeverity
from ayase.modules.physics_iq import PhysicsIQModule
from ayase.pipeline import ModuleRegistry, Pipeline
from tests.test_sidecar_storage import sidecar_api


NEW = {"physics_iq_st_star", "physics_iq_p00", "physics_iq_ref_activity", "physics_iq_valid_frames"}
DATA = {"physics_iq_star", "physics_iq_star_valid_pairs", "physics_iq_star_status"}
FULL = {
    "physics_iq_" + suffix
    for suffix in (
        "neutral_score",
        "spatial_iou",
        "spatiotemporal_iou",
        "weighted_spatial_iou",
        "mse",
        "verified_score",
        "verified_spatial_score",
        "verified_spatiotemporal_score",
        "verified_weighted_spatial_score",
        "verified_mse_score",
    )
}


@pytest.mark.parametrize("model,fields", [(QualityMetrics, NEW), (DatasetStats, DATA)])
def test_schema(model, fields):
    assert fields <= model.model_fields.keys(), "G1 contract: missing Physics-IQ star fields"
    assert all(model.model_fields[key].default is None for key in fields)
    if model is QualityMetrics:
        ModuleRegistry.prepare_named_lookup([])
        assert all(model._FIELD_GROUPS[key] == "fr_quality" for key in fields)


def test_declarations():
    cls = PhysicsIQModule
    assert cls.supports_in_memory_rgb is True
    assert cls.required_input_capabilities == ("rgb",)
    assert cls.cohort_policy == "replay" and callable(cls.reset_cohort)
    meta = cls.get_metadata()
    for field in NEW | DATA | FULL:
        for key in ("metric_info", "provenance", "sources"):
            assert meta[key].get(field), (field, key)
        assert cls.metric_groups.get(field)
    assert {
        "temporal_alignment": "strict",
        "fps_tolerance": 0.05,
        "start_time_tolerance": 1e-3,
        "vfr_jitter_tolerance": 0.15,
    }.items() <= cls.default_config.items()


def clip(static=False):
    frames = np.zeros((48, 96, 160, 3), np.uint8)
    for t, frame in enumerate(frames):
        x = 24 if static else 24 + 6 * max(0, t - 35)
        frame[30:54, x : x + 24] = 230
    return frames


def media(name, frames, fps=24, start=0, jitter=False, **kwargs):
    times = np.arange(len(frames)) / fps + start
    if jitter:
        times[1::2] += 0.45 / fps
    return InMemoryMedia(
        frames=frames, fps=fps, timestamps=times, content_version="1", sample_id=name, **kwargs
    )


def pipeline(**options):
    return Pipeline([PhysicsIQModule(options)], allow_provenance=["own", "adapted"])


def evaluate(
    monkeypatch,
    tmp_path,
    *,
    length=48,
    fps=24,
    start=0,
    jitter=False,
    static=False,
    alignment="strict",
    variance="metadata",
):
    assert PhysicsIQModule.supports_in_memory_rgb, "G1 contract: Physics-IQ RGB missing"
    from tests.test_rgb_module_capabilities import forbid_disk

    frames = clip(static)
    ref = media("take1", frames)
    other = media("take2", frames[:32] if variance == "short" else frames)
    metadata = {}
    config = {}
    if variance == "metadata":
        config["variance_reference_path"] = str(tmp_path / "absent.avi")
    if variance == "config":
        config["variance_reference_path"] = str(other.synthetic_path)
    elif variance is not None:
        metadata["variance_reference_path"] = str(other.synthetic_path)
    gen = media("gen", frames[:length], fps, start, jitter, reference=ref, metadata=metadata)
    if alignment != "strict":
        config["temporal_alignment"] = alignment
    pipe = pipeline(**config)
    with monkeypatch.context() as patch:
        calls = forbid_disk(patch)
        with pipe._scoped_in_memory_inputs([gen, other]):
            pipe.start()
            try:
                sample = pipe.process_sample(gen.to_sample())
            finally:
                pipe.stop()
    assert not calls
    assert "physics_iq_diagnostics" in sample.metadata
    report = tmp_path / "report.json"
    pipe.export_report(report)
    api = sidecar_api()
    from ayase._reporting import read_report

    data = read_report(report)
    assert api.verify_sidecars(report)["ok"]
    refs = data["samples"][0]["metadata"]["sidecar_refs"]
    ref = api.SidecarRef(**refs["physics_iq"])
    payload = api.SidecarReader.read(ref, tmp_path).record.payload
    return sample, pipe.stats, payload.get("diagnostics", payload), ref, data


@pytest.mark.parametrize("variance", ["metadata", "config"])
def test_self_and_variance_precedence(monkeypatch, tmp_path, variance):
    sample, stats, _, _, _ = evaluate(monkeypatch, tmp_path, variance=variance)
    q = sample.quality_metrics
    assert q.physics_iq_spatiotemporal_iou == 1
    assert q.physics_iq_p00 == 0.75
    assert q.physics_iq_st_star == q.physics_iq_ref_activity == 0.25
    assert q.physics_iq_valid_frames == 48
    assert all(getattr(q, key) is not None for key in FULL)
    assert q.physics_iq_neutral_score == q.physics_iq_verified_score == 100
    assert stats.physics_iq_star == 100 and stats.physics_iq_star_valid_pairs == 1
    assert stats.physics_iq_star_status == "ok"


@pytest.mark.parametrize(
    "status,options",
    [
        ("prefix_truncated", {"length": 32}),
        ("prefix_truncated", {"length": 32, "alignment": "resample"}),
        ("fps_mismatch", {"fps": 12}),
        ("start_mismatch", {"start": 0.25}),
        ("vfr_mismatch", {"jitter": True}),
    ],
)
def test_rejected_window(monkeypatch, tmp_path, status, options):
    sample, stats, payload, ref, _ = evaluate(monkeypatch, tmp_path, **options)
    q = sample.quality_metrics or QualityMetrics()
    assert all(getattr(q, key) is None for key in FULL)
    assert any(
        issue.severity == ValidationSeverity.WARNING
        and issue.issue_type == "physics_iq_temporal_alignment"
        for issue in sample.validation_issues
    )
    assert stats.physics_iq_star_valid_pairs == 0 and stats.physics_iq_star is None
    for diag in (sample.metadata["physics_iq_diagnostics"], payload):
        assert diag["status"] == status
        if status == "prefix_truncated":
            assert diag["st_star"] == q.physics_iq_st_star == 0
            assert diag["p00"] == q.physics_iq_p00 == 1
            assert diag["ref_activity"] == q.physics_iq_ref_activity == 0
            assert diag["valid_frames"] == q.physics_iq_valid_frames == 32
            assert diag["coverage"] == pytest.approx(32 / 48)
            assert ref.coverage == pytest.approx(32 / 48)


def test_resample_half_fps(monkeypatch, tmp_path):
    sample, _, payload, ref, _ = evaluate(monkeypatch, tmp_path, fps=12, alignment="resample")
    q = sample.quality_metrics
    assert q.physics_iq_valid_frames == 48 and ref.coverage == 1
    # At t <= 47/24 the nearest 12 Hz frame is still in the stationary prefix.
    assert q.physics_iq_spatiotemporal_iou == pytest.approx(0.75)
    assert q.physics_iq_st_star == 0 and q.physics_iq_neutral_score is not None
    for diag in (sample.metadata["physics_iq_diagnostics"], payload):
        assert diag["temporal_alignment"] == "resample"
        assert diag["target_fps"] == 24 and diag["coverage"] == 1
        assert diag["resample_method"] == "nearest_pts"


def test_static_and_degenerate_denominator(monkeypatch, tmp_path):
    sample, stats, _, _, data = evaluate(monkeypatch, tmp_path, static=True)
    assert sample.quality_metrics.physics_iq_ref_activity == 0
    assert sample.quality_metrics.physics_iq_spatial_iou == 1
    diag = sample.metadata["physics_iq_diagnostics"]
    assert diag["static_scene"] is True
    assert not sample.validation_issues
    assert stats.physics_iq_star is None and stats.physics_iq_star_valid_pairs == 1
    assert stats.physics_iq_star_status == "degenerate_denominator"
    api = sidecar_api()
    refs = data["run_status"]["sidecar_refs"]
    records = [api.SidecarReader.read(api.SidecarRef(**r), tmp_path).record for r in refs.values()]
    dataset = next(r.payload for r in records if r.method.startswith("physics_iq"))
    for source in (diag, dataset):
        assert source["mean_a"] == source["mean_b"] == [0, 1, 1, 0]


@pytest.mark.parametrize(
    "variance,status", [(None, "missing_variance_reference"), ("short", "no_valid_pairs")]
)
def test_no_usable_second_take(monkeypatch, tmp_path, variance, status):
    sample, stats, *_ = evaluate(monkeypatch, tmp_path, variance=variance)
    assert sample.quality_metrics.physics_iq_st_star == 0.25
    assert stats.physics_iq_star is None and stats.physics_iq_star_valid_pairs == 0
    assert stats.physics_iq_star_status == status


def write_video(path, frames, fps=24):
    size = (frames.shape[2], frames.shape[1])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.mark.parametrize(
    "length,fps,status", [(32, 24, "prefix_truncated"), (48, 12, "fps_mismatch")]
)
def test_strict_files_never_report_perfect_mismatched_pairs(tmp_path, length, fps, status):
    frames = clip()
    ref = write_video(tmp_path / "take1.avi", frames)
    gen = write_video(tmp_path / "gen.avi", frames[:length], fps)
    sample = Sample(path=gen, reference_path=ref, is_video=True)
    module = PhysicsIQModule({"variance_reference_path": ref})
    assert module.process(sample) is sample
    q = sample.quality_metrics or QualityMetrics()
    assert all(getattr(q, key) is None for key in FULL), f"G1 contract: full score for {status}"
    assert sample.metadata["physics_iq_diagnostics"]["status"] == status


def calibration_video(path, shared, overlap, level):
    # Frozen black background. Nine active frames per shared column, four per
    # extra column. Thus SP = shared/5 and WS = 9s/(9s + 4(5-s)).
    frames = np.zeros((20, 16, 16, 3), np.uint8)
    if overlap is None:
        frames[1:10, :, :shared] = level
    else:
        frames[1 : 1 + overlap, :, :shared] = level
        frames[10 : 19 - overlap, :, :shared] = level
        frames[10:14, :, shared:5] = level
    return write_video(path, frames)


@pytest.mark.parametrize("same,resume", [(False, False), (True, False), (False, True)])
def test_ratio_of_cohort_means(monkeypatch, tmp_path, same, resume):
    assert "physics_iq_star" in DatasetStats.model_fields, "G1 contract: cohort IQ star missing"
    rows = []
    for i, shared in enumerate((2, 4)):
        ref = calibration_video(tmp_path / f"ref{i}.avi", shared, None, 100)
        second = calibration_video(tmp_path / f"second{i}.avi", shared, 2 + 2 * i, 180)
        gen = calibration_video(tmp_path / f"gen{i}.avi", shared, 1 + 3 * i, 255)
        rows.append(
            Sample(
                path=second if same else gen,
                reference_path=ref,
                is_video=True,
                metadata={"variance_reference_path": str(second)},
            )
        )

    def mse(left, right):
        return np.full(len(left), 0.03 if max(left.max(), right.max()) > 0.9 else 0.02)

    monkeypatch.setattr(PhysicsIQModule, "_mse_per_frame", staticmethod(mse))

    def make():
        return pipeline(gaussian_kernel=1, morph_kernel=1, downscale_factor=1, accumulate_alpha=0)

    pipe = make()
    if resume:
        state = tmp_path / "state.json"
        pipe.start()
        pipe.process_sample(rows[0].model_copy(deep=True))
        pipe.save_state(state)
        pipe.stop()
        pipe = make()
        pipe.load_state(state)
        assert len(pipe.results) == 1
    pipe.start()
    try:
        for row in [*rows, rows[0]]:
            pipe.process_sample(row.model_copy(deep=True))
    finally:
        pipe.stop()
    for i, row in enumerate(rows):
        q = pipe.results[str(row.path)].quality_metrics
        assert q.physics_iq_st_star == pytest.approx((0.1 if same else 0.05, 0.2)[i])
        assert q.physics_iq_spatial_iou == pytest.approx((0.4, 0.8)[i])
        assert q.physics_iq_weighted_spatial_iou == pytest.approx((0.6, 0.9)[i])
        assert q.physics_iq_mse == pytest.approx(0.02 if same else 0.03)
    assert pipe.stats.physics_iq_star_valid_pairs == 2
    assert pipe.stats.physics_iq_star_status == "ok"
    assert pipe.stats.physics_iq_star == pytest.approx(
        100 if same else 93.44444444444444, abs=1e-10
    )


@pytest.mark.parametrize("allowed", [False, True])
def test_star_dataset_provenance(allowed):
    module = PhysicsIQModule({"allow_provenance": ["adapted"] if allowed else []})
    pipe = Pipeline([module])
    pipe.start()
    sample = Sample(path="clip.mp4", is_video=True)
    pipe.process_sample(sample)
    module._pairs[str(sample.path)] = ((1, 1, 1, 0), (1, 1, 1, 0))
    pipe.stop()
    assert pipe.stats.physics_iq_star == (100 if allowed else None)
    assert pipe.stats.physics_iq_star_status == ("ok" if allowed else None)
    assert pipe.stats.physics_iq_star_valid_pairs == (1 if allowed else None)
    assert ("physics_iq_star" in pipe.get_run_status().get("sidecar_refs", {})) is allowed
