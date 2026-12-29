"""Motion and texture screening before lazy, group-local prediction."""

import importlib.util
import socket
from statistics import median

import cv2
import numpy as np
import pytest

import ayase
from ayase._reporting import read_report
from ayase.config import AyaseConfig
from ayase.in_memory import InMemoryMedia
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import ModuleRegistry, Pipeline
from tests.modules.conftest import _test_module_basics
from tests.test_sidecar_storage import sidecar_api


METHOD = "motion_texture_reward"
FIELDS = {
    "mtr_" + key
    for key in (
        "motion_fraction",
        "motion_ratio",
        "texture_preservation",
        "deficit",
        "admitted",
        "selected",
    )
}


def module_class():
    name = "ayase.modules.motion_texture_reward"
    assert importlib.util.find_spec(name), (
        "G3 contract: ayase.modules.motion_texture_reward missing"
    )
    return importlib.import_module(name).MotionTextureRewardModule


def test_schema():
    assert FIELDS <= QualityMetrics.model_fields.keys(), "G3 contract: missing mtr fields"
    ModuleRegistry.prepare_named_lookup([])
    for key in FIELDS:
        assert QualityMetrics.model_fields[key].default is None
        assert QualityMetrics._FIELD_GROUPS[key] == "temporal"


def test_public_module():
    cls = module_class()
    _test_module_basics(cls, METHOD)
    assert ayase.modules.MotionTextureRewardModule is cls
    assert cls.supports_in_memory_rgb is True and cls.required_input_capabilities == ("rgb",)
    assert cls.input_type == "vid" and cls.cohort_policy == "replay"
    assert cls.implementation_status == "implemented"
    assert callable(cls.select_group)
    meta = cls.get_metadata()
    for field in FIELDS | {"latent_prediction_reward"}:
        for key in ("metric_info", "sources", "provenance"):
            assert meta[key].get(field), (field, key)
        assert cls.metric_groups.get(field)
    for name, value in dict(
        filter_frames=80,
        filter_fps=16,
        motion_threshold=10,
        texture_grid=4,
        alpha=0.24,
        beta=0.58,
        task_type="auto",
    ).items():
        assert cls.default_config[name] == value


def screen(motion, texture, errors, **options):
    """Supply phase-one scalars so admission is independent of video encoding."""
    cls = module_class()
    calls = []

    def predict(sample):
        i = int(sample.metadata["candidate_id"])
        calls.append(i)
        value = errors[i]
        if isinstance(value, Exception):
            raise value
        return value

    module = cls(dict(test_mode=True, predictor_fn=predict, **options))
    Pipeline([module], allow_provenance=["own", "adapted"])
    rows = [
        Sample(
            path=f"{i}.mp4",
            is_video=True,
            metadata={"group_id": "g", "candidate_id": str(i)},
            quality_metrics=QualityMetrics(mtr_motion_fraction=m, mtr_texture_preservation=q),
        )
        for i, (m, q) in enumerate(zip(motion, texture))
    ]
    module.post_process(rows)
    metrics = [s.quality_metrics for s in rows]
    admitted = [i for i, q in enumerate(metrics) if q.mtr_admitted == 1]
    assert sorted(calls) == (admitted if len(rows) > 1 else [])
    for i, sample in enumerate(rows):
        diag = sample.metadata["mtr"]
        assert diag["predictor_calls"] == len(calls)
        assert metrics[i].mtr_admitted in (0, 1)
        if i not in admitted:
            assert metrics[i].mtr_selected == 0
            assert metrics[i].latent_prediction_reward is None
        elif i in calls and isinstance(errors[i], float) and np.isfinite(errors[i]):
            assert metrics[i].latent_prediction_reward == errors[i]
    return rows, admitted, [i for i, q in enumerate(metrics) if q.mtr_selected == 1]


@pytest.mark.parametrize(
    "motion,texture,eligible,winner",
    [
        ([0.01, 0.02, 0.02, 0.02], [1] * 4, [0, 1, 2, 3], 0),
        ([0.01, 0.10, 0.10, 0.10], [1] * 4, [1, 2, 3], 1),
        ([0.0] * 4, [1] * 4, [0, 1, 2, 3], 0),
        ([0.10] * 4, [0.1, 0.1, 0.2, 0.1], [0, 1, 2, 3], 0),
    ],
    ids=["low_peers", "high_peers", "all_still", "ties"],
)
def test_calibration(motion, texture, eligible, winner):
    rows, admitted, chosen = screen(motion, texture, [0.01, 0.2, 0.3, 0.4])
    assert admitted == eligible and chosen == [winner]
    middle = median([m for m in motion if m > 0] or [1])
    deficits = [max(0.24 - m / middle, 0.58 - q) for m, q in zip(motion, texture)]
    for i, row in enumerate(rows):
        diag = row.metadata["mtr"]
        assert diag["median_motion"] == middle and diag["k"] == 2
        assert diag["degenerate_static_group"] is (not any(motion))
        assert diag["d_k"] == pytest.approx(sorted(deficits)[1])
        assert diag["relax_threshold"] == pytest.approx(max(0, sorted(deficits)[1]))
        assert row.quality_metrics.mtr_motion_ratio == pytest.approx(motion[i] / middle)
        assert row.quality_metrics.mtr_deficit == pytest.approx(deficits[i])


@pytest.mark.parametrize("n,extra", [(5, 0), (16, 0), (16, 3), (16, 8)])
def test_lazy_admission_and_boundary_ties(n, extra):
    k = (n + 1) // 2
    texture = [0.5 - min(i, k - 1) * 0.02 if i < k + extra else 0.5 - i * 0.02 for i in range(n)]
    rows, admitted, chosen = screen([0.1] * n, texture, [1 - i / n for i in range(n)])
    assert admitted == list(range(k + extra))
    assert chosen == [k + extra - 1]
    for row in rows:
        diag = row.metadata["mtr"]
        assert diag["k"] == k and diag["predictor_calls"] == k + extra
        assert diag["candidate_savings_ratio"] == pytest.approx(1 - (k + extra) / n)


def test_singleton():
    rows, admitted, chosen = screen([0.0], [1], [0.1])
    assert admitted == [0] and not chosen
    assert rows[0].quality_metrics.mtr_selected is None
    diag = rows[0].metadata["mtr"]
    assert diag["singleton_no_selection"] is True
    assert diag["selection_status"] == "singleton_no_selection"


def test_group_boundaries_and_positive_median():
    cls = module_class()
    module = cls(
        {"test_mode": True, "predictor_fn": lambda s: float(s.metadata["candidate_id"]) / 10}
    )
    Pipeline([module], allow_provenance=["own", "adapted"])
    rows = []
    for group, motion in enumerate(([0, 0.1, 0.3], [0.2, 0.4], [0.5, 0.7])):
        for value in motion:
            i = len(rows)
            meta = {"candidate_id": str(i)}
            if group < 2:
                meta["condition"] = "condition"
            if group == 0:
                meta["group_id"] = "explicit"
            rows.append(
                Sample(
                    path=f"row{i}.mp4",
                    is_video=True,
                    metadata=meta,
                    quality_metrics=QualityMetrics(
                        mtr_motion_fraction=value, mtr_texture_preservation=1
                    ),
                )
            )
    module.post_process(rows)
    assert [s.metadata["mtr"]["median_motion"] for s in rows] == pytest.approx(
        [0.2] * 3 + [0.3] * 2 + [0.6] * 2
    )
    assert [s.quality_metrics.mtr_selected for s in rows] == [0, 1, 0, 1, 0, 1, 0]


@pytest.mark.parametrize("breaker,expected", [("candidate_order", [1]), ("tie", [])])
def test_prediction_ties(breaker, expected):
    rows, _, chosen = screen(
        [0.1] * 3, [1] * 3, [0.4, 0.100001, 0.1], tie_tolerance=1e-5, tie_breaker=breaker
    )
    assert chosen == expected
    if breaker == "tie":
        assert rows[0].metadata["mtr"]["selection_status"] == "tie"


@pytest.mark.parametrize("last", [0.7, None])
def test_prediction_failures(last):
    errors = [RuntimeError("bad candidate"), None, np.nan, np.inf, last]
    rows, admitted, chosen = screen([0.1] * 5, [1] * 5, errors)
    assert admitted == list(range(5))
    assert chosen == ([] if last is None else [4])
    for row in rows[:4]:
        diag = row.metadata["mtr"]
        assert row.quality_metrics.latent_prediction_reward is None
        assert "predictor_failed" in diag.values()
    if last is None:
        assert all(row.metadata["mtr"]["selection_status"] == "predictor_failed" for row in rows)


def checker(level=80):
    grid = (np.indices((32, 32)).sum(0) % 2).astype(np.uint8)
    return np.repeat((grid * level)[..., None], 3, axis=2)


def video(i, reference=None, count=4):
    frames = np.repeat(checker()[None], count, axis=0)
    frames[1::2, :8] += 11
    frames[1::2, 8:16] += 10
    return InMemoryMedia(
        frames=frames,
        fps=16,
        content_version="1",
        sample_id=f"clip{i}",
        candidate_id=str(i),
        group_id="g",
        reference=reference,
    )


@pytest.mark.parametrize(
    "task,kind,expected",
    [
        ("i2v", "image", 0.25),
        ("auto", "image", 0.25),
        ("v2v", "video", 0.25),
        ("auto", "video", 0.25),
        ("t2v", "image", 1),
        ("auto", None, 1),
        ("i2v", "blank", 0),
        ("i2v", "grid", 0.5),
    ],
)
def test_texture_reference_and_grid(monkeypatch, task, kind, expected):
    cls = module_class()
    from tests.test_rgb_module_capabilities import forbid_disk

    frame = checker()
    ref = checker(160)
    if kind == "video":
        ref = np.stack([checker(), ref])
    elif kind == "blank":
        ref[:] = 0
    elif kind == "grid":
        # Equal total energy in different tiles. Half of the impulses coincide.
        frame[:] = ref[:] = 0
        frame[4::8, 4] = ref[4::8, 4] = 100
        frame[4::8, 20] = ref[4::8, 28] = 100
    source = InMemoryMedia(frames=ref, fps=16, content_version="1") if kind else None
    entry = InMemoryMedia(
        frames=np.stack([frame] * 4), fps=16, content_version="1", reference=source
    )
    module = cls({"task_type": task, "test_mode": True})
    pipe = Pipeline([module], allow_provenance=["own", "adapted"])
    with monkeypatch.context() as patch:
        calls = forbid_disk(patch)
        with pipe._scoped_in_memory_inputs([entry]):
            sample = entry.to_sample()
            assert module.process(sample) is sample
            module.post_process([sample])
    assert not calls
    assert sample.quality_metrics.mtr_texture_preservation == pytest.approx(expected)
    assert sample.metadata["mtr"]["zero_reference_texture"] is (kind == "blank")


@pytest.mark.parametrize("source,expected", [("config", 1), ("reference", 0.25), ("metadata", 0)])
def test_image_condition_precedence_on_disk(tmp_path, source, expected):
    cls = module_class()
    path = tmp_path / "candidate.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 16, (32, 32))
    try:
        assert writer.isOpened()
        for _ in range(4):
            writer.write(checker())
    finally:
        writer.release()
    images = [tmp_path / f"{level}.png" for level in (80, 160, 0)]
    for image, level in zip(images, (80, 160, 0)):
        assert cv2.imwrite(str(image), checker(level))
    sample = Sample(
        path=path, is_video=True, reference_path=images[1] if source != "config" else None
    )
    if source == "metadata":
        sample.metadata["condition_image_path"] = str(images[2])
    module = cls({"test_mode": True, "task_type": "i2v", "reference_path": str(images[0])})
    assert module.process(sample) is sample
    assert sample.quality_metrics.mtr_texture_preservation == pytest.approx(expected)


@pytest.mark.parametrize("expected", [3, 4])
def test_candidate_group_rgb(monkeypatch, expected):
    module_class()
    from tests.test_rgb_module_capabilities import forbid_disk

    calls = []

    def predict(sample):
        calls.append(sample.metadata["candidate_id"])
        return [0.4, 0.1, 0.3][int(calls[-1])]

    app = ayase.AyasePipeline(modules=[METHOD], config=AyaseConfig())
    assert app.pipeline.modules[0] is not app._modules[0]
    app.pipeline.modules[0].config.update(test_mode=True, predictor_fn=predict)
    group = ayase.CandidateGroup(
        group_id="g", candidates=[video(i) for i in range(3)], expected_candidates=expected
    )
    with monkeypatch.context() as patch:
        disk = forbid_disk(patch)
        result = app.evaluate_group(group, batch_size=2)
    assert not disk and not result.errors
    assert result.complete is (expected == 3)
    assert len(result.results) == 3
    for sample in result.results:
        diag = sample.metadata["mtr"]
        assert diag["expected_candidates"] == expected
        assert diag["incomplete_group"] is (expected != 3)
        assert sample.quality_metrics.mtr_motion_fraction == pytest.approx(0.25)
    if expected == 3:
        assert sorted(calls) == ["0", "1", "2"]
        assert [s.quality_metrics.mtr_selected for s in result.results] == [0, 1, 0]


def test_two_phases_and_sidecar(tmp_path):
    cls = module_class()
    calls = []

    def predict(sample):
        calls.append(sample.metadata["candidate_id"])
        return 0.1 if calls[-1] == "1" else 0.5

    module = cls({"test_mode": True, "predictor_fn": predict})
    pipe = Pipeline([module], allow_provenance=["own", "adapted"])
    entries = [video(i, count=80) for i in range(2)]
    with pipe._scoped_in_memory_inputs(entries):
        pipe.start()
        try:
            for entry in entries:
                pipe.process_sample(entry.to_sample())
                assert not calls
        finally:
            pipe.stop()
    assert sorted(calls) == ["0", "1"]
    report = tmp_path / "report.json"
    pipe.export_report(report)
    api = sidecar_api()
    assert api.verify_sidecars(report)["ok"]
    rows = read_report(report)["samples"]
    assert len(rows) == 2
    for row in rows:
        meta = row["metadata"]
        ref = api.SidecarRef(**meta["sidecar_refs"][METHOD])
        payload = api.SidecarReader.read(ref, tmp_path).record.payload
        for diag in (meta["mtr"], payload.get("mtr", payload)):
            assert diag["filter_frames"] == 80 and diag["filter_fps"] == 16
            assert diag["predictor_max_frames"] == 49
            assert diag["predictor_calls"] == 2 and diag["candidate_savings_ratio"] == 0
            assert not any(
                diag[k]
                for k in (
                    "degenerate_static_group",
                    "zero_reference_texture",
                    "singleton_no_selection",
                    "incomplete_group",
                )
            )
            assert diag["selection_status"] == meta["mtr"]["selection_status"]
            assert diag["candidate_ids"] == ["0", "1"] and diag["winner_id"] == "1"
        assert row["quality_metrics"]["mtr_selected"] == int(ref.candidate_id == "1")


def test_no_predictor_in_test_mode(monkeypatch):
    attempted = []

    def forbidden(*args, **kwargs):
        attempted.append(True)
        raise AssertionError("unexpected network or WMReward setup")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr("ayase.config.download_model_file", forbidden)
    monkeypatch.setattr("ayase.modules.wmreward._load_vitg", forbidden)
    cls = module_class()
    pipe = Pipeline([cls({"test_mode": True})], allow_provenance=["own", "adapted"])
    entries = [video(i) for i in range(2)]
    with pipe._scoped_in_memory_inputs(entries):
        pipe.start()
        try:
            rows = [pipe.process_sample(entry.to_sample()) for entry in entries]
        finally:
            pipe.stop()
    assert not attempted
    for row in rows:
        assert row.metadata["mtr"]["selection_status"] == "predictor_unavailable"
        assert row.quality_metrics.latent_prediction_reward is None
        assert not row.quality_metrics.mtr_selected


def test_filter_tolerance_and_vfr_gap():
    entry = video(0, count=5)
    entry.timestamps = (0, 0.0625 - 5e-10, 0.09375, 4.01, 4.02)
    module = module_class()({"test_mode": True})
    pipe = Pipeline([module], allow_provenance=["adapted"])
    with pipe._scoped_in_memory_inputs([entry]):
        assert len(list(module._frames(entry.synthetic_path))) == 3


def test_singleton_reward_ownership_and_expected_fallback(monkeypatch):
    module = module_class()({"test_mode": True, "expected_candidates": 4})
    rows, _, _ = screen([1, 1], [1, 1], [0.2, 0.3])
    first, second = rows
    first.metadata["expected_candidates"] = None
    module.select_group([first])
    assert first.metadata["mtr"]["expected_candidates"] == 4
    assert first.quality_metrics.latent_prediction_reward is None
    first.quality_metrics.latent_prediction_reward = 0.7
    first.metadata["expected_candidates"] = 0
    monkeypatch.setattr(module, "_frames", lambda path: [checker()[:, :, 0]])
    for row in rows:
        module.select_group([module.process(row)])
    assert first.metadata["mtr"]["expected_candidates"] == 0
    assert first.quality_metrics.latent_prediction_reward == 0.7
    assert second.quality_metrics.latent_prediction_reward is None


def test_injected_unavailable_predictor(monkeypatch):
    from ayase.modules.wmreward import WMRewardModule

    scorer = WMRewardModule({"test_mode": True})
    mounted = []
    monkeypatch.setattr(scorer, "on_mount", lambda: mounted.append(True))
    module = module_class()({"predictor": scorer})
    monkeypatch.setattr(type(module), "test_mode", False)
    rows, _, _ = screen([1, 1], [1, 1], [0.2, 0.3])
    module.select_group(rows)
    diag = rows[0].metadata["mtr"]
    assert mounted == [True]
    assert diag["selection_status"] == "predictor_unavailable" and diag["predictor_calls"] == 0
    monkeypatch.setattr(scorer, "score", lambda sample, frames: 0.1)
    assert module.select_group(rows) is rows[0]


@pytest.mark.parametrize("paths", [None, "aaa", "aba"])
def test_fp32_replays_whole_selection_but_only_updates_disputed(monkeypatch, paths):
    calls = []

    def predict(sample):
        calls.append(sample.metadata["candidate_id"])
        return float(calls[-1])

    app = ayase.AyasePipeline(modules=[METHOD], config=AyaseConfig())
    app.pipeline.modules[0].config.update(test_mode=True, predictor_fn=predict)
    candidates = [video(i) for i in range(3)]
    if paths:
        monkeypatch.setattr(module_class(), "_frames", lambda self, path: [checker()[:, :, 0]])
        candidates = [
            Sample(path=f"{name}.mp4", is_video=True, metadata={"candidate_id": str(i)})
            for i, name in enumerate(paths)
        ]
    result = app.evaluate_group(
        ayase.CandidateGroup("g", candidates),
        ranking_policy=ayase.GroupRankingPolicy("mtr_selected"),
        batch_size=2,
    )
    assert result.complete, result.errors
    assert result.dataset_stats.total_samples == 3
    assert calls == ["0", "1", "2"] * 2
    assert result.fp32_reevaluated_candidates == ["1", "2"]
    assert [s.quality_metrics.mtr_selected for s in result.results] == [1, 0, 0]


def test_fp32_independent_metric_skips_unrelated_selection():
    calls = []

    def predict(sample):
        calls.append(sample.metadata["candidate_id"])
        return 0.1

    app = ayase.AyasePipeline(modules=["basic_quality", METHOD], config=AyaseConfig())
    app.pipeline.modules[1].config.update(test_mode=True, predictor_fn=predict)
    result = app.evaluate_group(
        ayase.CandidateGroup("g", [video(i) for i in range(3)]),
        ranking_policy=ayase.GroupRankingPolicy("brightness"),
        batch_size=2,
    )
    assert result.complete, result.errors
    assert result.fp32_reevaluated_candidates == ["0", "1", "2"]
    assert calls == ["0", "1", "2"]
