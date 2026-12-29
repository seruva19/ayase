"""Group-local state, cross-group CLIP calls and ranking under precision changes."""

import importlib
from itertools import combinations
from threading import Event

import numpy as np
import pytest

import ayase
from ayase import runtime
from ayase.modules.basic import BasicQualityModule
from ayase.modules.fid import FIDModule
from ayase.modules.semantic_alignment import SemanticAlignmentModule
from tests.test_in_memory_rgb_contract import install_clip, media, runner


def groups_api():
    assert importlib.util.find_spec("ayase.groups"), "F4 contract: ayase.groups missing"
    api = importlib.import_module("ayase.groups")
    for name in ("CandidateGroup", "GroupRankingPolicy", "CandidateRankingEntry",
                 "GroupEvaluationResult"):
        assert getattr(ayase, name, None) is getattr(api, name)
    return api


IDS = ["z", "a", "m", "b"]


def group(name, values=(20, 40, 60, 80), *, condition=None, frames=4, **options):
    api = groups_api()
    entries = [
        media(frames=np.full((frames, 32, 32, 3), value, np.uint8),
              candidate_id=cid, group_id=name, condition=condition)
        for cid, value in zip(IDS, values)
    ]
    return api.CandidateGroup(group_id=name, candidates=entries, condition=condition, **options)


def policy(field="clip_score", **kwargs):
    return groups_api().GroupRankingPolicy(ranking_metric=field, **kwargs)


def assert_ranks(report, expected):
    assert report.complete and not report.errors and not report.cancelled
    assert report.ordered_candidates == IDS[:len(expected)]
    assert [s.metadata["candidate_id"] for s in report.results] == report.ordered_candidates
    entries = {item.candidate_id: item for item in report.rankings}
    assert len(entries) == len(expected) == report.completed_candidates
    assert len(set(expected)) == len(expected)
    for cid, value in zip(IDS, expected):
        assert entries[cid].score == value
        assert entries[cid].rank == 1 + sum(other > value for other in expected)
    for i, j in combinations(range(len(expected)), 2):
        assert (entries[IDS[i]].rank < entries[IDS[j]].rank) == (expected[i] > expected[j])
    assert report.winner_id == IDS[int(np.argmax(expected))]


def test_prompt_reuse_and_key_isolation(monkeypatch):
    inputs = [group("A", condition="day"), group("B", [90, 50, 30, 10], condition="night"),
              group("C", [15, 25, 35, 45], condition="day")]
    observed = {}
    original = BasicQualityModule.process

    def trace(self, sample):
        key = (sample.metadata["group_id"], sample.metadata["candidate_id"])
        observed[key] = runtime.media_state_key(sample.path)
        return original(self, sample)

    monkeypatch.setattr(BasicQualityModule, "process", trace)
    app = runner("basic_quality")
    reports = app.evaluate_groups(inputs, ranking_policy=policy("brightness"))
    assert [r.group_id for r in reports] == ["A", "B", "C"]
    assert len(set(observed.values())) == 12
    assert len({id(r.dataset_stats) for r in reports}) == 3
    for report, source in zip(reports, inputs):
        assert report.condition == source.condition
        assert report.dataset_stats.total_samples == 4
        expected = [int(x.frames[0, 0, 0, 0]) for x in source.candidates]
        assert [x.quality_metrics.brightness for x in report.results] == expected
        assert_ranks(report, expected)


@pytest.mark.parametrize("count", [0, 3])
def test_short_group(count):
    source = group("A", [15, 25, 35][:count], expected_candidates=4)
    result = runner("basic_quality").evaluate_group(source, ranking_policy=policy("brightness"))
    assert not result.complete and result.winner_id is None
    assert result.completed_candidates == count and result.expected_candidates == 4
    assert result.ordered_candidates == IDS[:count]
    assert [x.metadata["candidate_id"] for x in result.results] == IDS[:count]


def interrupt_candidate(monkeypatch, event, mode, pipelines):
    original = BasicQualityModule.process
    hits = []

    def process(self, sample):
        pipelines.add(self.pipeline)
        result = original(self, sample)
        if sample.metadata["group_id"] == "A" and sample.metadata["candidate_id"] == IDS[1]:
            hits.append(True)
            if mode == "error":
                raise RuntimeError("candidate failed")
            event.set()
        return result

    monkeypatch.setattr(BasicQualityModule, "process", process)
    return hits


@pytest.mark.parametrize("mode", ["error", "cancel", "pre_cancel"])
def test_failed_group_does_not_change_peer(monkeypatch, mode):
    event = Event()
    a = group("A", [15, 25, 35, 45], cancel_event=event)
    b = group("B", [80, 60, 40, 20])
    hits = interrupt_candidate(monkeypatch, event, mode, set())
    if mode == "pre_cancel":
        event.set()
    # Keep BatchMetricModule's real accumulation and disposal. A sum exposes stray rows.
    def mount(self):
        self._mounted = True
        self._backend = "fid_inception_v3"

    def feature(self, sample):
        return np.array([self.pipeline.load_representative_frame(sample.path, "rgb")[0, 0, 0]])

    monkeypatch.setattr(FIDModule, "on_mount", mount)
    monkeypatch.setattr(FIDModule, "extract_features", feature)
    monkeypatch.setattr(FIDModule, "compute_distribution_metric",
                        lambda self, features, refs: float(np.sum(features)))
    app = runner("fid", "basic_quality")
    left, right = app.evaluate_groups([a, b], ranking_policy=policy("brightness"), batch_size=1)
    assert hits == ([] if mode == "pre_cancel" else [True])
    assert left.group_id == "A" and not left.complete and left.winner_id is None
    if mode == "error":
        assert left.errors and not left.cancelled
    else:
        assert left.cancelled and left.completed_candidates < 4
    assert right.group_id == "B" and right.dataset_stats.total_samples == 4
    assert right.dataset_stats.fid == 200
    assert [s.quality_metrics.brightness for s in right.results] == [80, 60, 40, 20]
    assert_ranks(right, [80, 60, 40, 20])


def test_cross_group_forward_matches_individual_groups(monkeypatch):
    groups = [group("A"), group("B", [90, 110, 100, 120]), group("C", [15, 25, 35, 45])]
    model = install_clip(monkeypatch)
    app = runner("clip_temporal", "semantic_alignment", max_clip_images_per_forward=64)
    ranking = policy(fp32_reeval_margin=0)
    baseline = [app.evaluate_group(g, ranking_policy=ranking, batch_size=1) for g in groups]
    separate_calls = len(model.calls)
    model.calls.clear()
    model.batches.clear()
    joint = app.evaluate_groups(groups, ranking_policy=ranking, batch_size=12,
                                cross_group_batching=True)
    assert len(joint) == len(baseline) == 3
    owners = {int(x.frames[0, 0, 0, 0]): g.group_id for g in groups for x in g.candidates}
    assert any(len({owners[v] for v in batch}) > 1 for batch in model.batches)
    assert len(model.calls) < separate_calls and sum(model.calls) == 48
    for single, together in zip(baseline, joint):
        assert single.group_id == together.group_id
        scores = [s.quality_metrics.clip_score for s in single.results]
        assert_ranks(single, scores)
        assert_ranks(together, scores)
        for a, b in zip(single.results, together.results):
            assert a.quality_metrics.clip_temp is not None
            assert a.quality_metrics.model_dump() == b.quality_metrics.model_dump()


@pytest.mark.parametrize("breaker,tied,winner", [
    ("tie", False, "a"), ("tie", True, None), ("candidate_order", True, "z"),
])
def test_only_close_pair_reencoded_in_fp32(monkeypatch, breaker, tied, winner):
    source = group("A")
    model = install_clip(monkeypatch)
    primary = [0.90004, 0.90001, 0.45, 0.1]
    reference = [0.9, 0.9 if tied else 0.90003, 0.45, 0.1]
    calls = []
    apply = SemanticAlignmentModule._apply_score

    def jitter(self, sample, text, score):
        cfg = self.config
        full = (cfg["amp_enabled"] is False and cfg["dtype"] == "float32"
                and cfg["max_clip_images_per_forward"] == 1)
        cid = sample.metadata["candidate_id"]
        calls.append((cid, full))
        apply(self, sample, text, (reference if full else primary)[IDS.index(cid)])

    monkeypatch.setattr(SemanticAlignmentModule, "_apply_score", jitter)
    app = runner("semantic_alignment", amp_enabled=True, dtype="float16",
                 max_clip_images_per_forward=32)
    result = app.evaluate_group(source, ranking_policy=policy(
        fp32_reeval_margin=1e-4, tie_tolerance=1e-6, tie_breaker=breaker), batch_size=4)
    assert result.complete and result.winner_id == winner
    assert [cid for cid, full in calls if not full] == IDS
    assert sorted(cid for cid, full in calls if full) == sorted(IDS[:2])
    assert result.fp32_reevaluated_candidates == IDS[:2]
    assert sum(model.calls) == 24 and model.calls[-8:] == [1] * 8
    assert sorted(v for batch in model.batches[-8:] for v in batch) == [20] * 4 + [40] * 4
    entries = {e.candidate_id: e for e in result.rankings}
    assert [entries[c].fp32_reevaluated for c in IDS] == [True, True, False, False]
    assert [entries[c].score for c in IDS] == reference
    if tied:
        assert len(result.tie_groups) == 1 and set(result.tie_groups[0]) == set(IDS[:2])
        assert entries["z"].rank == entries["a"].rank == 1
    else:
        assert not result.tie_groups
        assert_ranks(result, reference)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_is_not_a_score(value):
    from types import SimpleNamespace

    sample = SimpleNamespace(quality_metrics=SimpleNamespace(flag=value))
    assert groups_api()._score(sample, "flag") is None


@pytest.mark.parametrize("alias", ["same.png", "sub/../same.png"])
def test_fp32_same_file_distinct_captions(monkeypatch, tmp_path, alias):
    from ayase.models import CaptionMetadata, QualityMetrics, Sample

    candidates = [
        Sample(path=tmp_path / path, is_video=False, metadata={"candidate_id": cid},
               caption=CaptionMetadata(text=text, length=len(text)))
        for cid, text, path in zip(IDS, ["one", "two"], ["same.png", alias])
    ]
    calls = []

    def score(self, sample):
        value = 0.5
        if self.config["dtype"] == "float32":
            calls.append(sample.caption.text)
            value = {"one": 0.8, "two": 0.2}[sample.caption.text]
        sample.quality_metrics = QualityMetrics(brightness=value)
        return sample

    monkeypatch.setattr(BasicQualityModule, "process", score)
    monkeypatch.setattr(
        BasicQualityModule, "process_batch", lambda m, rows: [score(m, s) for s in rows]
    )
    result = runner("basic_quality", dtype="float16").evaluate_group(
        groups_api().CandidateGroup("same", candidates),
        ranking_policy=policy("brightness", fp32_reeval_margin=0.01),
    )
    assert result.complete, result.errors
    assert calls == ["one", "two"]
    assert result.fp32_reevaluated_candidates == IDS[:2]
    assert [s.quality_metrics.brightness for s in result.results] == [0.8, 0.2]


def test_frozen_action_keeps_warning():
    source = group("freeze", [30], frames=16)
    result = runner("motion").evaluate_group(source)
    sample, = result.results
    assert sample.caption.text == "running fast"
    assert sample.quality_metrics.motion_score == pytest.approx(0)
    assert any("static" in issue.message.lower() or "low motion" in issue.message.lower()
               for issue in sample.validation_issues)
