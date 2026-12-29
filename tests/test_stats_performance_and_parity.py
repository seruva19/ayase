"""Incremental, final and restored sample aggregates against an independent reduction."""

import warnings
from collections import Counter
from fractions import Fraction
from time import perf_counter
from unittest.mock import patch

import pytest

from ayase.models import ImageMetadata, QualityMetrics, Sample, ValidationIssue
from ayase.pipeline import Pipeline, PipelineModule


def row(path, motion, aesthetic=None, severity=None):
    issues = []
    if severity:
        issues.append(ValidationIssue(severity=severity, message="blur: soft"))
    return Sample(
        path=path,
        is_video=False,
        image_metadata=ImageMetadata(width=1, height=2, channels=3, format="rgb", file_size=6),
        quality_metrics=QualityMetrics(motion_score=motion, aesthetic_v25_score=aesthetic),
        validation_issues=issues,
    )


def check(p):
    rows = list(p.results.values())
    stats = p.stats
    assert stats.total_samples == len(rows)
    assert stats.total_size == sum(s.image_metadata.file_size for s in rows)
    assert stats.valid_samples == sum(s.is_valid for s in rows)
    assert stats.invalid_samples == sum(not s.is_valid for s in rows)
    issues = [v for s in rows for v in s.validation_issues]
    assert stats.severity_distribution == Counter(v.severity.value for v in issues)
    assert stats.issues_by_type == Counter(v.issue_type or v.message.split(":")[0] for v in issues)
    dumps = [s.quality_metrics.canonical_model_dump() if s.quality_metrics else {} for s in rows]
    for field, key in p._AVG_METRIC_MAP.items():
        values = [Fraction(d[key]) for d in dumps if d.get(key) is not None]
        assert p._metric_counts[field] == len(values)
        assert getattr(stats, field) == (float(sum(values) / len(values)) if values else None)
    before = stats.model_dump()
    p._rebuild_sample_stats()
    assert p.stats.model_dump() == before


def test_replace_remove_and_resume(tmp_path):
    p = Pipeline([])
    p.start()
    paths = [tmp_path / str(i) for i in range(4)]
    for path in paths:
        path.touch()
    for sample in [
        row(paths[0], 1e18, 0.0, "error"),
        row(paths[1], 0.1, None, "warning"),
        row(paths[2], 0.2, 0.3),
        row(paths[3], None),
        row(paths[0], 0.0, None),
    ]:
        p.process_sample(sample)
        check(p)
    assert p.stats.total_samples == 4 and p.stats.invalid_samples == 0
    assert p.stats.avg_motion_score == 0.1
    state = tmp_path / "cache.json"
    p.stop()
    p.save_state(state)
    restored = Pipeline([])
    restored.load_state(state)
    assert restored.stats.model_dump() == p.stats.model_dump()
    check(restored)
    for key in list(restored.results):
        restored._apply_sample_stats(restored.results.pop(key), -1)
        check(restored)
    assert not restored._metric_sums


@pytest.mark.parametrize("protocol,suffix", [("wav2lip", "syncnet"), ("verse_bench", "verse")])
def test_canonical_reads_ignore_legacy_names(protocol, suffix):
    p = Pipeline([])
    sample = row("sample", None)
    qm = sample.quality_metrics
    qm._set_lip_sync_legacy_protocol(protocol)
    setattr(qm, f"lse_c_{suffix}", 0.75)
    p._AVG_METRIC_MAP.update(avg_motion_score=f"lse_c_{suffix}", avg_aesthetic_score="lse_c")
    p.results["sample"] = sample
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        p._apply_sample_stats(sample, 1)
        check(p)
    assert p.stats.avg_motion_score == 0.75
    assert p.stats.avg_aesthetic_score is None
    assert qm.model_dump()["lse_c"] == 0.75
    assert qm.canonical_model_dump()[f"lse_c_{suffix}"] == 0.75


def test_finalizers_rebuild_once(tmp_path):
    class Late(PipelineModule):
        name = "stats_late_mutations"

        def process(self, sample):
            return sample

        def post_process(self, samples):
            samples[0].quality_metrics.motion_score = 0.0
            samples[0].validation_issues.append(
                ValidationIssue(severity="error", message="late", issue_type="quality")
            )

        def on_dispose(self):
            list(self.pipeline.results.values())[1].quality_metrics = None
            self.pipeline.add_dataset_metric("fid", 1.5)
            super().on_dispose()

    p = Pipeline([Late()], allow_provenance=["own", "adapted"])
    p.start()
    for i in range(2):
        path = tmp_path / str(i)
        path.touch()
        p.process_sample(row(path, 3.0, 0.5))
    with patch.object(p, "_rebuild_sample_stats", wraps=p._rebuild_sample_stats) as rebuild:
        p.stop()
        p.stop()
        rebuild.assert_called_once()
    check(p)
    assert p.stats.fid == 1.5
    assert p.stats.avg_motion_score == 0.0
    assert p.stats.invalid_samples == 1
    assert p._metric_counts["avg_aesthetic_score"] == 1


def test_thousand_direct_reads(monkeypatch, record_property):
    samples = [row(str(i), i / 1000, 0.0) for i in range(1000)]
    baseline = Pipeline([])
    start = perf_counter()
    for sample in samples:
        dumped = sample.quality_metrics.canonical_model_dump()
        for field, key in baseline._AVG_METRIC_MAP.items():
            baseline._update_average_stat(field, dumped.get(key), 1)
    elapsed_dump = perf_counter() - start

    def forbidden(*args, **kwargs):
        pytest.fail("Serialized QualityMetrics during aggregation")

    monkeypatch.setattr(QualityMetrics, "canonical_model_dump", forbidden)
    direct = Pipeline([])
    direct.results = {str(s.path): s for s in samples}
    start = perf_counter()
    direct._rebuild_sample_stats()
    elapsed_direct = perf_counter() - start
    record_property("direct_seconds", elapsed_direct)
    record_property("dump_seconds", elapsed_dump)
    assert direct.stats.avg_motion_score == baseline.stats.avg_motion_score
    assert direct._metric_counts == baseline._metric_counts
    # The call guard above is deterministic. Allow ample headroom on shared runners.
    assert elapsed_direct < 5.0
