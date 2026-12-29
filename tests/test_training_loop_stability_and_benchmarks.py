"""CPU training-loop probes. Report paired measurements without a machine-specific speed gate."""

import gc
import statistics
import tracemalloc
import weakref
from threading import Event
from time import perf_counter_ns

import numpy as np
import pytest

from ayase.config import GeneralConfig
from ayase.models import CaptionMetadata, Sample
from tests.test_candidate_group_isolation import (
    IDS, assert_ranks, group, groups_api, interrupt_candidate, policy,
)
from tests.test_in_memory_rgb_contract import assert_clean, install_clip, media, runner
from tests.test_prefetch_and_phase_timings import watch_prefetch, write_clip
from tests.test_weight_pool_lifecycle import (
    checkpoint, instrument_weights, pool_type, run_once, weight_runner,
)


def measure(operation):
    start = perf_counter_ns()
    result = operation()
    elapsed = (perf_counter_ns() - start) / 1e6
    assert np.isfinite(elapsed) and elapsed > 0
    return result, elapsed


def paired(record_property, a, b, prefix=""):
    blocks = []
    for index in range(8):
        row = {}
        for label, fn in ([("A", a), ("B", b)] if index % 2 == 0 else [("B", b), ("A", a)]):
            row[label] = measure(fn)
        assert row["A"][0] == row["B"][0]
        blocks.append([row["A"][1], row["B"][1]])
    record_property(prefix + "paired_ms", blocks)
    record_property(prefix + "median_delta_ms", statistics.median(x - y for x, y in blocks))


def test_cold_warm_post_release(monkeypatch, tmp_path, record_property):
    pool_type()
    builds = instrument_weights(monkeypatch, checkpoint(tmp_path))
    app = weight_runner(reuse_model_weights=True)
    for label, expected in [("cold", 1), ("warm", 1), ("post_release", 2)]:
        if label == "post_release":
            app.release_model_weights()
            gc.collect()
            assert builds[0]() is None
        _, ms = measure(lambda: run_once(app, tmp_path))
        record_property(label + "_ms", ms)
        assert len(builds) == expected and builds[-1]() is not None


def test_local_pool_ab_ba(monkeypatch, tmp_path, record_property):
    pool_type()
    builds = instrument_weights(monkeypatch, checkpoint(tmp_path))
    fresh = weight_runner(reuse_model_weights=False)
    warm = weight_runner(reuse_model_weights=True)
    run_once(warm, tmp_path)

    def evaluate(app, expected):
        before = len(builds)
        run_once(app, tmp_path)
        assert len(builds) - before == expected
        return app.pipeline.get_run_status()["complete"]

    paired(record_property, lambda: evaluate(fresh, 1), lambda: evaluate(warm, 0))
    assert len(builds) == 9


def test_prefetch_ab_ba(monkeypatch, tmp_path, record_property):
    assert hasattr(GeneralConfig(), "prefetch_min_samples"), "prefetch_min_samples threshold missing"
    path = write_clip(tmp_path / "short.avi", 40)
    pools, tasks = watch_prefetch(monkeypatch)
    forced, adaptive = [
        runner("basic_quality", prefetch_workers=2, prefetch_min_samples=n, video_decode_timeout=0)
        for n in (1, 2)
    ]

    def evaluate(app, background):
        pools.clear()
        tasks.clear()
        item = Sample(path=path, is_video=True)
        app.run(tmp_path, samples=[item])
        assert bool(pools) == bool(tasks) == background
        assert item.quality_metrics.brightness > 0
        return item.quality_metrics.brightness

    paired(record_property, lambda: evaluate(forced, True), lambda: evaluate(adaptive, False))


@pytest.mark.parametrize("count", [1, 4])
def test_ready_rgb_vs_disk_ab_ba(count, monkeypatch, tmp_path, record_property):
    api = groups_api()
    model = install_clip(monkeypatch)
    app = runner("clip_temporal", "semantic_alignment", max_clip_images_per_forward=128,
                 sample_batch_size=4)
    ranking = policy(fp32_reeval_margin=0)
    # Disjoint intensity bands identify the group of every frame in a joint forward.
    levels = [[10, 30, 50, 70][:count], [90, 110, 130, 150][:count]]
    paths = [[write_clip(tmp_path / f"{v}.avi", v) for v in row] for row in levels]
    sources = []
    for index, row in enumerate(levels):
        name = f"g{index}"
        entries = []
        for cid, v in zip(IDS, row):
            frames = np.stack([np.full((32, 32, 3), v + i, np.uint8) for i in range(8)])
            entry = media(frames=frames, candidate_id=cid, group_id=name)
            decoded = media(frames=frames, candidate_id=cid, group_id=name,
                            input_protocol="decoded_video_rgb")
            assert entry.cache_state_key() != decoded.cache_state_key()
            entries.append(entry)
        sources.append(api.CandidateGroup(group_id=name, candidates=entries))

    def disk(rows=paths):
        results = []
        for row in rows:
            inputs = [Sample(path=p, is_video=True,
                             caption=CaptionMetadata(text="running fast", length=12)) for p in row]
            app.run(tmp_path, samples=inputs)
            results.append([s.quality_metrics.clip_score for s in inputs])
        return results

    baseline = disk()
    assert all(len(set(row)) == count and all(np.isfinite(row)) for row in baseline)

    def rgb():
        model.calls.clear()
        model.batches.clear()
        reports = app.evaluate_groups(sources, ranking_policy=ranking, batch_size=count * 2,
                                      cross_group_batching=True)
        assert len(reports) == 2
        assert sum(model.calls) == 16 * count  # temporal and alignment share each frame
        assert any(min(batch) < 85 < max(batch) for batch in model.batches)
        results = []
        for report in reports:
            assert all(s.metadata["input_protocol"] == "pre_codec_rgb" for s in report.results)
            assert all(s.quality_metrics.clip_temp is not None for s in report.results)
            scores = [s.quality_metrics.clip_score for s in report.results]
            assert_ranks(report, scores)
            results.append(scores)
        return results

    def ranks(scores):
        # A codec can change scores. Compare every pair through the complete sorted order.
        assert all(len(set(row)) == count and all(np.isfinite(row)) for row in scores)
        return [np.argsort(row).tolist() for row in scores]

    def single():
        model.calls.clear()
        sample, = app.evaluate_rgb(sources[0].candidates)
        assert sample.metadata["input_protocol"] == "pre_codec_rgb"
        assert sum(model.calls) == 8 and sample.quality_metrics.clip_temp is not None
        return sample.quality_metrics.clip_score

    if count == 1:
        # Compare actual single-candidate latency as well as two concurrent singleton groups.
        paired(record_property, lambda: disk(paths[:1])[0][0],
               lambda: pytest.approx(single(), abs=1e-5), prefix="single_")
    paired(record_property, lambda: ranks(disk()), lambda: ranks(rgb()))


def test_training_buffers_plateau(monkeypatch, record_property):
    groups_api()
    model = install_clip(monkeypatch)
    app = runner("clip_temporal", "semantic_alignment", max_clip_images_per_forward=64)

    def step(index):
        source = group(f"step{index}", frames=16)
        refs = [weakref.ref(obj) for x in source.candidates for obj in (x, x.frames)]
        model.batches.clear()
        model.calls.clear()
        report = app.evaluate_group(source, ranking_policy=policy(), batch_size=4)
        assert report.complete and report.completed_candidates == 4
        assert all(s.quality_metrics.clip_score is not None for s in report.results)
        assert sum(model.calls) == 64
        assert_clean(app.pipeline)
        return refs, report

    owned = not tracemalloc.is_tracing()
    if owned:
        tracemalloc.start()
    try:
        sizes = []
        for i in range(36):
            refs, report = step(i)
            gc.collect()
            assert all(ref() is None for ref in refs), report.group_id
            if i >= 6:
                sizes.append(tracemalloc.get_traced_memory()[0])
        medians = [statistics.median(sizes[i:i + 5]) for i in range(0, 30, 5)]
        record_property("live_bytes", medians)
        # One retained video per iteration would cost 49,152 bytes per step.
        slope = np.polyfit(np.arange(6) * 5, medians, 1)[0]
        assert slope < 8192, medians
        assert medians[-1] - medians[0] < 256 * 1024, medians
    finally:
        if owned:
            tracemalloc.stop()


@pytest.mark.parametrize("mode", ["cancel", "error"])
def test_mid_group_cleanup(monkeypatch, mode):
    groups_api()
    event = Event()
    pipelines = set()
    hits = interrupt_candidate(monkeypatch, event, mode, pipelines)
    app = runner("basic_quality")

    def evaluate():
        source = group("A", frames=16, cancel_event=event)
        refs = [weakref.ref(obj) for x in source.candidates for obj in (x, x.frames)]
        return refs, app.evaluate_group(source, batch_size=1)

    refs, report = evaluate()
    assert hits == [True] and not report.complete and report.winner_id is None
    assert report.cancelled if mode == "cancel" else report.errors
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert pipelines
    for pipeline in pipelines | {app.pipeline}:
        assert_clean(pipeline)
