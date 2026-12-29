"""Offline distribution metrics with fixed features and analytical oracles."""

import logging
from itertools import combinations
from time import perf_counter

import numpy as np
import pytest
from scipy import linalg

from ayase._frechet import RunningFeatureStats, frechet_distance
from ayase.models import Sample
from ayase.modules import image_lpips
from ayase.modules.fid import FIDModule
from ayase.modules.fvd import FVDModule
from ayase.modules.mmd_selfsplit import JEDiModule
from ayase.pipeline import Pipeline


@pytest.mark.parametrize("n", range(2, 9))
def test_triangle(n):
    assert [image_lpips._decode_pair(i, n) for i in range(n * (n - 1) // 2)] == list(
        combinations(range(n), 2)
    )


def test_large_group(monkeypatch):
    original = image_lpips._decode_pair
    decoded = []

    def decode(rank, n):
        decoded.append(rank)
        return original(rank, n)

    monkeypatch.setattr(image_lpips, "_decode_pair", decode)
    image = np.zeros((1, 1, 3), dtype=np.uint8)

    def run(seed):
        module = image_lpips.ImageLPIPSModule(
            {"seed": seed, "max_cache_items": 10000, "diversity_batch_size": 17}
        )
        for _ in range(10003):
            module._cache_for_diversity("a", image)
        assert len(module._tensor_cache) == 10000
        seen = []

        def compute(pairs):
            assert len(pairs) <= 17
            seen.extend(pairs)
            return [0.2] * len(pairs)

        module._compute_distances_batched = compute
        start = perf_counter()
        module.post_process([])
        assert perf_counter() - start < 3
        assert len(seen) == len(set(seen)) == 500
        assert all(0 <= i < j < 10000 for i, j in seen)
        assert module.last_diversity_stats == dict(
            eligible_pairs=49995000, selected_pairs=500, computed_pairs=500, skipped_pairs=49994500
        )
        assert not module._tensor_cache
        return seen

    first = run(42)
    assert first == run(42) and first != run(43)
    assert len(decoded) == 1500


@pytest.mark.parametrize("policy,total", [("skip", 6), ("pool", 12), ("invalid", 6)])
def test_mixed_groups(policy, total, caplog):
    caplog.set_level(logging.INFO, logger=image_lpips.__name__)
    module = image_lpips.ImageLPIPSModule({"unconditioned_policy": policy})
    if policy == "invalid":
        assert "unconditioned_policy" in caplog.text
    p = Pipeline([module])
    module._ml_available = True
    module._load_image = lambda path: np.zeros((2, 2, 3))
    module._compute_distance = lambda *args: None
    seen = []

    def compute(pairs):
        seen.extend(pairs)
        return [0.25 if i < 4 else 0.75 for i, j in pairs]

    module._compute_distances_batched = compute
    for i in range(8):
        module.process(Sample(path=str(i), is_video=False, reference_path="None" if i < 4 else None))
    module.post_process([])
    expected = list(combinations(range(4), 2))
    if policy == "pool":
        expected.extend(combinations(range(4, 8), 2))
    assert seen == expected
    assert p.stats.lpips_diversity == (0.5 if policy == "pool" else 0.25)
    assert module.last_diversity_stats == dict(
        eligible_pairs=total, selected_pairs=total, computed_pairs=total, skipped_pairs=0
    )
    assert any(getattr(r, "computed_pairs", None) == total for r in caplog.records)


def test_skipped_images_cannot_displace_conditioned_pairs():
    module = image_lpips.ImageLPIPSModule({"max_cache_items": 4})
    image = np.zeros((3, 3, 3))
    for _ in range(4):
        module._cache_for_diversity(None, image)
    assert all(not pixels.size for _, pixels in module._tensor_cache)
    for _ in range(4):
        module._cache_for_diversity("ref", image)
    assert len(module._tensor_cache) == 4
    module._compute_distances_batched = lambda pairs: [0.1] * len(pairs)
    module.post_process([])
    assert module.last_diversity_stats["computed_pairs"] == 6
    assert not module._skipped_slots


def test_failed_pairs():
    module = image_lpips.ImageLPIPSModule()
    module._tensor_cache = [("a", np.zeros(1))] * 4 + [(None, np.zeros(1))] * 4
    module._compute_distances_batched = lambda pairs: [0.0]
    module.post_process([])
    assert module.last_diversity_stats == dict(
        eligible_pairs=6, selected_pairs=6, computed_pairs=1, skipped_pairs=5
    )


def test_split_protocols():
    data = np.arange(15.0)[:, None] ** 2

    def score(x, **config):
        module = JEDiModule(config)
        p = Pipeline([module], allow_provenance=["own"])
        module._feature_cache.extend(x)
        module.on_dispose()
        assert not module._feature_cache
        return p.stats, module.last_split_report

    ordered, report = score(data)
    expected = JEDiModule._compute_mmd(data[:7], data[7:])
    assert ordered.mmd_selfsplit == expected
    assert ordered.mmd_selfsplit_shuffled is None
    assert report == dict(protocol="order", seed=None, num_splits=1, splits=[expected])
    mixed = data[np.random.default_rng(38).permutation(len(data))]
    assert score(mixed, split_protocol="order")[0].mmd_selfsplit != expected
    shuffled, report = score(data, split_protocol="shuffled")
    assert shuffled.mmd_selfsplit is None
    assert report["protocol"] == "shuffled" and report["seed"] == 42
    assert report["num_splits"] == len(report["splits"]) == 5
    assert shuffled.mmd_selfsplit_shuffled == np.mean(report["splits"])
    assert shuffled.mmd_selfsplit_shuffled_std == np.std(report["splits"], ddof=0) > 0
    assert score(mixed, split_protocol="shuffled", seed=42)[1] == report
    assert score(data, split_protocol="shuffled", seed=43)[1]["splits"] != report["splits"]
    assert score(data, split_protocol="shuffled", num_splits=1)[0].mmd_selfsplit_shuffled_std == 0


@pytest.mark.parametrize("protocol", ["order", "shuffled"])
def test_split_resume(tmp_path, protocol):
    paths = [tmp_path / str(i) for i in range(13)]
    for path in paths:
        path.touch()
    state = tmp_path / "cache.json"

    def run(count, resume=False):
        mod = JEDiModule({"split_protocol": protocol, "seed": 12})
        mod._ml_available = True
        mod._extract_features = lambda s: np.array([int(s.path.name), 1.0])
        p = Pipeline([mod], allow_provenance=["own"])
        if resume:
            p.load_state(state)
            assert len(p.results) == 6
        p.start()
        p.process_samples([Sample(path=path, is_video=True) for path in paths[:count]])
        if count == 6:
            p.save_state(state)
        p.stop()
        return p.stats, mod.last_split_report

    clean = run(13)
    run(6)
    restored = run(13, True)
    assert restored == clean
    name = "mmd_selfsplit" if protocol == "order" else "mmd_selfsplit_shuffled"
    assert getattr(restored[0], name) is not None
    assert restored[0].metric_provenance[name] == "own"


def symmetric_oracle(x, y):
    cx, cy = [np.atleast_2d(np.cov(a, rowvar=False)) for a in (x, y)]
    values, vectors = np.linalg.eigh(cx)
    root = (vectors * np.sqrt(values.clip(min=0))) @ vectors.T
    weights = np.linalg.eigvalsh(root @ cy @ root)
    rank = min(len(x) - 1, len(y) - 1, len(cx))
    diff = x.mean(axis=0) - y.mean(axis=0)
    return diff @ diff + np.trace(cx + cy) - 2 * np.sqrt(weights[-rank:].clip(min=0)).sum()


@pytest.mark.parametrize("cls", [FIDModule, FVDModule])
def test_gaussian_cases(cls):
    compute = cls().compute_distribution_metric
    rng = np.random.default_rng(20261228)
    x = rng.normal(size=(8, 64))
    full = rng.normal(size=(300, 32))
    aniso = rng.normal(size=(128, 32)) * 10
    high = np.tile(x, (1, 4))
    constant = np.ones((4, 8))
    for a, b, expected in [
        (constant, constant, 0), ([[0], [2]], [[2], [6]], 11), (x, x, 0),
        (x, x[::-1], 0), (x, x + 0.125, 1), (high, high, 0),
    ]:
        assert compute(a, b) == pytest.approx(expected, abs=1e-9)
    for a, b in [(full, aniso), (x, rng.normal(size=(11, 64)))]:
        assert compute(a, b) == pytest.approx(symmetric_oracle(a, b), abs=5e-6)
    for bad in [None, [], x[:1], x[:, :-1], x[:, :0], x[0], x[:, None], x * np.nan, x * np.inf]:
        assert compute(bad, x) is None
        assert compute(x, bad) is None


@pytest.mark.parametrize("n,m,d", [(2, 2, 2), (4, 7, 9), (16, 11, 25), (43, 38, 16), (65, 80, 40)])
def test_random_gaussians(n, m, d):
    rng = np.random.default_rng(20261228)
    for _ in range(10):
        x, y = rng.normal(size=(n, d)), rng.normal(size=(m, d))
        actual = frechet_distance(x, y)
        assert actual == pytest.approx(symmetric_oracle(x, y), abs=1e-6, rel=1e-6)
        assert actual == pytest.approx(frechet_distance(y, x), abs=1e-6, rel=1e-6)


@pytest.mark.parametrize("cls", [FIDModule, FVDModule])
def test_branch_selection(monkeypatch, cls):
    calls = []
    for name in ("svdvals", "sqrtm"):
        original = getattr(linalg, name)

        def spy(matrix, fn=original, op=name):
            calls.append((op, matrix.shape))
            return fn(matrix)

        monkeypatch.setattr(linalg, name, spy)
    x, y = np.random.default_rng(17).normal(size=(2, 3, 5))
    for budget in (48, 47):
        compute = cls({"svd_memory_budget_bytes": budget}).compute_distribution_metric
        assert compute(x[:2], y) == pytest.approx(symmetric_oracle(x[:2], y), abs=1e-6)
    cls().compute_distribution_metric(x[:, :3], y[:, :3])
    assert calls == [("svdvals", (2, 3)), ("sqrtm", (5, 5)), ("sqrtm", (3, 3))]


@pytest.mark.parametrize("d", [2, 3])
def test_residual_guard(monkeypatch, d):
    x = np.zeros((2, d))
    for value, expected in [(1e-11, 0.0), (1e-6, None), (np.inf, None)]:
        monkeypatch.setattr(linalg, "svdvals", lambda a: np.array([value]))
        monkeypatch.setattr(linalg, "sqrtm", lambda a: np.diag([value, 0.0]))
        assert frechet_distance(x, x) == expected
        if expected is None:
            assert frechet_distance(x, x + 100) is None


def test_running_moments():
    data = np.random.default_rng(42).normal(size=(101, 9))
    left, right = RunningFeatureStats(), RunningFeatureStats()
    left.merge(right)
    left.update(data[:1])
    with pytest.raises(ValueError):
        left.covariance()
    for chunk in np.array_split(data[1:51], 7):
        left.update(chunk)
    right.update(data[51:])
    left.merge(right)
    assert left.count == len(data)
    np.testing.assert_allclose(left.mean, data.mean(axis=0), atol=1e-14)
    np.testing.assert_allclose(left.covariance(), np.cov(data, rowvar=False), atol=1e-14)
    np.testing.assert_allclose(left.M2, left.covariance() * 100)
    with pytest.raises(ValueError):
        left.update(np.ones((3, 1)))


def test_frechet_large_scales():
    x = np.array([[-2.0**27], [2.0**27]])
    assert frechet_distance(x, x + 1) == pytest.approx(1.0)
    with np.errstate(over="raise"):
        for exponent in (300, 511):
            x = np.array([[-2.0**exponent], [2.0**exponent]])
            assert frechet_distance(x, x) == 0.0


def test_large_offset_scatter_matches_singletons():
    x = [[2**53], [2**53 + 2]]
    batch, left, right = RunningFeatureStats(), RunningFeatureStats(), RunningFeatureStats()
    batch.update(x)
    left.update(x[:1])
    right.update(x[1:])
    left.merge(right)
    for stats in (batch, left):
        np.testing.assert_array_equal(stats.M2, [[2.0]])
        np.testing.assert_array_equal(stats.covariance(), [[2.0]])
