"""Offline regression and retrieval tests for WEB."""

from unittest.mock import Mock

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_basics():
    from ayase.modules.world_embedding_bench import WorldEmbeddingBenchModule

    _test_module_basics(WorldEmbeddingBenchModule, "world_embedding_bench")


def test_nested_probe_differentiates_linear_and_random_targets():
    from ayase.modules.world_embedding_bench import _nested_probe

    rng = np.random.default_rng(42)
    embedding = rng.normal(size=(500, 5))
    target = embedding @ np.arange(1, 6)
    args = (5, 4, (0.0001, 1, 100), 42)
    r2, rmse = _nested_probe(embedding, target, *args)
    assert r2 > 0.999
    assert rmse < 0.01
    random_r2, _ = _nested_probe(embedding, rng.permutation(target), *args)
    assert abs(random_r2) < 0.1


def test_retrieval_excludes_self_for_shared_embedding_space():
    from ayase.modules.world_embedding_bench import _retrieval_ndcg

    records = [
        ("a", np.array([1.0, 0.0]), None, None, {"a", "b"}),
        ("b", np.array([0.9, 0.1]), None, None, {"a"}),
        ("c", np.array([0.0, 1.0]), None, np.array([0.0, 1.0]), {"c"}),
    ]
    assert _retrieval_ndcg(records, 1) == pytest.approx(1.0)


def test_publishes_all_dataset_scores(video_sample):
    from ayase.modules.world_embedding_bench import WorldEmbeddingBenchModule

    module = WorldEmbeddingBenchModule()
    module.pipeline = Mock()
    for i in range(10):
        sample = video_sample.model_copy(deep=True)
        sample.metadata["web"] = dict(id=str(i), embedding=[i + 1, 1], target=2 * i,
                                      relevant_ids=[str(i)], query_embedding=[i + 1, 1])
        assert module.process(sample) is sample
    module.post_process([])
    metrics = dict(args.args for args in module.pipeline.add_dataset_metric.call_args_list)
    assert metrics["web_physics_r2"] > 0.99
    assert metrics["web_physics_rmse"] < 0.01
    assert metrics["web_retrieval_ndcg"] == pytest.approx(1.0)
    module.post_process([])
    assert module.pipeline.add_dataset_metric.call_count == 3
