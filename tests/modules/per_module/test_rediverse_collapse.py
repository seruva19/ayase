import numpy as np
import pytest


@pytest.mark.parametrize("features, rank, top1", [
    (np.array([[-1e12, 0, 0], [0, 0, 0], [1e12, 0, 0]]), 1.0, 1.0),
    (np.concatenate((np.eye(3), -np.eye(3))), 3.0, 1 / 3),
    (np.ones((4, 3)), 0.0, 1.0),
])
def test_rediverse_covariance_energy(features, rank, top1):
    from ayase.modules.rediverse_collapse import _spectrum

    assert _spectrum(features) == pytest.approx((rank, top1))


def test_rediverse_publishes_dataset_fields(video_sample):
    from ayase.modules.rediverse_collapse import ReDiverseCollapseModule
    from ayase.pipeline import Pipeline

    module = ReDiverseCollapseModule({"feature_source": "activation"})
    pipeline = Pipeline([module], allow_provenance=("adapted",))
    pipeline.start()
    try:
        for index in (-1, 0, 1):
            sample = video_sample.model_copy(
                update={"metadata": {"rediverse_activation": [1e12 * index, 0, 0]}}
            )
            assert module.process(sample) is sample
            assert sample.quality_metrics is None
    finally:
        pipeline.stop()
    assert pipeline.stats.rediverse_effective_rank == pytest.approx(1.0)
    assert pipeline.stats.rediverse_top1_energy_ratio == pytest.approx(1.0)
