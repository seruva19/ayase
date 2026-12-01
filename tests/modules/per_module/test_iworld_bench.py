"""CPU-only tests for iWorld-Bench score components."""

from unittest.mock import Mock

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_basics():
    from ayase.modules.iworld_bench import IWorldBenchModule

    _test_module_basics(IWorldBenchModule, "iworld_bench")


def test_sharpness_degrades_when_end_is_blurred(video_sample, monkeypatch):
    import cv2

    from ayase import image
    from ayase.modules.iworld_bench import IWorldBenchModule

    sharp = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    blur = cv2.GaussianBlur(sharp, (9, 9), 2)
    decode = Mock(return_value=[sharp] * 8)
    monkeypatch.setattr(image, "sample_frames", decode)
    module = IWorldBenchModule()
    assert module.process(video_sample).quality_metrics.iworld_sharpness_retention == 1
    decode.return_value = [sharp] * 4 + [blur] * 4
    assert module.process(video_sample).quality_metrics.iworld_sharpness_retention < 0.1


def test_loop_recall_uses_only_endpoints(video_sample, monkeypatch):
    from ayase import image
    from ayase.modules.iworld_bench import IWorldBenchModule

    first = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    last = first.copy()
    monkeypatch.setattr(image, "sample_frames", lambda *a, **kw: [first, 255 - first, last])
    module = IWorldBenchModule({"loop_closed": True})
    module._model = object()

    def compare(a, b):
        assert a is first and b is last
        return float(np.array_equal(a, b))

    monkeypatch.setattr(module, "_memory", compare)
    assert module.process(video_sample).quality_metrics.iworld_memory_recall == 1
    assert video_sample.quality_metrics.iworld_trajectory_tolerance is None


def test_trajectory_agreement(video_sample, monkeypatch):
    from ayase import image
    from ayase.modules.iworld_bench import IWorldBenchModule

    video_sample.metadata["camera_trajectory"] = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
    video_sample.metadata["observed_trajectory"] = [[0, 0, 0], [1.5, 0, 0], [0, 0, 0]]
    monkeypatch.setattr(image, "sample_frames", lambda *a, **kw: [])
    module = IWorldBenchModule()
    result = module.process(video_sample)
    assert result.quality_metrics.iworld_trajectory_tolerance == pytest.approx(2 / 3)
    assert result.quality_metrics.iworld_memory_recall is None
