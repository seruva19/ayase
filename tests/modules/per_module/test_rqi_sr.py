"""CPU-only tests for relative SR quality and the fidelity penalty."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_rqi_sr_basics():
    from ayase.modules.rqi_sr import RQISRModule

    _test_module_basics(RQISRModule, "rqi_sr")


def test_clean_sr_beats_blur_against_noisy_reference(image_sample, monkeypatch, tmp_path):
    import torch

    from ayase import image
    from ayase.modules.rqi_sr import RQISRModule

    reference = tmp_path / "reference.png"
    reference.touch()
    image_sample.reference_path = reference
    output = np.zeros((64, 64, 3), dtype=np.uint8)
    noisy = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    decode = Mock(side_effect=lambda path, **kw: output if path == image_sample.path else noisy)
    monkeypatch.setattr(image, "load_representative_frame", decode)

    module = RQISRModule()
    module._nr_model = Mock(side_effect=[80.0, 50.0, 30.0, 50.0])

    def distance(candidate, ground_truth):
        assert candidate.shape == ground_truth.shape == (1, 3, 32, 32)
        assert candidate.device.type == ground_truth.device.type == "cpu"
        assert not torch.is_grad_enabled()
        return 0.06

    module._fr_model = Mock(side_effect=distance)
    assert module.process(image_sample) is image_sample
    clear_score = image_sample.quality_metrics.rqi_sr_score
    assert clear_score == pytest.approx(0.3)
    assert module.process(image_sample).quality_metrics.rqi_sr_score == pytest.approx(-0.2)
    assert module._fr_model.call_count == 2
    assert decode.call_args_list[:2] == [
        call(image_sample.path, color="rgb"), call(reference, color="rgb")
    ]


def test_rqi_sr_uses_niqe_direction_and_penalizes_excess_distance():
    from ayase.modules.rqi_sr import RQISRModule

    module = RQISRModule({"nr_metric": "niqe"})
    close_better = module._combine(3.0, 6.0, 0.1)
    far_better = module._combine(3.0, 6.0, 0.5)
    close_worse = module._combine(8.0, 6.0, 0.1)
    far_worse = module._combine(8.0, 6.0, 0.5)
    assert close_better == pytest.approx(0.3)
    assert far_better < close_better
    assert far_worse < close_worse < 0
    assert module._combine(float("nan"), 6, 0.1) is None
    assert module._combine(3, 6, -0.1) is None


def test_rqi_sr_skips_without_reference_or_models(image_sample):
    from ayase.modules.rqi_sr import RQISRModule

    module = RQISRModule()
    assert module.process(image_sample) is image_sample
    image_sample.reference_path = image_sample.path
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
