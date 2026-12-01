"""Stereo reference tests for the Binaqual adaptation."""

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_binaqual_basics():
    from ayase.modules.binaqual import BinaqualModule

    _test_module_basics(BinaqualModule, "binaqual")


def test_binaqual_reference_and_swapped_cues(tmp_path):
    import soundfile

    from ayase.models import Sample
    from ayase.modules.binaqual import BinaqualModule

    rate = 16000
    left = np.random.default_rng(42).normal(0, 0.08, rate)
    right = np.pad(left[:-8], (8, 0)) * 0.4
    reference = np.column_stack((left, right))
    path = tmp_path / "reference.wav"
    swapped = tmp_path / "swapped.wav"
    soundfile.write(path, reference, rate, subtype="FLOAT")
    soundfile.write(swapped, reference[:, ::-1], rate, subtype="FLOAT")

    module = BinaqualModule()
    same = Sample(path=path, is_video=False, reference_path=path)
    flipped = Sample(path=swapped, is_video=False, reference_path=path)
    assert module.process(same) is same
    assert same.quality_metrics.binaqual_score == pytest.approx(1.0)
    assert module.compute_reference_score(path, path) == pytest.approx(1.0)
    assert module.process(flipped) is flipped
    assert 0.0 <= flipped.quality_metrics.binaqual_score < 0.75
    assert flipped.quality_metrics.binaqual_itd_sim < 0.5
    assert flipped.quality_metrics.binaqual_ild_sim < 0.5


def test_binaqual_skips_mono_silence_and_missing_reference(tmp_path):
    import soundfile

    from ayase.models import Sample
    from ayase.modules.binaqual import BinaqualModule

    rate = 16000
    path = tmp_path / "mono.wav"
    soundfile.write(path, np.ones(rate) * 0.1, rate)
    module = BinaqualModule()
    for reference in (None, path):
        sample = Sample(path=path, is_video=False, reference_path=reference)
        assert module.process(sample) is sample
        assert sample.quality_metrics is None
    silent = np.zeros((rate, 2))
    assert module._compare(silent, silent, rate) is None
