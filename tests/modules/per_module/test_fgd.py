"""Fréchet distance on sequences and degenerate covariance matrices."""

import numpy as np
import pytest

from ayase.modules.fgd import FGDModule


def test_shifted_distribution():
    samples = np.array([[1., 0.], [2., 0.], [3., 0.]])
    module = FGDModule()
    assert module.compute_distribution_metric([samples], [samples]) == pytest.approx(0)
    assert module.compute_distribution_metric([samples], [samples + 2]) == pytest.approx(8)
    assert module.compute_distribution_metric([samples], []) is None


def test_fgd_basics():
    from ..conftest import _test_module_basics

    _test_module_basics(FGDModule, "fgd")
