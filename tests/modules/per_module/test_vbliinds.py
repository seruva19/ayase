"""Tests for vbliinds module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_vbliinds_basics():
    from ayase.modules.vbliinds import VBLIINDSModule
    _test_module_basics(VBLIINDSModule, "vbliinds")

def test_vbliinds_image(image_sample):
    from ayase.modules.vbliinds import VBLIINDSModule
    image_sample.quality_metrics = QualityMetrics()
    m = VBLIINDSModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_vbliinds_video(video_sample):
    from ayase.modules.vbliinds import VBLIINDSModule
    video_sample.quality_metrics = QualityMetrics()
    m = VBLIINDSModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_released_dmos_inverse_scale():
    import numpy as np
    from ayase.modules.vbliinds import VBLIINDSModule

    m = VBLIINDSModule()
    m._parameters = dict(center=np.zeros(46), scale=np.ones(46), w=np.ones(46),
                         b=2., my=25., sy=2.)
    assert m.score_features(np.ones((1, 46)), None) == 0
    assert m.score_features(np.zeros((1, 46)), None) == 0.79
