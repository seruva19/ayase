"""Tests for chronomagic module."""

import pytest

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_chronomagic_basics():
    from ayase.modules.chronomagic import ChronoMagicModule
    _test_module_basics(ChronoMagicModule, "chronomagic")

def test_chronomagic_video(video_sample):
    from ayase.modules.chronomagic import ChronoMagicModule
    video_sample.quality_metrics = QualityMetrics()
    m = ChronoMagicModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_metamorphic_probability_mass(video_sample):
    from ayase.modules.chronomagic import ChronoMagicModule, _MT_TEXT_CANDIDATES

    module = ChronoMagicModule()
    module._mt_config = {"num_frames": 4}
    module._retrieve_text = lambda *args, **kwargs: (
        [_MT_TEXT_CANDIDATES[0], _MT_TEXT_CANDIDATES[6]], [.65, .35])
    assert module._compute_mtscore(video_sample) == pytest.approx(.35)
