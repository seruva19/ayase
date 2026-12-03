"""Wrist peak recall with known audio onset times."""

import numpy as np
from unittest.mock import Mock
import sys

from ..conftest import _test_module_basics
from ayase.modules import srgr


def test_basics(video_sample):
    _test_module_basics(srgr.SRGRModule, "srgr")
    assert srgr.SRGRModule().process(video_sample).quality_metrics is None


def test_one_of_two_onsets_matched(monkeypatch, video_sample):
    mod = srgr.SRGRModule()
    mod.pose_path = video_sample.path
    monkeypatch.setattr(srgr, "video_fps", lambda path: 30)
    monkeypatch.setattr(srgr, "_task_pose_sequence", lambda *a: (np.ones((10, 33, 4)), np.arange(10)))
    monkeypatch.setattr(srgr, "_pose_metrics", lambda *a: ([.1], None))
    monkeypatch.setattr(srgr, "load_audio", lambda *a, **kw: np.zeros(22050))
    lib = Mock()
    lib.onset.onset_detect.return_value = [.1, .6]
    monkeypatch.setitem(sys.modules, "librosa", lib)
    assert mod.process(video_sample).quality_metrics.srgr == .5
