"""Offline tests for music and motion beat alignment."""

import math
from unittest.mock import Mock

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_tmd_bench_basics():
    from ayase.modules.tmd_bench import TMDBenchModule

    _test_module_basics(TMDBenchModule, "tmd_bench")


def test_beat_alignment_for_matching_and_shifted_events():
    from ayase.modules.tmd_bench import _beat_alignment

    music = np.array([0.0, 1.0, 2.0])
    assert _beat_alignment(music, music, 0.1) == pytest.approx(1.0)
    assert _beat_alignment(music, music + 0.2, 0.1) == pytest.approx(math.exp(-2.0))


def test_tmd_bench_no_audio_leaves_sample_unchanged(video_sample, monkeypatch):
    from ayase.modules import tmd_bench

    load_audio = Mock(return_value=None)
    monkeypatch.setattr(tmd_bench, "load_audio", load_audio)
    result = tmd_bench.TMDBenchModule().process(video_sample)

    load_audio.assert_called_once()
    assert result is video_sample
    assert result.quality_metrics is None

def test_pose_accents_and_continuity_ignore_visibility_gaps():
    from ayase.modules.tmd_bench import _pose_metrics

    fps = 20
    frame_indices = np.arange(60)
    steps = np.zeros(59)
    steps[[9, 29, 49]] = 0.1
    poses = np.zeros((60, 2, 4))
    poses[:, :, 0] = np.r_[0, np.cumsum(steps)][:, None]
    poses[:, :, 3] = 1.0
    poses[29:31, :, 3] = 0.0

    accents, consistency = _pose_metrics(poses, frame_indices, fps, 0.5, 1)
    assert accents == pytest.approx([0.475, 2.475])
    assert 0.0 <= consistency < 1.0

    poses[:, :, 3] = 1.0
    poses[:, :, 0] = (frame_indices * 0.005)[:, None]
    accents, consistency = _pose_metrics(poses, frame_indices, fps, 0.5, 1)
    assert accents.size == 0
    assert consistency == pytest.approx(1.0)
