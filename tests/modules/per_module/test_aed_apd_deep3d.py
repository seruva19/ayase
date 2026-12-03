"""Aligned TDDFA distances across dropped detections."""

import numpy as np
from unittest.mock import Mock

from ..conftest import _test_module_basics
from ayase.modules.aed_apd_deep3d import AedApdDeep3DModule


def test_basics(video_sample):
    _test_module_basics(AedApdDeep3DModule, "aed_apd_deep3d")
    assert AedApdDeep3DModule().process(video_sample).quality_metrics is None


def test_shared_frame_indices(video_sample):
    mod = AedApdDeep3DModule()
    a = np.ones((2, 62))
    a[1, 52:] = 0
    video_sample.reference_path = video_sample.path
    mod._extractor = Mock()
    mod._extractor.extract.side_effect = [(a, [0, 3]), (np.zeros_like(a), [1, 3])]
    result = mod.process(video_sample).quality_metrics
    assert result.tddfa_expression_l2 == 0
    assert result.tddfa_pose_l2 == np.sqrt(12)
