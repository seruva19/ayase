"""Tests for compressed_vqa_hdr module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_compressed_vqa_hdr_basics():
    from ayase.modules.compressed_vqa_hdr import CompressedVQAHDRModule
    _test_module_basics(CompressedVQAHDRModule, "compressed_vqa_hdr")

def test_compressed_vqa_hdr_no_reference(image_sample):
    from ayase.modules.compressed_vqa_hdr import CompressedVQAHDRModule
    m = CompressedVQAHDRModule()
    result = m.process(image_sample)
    assert result is image_sample

def test_compressed_vqa_preserves_sub_8_bit_differences(video_sample):
    import numpy as np
    import pytest
    pytest.importorskip("torch")

    from ayase._hdr_frames import Stream
    from ayase.modules.compressed_vqa_hdr import _frame_tensor

    class Reader:
        def frame(self, path, seconds, width, height):
            assert (width, height) == (384, 384)
            return np.full((height, width, 3), 32768 + int(seconds), dtype=np.uint16)

    stream = Stream(10, 10, 2, "smpte2084", "bt2020")
    a = _frame_tensor(Reader(), video_sample.path, stream, 0)
    b = _frame_tensor(Reader(), video_sample.path, stream, 1)
    assert a.shape == (3, 384, 384)
    assert (b > a).all()


def test_compressed_vqa_records_raw_and_calibrated(video_sample, monkeypatch):
    import numpy as np
    from ayase.modules.compressed_vqa_hdr import CompressedVQAHDRModule

    video_sample.reference_path = video_sample.path
    module = CompressedVQAHDRModule()
    module._model = object()
    module._profile = np.array([4.5, 0.5, 2.0, 1.0])
    monkeypatch.setattr(module, "_raw_score", lambda *args: 2.0)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.compressed_vqa_hdr == 2.5
    assert video_sample.quality_metrics.compressed_vqa_hdr_raw == 2.0
