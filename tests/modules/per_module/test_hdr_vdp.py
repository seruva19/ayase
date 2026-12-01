"""Tests for hdr_vdp module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_hdr_vdp_basics():
    from ayase.modules.hdr_vdp import HDRVDPModule
    _test_module_basics(HDRVDPModule, "hdr_vdp")

def test_hdr_vdp_no_reference(image_sample):
    from ayase.modules.hdr_vdp import HDRVDPModule
    m = HDRVDPModule()
    result = m.process(image_sample)
    assert result is image_sample

def test_hdr_vdp_preserves_pq_codes_and_reports_both_scores(image_sample, monkeypatch):
    import numpy as np
    import pytest
    from ayase._hdr_frames import Stream
    from ayase.modules import hdr_vdp

    stream = Stream(2, 2, 0, "smpte2084", "bt2020")
    pixels = np.full((2, 2, 3), 32768, dtype=np.uint16)

    class Reader:
        def probe(self, path):
            return stream

        def frame(self, path, seconds, width, height):
            assert (seconds, width, height) == (0.0, 2, 2)
            return pixels

    def measure(octave, toolbox, distorted, reference, encoding, ppd, work_dir):
        assert encoding == "rgb-bt.2020"
        assert ppd == 60
        assert distorted[0, 0, 0] == pytest.approx(92.25, rel=0.002)
        assert np.array_equal(distorted, reference)
        return 9.0, 8.5

    image_sample.reference_path = image_sample.path
    module = hdr_vdp.HDRVDPModule()
    module._reader = Reader()
    monkeypatch.setattr(hdr_vdp, "_measure", measure)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.hdr_vdp == 9.0
    assert image_sample.quality_metrics.hdr_vdp_jod == 8.5


def test_hdr_vdp_octave_protocol_uses_correct_reference_order(tmp_path, monkeypatch):
    import numpy as np
    from scipy.io import loadmat
    from types import SimpleNamespace
    from ayase.modules import hdr_vdp

    def run(command, **kwargs):
        script, toolbox, data, encoding, ppd = command[-5:]
        assert "hdrvdp3('quality', distorted, reference" in open(script, encoding="utf-8").read()
        arrays = loadmat(data)
        assert arrays["reference"][0, 0] > arrays["distorted"][0, 0]
        return SimpleNamespace(stdout="banner\nAYASE_HDRVDP 9.1 8.2\n")

    monkeypatch.setattr(hdr_vdp.subprocess, "run", run)
    assert hdr_vdp._measure(
        "octave", tmp_path, np.array([[0.5]]), np.array([[1.0]]), "sRGB-display", 60, tmp_path,
    ) == (9.1, 8.2)

def test_hdr_short_stream_uses_first_frame():
    from ayase._hdr_frames import Stream, paired_times

    stream = Stream(32, 32, 0.04, "smpte2084", "bt2020", frame_period=0.04)
    assert paired_times(stream, stream, 5) == [0.0]
    assert paired_times(stream, stream, 8, cadence=True) == [0.0]
