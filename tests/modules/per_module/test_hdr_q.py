import numpy as np
import pytest


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
def test_hdr_q_high_bit_depth_diagnostics(video_sample, monkeypatch, transfer):
    from ayase.modules.hdr_q import HDRQModule, _stream_info

    stream = _stream_info({
        "width": 4, "height": 1, "pix_fmt": "yuv420p10le", "color_range": "tv",
        "color_transfer": transfer, "color_space": "bt2020nc",
    }, {"duration": "1.5"})
    assert stream.depth == 10 and stream.limited
    assert stream.duration == pytest.approx(1.5)
    frame = np.array([[[64, 67, 512, 940]], [[512] * 4], [[512] * 4]], dtype=np.uint16)
    module = HDRQModule()
    monkeypatch.setattr(module, "_probe", lambda path: stream)
    monkeypatch.setattr(module, "_frames", lambda path, metadata: [frame])
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.hdr_q_shadow_crush == pytest.approx(0.25)
    assert result.hdr_q_highlight_clipping == pytest.approx(0.25)
    assert result.hdr_q_score is None


def test_hdr_q_rejects_8_bit_and_non_hdr(video_sample, monkeypatch):
    from ayase.modules.hdr_q import HDRQModule, _stream_info

    stream = {"width": 4, "height": 4, "pix_fmt": "yuv420p", "color_transfer": "smpte2084"}
    assert _stream_info(stream, {}) is None
    stream.update(pix_fmt="yuv420p12le", color_transfer="bt709")
    assert _stream_info(stream, {}) is None
    stream.update(color_transfer="arib-std-b67")
    assert _stream_info(stream, {}).depth == 12
    module = HDRQModule()
    monkeypatch.setattr(module, "_probe", lambda path: None)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
