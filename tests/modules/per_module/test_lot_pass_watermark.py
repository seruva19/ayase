import numpy as np
import pytest


def test_lot_pass_survival_with_falling_signal(tmp_path, monkeypatch):
    import cv2

    from ayase.models import Sample
    from ayase.modules.lot_pass_watermark import LoTPassWatermarkModule

    reference = tmp_path / "marked.png"
    assert cv2.imwrite(str(reference), np.full((16, 16, 3), 255, dtype=np.uint8))
    video = tmp_path / "sequence.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (16, 16), True)
    assert writer.isOpened()
    try:
        for signal in (255, 192, 128, 64):
            writer.write(np.full((16, 16, 3), signal, dtype=np.uint8))
    finally:
        writer.release()

    seen = []
    module = LoTPassWatermarkModule({"expected_bits": "1" * 32, "batch_size": 3})
    module._model = object()

    def decode(frames):
        seen.append(len(frames))
        correct = [32, 30, 24, 16]
        return np.array([
            np.arange(32) < correct[min(3, max(0, round((255 - float(frame.mean())) / 64)))]
            for frame in frames
        ])

    monkeypatch.setattr(module, "_decode", decode)
    sample = Sample(path=video, is_video=True, reference_path=reference)
    assert module.process(sample) is sample
    assert seen == [3, 1]
    result = sample.quality_metrics
    assert result.lot_pass_bit_accuracy == pytest.approx((32 + 30 + 24 + 16) / 128)
    assert result.lot_pass_survival_frames == 2


def test_lot_pass_without_reference_skips(video_sample):
    from ayase.modules.lot_pass_watermark import LoTPassWatermarkModule

    module = LoTPassWatermarkModule()
    module._model = object()
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
