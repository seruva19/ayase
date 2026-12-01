from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_basics_and_no_reference(video_sample):
    from ayase.modules.ivebench import IVEBenchModule

    _test_module_basics(IVEBenchModule, "ivebench")
    module = IVEBenchModule({"test_mode": True})
    module.setup()
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None


def test_long_video_sampling():
    from ayase.modules.ivebench import _indices

    positions = _indices(4096, 1024)
    assert len(positions) == 1024
    assert positions[0] == 0
    assert positions[-1] == 4095
    assert np.all(positions[1::2] - positions[::2] == 1)


def test_full_reference_axes_and_mask(tmp_path):
    from ayase.models import CaptionMetadata, Sample
    from ayase.modules.ivebench import IVEBenchModule

    source = tmp_path / "source.avi"
    edited = tmp_path / "edit.avi"
    for path, changed in ((source, False), (edited, True)):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (32, 32))
        assert writer.isOpened()
        for index in range(1100):
            frame = np.full((32, 32, 3), 32 + index % 20, dtype=np.uint8)
            if changed:
                frame[:, :16] = 192
            writer.write(frame)
        writer.release()

    mask_path = tmp_path / "mask.png"
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:, :16] = 255
    assert cv2.imwrite(str(mask_path), mask)
    sample = Sample(path=edited, reference_path=source, is_video=True,
                    caption=CaptionMetadata(text="brighten the left half", length=22))
    module = IVEBenchModule({"max_frames": 16, "frame_size": 32, "judge_frames": 4})
    plain = module.compute_reference_score(edited, source)
    module.config["edit_mask_path"] = mask_path
    calls = []

    def ask(frames, prompt):
        calls.append((frames.shape, prompt))
        return "5" if len(calls) == 1 else "4/5"

    module._judge = SimpleNamespace(active_backend="vlm", _ask_vlm=ask)
    assert module.process(sample) is sample
    metrics = sample.quality_metrics
    assert metrics.ivebench_video_fidelity > plain
    assert metrics.ivebench_video_quality == 1
    assert metrics.ivebench_instruction_compliance == 0.75
    assert metrics.ivebench_overall == pytest.approx((1.75 + metrics.ivebench_video_fidelity) / 3)
    assert calls[0][0] == (4, 32, 32, 3)
    assert calls[1][0] == (4, 32, 64, 3)
    assert "brighten the left half" in calls[1][1]
