from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_basics_and_still_image(image_sample):
    from ayase.modules.msvbench import MSVBenchModule

    _test_module_basics(MSVBenchModule, "msvbench")
    module = MSVBenchModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None


def test_three_cuts_and_ordered_shot_evaluation(tmp_path, monkeypatch):
    from ayase.models import CaptionMetadata, Sample
    from ayase.modules.msvbench import MSVBenchModule

    path = tmp_path / "shots.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (48, 48))
    assert writer.isOpened()
    for color in ((0, 0, 255), (0, 255, 0), (255, 0, 0), (10, 10, 10)):
        frame = np.full((48, 48, 3), color, dtype=np.uint8)
        for _ in range(20):
            writer.write(frame)
    writer.release()

    prompts = ["red", "green", "blue", "dark"]
    sample = Sample(path=path, is_video=True, caption=CaptionMetadata(text="Color story", length=11),
                    metadata={"scene_ids": [1, 1, 2, 2], "shot_prompts": prompts})
    module = MSVBenchModule({"cut_threshold": 15.0})
    calls = []

    def embeddings(frames):
        assert len(frames) == 4
        return np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)

    def ask(frames, prompt):
        calls.append((len(frames), prompt))
        return "4" if len(frames) == 4 else "5"

    monkeypatch.setattr(module, "_shot_embeddings", embeddings)
    module._judge = SimpleNamespace(active_backend="vlm", _ask_vlm=ask)
    assert module.process(sample) is sample
    scores = sample.quality_metrics
    assert scores.msvbench_scene_consistency == 1
    assert scores.msvbench_global_score == 0.75
    assert scores.msvbench_shot_alignment == 1
    assert scores.msvbench_overall == pytest.approx(2.75 / 3)
    assert calls[0][0] == 4
    assert [prompt.split("Instruction: ")[-1] for _, prompt in calls[1:]] == prompts
