"""Offline checks for the Visual Chronometer public inference path."""

import numpy as np
import pytest


def test_visual_chronometer_enabled_but_offline_in_test_mode(video_sample):
    from ayase.modules.visual_chronometer import VisualChronometerModule
    from ayase.pipeline import ModuleRegistry

    module = VisualChronometerModule({"test_mode": True})
    assert module.get_metadata()["implementation_status"] == "implemented"
    assert "visual_chronometer" in ModuleRegistry.list_modules(include_external_backends=False)
    module.on_mount()
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None or (
        video_sample.quality_metrics.visual_chronometer_phyfps is None
    )


def test_visual_chronometer_aggregates_physical_fps(monkeypatch, video_sample):
    from ayase.modules import visual_chronometer as vc

    module = vc.VisualChronometerModule({"stride": 4, "max_clips": 3})
    module._model = object()

    def clips(path, stride, max_clips):
        assert (stride, max_clips) == (4, 3)
        return iter([20.0, 30.0, 40.0])

    monkeypatch.setattr(vc, "_clips", clips)
    monkeypatch.setattr(module, "_score_clip", float)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.visual_chronometer_phyfps == 30
    assert video_sample.quality_metrics.visual_chronometer_phyfps_std == pytest.approx(np.std([20, 30, 40]))


def test_visual_chronometer_tensor_preprocess():
    torch = pytest.importorskip("torch")
    from ayase.modules.visual_chronometer import VisualChronometerModule

    module = VisualChronometerModule()

    def model(tensor):
        assert tensor.shape == (1, 3, 30, 216, 216)
        assert tensor[0, 0, 0, 0, 0] == -1
        assert tensor[0, 0, 1, 0, 0] == 1
        return torch.tensor(32.0).log()

    module._model = model
    clip = np.zeros((30, 216, 216, 3), dtype=np.uint8)
    clip[1] = 255
    assert module._score_clip(clip) == pytest.approx(32.0)
