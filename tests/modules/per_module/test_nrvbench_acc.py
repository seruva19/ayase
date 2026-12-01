from types import SimpleNamespace

import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_nrve_missing_reference(video_sample):
    from ayase.modules.nrvbench_acc import NRVBenchAccModule

    _test_module_basics(NRVBenchAccModule, "nrvbench_acc")
    module = NRVBenchAccModule({"test_mode": True})
    module.setup()
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None


def test_nrve_scores_instruction_material_and_flow(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata
    from ayase.modules.nrvbench_acc import NRVBenchAccModule

    video_sample.reference_path = video_sample.path
    video_sample.caption = CaptionMetadata(text="Make the flag billow", length=20)
    video_sample.metadata["nrve_material"] = "cloth"
    module = NRVBenchAccModule()
    frames = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(module, "_videos", lambda sample: (frames, frames))
    responses = iter(["B", "4", "3"])
    calls = []

    def ask(evidence, prompt):
        calls.append((evidence.shape, prompt))
        return next(responses)

    module._judge = SimpleNamespace(active_backend="vlm", _ask_vlm=ask)
    assert module.process(video_sample) is video_sample
    metrics = video_sample.quality_metrics
    assert metrics.nrve_instruction_acc == 0.5
    assert metrics.nrve_deformation_plausibility == pytest.approx(0.8)
    assert metrics.nrve_temporal_coherence == pytest.approx(0.6)
    assert calls[0][0] == (3, 32, 64, 3)
    assert "folds" in calls[1][1]
    assert calls[2][0] == (5, 32, 32, 3)
