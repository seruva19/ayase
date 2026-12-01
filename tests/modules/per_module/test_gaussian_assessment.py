import numpy as np
import pytest


@pytest.fixture
def gaussian_ply(tmp_path):
    from pathlib import Path

    def write(path: Path, move=0):
        points = [(0.0, 0.0, 1.0), (1.0 + move, 0.0, 1.0), (0.0, 1.0, 1.0)]
        names = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2", "opacity")
        data = ["ply", "format ascii 1.0", "element vertex 3"]
        data.extend(f"property float {name}" for name in names)
        data.append("end_header")
        data.extend(" ".join(map(str, (*xyz, 0, 0, 0, -2, -2, -2, 4))) for xyz in points)
        path.write_text("\n".join(data) + "\n", encoding="ascii")
        return path

    return write


def test_aes3d_with_gaussians_and_mock_model(tmp_path, gaussian_ply):
    import torch

    from ayase.models import Sample
    from ayase.modules.aes3d_gs import Aes3DGSModule

    path = gaussian_ply(tmp_path / "sample.ply")
    np.savez(
        path.with_suffix(".cameras.npz"),
        extrinsic=np.eye(4, dtype=np.float32)[None],
        intrinsic=np.eye(3, dtype=np.float32)[None],
    )
    module = Aes3DGSModule()

    def model(batch):
        assert batch["coords"].shape == (1, 3, 3)
        assert torch.allclose(batch["coords"].mean(dim=1), torch.zeros(1, 3), atol=1e-6)
        assert torch.all(batch["colors"] == 0.5)
        assert torch.all(batch["view_mask"])
        return {"pred": torch.tensor([[0.7]])}

    module._model = model
    module._device = "cpu"
    sample = Sample(path=path, is_video=False)
    assert module.process(sample) is sample
    assert sample.quality_metrics.aes3d_score == pytest.approx(0.7)
    invalid = Sample(path=tmp_path / "ordinary.png", is_video=False)
    assert module.process(invalid).quality_metrics is None


def test_gscomp_matches_render_baseline_or_gaussians(tmp_path, gaussian_ply, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.gscomp_qa import GSCompQAModule

    reference = gaussian_ply(tmp_path / "ref.ply")
    edited = gaussian_ply(tmp_path / "edited.ply", move=0.25)
    module = GSCompQAModule()
    control = Sample(path=reference, reference_path=reference, is_video=False)
    sample = Sample(path=edited, reference_path=reference, is_video=False)
    assert module.process(control).quality_metrics.gscomp_quality_score == pytest.approx(1.0)
    assert 0 < module.process(sample).quality_metrics.gscomp_quality_score < 1

    sample.metadata.update(gscomp_render="compressed.mp4", gscomp_reference_render="source.mp4")
    monkeypatch.setattr(module, "_render_fidelity", lambda edited, source: 0.9)
    assert module.process(sample).quality_metrics.gscomp_quality_score == pytest.approx(0.9)
    assert sample.quality_metrics.metric_backends["gscomp_quality_score"] == "matched_render_nlpd"
    unrelated = Sample(path=tmp_path / "ordinary.mp4", is_video=True)
    assert module.process(unrelated).quality_metrics is None
