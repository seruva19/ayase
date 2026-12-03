"""Registration and provenance of gesture, lip and identity metrics."""

import pytest

from ayase.models import QualityMetrics, Sample


@pytest.mark.parametrize("module_name,cls_name,field", [
    ("fgd", "FGDModule", "fgd"),
    ("acc_emo", "AccEmoModule", "acc_emo"),
    ("fdd", "FDDModule", "fdd"),
    ("lve", "LVEModule", "lve"),
    ("mouth_opening_distance", "MouthOpeningDistanceModule", "mod"),
    ("srgr", "SRGRModule", "srgr"),
    ("poi_forensics", "POIForensicsModule", "poi_forensics_score"),
    ("manner_correlations", "MannerCorrelationsModule", "manner_correlation"),
    ("face_gesture_correlations", "FaceGestureCorrelationsModule",
     "face_gesture_correlation"),
    ("behavioral_embedding", "BehavioralEmbeddingModule",
     "behavioral_embedding_distance"),
])
def test_registered_gesture_metric(module_name, cls_name, field):
    import importlib

    mod = importlib.import_module(f"ayase.modules.{module_name}")
    cls = getattr(mod, cls_name)
    assert cls.name == module_name
    assert not cls.requires_external_backend
    meta = cls.get_metadata()
    prov = meta["provenance"]
    expected = "published" if module_name == "poi_forensics" else "adapted"
    assert prov[field] == expected


def test_stub_process_passthrough(tmp_path):
    from ayase.modules.acc_emo import AccEmoModule
    m = AccEmoModule()
    sample = Sample(path=tmp_path / "v.mp4", is_video=True)
    sample.quality_metrics = QualityMetrics()
    out = m.process(sample)
    assert out is sample
    assert out.quality_metrics.acc_emo is None
