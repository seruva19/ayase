"""POI-Forensics requires an unambiguous reference track."""

from pathlib import Path

from ayase.modules.poi_forensics import POIForensicsModule


def test_ambiguous_reference_stays_unscored(video_sample, monkeypatch):
    module = POIForensicsModule()
    module._resources = True
    video_sample.reference_path = video_sample.path
    calls = []

    def extract(script, args):
        calls.append(script)
        ref = Path(args[args.index("--dir_ref") + 1])
        ref.mkdir(parents=True)
        for i in range(2):
            (ref / f"embs_track{i}.npz").touch()

    monkeypatch.setattr(module, "_run", extract)
    result = module.process(video_sample)
    assert calls == ["main_feat_extractor.py"]
    assert result.quality_metrics is None or result.quality_metrics.poi_forensics_score is None


def test_poi_forensics_basics():
    from ..conftest import _test_module_basics

    _test_module_basics(POIForensicsModule, "poi_forensics")


def test_multiple_reference_recordings_enable_normalization(video_sample, tmp_path, monkeypatch):
    import numpy as np

    second = tmp_path / "other.mp4"
    second.touch()
    video_sample.reference_path = video_sample.path
    video_sample.metadata["poi_reference_paths"] = [str(video_sample.path), str(second)]
    module = POIForensicsModule()
    module._resources = True
    inputs = []

    def run(script, args):
        if script == "main_feat_extractor.py":
            inputs.append(args[args.index("--video_input") + 1])
            ref = args[args.index("--dir_ref") + 1]
            ref.mkdir(parents=True)
            (ref / "embs_track0.npz").touch()
        else:
            assert args[args.index("--dist_normalization") + 1] == 1
            np.savez(args[args.index("--file_output") + 1], global_score=0.25)

    monkeypatch.setattr(module, "_run", run)
    assert module.process(video_sample).quality_metrics.poi_forensics_score == 0.25
    assert inputs == [video_sample.path.resolve(), second.resolve()]
