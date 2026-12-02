"""Corpus evaluation contracts for the TTSDS2 adapter."""

from ayase.models import Sample
from ayase.modules.tts_system_dist import TTSDS2Module
from ..conftest import _test_module_basics


def test_basics():
    _test_module_basics(TTSDS2Module, "tts_system_dist")


def test_empty_and_test_mode_skip(tmp_path, monkeypatch):
    from unittest.mock import Mock

    module = TTSDS2Module({"test_mode": True})
    evaluate = Mock()
    monkeypatch.setattr(module, "_evaluate", evaluate)
    sample = Sample(path=tmp_path / "absent.wav", is_video=False)
    module.setup()
    assert module.process(sample) is sample
    module.post_process([])
    module.post_process([sample])
    ready = []
    for i in range(2):
        path = tmp_path / f"speech{i}.wav"
        path.touch()
        ready.append(Sample(path=path, reference_path=path, is_video=False))
    module.post_process(ready)
    assert all(s.quality_metrics is None for s in ready)
    assert sample.quality_metrics is None
    evaluate.assert_not_called()


def test_corpus_result_belongs_to_participating_recordings(tmp_path, monkeypatch):
    module = TTSDS2Module()
    monkeypatch.setattr(TTSDS2Module, "test_mode", False)
    samples = []
    for index in (1, 2):
        generated = tmp_path / f"generated{index}.wav"
        reference = tmp_path / f"reference{index}.wav"
        generated.touch()
        reference.touch()
        samples.append(Sample(path=generated, reference_path=reference, is_video=False))

    def evaluate(paths, references):
        assert paths == [s.path for s in samples]
        assert references == [s.reference_path for s in samples]
        return 72.5, {"Pitch": 80.0}

    monkeypatch.setattr(module, "_evaluate", evaluate)
    unrelated = Sample(path=tmp_path / "image.png", is_video=False)
    module.post_process([*samples, unrelated])
    assert all(s.quality_metrics.tts_system_dist_score == 72.5 for s in samples)
    assert all(s.metadata["tts_system_dist"]["benchmarks"] == {"Pitch": 80.0} for s in samples)
    assert unrelated.quality_metrics is None
