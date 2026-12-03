"""Tests for audiobox_aesthetics module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_audiobox_aesthetics_basics():
    from ayase.modules.audiobox_aesthetics import AudioboxAestheticsModule
    _test_module_basics(AudioboxAestheticsModule, "audiobox_aesthetics")

def test_audiobox_aesthetics_image(image_sample):
    from ayase.modules.audiobox_aesthetics import AudioboxAestheticsModule
    image_sample.quality_metrics = QualityMetrics()
    m = AudioboxAestheticsModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_audiobox_aesthetics_video(video_sample):
    from ayase.modules.audiobox_aesthetics import AudioboxAestheticsModule
    video_sample.quality_metrics = QualityMetrics()
    m = AudioboxAestheticsModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_audiobox_aesthetics_passes_predecoded_waveform(tmp_path):
    import wave

    import numpy as np
    import torch

    from ayase.models import Sample
    from ayase.modules.audiobox_aesthetics import AudioboxAestheticsModule

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    pcm = (np.sin(2.0 * np.pi * 440.0 * np.arange(sr // 2) / sr) * 16000).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    seen = []

    class FakePredictor:
        data_col = "path"
        sample_rate = 16000

        def forward(self, batch):
            seen.extend(batch)
            return [{"PQ": 6.5, "CE": 5.2, "PC": 4.1, "CU": 7.0}]

    mod = AudioboxAestheticsModule()
    mod._ml_available = True
    mod._backend = "audiobox"
    mod._model = FakePredictor()

    sample = Sample(path=wav_path, is_video=False)
    mod.process(sample)

    assert len(seen) == 1
    assert isinstance(seen[0]["path"], torch.Tensor)
    assert seen[0]["path"].shape == (1, sr // 2)
    assert seen[0]["path"].dtype == torch.float32
    assert seen[0]["sample_rate"] == 16000
    assert sample.quality_metrics.audiobox_production == 6.5
    assert sample.quality_metrics.audiobox_enjoyment == 5.2
    assert sample.quality_metrics.audiobox_pc == 4.1
    assert sample.quality_metrics.audiobox_cu == 7.0
