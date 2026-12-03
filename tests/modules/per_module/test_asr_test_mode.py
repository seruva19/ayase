def test_lazy_transcription_does_not_load_model_in_test_mode(image_sample, monkeypatch):
    import builtins

    from ayase.modules.asr_transcribe import ASRTranscribeModule

    module = ASRTranscribeModule({"test_mode": True})
    original_import = builtins.__import__
    attempted = []

    def track_import(name, *args, **kwargs):
        if name in {"faster_whisper", "whisper"}:
            attempted.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)
    assert module.process(image_sample) is image_sample
    assert module._backend is None
    assert not attempted


def test_faster_whisper_receives_predecoded_waveform(tmp_path):
    import types
    import wave

    import numpy as np

    from ayase.modules.asr_transcribe import ASRTranscribeModule, _run_backend

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    samples = (np.sin(2.0 * np.pi * 440.0 * np.arange(sr // 4) / sr) * 16000).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    seen = []

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            seen.append((audio, kwargs))
            return [types.SimpleNamespace(text="hello world")], None

    holder = ASRTranscribeModule({"language": "en"})
    holder._backend = "faster_whisper"
    holder._model = FakeModel()

    text = _run_backend(holder, wav_path)
    assert text == "hello world"
    assert len(seen) == 1
    audio_arg, kwargs = seen[0]
    assert isinstance(audio_arg, np.ndarray)
    assert audio_arg.dtype == np.float32
    assert audio_arg.ndim == 1
    assert audio_arg.size == sr // 4
    assert kwargs["language"] == "en"
    assert kwargs["vad_filter"] is True


def test_faster_whisper_skips_media_without_audio(image_sample):
    from ayase.modules.asr_transcribe import ASRTranscribeModule, _run_backend

    called = []

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            called.append(audio)
            return [], None

    holder = ASRTranscribeModule()
    holder._backend = "faster_whisper"
    holder._model = FakeModel()

    assert _run_backend(holder, image_sample.path) is None
    assert not called
