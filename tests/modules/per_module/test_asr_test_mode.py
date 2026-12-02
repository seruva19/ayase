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
