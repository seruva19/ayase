"""Regression tests for torchaudio>=2.9 fallback and SciPy>=1.15 niqe imports."""

import importlib
import sys
import types
import wave

import numpy as np
import pytest


def _write_wav(path, sr=24000, n_samples=1200, channels=2):
    t = np.arange(n_samples, dtype=np.float32) / sr
    wave_mono = np.sin(2.0 * np.pi * 440.0 * t) * 0.5
    if channels == 2:
        data = np.stack([wave_mono, wave_mono * 0.5], axis=-1)
    else:
        data = wave_mono[:, None]
    pcm = (data * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_torchaudio_compat_fallback_when_torchcodec_missing(tmp_path):
    import torch

    from ayase._compat import _patch_torchaudio_load

    wav_path = tmp_path / "stereo.wav"
    _write_wav(wav_path, sr=24000, n_samples=1200, channels=2)

    fake_ta = types.SimpleNamespace()

    def broken_load(*args, **kwargs):
        raise ImportError("TorchCodec is required for load_with_torchcodec")

    fake_ta.load = broken_load
    _patch_torchaudio_load(fake_ta)

    tensor, sr = fake_ta.load(str(wav_path))
    assert sr == 24000
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (2, 1200)
    assert tensor.dtype == torch.float32

    sliced, sr2 = fake_ta.load(str(wav_path), frame_offset=100, num_frames=250, channels_first=False)
    assert sr2 == 24000
    assert sliced.shape == (250, 2)


def test_torchaudio_compat_preserves_native_success_and_unrelated_errors():
    from ayase._compat import _patch_torchaudio_load

    fake_ta = types.SimpleNamespace()
    fake_ta.load = lambda uri, **kwargs: ("native_ok", 16000)
    _patch_torchaudio_load(fake_ta)
    assert fake_ta.load("any.wav") == ("native_ok", 16000)

    fake_ta_err = types.SimpleNamespace()

    def raise_unrelated(*args, **kwargs):
        raise RuntimeError("corrupt header")

    fake_ta_err.load = raise_unrelated
    _patch_torchaudio_load(fake_ta_err)
    with pytest.raises(RuntimeError, match="corrupt header"):
        fake_ta_err.load("bad.wav")


def test_scipy_misc_stub_allows_skvideo_and_niqe_on_scipy_115(monkeypatch):
    import importlib.machinery

    from ayase._compat import _CompatibilityFinder

    orig_find_spec = importlib.machinery.PathFinder.find_spec

    def fake_find_spec(fullname, path=None, target=None):
        if fullname == "scipy.misc":
            return None
        return orig_find_spec(fullname, path, target)

    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", classmethod(lambda cls, *a, **kw: fake_find_spec(*a, **kw)))
    spec = _CompatibilityFinder().find_spec("scipy.misc")
    assert spec is not None
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    assert int(stub.factorial(5)) == 120
    assert int(stub.comb(5, 2)) == 10

    monkeypatch.setitem(sys.modules, "scipy.misc", stub)
    for mod_name in (
        "ayase.third_party.brightvq.HDR.niqe",
        "ayase.third_party.hdr_chipqa.chipqa.niqe",
    ):
        sys.modules.pop(mod_name, None)
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "extract_on_patches")


def test_viideo_reads_luminance_channel_for_skvideo(monkeypatch, tmp_path):
    from ayase.models import Sample
    from ayase.modules.viideo import VIIDEOModule

    seen = {}

    def fake_vread(path, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return np.zeros((16, 64, 64, 1), dtype=np.uint8)

    fake_io = types.SimpleNamespace(vread=fake_vread)
    monkeypatch.setitem(sys.modules, "skvideo", types.SimpleNamespace(io=fake_io))
    monkeypatch.setitem(sys.modules, "skvideo.io", fake_io)

    mod = VIIDEOModule()
    mod._ml_available = True
    mod._backend = "skvideo"
    mod._skvideo_fn = lambda arr: 0.42 if arr.shape[-1] == 1 else (_ for _ in ()).throw(ValueError("3 channels"))

    vid_path = tmp_path / "color.mp4"
    vid_path.write_bytes(b"")
    sample = Sample(path=vid_path, is_video=True)
    mod.process(sample)

    assert seen["kwargs"].get("as_grey") is True
    assert sample.quality_metrics is not None
    assert sample.quality_metrics.viideo_score == pytest.approx(0.42)
