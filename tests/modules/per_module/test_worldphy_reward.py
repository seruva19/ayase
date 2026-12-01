"""Offline contracts for the published WorldPhyReward adapter."""

import hashlib
import io
import sys
from types import SimpleNamespace

import pytest

from ayase.models import CaptionMetadata, Sample
from tests.modules.conftest import _test_module_basics


def _settings():
    return {
        "context_length": 24576,
        "max_frames": 128,
        "attention_backend": "FLASH_ATTN",
        "flash_attn_version": 2,
        "seed": 20261011,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": 1024,
        "video_fps": 5.0,
        "video_pixels": 307200,
        "image_pixels": 307200,
        "chat_template": "image + video + {caption}",
    }


def _prediction(scores=(1, 0, 1, 1, 0, 1, 1)):
    return {
        f"R{index}": {"reason": f"reason {index}", "score": score}
        for index, score in enumerate(scores, 1)
    }


def _sample(tmp_path, caption="move the object", reference=True, video=True):
    video_path = tmp_path / "candidate.mp4"
    reference_path = tmp_path / "initial.png"
    video_path.write_bytes(b"video")
    reference_path.write_bytes(b"image")
    return Sample(
        path=video_path,
        is_video=video,
        reference_path=reference_path if reference else None,
        caption=CaptionMetadata(text=caption, length=len(caption)) if caption else None,
    )


def _ready_module(prediction, calls):
    from ayase.modules.worldphy_reward import WorldPhyRewardModule

    def load_media(*args, **kwargs):
        calls.append(("media", args, kwargs))
        return "image-data", ["frame1", "frame2"], {"duration": 2.0}

    def parse(text):
        calls.append(("parse", text))
        if isinstance(prediction, Exception):
            raise prediction
        return prediction

    def generate(requests, params, **kwargs):
        calls.append(("generate", requests, params, kwargs))
        return [SimpleNamespace(outputs=[SimpleNamespace(text="native response")])]

    module = WorldPhyRewardModule()
    module._protocol = SimpleNamespace(PROTOCOL=_settings(), load_media=load_media, parse_prediction=parse)
    module._llm = SimpleNamespace(generate=generate)
    module._params = "sampling-params"
    module._backend = "test:official-protocol"
    module._tensor_parallel_size = 1
    module._ml_available = True
    return module


def test_module_metadata_and_managed_requirements():
    from ayase.backend_dependencies import BACKEND_DEPENDENCIES, managed_requirements
    from ayase.modules.worldphy_reward import WorldPhyRewardModule

    _test_module_basics(WorldPhyRewardModule, "worldphy_reward")
    assert WorldPhyRewardModule.input_type == "video"
    dependency = BACKEND_DEPENDENCIES["worldphy_reward"]
    requirements = managed_requirements(dependency)
    assert dependency.python_version == "3.11"
    assert {"win-64", "darwin"} <= dict(dependency.unsupported_platforms).keys()
    assert {
        "vllm==0.19.1", "torch==2.10.0", "transformers==5.5.4", "av==16.0.0",
        "numpy==2.2.6", "pillow==11.3.0", "tokenizers==0.22.2",
    } <= set(requirements)
    assert "numpy==1.26.4" not in requirements
    assert "scipy==1.11.4" not in requirements
    assert "huggingface-hub==0.36.0" not in requirements


def test_windows_and_test_mode_never_provision(tmp_path, monkeypatch):
    import ayase.managed_module as bridge
    import ayase.modules.worldphy_reward as impl

    def no_provision(*_args, **_kwargs):
        pytest.fail("must not provision")

    monkeypatch.setattr(impl, "_ensure_protocol", no_provision)
    monkeypatch.setattr(impl, "download_hf_snapshot", no_provision)
    monkeypatch.setattr(bridge, "attach_managed_backend", no_provision)
    monkeypatch.setattr(impl.sys, "platform", "win32")
    module = impl.WorldPhyRewardModule({"models_dir": str(tmp_path)})
    module.on_mount()
    module.setup()
    assert not module._ml_available
    assert module.process(_sample(tmp_path)).quality_metrics is None

    monkeypatch.setattr(impl.sys, "platform", "linux")
    test_module = impl.WorldPhyRewardModule({"test_mode": True})
    test_module.on_mount()
    test_module.setup()
    assert not test_module._ml_available


def test_pinned_protocol_download_is_verified_and_cached(tmp_path, monkeypatch):
    import ayase.modules.worldphy_reward as impl

    content = b"VALUE = 42\n"
    monkeypatch.setattr(impl, "SOURCE_MODULE", "_worldphy_test_fixture")
    monkeypatch.setattr(impl, "SOURCE_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.setitem(sys.modules, impl.SOURCE_MODULE, None)
    calls = []

    def download(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(content)

    monkeypatch.setattr(impl.urllib.request, "urlopen", download)
    assert impl._ensure_protocol(tmp_path, True).VALUE == 42
    assert impl._ensure_protocol(tmp_path, False).VALUE == 42
    assert calls == [(impl.SOURCE_URL, 30)]
    path = tmp_path / ".ayase" / "sources" / "worldphy_reward" / f"{impl.SOURCE_MODULE}.py"
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        impl._ensure_protocol(tmp_path, False)


def test_setup_uses_exact_official_engine_and_sampling_settings(tmp_path, monkeypatch):
    import ayase.modules.worldphy_reward as impl

    calls = []
    monkeypatch.setattr(impl.sys, "platform", "linux")
    monkeypatch.setattr(impl.WorldPhyRewardModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2, is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)

    def llm(**kwargs):
        calls.append(("llm", kwargs))
        return "engine"

    def params(**kwargs):
        calls.append(("params", kwargs))
        return "params"

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm, SamplingParams=params))
    processor = type("RubricOpeningBiasProcessor", (), {})
    protocol = SimpleNamespace(
        PROTOCOL=_settings(), RubricOpeningBiasProcessor=processor,
        EXTRA_KEY="rubric_opening_cons_bias", OPENING_BIAS={"cons_bias": {"R1": -0.1875}},
    )
    monkeypatch.setattr(impl, "_ensure_protocol", lambda root, auto: protocol)

    def snapshot(*args, **kwargs):
        calls.append(("snapshot", args, kwargs))
        return tmp_path / "checkpoint"

    monkeypatch.setattr(impl, "download_hf_snapshot", snapshot)
    module = impl.WorldPhyRewardModule({"models_dir": str(tmp_path)})
    module.setup()
    assert module._ml_available
    assert calls[0] == ("snapshot", (impl.MODEL_ID, str(tmp_path)), {"revision": impl.MODEL_REVISION})
    engine, sampling = calls[1][1], calls[2][1]
    assert engine["tensor_parallel_size"] == 2
    assert engine["dtype"] == "bfloat16"
    assert engine["max_model_len"] == 24576
    assert engine["logits_processors"] == [processor]
    assert engine["attention_config"] == {"backend": "FLASH_ATTN", "flash_attn_version": 2}
    assert engine["limit_mm_per_prompt"]["video"]["num_frames"] == 128
    assert sampling["extra_args"] == {"rubric_opening_cons_bias": {"R1": -0.1875}}
    assert sampling["seed"] == 20261011 and sampling["temperature"] == 0.0
    assert sampling["max_tokens"] == 1024 and sampling["logprobs"] == 20


def test_no_cuda_or_wrong_parallel_size_skips_before_download(tmp_path, monkeypatch):
    import ayase.modules.worldphy_reward as impl

    monkeypatch.setattr(impl.sys, "platform", "linux")
    monkeypatch.setattr(impl.WorldPhyRewardModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    monkeypatch.setattr(impl, "_ensure_protocol", lambda *_: pytest.fail("unexpected download"))
    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0, is_available=lambda: False)),
    )
    module = impl.WorldPhyRewardModule({"models_dir": str(tmp_path)})
    module.setup()
    assert module._backend == "unavailable" and not module._ml_available
    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2, is_available=lambda: True)),
    )
    module = impl.WorldPhyRewardModule({"tensor_parallel_size": 1})
    module.setup()
    assert module._backend == "unavailable" and not module._ml_available


def test_process_uses_conditioning_video_caption_and_writes_all_axes(tmp_path):
    calls = []
    module = _ready_module(_prediction(), calls)
    sample = _sample(tmp_path)
    assert module.process(sample) is sample
    assert calls[0] == (
        "media", (sample.reference_path, sample.path),
        {"fps": 5.0, "max_frames": 128, "video_pixels": 307200, "image_pixels": 307200},
    )
    request = calls[1][1][0]
    assert request["prompt"] == "image + video + move the object"
    assert request["multi_modal_data"]["image"] == "image-data"
    assert request["multi_modal_data"]["video"] == [(["frame1", "frame2"], {"duration": 2.0})]
    assert request["mm_processor_kwargs"] == {"do_sample_frames": False, "fps": 5.0}
    assert calls[1][2:] == ("sampling-params", {"use_tqdm": False})
    assert calls[2] == ("parse", "native response")
    metrics = sample.quality_metrics
    assert [getattr(metrics, name) for name in (
        "worldphy_eic", "worldphy_gmp", "worldphy_cjc", "worldphy_penetration",
        "worldphy_cic", "worldphy_smd", "worldphy_if",
    )] == [1, 0, 1, 1, 0, 1, 1]
    assert metrics.worldphy_overall == pytest.approx(5 / 7)
    assert metrics.metric_backends[module.name] == "test:official-protocol"
    assert sample.metadata[module.name]["reasons"]["R7"] == "reason 7"


def test_caption_sidecar_and_missing_inputs(tmp_path):
    calls = []
    module = _ready_module(_prediction(), calls)
    sample = _sample(tmp_path, caption=None)
    assert module.process(sample).quality_metrics is None
    assert not calls
    sample.path.with_suffix(".txt").write_text(" sidecar instruction ", encoding="utf-8")
    module.process(sample)
    assert calls[1][1][0]["prompt"] == "image + video + sidecar instruction"
    calls.clear()
    assert module.process(_sample(tmp_path, reference=False)).quality_metrics is None
    assert module.process(_sample(tmp_path, video=False)).quality_metrics is None
    assert not calls


@pytest.mark.parametrize("prediction", [ValueError("malformed"), _prediction((1, 1, 1, 1, 1, 1, True)), {}])
def test_invalid_predictions_do_not_write_partial_metrics(tmp_path, prediction):
    module = _ready_module(prediction, [])
    sample = _sample(tmp_path)
    assert module.process(sample) is sample
    assert sample.quality_metrics is None
    assert module.name not in sample.metadata
