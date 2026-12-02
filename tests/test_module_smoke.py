import importlib
import pkgutil
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import ModuleRegistry, PipelineModule


@pytest.fixture(autouse=True)
def isolate_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def synthetic_image(tmp_path: Path) -> Path:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[16:48, 16:48] = (255, 255, 255)
    path = tmp_path / "sample.png"
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    path = tmp_path / "sample.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc")
    writer = cv2.VideoWriter(str(path), fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(10):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :] = (i * 20 % 255, i * 10 % 255, i * 5 % 255)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def synthetic_audio(tmp_path: Path) -> Path:
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(bytes(32000))
    return path


def _discover_module_names() -> list[str]:
    modules_pkg = importlib.import_module("ayase.modules")
    # Skip underscore-prefixed helper files (e.g. _reward_utils) — these are
    # shared utilities, not registered PipelineModules.
    return [
        name
        for _, name, _ in pkgutil.iter_modules(modules_pkg.__path__)
        if not name.startswith("_")
    ]


ModuleRegistry.discover_modules()
MODULE_NAMES = sorted(ModuleRegistry.list_modules(packaged_only=True))


def test_readiness_covers_all_modules() -> None:
    readiness = ModuleRegistry.readiness_report()
    for filename in _discover_module_names():
        assert filename in readiness
        assert readiness[filename]["status"] == "ready", readiness[filename]["error"]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_module_smoke(
    module_name: str,
    synthetic_image: Path,
    synthetic_video: Path,
    synthetic_audio: Path,
    tmp_path: Path,
) -> None:
    module_cls = ModuleRegistry.get_module(module_name)
    assert module_cls is not None
    assert module_cls.name == module_name
    assert isinstance(module_cls.description, str)
    assert isinstance(module_cls.default_config, dict)

    module = module_cls(config={"models_dir": str(tmp_path)})
    module.on_mount()

    image_sample = Sample(
        path=synthetic_image,
        is_video=False,
        quality_metrics=QualityMetrics())
    video_sample = Sample(
        path=synthetic_video,
        is_video=True,
        quality_metrics=QualityMetrics())
    reference_sample = Sample(
        path=synthetic_image,
        is_video=False,
        reference_path=synthetic_image,
        quality_metrics=QualityMetrics())
    audio_sample = Sample(
        path=synthetic_audio,
        is_video=False,
        quality_metrics=QualityMetrics())
    for sample in (image_sample, video_sample, reference_sample, audio_sample):
        assert module.process(sample) is sample
    if type(module).post_process is not PipelineModule.post_process:
        module.post_process([image_sample, video_sample, reference_sample, audio_sample])
