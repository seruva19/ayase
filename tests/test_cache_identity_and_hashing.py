"""Result and media cache identity across execution modes and checkpoints."""

import json
import os

import pytest
from PIL import Image

from ayase.models import CaptionMetadata, QualityMetrics, Sample
from ayase.modules.basic import BasicQualityModule
from ayase.pipeline import Pipeline, PipelineModule
from ayase.runtime import content_digest, media_state_key, pipeline_context


@pytest.fixture(autouse=True)
def offline():
    previous = PipelineModule._global_test_mode
    PipelineModule.set_test_mode(True)
    yield
    PipelineModule.set_test_mode(previous)


@pytest.fixture(params=["sample_first", "staged"])
def mode(request):
    return request.param


@pytest.fixture(params=[1, 2])
def size(request):
    return request.param


def row(path, **kwargs):
    return Sample(path=path, is_video=False, **kwargs)


def replace(path, value):
    old = path.stat()
    Image.new("RGB", (32, 32), (value,) * 3).save(path)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (old.st_size, old.st_mtime_ns)


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "input.bmp"
    Image.new("RGB", (32, 32), (20,) * 3).save(path)
    return path


class Probe(PipelineModule):
    name = "cache_identity_probe"
    stage_safe = True

    def __init__(self, strict=True):
        super().__init__({"cache_enabled": True, "content_hash_keys": strict})
        self.calls = 0

    def process(self, sample):
        self.calls += 1
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.brightness = sample.quality_metrics.motion_score or self.calls
        sample.metadata["computed"] = True
        return sample


def test_overwrite(media, tmp_path, mode, size):
    def make():
        return Pipeline([BasicQualityModule({"content_hash_keys": True})], execution_mode=mode)

    p = make()
    p.start()
    first = p.process_samples([row(media)], batch_size=size)[0]
    assert first.quality_metrics.brightness == pytest.approx(20)
    p.save_state(tmp_path / "state.json")
    replace(media, 210)
    same_run = p.process_samples([row(media)], batch_size=size)[0]
    p.stop()
    restored = make()
    restored.load_state(tmp_path / "state.json")
    restored.start()
    after = restored.process_samples([row(media)], batch_size=size)[0]
    restored.stop()
    assert same_run is not first
    assert [s.quality_metrics.brightness for s in (same_run, after)] == pytest.approx([210, 210])


def test_large_middle(tmp_path):
    path = tmp_path / "large.bmp"
    Image.new("RGB", (1800, 1800)).save(path)
    old = path.stat()
    assert old.st_size > 8 * 1024**2
    probe = Probe()
    p = Pipeline([probe])
    p.start()
    with pipeline_context(p):
        p.process_sample(row(path))
        digest, key = content_digest(path), media_state_key(path)
        assert not p.load_representative_frame(path).any()
        with path.open("r+b") as stream:
            stream.seek(old.st_size // 2)
            stream.write(b"\xff" * 24)
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert digest != content_digest(path)
        assert key != media_state_key(path)
        assert p.load_representative_frame(path).any()
        p.process_sample(row(path))
        assert probe.calls == 2
    p.stop()


@pytest.mark.parametrize("field", [
    "reference_path", "reference_mask_path", "style_reference_path", "source_video", "source_file"
])
def test_conditions(media, tmp_path, field):
    other = tmp_path / "other.bmp"
    other.write_bytes(media.read_bytes())
    probe = Probe()
    p = Pipeline([probe])
    p.start()

    def process(path, text):
        caption = CaptionMetadata(text=text, length=len(text))
        sample = row(media, caption=caption)
        if field == "source_file":
            caption.source_file = path
        else:
            setattr(sample, field, path)
        p.process_sample(sample)

    process(media, "a")
    process(other, "a")
    process(other, "b")
    assert probe.calls == 3
    replace(other, 210)
    process(other, "b")
    assert probe.calls == 4
    p.stop()


def test_input_metrics_and_resume(media, tmp_path, mode, size):
    def source(score):
        return row(media, quality_metrics=QualityMetrics(motion_score=score))

    probe = Probe()
    p = Pipeline([probe], execution_mode=mode)
    p.start()
    a, b = p.process_samples([source(3), source(3)], batch_size=size)
    assert a is b and probe.calls == 1
    assert a.quality_metrics.brightness == 3
    p.save_state(tmp_path / "state.json")
    assert p.process_samples([source(17)], batch_size=size)[0].quality_metrics.brightness == 17
    p.stop()
    resumed = Probe()
    p = Pipeline([resumed], execution_mode=mode)
    p.load_state(tmp_path / "state.json")
    p.start()
    c, d = p.process_samples([source(3), source(17)], batch_size=size)
    assert [c.quality_metrics.brightness, d.quality_metrics.brightness] == [3, 17]
    assert resumed.calls == 1
    p.stop()


class Writer(Probe):
    name = "cache_identity_writer"

    def process(self, sample):
        super().process(sample)
        target = sample.reference_path or sample.path
        with Image.open(target) as image:
            sample.quality_metrics.brightness = image.getpixel((0, 0))[0]
        if self.calls == 1:
            replace(target, 210)
        return sample


@pytest.mark.parametrize("reference", [True, False])
def test_change_during_processing(media, tmp_path, mode, size, reference, caplog):
    ref = tmp_path / "ref.bmp" if reference else None
    if ref:
        ref.write_bytes(media.read_bytes())
    probe = Writer()
    p = Pipeline([probe], execution_mode=mode)
    p.start()

    def run():
        return p.process_samples([row(media, reference_path=ref)], batch_size=size)[0]

    assert run().quality_metrics.brightness == 20
    state = tmp_path / "state.json"
    p.save_state(state)
    assert not json.loads(state.read_text())["results"]
    assert str(media) in caplog.text
    assert run().quality_metrics.brightness == 210
    assert probe.calls == 2
    p.stop()


def test_versions_and_cache_domains(media):
    from ayase.runtime import clip_image_features_cache_key, shared_model_weights

    probe = Probe()
    p = Pipeline([probe])
    p.start()
    with pipeline_context(p):
        key = media_state_key(media)
        weights = shared_model_weights(probe, ("model",), object)
        feature = clip_image_features_cache_key(("model",), "cpu", key)
        assert p.get_runtime_value(feature, object) is not weights
        p.process_sample(row(media, input_version="a"))
        p.process_sample(row(media, input_version="b"))
        assert probe.calls == 2
        assert media_state_key(media) == key
        assert shared_model_weights(probe, ("model",), object) is weights
        probe.config["model_revision"] = "next"
        assert shared_model_weights(probe, ("model",), object) is not weights
        p.process_sample(row(media, input_version="b"))
        assert probe.calls == 3
        replace(media, 210)
        assert clip_image_features_cache_key(("model",), "cpu", media_state_key(media)) != feature
    p.stop()


def test_fast_mode_and_policy_switch(media, tmp_path, monkeypatch):
    from ayase.config import AyaseConfig
    from ayase.runtime import runtime_module_config

    config = AyaseConfig()
    config.general.content_hash_keys = True
    assert runtime_module_config(config)["content_hash_keys"] is True
    probe = Probe(strict=False)
    p = Pipeline([probe])
    state = tmp_path / "fast.json"
    with monkeypatch.context() as patch:
        patch.setattr("ayase.runtime.content_digest", lambda path: pytest.fail("unexpected hash"))
        p.start()
        p.process_sample(row(media))
        p.process_sample(row(media))
        assert probe.calls == 1
        p.save_state(state)
        p.stop()
    assert json.loads(state.read_text())["results"]
    restored = Pipeline([Probe()])
    restored.load_state(state)
    assert not restored.results


def test_unverified_digest(media, monkeypatch):
    monkeypatch.setattr("ayase.runtime.content_digest", lambda path: None)
    probe = Probe()
    p = Pipeline([probe])
    p.start()
    p.process_sample(row(media))
    p.process_sample(row(media))
    assert probe.calls == 2
    p.stop()


def test_change_before_checkpoint(media, tmp_path):
    p = Pipeline([Probe()])
    p.start()
    p.process_sample(row(media))
    replace(media, 210)
    state = tmp_path / "state.json"
    p.save_state(state)
    data = json.loads(state.read_text())
    assert not data["results"]
    assert data["cohort"] == {"paths": [str(media)], "processed": []}
    p.stop()


def test_real_batch_invalidates_only_changed_row(media, tmp_path, mode, size):
    other = tmp_path / "second.bmp"
    other.write_bytes(media.read_bytes())
    probe = Probe()
    p = Pipeline([probe], execution_mode=mode)
    p.start()

    def run():
        return p.process_samples([row(media), row(other)], batch_size=size)

    a, b = run()
    assert p.effective_execution_mode == mode
    replace(other, 210)
    c, d = run()
    assert c is a and d is not b
    assert probe.calls == 3
    p.stop()


def test_ambiguous_version_and_missing_signature(media, tmp_path):
    probe = Probe()
    p = Pipeline([probe])
    p.start()
    for _ in range(2):
        p.process_sample(row(media, input_version=" "))
    assert probe.calls == 2
    p.process_sample(row(media))
    state = tmp_path / "state.json"
    p.save_state(state)
    p.stop()
    data = json.loads(state.read_text())
    del data["cache_signatures"]
    state.write_text(json.dumps(data))
    restored = Pipeline([Probe()])
    restored.load_state(state)
    assert not restored.results


@pytest.mark.parametrize("interrupt", ["fdopen", "dump"])
def test_interrupt_closes_checkpoint(tmp_path, monkeypatch, interrupt):
    from ayase import _state

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(os if interrupt == "fdopen" else _state.json, interrupt, stop)
    with pytest.raises(KeyboardInterrupt):
        Pipeline([]).save_state(tmp_path / "state.json")
    assert not list(tmp_path.iterdir())
