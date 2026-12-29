"""Offline weight ownership across pipeline runs."""

import gc
import os
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

import ayase
from ayase import AyasePipeline, runtime
from ayase.config import AyaseConfig
from ayase.models import Sample
from ayase.modules.basic import BasicQualityModule


def pool_type():
    cls = getattr(runtime, "ModelWeightPool", None)
    assert cls is not None, "F1 contract: runtime.ModelWeightPool missing"
    assert getattr(ayase, "ModelWeightPool", None) is cls
    return cls


def fingerprint():
    fn = getattr(runtime, "local_model_fingerprint", None)
    assert callable(fn), "F1 contract: local_model_fingerprint missing"
    return fn


class Weight:
    def to(self, device):
        return self

    def eval(self):
        return self


def checkpoint(root):
    folder = root / "model"
    folder.mkdir()
    (folder / "weights.bin").write_bytes(b"v1")
    (folder / "config.json").write_text("{}")
    return folder


def instrument_weights(monkeypatch, path):
    builds = []

    def build(*args, **kwargs):
        weight = Weight()
        builds.append(weakref.ref(weight))
        return weight

    processor = SimpleNamespace(from_pretrained=lambda *args, **kw: object())
    fake = SimpleNamespace(CLIPModel=Weight, CLIPProcessor=processor)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(runtime, "from_pretrained_with_attention", build)

    def process(self, sample):
        runtime.shared_hf_clip_resource(self, str(path), self.config["device"])
        sample.metadata["loaded"] = True
        return sample

    monkeypatch.setattr(BasicQualityModule, "process", process)
    return builds


def weight_runner(**kwargs):
    config = AyaseConfig()
    config.general.device = "cpu"
    return AyasePipeline(modules=["basic_quality"], config=config, **kwargs)


def run_once(app, root):
    sample = Sample(path=root / "input.png", is_video=False)
    results = app.run(root, samples=[sample])
    assert len(results) == 1 and sample.metadata.get("loaded")


@pytest.mark.parametrize("local", [False, True])
def test_warm_and_release(monkeypatch, tmp_path, local):
    cls = pool_type()
    path = checkpoint(tmp_path) if local else "offline/clip"
    builds = instrument_weights(monkeypatch, path)
    app = weight_runner(reuse_model_weights=True)
    assert isinstance(app._weight_pool, cls)
    for _ in range(2):
        run_once(app, tmp_path)
        assert len(builds) == len(app._weight_pool) == 1 and builds[0]() is not None
    app.release_model_weights()
    gc.collect()
    assert builds[0]() is None and len(app._weight_pool) == 0
    run_once(app, tmp_path)
    assert len(builds) == 2 and builds[1]() is not None


@pytest.mark.parametrize("filename,hashed", [
    ("weights.bin", False), ("config.json", False), ("weights.bin", True),
])
def test_replace_local_version(monkeypatch, tmp_path, filename, hashed):
    fp = fingerprint()
    folder = checkpoint(tmp_path)
    file = folder / filename
    builds = instrument_weights(monkeypatch, folder)
    app = weight_runner(reuse_model_weights=True)
    app.pipeline.modules[0].config["content_hash_keys"] = hashed
    run_once(app, tmp_path)
    assert builds[0]() is not None
    old = fp(folder, content_hash=hashed)
    fast = fp(folder)
    stat = file.stat()
    if hashed:
        file.write_bytes(b"v2")
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert fp(folder) == fast
    else:
        file.write_bytes(b'{"new":true}')
    assert fp(folder, content_hash=hashed) != old
    run_once(app, tmp_path)
    gc.collect()
    assert len(builds) == 2 and builds[0]() is None and builds[1]() is not None
    assert len(app._weight_pool) == 1


def test_recursive_fingerprint_and_missing_file(tmp_path):
    fp = fingerprint()
    root = checkpoint(tmp_path)
    nested = root / "tokenizer"
    nested.mkdir()
    file = nested / "vocab.txt"
    assert fp(file) != fp(file)
    file.write_text("abc")
    before = fp(root)
    assert isinstance(before, tuple) and before == fp(str(root))
    (nested / "download.part").write_text("pending")
    assert before == fp(root)
    file.write_text("abcd")
    assert before != fp(root)


@pytest.mark.parametrize("option,value", [
    ("device", "cpu:1"), ("revision", "other"), ("attention_backend", "eager"),
    ("dtype", "float16"), ("amp_enabled", False),
])
def test_explicit_pool_partitions_loading_policy(monkeypatch, tmp_path, option, value):
    pool = pool_type()()
    builds = instrument_weights(monkeypatch, checkpoint(tmp_path))
    base = dict(device="cpu", revision="main", attention_backend="auto",
                dtype="float32", amp_enabled=True)
    for override in ({}, {option: value}, {}):
        app = weight_runner(weight_pool=pool, reuse_model_weights=False)
        assert app._weight_pool is pool
        app.pipeline.modules[0].config.update({**base, **override})
        run_once(app, tmp_path)
    assert len(pool) == len(builds) == 2 and all(ref() is not None for ref in builds)


def test_retired_version_survives_only_while_owned(tmp_path):
    pool = pool_type()()
    fp = fingerprint()
    file = checkpoint(tmp_path) / "weights.bin"
    identity = ("clip", str(file))
    first = (*identity, fp(file))
    ready, resume = Event(), Event()
    refs = []

    def load():
        model = Weight()
        model.data = file.read_bytes()
        refs.append(weakref.ref(model))
        return model

    def reader():
        with pool.acquire_run():
            model = pool.get_or_load(first, load, identity_key=identity)
            del model  # The pool must keep v1 alive even without an external reference.
            ready.set()
            assert resume.wait(10)
            assert refs[0]().data == b"v1" and pool.contains(first)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(reader)
        try:
            assert ready.wait(5)
            file.write_bytes(b"version two")
            second = (*identity, fp(file))
            with pool.acquire_run():
                new = pool.get_or_load(second, load, identity_key=identity)
                assert new.data == b"version two"
                assert pool.get_or_load(second, load, identity_key=identity) is new
            gc.collect()
            assert len(pool) == 2 and refs[0]() is not None
        finally:
            resume.set()
        future.result(timeout=5)
    gc.collect()
    assert not pool.contains(first) and refs[0]() is None
    assert pool.contains(second) and len(refs) == 2


def test_weight_run_and_sample_lifetimes(monkeypatch, tmp_path):
    pool = pool_type()()
    seen = []

    def process(self, sample):
        row = []
        for fetch in (runtime.shared_model_weights, runtime.shared_runtime_resource,
                      runtime.shared_runtime_value):
            item = fetch(self, ("probe",), object)
            assert fetch(self, ("probe",), object) is item
            row.append(item)
        seen.append(row)
        return sample

    monkeypatch.setattr(BasicQualityModule, "process", process)
    app = weight_runner(weight_pool=pool)
    for _ in range(2):
        inputs = [Sample(path=tmp_path / f"{i}.png", is_video=False) for i in range(2)]
        app.run(tmp_path, samples=inputs)
        assert not app.pipeline._runtime_resource_cache
        assert not app.pipeline._runtime_value_cache
    assert len(seen) == 4
    assert [len(set(column)) for column in zip(*seen)] == [1, 2, 4]
    assert seen[0][1] is seen[1][1] and seen[2][1] is seen[3][1]


def test_release_during_run_reloads_same_key():
    pool = pool_type()()
    ready, resume = Event(), Event()
    refs = []

    def reader():
        with pool.acquire_run():
            refs.append(weakref.ref(pool.get_or_load("clip", Weight)))
            ready.set()
            assert resume.wait(10)
            assert refs[0]() is not None

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(reader)
        try:
            assert ready.wait(5)
            pool.release()
            with pool.acquire_run():
                fresh = pool.get_or_load("clip", Weight)
                assert fresh is not refs[0]()
                resume.set()
                future.result(timeout=5)
                assert pool.active_owners("clip") == 1
        finally:
            resume.set()
    gc.collect()
    assert refs[0]() is None
    assert len(pool) == 1 and pool.get_or_load("clip", Weight) is fresh
