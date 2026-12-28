"""Cohort integrity across checkpoints, repeated inputs and recovery."""

import json
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from ayase.models import Sample
from ayase.modules.fvd import FVDModule
from ayase.modules.generative_distribution_metrics import (
    GenerativeDistributionCompatModule,
    GenerativeDistributionModule,
)
from ayase.modules.jedi import OfficialJEDiModule
from ayase.modules.mmd_selfsplit import JEDiCompatModule, JEDiModule
from ayase.pipeline import Pipeline, PipelineModule

V = np.random.default_rng(411).normal(size=(16, 4))
V[8:] += 3
V[4:8, 0] += 1
MODULES = [JEDiModule, JEDiCompatModule, FVDModule]
IDS = list(range(16))


@pytest.fixture(autouse=True)
def offline():
    PipelineModule.set_test_mode(True)


@pytest.fixture
def paths(tmp_path):
    files = [tmp_path / f"{i + 1:04}-test.mp4" for i in range(32)]
    for path in files:
        path.touch()
    return files


def rows(paths, ids=IDS):
    return [Sample(path=paths[i], is_video=True, reference_path=paths[i + 16]) for i in ids]


def pipeline(*modules):
    return Pipeline(list(modules), allow_provenance=("adapted", "own"))


def fixed(cls, paths, cache=True):
    def vector(path):
        i = paths.index(path)
        return V[i] if i < 16 else V[i - 16] * 0.4

    module = cls({"cache_enabled": cache})
    module._ml_available = True
    if cls is FVDModule:
        module.extract_features = lambda s: vector(s.path)
        module.extract_reference_features = lambda s: vector(s.path)
        module._load_video_frames = lambda path, n: [path] * n
        module._extract_i3d_batch = lambda clips: [vector(c[0]) for c in clips]
    else:
        module._extract_features = lambda s: vector(s.path)
    return module


def checkpoint(p, inputs, state, batch):
    p.start()
    p.process_samples(inputs, batch_size=batch)
    p.save_state(state)
    p.stop()


def score(p):
    return p.stats.fvd if isinstance(p.modules[0], FVDModule) else p.stats.mmd_selfsplit


@pytest.mark.parametrize("batch", [1, 4, 32])
@pytest.mark.parametrize("prefix", [0, 1, 6, 8, 15, 16])
@pytest.mark.parametrize("cls", MODULES + [OfficialJEDiModule])
def test_resume(paths, tmp_path, batch, prefix, cls):
    payloads = []

    def make():
        if cls is OfficialJEDiModule:
            m = cls({"num_samples": 16})
            m._ml_available = True
            m._backend = "videojedi_isolated"
            m._invoke_worker = lambda data: payloads.append(data) or {"jedi_score": 0.375}
            return pipeline(m)
        return pipeline(fixed(cls, paths))

    state = tmp_path / "state.json"
    clean = make()
    clean.start()
    clean.process_samples(rows(paths), batch_size=batch)
    clean.stop()
    checkpoint(make(), rows(paths)[:prefix], state, batch)
    payloads.clear()
    p = make()
    p.load_state(state)
    assert len(p.results) == prefix
    p.start()
    p.process_samples(rows(paths), batch_size=batch)
    p.stop()
    p.stop()
    assert p.get_run_status()["complete"]
    assert p.stats.total_samples == 16
    if cls is OfficialJEDiModule:
        assert len(payloads) == 1
        assert payloads[0]["num_samples"] == 16
        assert list(map(Path, payloads[0]["generated_paths"])) == paths[:16]
        assert list(map(Path, payloads[0]["reference_paths"])) == paths[16:]
        assert p.stats.jedi_generated_count == p.stats.jedi_reference_count == 16
    else:
        assert score(p) == score(clean) is not None
        if cls is not FVDModule:
            assert score(p) == pytest.approx(0.612289, abs=1e-6)


@pytest.mark.parametrize("cls", MODULES)
@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("batch", [1, 4, 32])
@pytest.mark.parametrize("case", ["unique", "adjacent", "trailing", "conflict"])
def test_duplicates(paths, cls, cache, batch, case):
    ids = {
        "unique": IDS,
        "adjacent": [0] + IDS[:8] + [7] + IDS[8:],
        "trailing": IDS + [0, 7],
        "conflict": IDS + [0],
    }[case]
    inputs = rows(paths, ids)
    m = fixed(cls, paths, cache)
    p = pipeline(m)
    p.start()
    try:
        if case == "conflict":
            inputs[-1].reference_path = paths[19]
            with pytest.raises(ValueError, match="Conflicting inputs for accumulated path"):
                p.process_samples(inputs, batch_size=batch)
            return
        assert len(p.process_samples(inputs, batch_size=batch)) == len(ids)
        assert len(m._feature_cache) == 16
        if cls is FVDModule:
            assert len(m._reference_cache) == 16
        if case != "unique":
            assert p.get_run_status()["duplicate_inputs"] == 2
    finally:
        p.stop()
    assert score(p) == pytest.approx(7.851143 if cls is FVDModule else 0.612289, abs=1e-6)


@pytest.mark.parametrize("cls", MODULES)
@pytest.mark.parametrize("legacy", [False, True])
def test_tail(paths, tmp_path, cls, legacy):
    state = tmp_path / "state.json"
    checkpoint(pipeline(fixed(cls, paths)), rows(paths)[:6], state, 4)
    if legacy:
        data = json.loads(state.read_text())
        data.pop("schema_version", None)
        data.pop("cohort", None)
        state.write_text(json.dumps(data))
    p = pipeline(fixed(cls, paths))
    p.load_state(state)
    p.start()
    p.process_samples(rows(paths)[6:])
    p.stop()
    assert not p.get_run_status()["complete"]
    assert score(p) is None
    p.load_state(state)
    p.start()
    p.process_samples(rows(paths))
    p.stop()
    assert p.get_run_status()["complete"]
    assert score(p) is not None


@pytest.mark.parametrize("kind", ["video", "images", "lpips", "mixed"])
def test_cohort(tmp_path, paths, kind):
    from ayase.modules.chd import CHDModule
    from ayase.modules.face_cross_similarity import FaceCrossSimilarityModule
    from ayase.modules.image_lpips import ImageLPIPSModule
    from ayase.modules.palate import PALATEModule
    from ayase.modules.t2v_compbench import T2VCompBenchOfficialModule

    pairs = []
    images = [tmp_path / f"{i}.png" for i in range(8)]
    for i, path in enumerate(images):
        Image.new("RGB", (128, 128), (i * 30, 0, 0)).save(path)

    def inputs():
        if kind == "video":
            return rows(paths)[:8]
        return [
            Sample(
                path=path,
                is_video=False,
                reference_path=images[-1]
                if kind == "lpips" or (kind == "mixed" and i < 4)
                else None,
            )
            for i, path in enumerate(images)
        ]

    def make():
        if kind == "video":
            face = FaceCrossSimilarityModule()
            face._backend = "fixed_vectors"
            face._load_frames = lambda s: [paths.index(s.path)]
            face._extract_embeddings = lambda i: [np.array([i, 1.0], dtype=np.float32)]
            return pipeline(
                T2VCompBenchOfficialModule({"categories": ["spatial_relationships"]}), face
            )
        if kind == "images":
            return pipeline(CHDModule(), PALATEModule())
        lp = ImageLPIPSModule({"resize": 16})
        lp._ml_available = True
        lp._compute_distance = lambda *args: None
        lp._compute_distances_batched = lambda items: pairs.extend(items) or []
        return pipeline(lp)

    state = tmp_path / "state.json"
    checkpoint(make(), inputs()[:3], state, 1)
    pairs.clear()
    p = make()
    p.load_state(state)
    p.start()
    p.process_samples(inputs(), batch_size=4)
    try:
        if kind == "video":
            assert sorted(p.modules[0]._samples["spatial_relationships"]) == list(range(1, 9))
            assert len(p.modules[1]._embeddings_cache) == 8
        elif kind == "images":
            for m in p.modules:
                assert m._generated_paths == images and not m._invalid_generated
        else:
            assert len(p.modules[0]._tensor_cache) == 8
    finally:
        p.stop()
    if kind == "video":
        matrix = np.asarray(p.stats.face_similarity_matrix)
        assert matrix.shape == (8, 8)
        values = [s.quality_metrics.face_cross_similarity for s in p.results.values()]
        assert len(values) == 8
        np.testing.assert_allclose(values, (matrix.sum(axis=1) - 1) / 7, atol=1e-6)
        assert np.mean(values) == pytest.approx(p.stats.avg_face_cross_similarity)
    elif kind == "lpips":
        assert sorted(pairs) == list(combinations(range(8), 2))
    elif kind == "mixed":
        assert set(combinations(range(4), 2)) <= set(pairs)
        assert all((a < 4) == (b < 4) for a, b in pairs)


@pytest.mark.parametrize(
    "classes",
    [
        (JEDiModule, JEDiCompatModule),
        (GenerativeDistributionModule, GenerativeDistributionCompatModule),
    ],
)
def test_collisions(classes):
    with pytest.raises(ValueError, match="dataset"):
        pipeline(*(c() for c in classes)).start()


def test_manifest(tmp_path, paths):
    state = tmp_path / "checkpoint.json"
    p = pipeline(fixed(JEDiModule, paths))
    p.start()
    batches = p.iter_processed_batches(rows(paths), batch_size=4)
    next(batches)
    p.save_state(state)
    data = json.loads(state.read_text())
    assert data["schema_version"] == 1
    assert data["cohort"]["paths"] == list(map(str, paths[:16]))
    assert data["cohort"]["processed"] == list(range(4))
    assert not data["complete"]
    assert data["pipeline_fingerprint"]["modules"][0]["config"]
    assert data["cache_manifest"][str(paths[0])]["reference"]
    with patch("os.replace", side_effect=OSError("interrupted")) as replace:
        p.save_state(state)
        replace.assert_called_once()
    assert json.loads(state.read_text()) == data
    list(batches)
    p.stop()
    p.save_state(state)
    assert json.loads(state.read_text())["complete"]


def test_recover(tmp_path, paths):
    from typer.testing import CliRunner
    from ayase._reporting import CheckpointJournal
    from ayase.cli import app

    output = tmp_path / "report.json"
    p = pipeline(fixed(JEDiModule, paths))
    journal = CheckpointJournal(p, output)
    p.start()
    p.process_samples(rows(paths)[:10])
    p.stop()
    assert p.stats.mmd_selfsplit is not None
    journal(p, 10)
    result = CliRunner().invoke(app, ["recover", str(journal.path), "-o", str(output)])
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text())
    assert report["stats"]["total_samples"] == 10
    assert not report["run_status"]["complete"]
    assert report["stats"].get("mmd_selfsplit") is None


def test_packaged_cohort_policies():
    from ayase.base_modules import BatchMetricModule
    from ayase.pipeline import load_module_index, ModuleRegistry

    for name, metadata in load_module_index().items():
        if not metadata.get("dataset_output_fields"):
            continue
        cls = ModuleRegistry.get_module(name)
        assert cls is not None, name
        if issubclass(cls, BatchMetricModule):
            assert cls.cohort_policy == "replay", name
        else:
            assert cls.cohort_policy in {"replay", "rows"}, name


def test_repeated_load_during_run_and_mixed_profile(tmp_path, paths):
    p = pipeline(fixed(FVDModule, paths), fixed(JEDiModule, paths))
    state = tmp_path / "state.json"
    p.start()
    p.process_samples(rows(paths)[:6])
    p.save_state(state)
    p.load_state(state)
    p.load_state(state)
    p.start()
    p.process_samples(rows(paths))
    assert [len(m._feature_cache) for m in p.modules] == [16, 16]
    p.stop()
    assert p.stats.fvd == pytest.approx(7.851143, abs=1e-6)
    assert p.stats.mmd_selfsplit == pytest.approx(0.612289, abs=1e-6)


def test_staged_tail_and_reordered_replay(tmp_path, paths):
    def make():
        return Pipeline(
            [fixed(FVDModule, paths, False)],
            execution_mode="staged",
            allow_provenance=("adapted", "own"),
        )

    state = tmp_path / "state.json"
    checkpoint(make(), rows(paths)[:6], state, 4)
    for ids in (IDS[6:], IDS[::-1], IDS + [7]):
        p = make()
        p.load_state(state)
        p.start()
        assert p.effective_execution_mode == "staged"
        p.process_samples(rows(paths, ids), batch_size=4)
        p.stop()
        if ids == IDS + [7]:
            assert p.stats.fvd == pytest.approx(7.851143, abs=1e-6)
            assert p.get_run_status()["duplicate_inputs"] == 1
        else:
            assert p.stats.fvd is None
            assert not p.get_run_status()["complete"]


def test_row_finalizer_accepts_tail(tmp_path, paths):
    from ayase.modules.geneval2 import GenEval2Module

    state = tmp_path / "state.json"
    checkpoint(pipeline(GenEval2Module()), rows(paths)[:6], state, 4)
    module = GenEval2Module()
    seen = []
    module.post_process = lambda samples: seen.extend(s.path for s in samples)
    p = pipeline(module)
    p.load_state(state)
    p.start()
    assert len(p.results) == 6
    p.process_samples(rows(paths)[6:])
    p.stop()
    assert seen == paths[:16]


def test_mutated_caption_on_same_object(paths):
    from ayase.models import CaptionMetadata

    p = pipeline(fixed(JEDiModule, paths, False))
    sample = rows(paths)[0]
    p.start()
    p.process_sample(sample)
    sample.caption = CaptionMetadata(text="changed", length=7)
    with pytest.raises(ValueError, match="Conflicting inputs for accumulated path"):
        p.process_sample(sample)
    p.stop()


@pytest.mark.parametrize("refs, expected", [(0, 0), (1, 1), (16, 5)])
def test_jedi_limit_and_unique_references(paths, refs, expected):
    m = OfficialJEDiModule({"num_samples": 5})
    m._ml_available = True
    m._backend = "videojedi_isolated"
    payloads = []
    m._invoke_worker = lambda data: payloads.append(data) or {"jedi_score": 0.375}
    inputs = rows(paths, IDS + [0])
    for i, sample in enumerate(inputs):
        sample.reference_path = paths[16 + i % refs] if refs else None
    p = pipeline(m)
    p.start()
    p.process_samples(inputs, batch_size=32)
    p.stop()
    if expected:
        assert len(payloads) == 1
        assert payloads[0]["num_samples"] == expected
        for key in ("generated_paths", "reference_paths"):
            assert len(set(payloads[0][key])) == expected
    else:
        assert not payloads and p.stats.jedi_score is None


def test_audio_pair_names_survive_until_reduction(tmp_path, paths):
    from ayase.modules.audio_kl import AudioKLModule

    def make():
        module = AudioKLModule()
        module.extract_features = lambda s: np.array([1.0, 0.0])
        module.extract_reference_features = lambda s: np.array([0.0, 1.0])
        return pipeline(module)

    samples = [Sample(path=p, reference_path=p, is_video=True) for p in paths[:4]]
    state = tmp_path / "state.json"
    checkpoint(make(), samples[:2], state, 1)
    resumed = make()
    resumed.load_state(state)
    resumed.start()
    resumed.process_samples(samples)
    resumed.stop()
    ref = np.array([1.0, np.e]) / (1.0 + np.e)
    expected = ref @ np.log((ref + 1e-6) / ref[::-1])
    assert resumed.stats.audio_kl == pytest.approx(expected)
    assert not resumed.modules[0]._feature_names


def test_uncached_input_count_and_relative_accumulator(paths, monkeypatch):
    from ayase.modules.basic import BasicQualityModule

    independent = BasicQualityModule({"cache_enabled": False})
    independent.process = lambda s: s
    p = Pipeline([independent])
    p.start()
    p.process_samples(rows(paths, [0, 0]), batch_size=2)
    p.stop()
    assert p.get_run_status()["duplicate_inputs"] == 1

    monkeypatch.chdir(paths[0].parent)
    module = fixed(JEDiModule, paths, cache=False)
    module._extract_features = lambda s: V[0]
    p = pipeline(module)
    p.start()
    items = rows(paths, [0, 0])
    items[0].path = Path(paths[0].name)
    p.process_samples(items, batch_size=2)
    assert len(module._feature_cache) == 1
    assert list(p.results) == [paths[0].name]
    assert items[1].path == paths[0]
    assert p.get_run_status()["duplicate_inputs"] == 1
    p.stop()


def test_extra_cohort_state_is_reset():
    from ayase.modules.chd import CHDModule
    from ayase.modules.divid import DiVidModule
    from ayase.modules.fad import FADModule
    from ayase.modules.fvmd import FVMDModule
    from ayase.modules.palate import PALATEModule
    from ayase.modules.rediverse_collapse import ReDiverseCollapseModule
    from ayase.modules.vendi import VendiModule
    from ayase.modules.world_embedding_bench import WorldEmbeddingBenchModule

    for module in (CHDModule(), PALATEModule()):
        module._generated_paths.append(Path("a"))
        module._invalid_generated = True
        module.last_metadata = {"old": True}
        module.reset_cohort()
        assert not (module._generated_paths or module._invalid_generated or module.last_metadata)
    for cls, flag in (
        (FADModule, "_processed_count"), (FVMDModule, "_processed_count"),
        (VendiModule, "_processed_count"), (DiVidModule, "_published"),
        (WorldEmbeddingBenchModule, "_published"), (ReDiverseCollapseModule, "_attempted"),
    ):
        module = cls()
        module._feature_cache.append(1)
        module._reference_cache.append(1)
        setattr(module, flag, 1)
        module.reset_cohort()
        assert not (module._feature_cache or module._reference_cache or getattr(module, flag))
