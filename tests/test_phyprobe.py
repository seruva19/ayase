"""Offline unit and contract tests for the PhyProbe module."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ayase.backend_dependencies import get_backend_dependency, managed_requirements
from ayase.in_memory import RgbVideoInput
from ayase.models import Sample, ValidationSeverity
from ayase.modules.phyprobe import (
    PE_CORE_REVISION,
    PERCEPTION_MODELS_REVISION,
    PHYPROBE_CODE_REVISION,
    PHYPROBE_HEAD_REVISION,
    PhyProbeModule,
    _resolve_precision,
    compute_phyprobe_frame_indices,
    inspect_video_sampling,
)
from ayase.pipeline import AyasePipeline, Pipeline
from ayase.sidecar import SidecarReader, SidecarRef
from tests.modules.conftest import _test_module_basics


def _write_video(path: Path, *, num_frames: int = 48, fps: float = 16.0, size=(64, 64), seed: int = 0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    rng = np.random.default_rng(seed)
    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), (i * 5 + seed * 17) % 256, dtype=np.uint8)
        x = (i * 2 + seed * 3) % max(1, size[0] - 8)
        frame[4:12, x : x + 8] = rng.integers(50, 220, size=(8, 8, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_phyprobe_basics_and_test_mode(tmp_path):
    _test_module_basics(PhyProbeModule, "phyprobe")
    assert PhyProbeModule.supports_in_memory_rgb is False

    sample = Sample(path=_write_video(tmp_path / "sample.mp4"), is_video=True)
    mod = PhyProbeModule()
    assert mod.test_mode is True
    mod.setup()
    assert mod._ml_available is False
    result = mod.process(sample)
    assert result is sample
    assert result.quality_metrics is None or result.quality_metrics.phyprobe_violation is None


def test_phyprobe_backend_dependency_contract():
    dep = get_backend_dependency("phyprobe")
    assert dep is not None
    assert dep.python_version == "3.11"
    assert dep.source_revision == PHYPROBE_CODE_REVISION
    assert any(PERCEPTION_MODELS_REVISION in item for item in dep.no_deps_requirements)
    assert any(PHYPROBE_CODE_REVISION in item for item in dep.no_deps_requirements)
    reqs = managed_requirements(dep)
    assert any(r.startswith("decord==") for r in reqs)
    assert any(r.startswith("einops==") for r in reqs)
    assert any(r.startswith("timm==") for r in reqs)


def test_compute_phyprobe_frame_indices_exact_upstream_rules():
    # Exact 3s @ 16 FPS -> 48 frames, no padding, full duration.
    exact = compute_phyprobe_frame_indices(48, 16.0, num_frames=48, target_fps=16.0, clip_sec=None)
    assert exact["sample_indices"] == list(range(48))
    assert exact["window_mode"] == "full_duration"
    assert exact["short_clip_padded"] is False
    assert exact["padded_frames"] == 0
    assert exact["truncated_by_clip_sec"] is False
    assert exact["coverage"] == pytest.approx(1.0)

    # 6s @ 24 FPS (144 frames): full duration vs clip_sec=3.0 must differ clearly.
    full = compute_phyprobe_frame_indices(144, 24.0, num_frames=48, target_fps=16.0, clip_sec=None)
    clipped = compute_phyprobe_frame_indices(144, 24.0, num_frames=48, target_fps=16.0, clip_sec=3.0)
    assert full["window_mode"] == "full_duration"
    assert clipped["window_mode"] == "clip_prefix"
    assert clipped["truncated_by_clip_sec"] is True
    assert full["sample_indices"][-1] > clipped["sample_indices"][-1]
    assert clipped["coverage"] < full["coverage"]

    # Short 1s @ 16 FPS clip -> 16 real frames + 32 repeated tail frames.
    short = compute_phyprobe_frame_indices(16, 16.0, num_frames=48, target_fps=16.0)
    assert short["short_clip_padded"] is True
    assert short["padded_frames"] == 32
    assert len(short["sample_indices"]) == 48
    assert short["sample_indices"][:16] == list(range(16))
    assert short["sample_indices"][16:] == [15] * 32


def test_phyprobe_batch_vs_single_incomplete_tail_and_corrupt_isolation(tmp_path):
    videos = [
        _write_video(tmp_path / f"v{i}.mp4", num_frames=24 + i * 4, fps=16.0, seed=i)
        for i in range(5)
    ]
    score_map = {str(p): 0.12 + 0.15 * i for i, p in enumerate(videos)}
    observed_chunks = []

    def fake_scorer(paths, *, fps, clip_sec, batch_size):
        observed_chunks.append((len(paths), fps, clip_sec, batch_size))
        return [score_map[str(p)] for p in paths]

    # Batch run with batch_size=2 over 5 videos -> chunks [2, 2, 1] (incomplete tail).
    mod_batch = PhyProbeModule({"batch_size": 2, "scorer_fn": fake_scorer})
    pipe_batch = Pipeline([mod_batch])
    samples_batch = [Sample(path=p, is_video=True) for p in videos]
    mod_batch.process_batch(samples_batch)

    assert [c[0] for c in observed_chunks] == [2, 2, 1]
    assert all(c[3] == 2 for c in observed_chunks)

    # Single run must match batch run identically on every position.
    mod_single = PhyProbeModule({"batch_size": 2, "scorer_fn": fake_scorer})
    pipe_single = Pipeline([mod_single])
    samples_single = [Sample(path=p, is_video=True) for p in videos]
    for s in samples_single:
        mod_single.process(s)

    report_path = tmp_path / "batch_report.json"
    pipe_batch._sidecars.bind(report_path)

    for sb, ss, path in zip(samples_batch, samples_single, videos):
        assert sb.quality_metrics is not None
        assert ss.quality_metrics is not None
        assert sb.quality_metrics.phyprobe_violation == pytest.approx(score_map[str(path)])
        assert sb.quality_metrics.phyprobe_violation == pytest.approx(
            ss.quality_metrics.phyprobe_violation
        )
        # Sidecar written with pinned revisions & sampling info.
        ref = SidecarRef(**sb.metadata["sidecar_refs"]["phyprobe"])
        rec = SidecarReader.read(ref, pipe_batch._sidecars.directory)
        assert rec.status == "ok"
        assert rec.record is not None
        assert rec.record.payload["head_revision"] == PHYPROBE_HEAD_REVISION
        assert rec.record.payload["encoder_revision"] == PE_CORE_REVISION
        assert rec.record.payload["window_mode"] == "full_duration"
        assert rec.record.payload["status"] == "ok"

    # No arbitrary universal threshold warning even for a high score (0.95).
    high_mod = PhyProbeModule({"scorer_fn": lambda paths, **_: [0.95 for _ in paths]})
    high_sample = Sample(path=videos[0], is_video=True)
    high_mod.process(high_sample)
    assert high_sample.quality_metrics.phyprobe_violation == pytest.approx(0.95)
    assert high_sample.validation_issues == []


def test_phyprobe_corrupt_video_in_middle_preserves_neighbor_positions(tmp_path):
    v0 = _write_video(tmp_path / "good0.mp4", num_frames=32, fps=16.0, seed=1)
    corrupt_file = tmp_path / "corrupt1.mp4"
    corrupt_file.write_bytes(b"not-a-valid-mp4-stream")
    v2 = _write_video(tmp_path / "good2.mp4", num_frames=32, fps=16.0, seed=2)

    # Case 1: unreadable file caught during inspection before score_batch.
    called_with = []

    def scorer(paths, **_):
        called_with.append([p.name for p in paths])
        return [0.2 if p == v0 else 0.7 for p in paths]

    mod = PhyProbeModule({"batch_size": 3, "scorer_fn": scorer})
    pipe = Pipeline([mod])
    samples = [
        Sample(path=v0, is_video=True),
        Sample(path=corrupt_file, is_video=True),
        Sample(path=v2, is_video=True),
    ]
    mod.process_batch(samples)

    assert called_with == [["good0.mp4", "good2.mp4"]]
    assert samples[0].quality_metrics.phyprobe_violation == pytest.approx(0.2)
    assert samples[1].quality_metrics is None or samples[1].quality_metrics.phyprobe_violation is None
    assert any(i.severity == ValidationSeverity.WARNING for i in samples[1].validation_issues)
    assert samples[2].quality_metrics.phyprobe_violation == pytest.approx(0.7)
    corrupt_report = tmp_path / "corrupt_report.json"
    pipe._sidecars.bind(corrupt_report)
    ref_bad = SidecarRef(**samples[1].metadata["sidecar_refs"]["phyprobe"])
    rec_bad = SidecarReader.read(ref_bad, pipe._sidecars.directory)
    assert rec_bad.status == "ok"
    assert rec_bad.record is not None
    assert rec_bad.record.payload["status"] == "failed"

    # Case 2: runtime exception inside score_batch on middle valid-looking video triggers isolation.
    v1 = _write_video(tmp_path / "boom1.mp4", num_frames=32, fps=16.0, seed=3)

    def flaky_scorer(paths, **_):
        if any(p == v1 for p in paths):
            raise RuntimeError("corrupt frame decode inside decord")
        return [0.25 if p == v0 else 0.85 for p in paths]

    mod2 = PhyProbeModule({"batch_size": 3, "scorer_fn": flaky_scorer})
    Pipeline([mod2])
    s2 = [
        Sample(path=v0, is_video=True),
        Sample(path=v1, is_video=True),
        Sample(path=v2, is_video=True),
    ]
    mod2.process_batch(s2)

    assert s2[0].quality_metrics.phyprobe_violation == pytest.approx(0.25)
    assert s2[1].quality_metrics is None or s2[1].quality_metrics.phyprobe_violation is None
    assert any("corrupt frame decode" in i.message for i in s2[1].validation_issues)
    assert s2[2].quality_metrics.phyprobe_violation == pytest.approx(0.85)


def test_phyprobe_clamping_non_finite_and_rgb_unsupported(tmp_path):
    vid = _write_video(tmp_path / "clip.mp4", num_frames=24, fps=16.0, seed=4)

    # Clamping to [0, 1].
    mod_clamp = PhyProbeModule({"scorer_fn": lambda paths, **_: [1.4]})
    s = Sample(path=vid, is_video=True)
    mod_clamp.process(s)
    assert s.quality_metrics.phyprobe_violation == pytest.approx(1.0)

    # Non-finite rejection.
    mod_nan = PhyProbeModule({"scorer_fn": lambda paths, **_: [float("nan")]})
    s_nan = Sample(path=vid, is_video=True)
    mod_nan.process(s_nan)
    assert s_nan.quality_metrics is None or s_nan.quality_metrics.phyprobe_violation is None
    assert any("non-finite" in i.message for i in s_nan.validation_issues)

    # Explicit UNSUPPORTED_INPUT on in-memory RGB input.
    rgb = np.zeros((16, 32, 32, 3), dtype=np.uint8)
    media = RgbVideoInput(frames=rgb, fps=16.0, content_version="v1")
    ap = AyasePipeline(modules=["phyprobe"])
    results = ap.evaluate_rgb([media])
    assert len(results) == 1
    out = results[0]
    assert out.quality_metrics is None or out.quality_metrics.phyprobe_violation is None
    assert out.metadata["unsupported_modules"]["phyprobe"] == {
        "status": "UNSUPPORTED_INPUT",
        "required_capabilities": ["file"],
    }
    assert ap.pipeline.unsupported_modules["phyprobe"].startswith("UNSUPPORTED_INPUT")


def test_phyprobe_precision_resolution_and_managed_sidecar_forwarding(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    prec_t4, cap_t4 = _resolve_precision("auto", "cuda")
    assert prec_t4 == "float16"
    assert cap_t4 == (7, 5)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    prec_l4, cap_l4 = _resolve_precision("auto", "cuda")
    assert prec_l4 == "bfloat16"
    assert cap_l4 == (8, 9)

    assert _resolve_precision("auto", "cpu") == ("float32", None)

    # Verify ManagedModuleBridge._forward_sidecars writes to host pipeline sidecar writer.
    from ayase.managed_module import ManagedModuleBridge

    host_mod = PhyProbeModule()
    host_pipe = Pipeline([host_mod])
    bridge = ManagedModuleBridge(host_mod, Path("python"), tmp_path)
    sample = Sample(path=tmp_path / "x.mp4", is_video=True)
    bridge._forward_sidecars(
        {str(id(sample)): sample},
        {
            "sidecars": [
                {
                    "dataset": False,
                    "sample_path": str(sample.path),
                    "method": "phyprobe",
                    "payload": {"status": "ok", "score": 0.42},
                    "summary": {"status": "ok"},
                    "coverage": 1.0,
                    "schema_version": 1,
                }
            ]
        },
    )
    managed_report = tmp_path / "managed_report.json"
    host_pipe._sidecars.bind(managed_report)
    ref = SidecarRef(**sample.metadata["sidecar_refs"]["phyprobe"])
    rec = SidecarReader.read(ref, host_pipe._sidecars.directory)
    assert rec.status == "ok"
    assert rec.record is not None
    assert rec.record.payload == {"status": "ok", "score": 0.42}


def test_inspect_video_sampling_reads_real_file(tmp_path):
    vid = _write_video(tmp_path / "short.mp4", num_frames=20, fps=20.0, seed=7)
    info = inspect_video_sampling(vid, num_frames=48, target_fps=16.0, clip_sec=None)
    assert info["total_frames"] == 20
    assert info["short_clip_padded"] is True
    assert len(info["sample_indices"]) == 48


def test_vision_only_clip_shim_locks_dtype_and_encodes():
    import torch
    import torch.nn as nn

    from ayase.modules.phyprobe import _make_vision_only_clip_shim

    visual = nn.Linear(4, 3).to(torch.float16)
    shim = _make_vision_only_clip_shim(visual, locked_dtype=torch.float16)

    # Upstream PEModel.__init__ unconditionally calls .to(torch.bfloat16);
    # the shim must preserve locked float16 to avoid SM<8.0 conversion spikes.
    shim.to(torch.bfloat16)
    shim.to(dtype=torch.bfloat16)
    assert next(shim.visual.parameters()).dtype == torch.float16

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    out = shim.encode_image(x)
    assert out.shape == (2, 3)
    assert out.dtype == torch.float16
    out_norm = shim.encode_image(x, normalize=True)
    assert torch.allclose(out_norm.float().norm(dim=-1), torch.ones(2), atol=1e-3)


def test_phyprobe_on_mount_with_injected_scorer_bypasses_managed_runtime(monkeypatch):
    from ayase.modules.dense_reward import DenseRewardModule
    from ayase.modules.phyprobe import PhyProbeModule
    from ayase.pipeline import PipelineModule

    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    prev = PipelineModule._global_test_mode
    PipelineModule.set_test_mode(False)
    try:
        mod_pp = PhyProbeModule({"scorer_fn": lambda frames: 0.25})
        mod_pp.on_mount()
        assert mod_pp._mounted is True
        assert mod_pp._backend == "injected"
        assert getattr(mod_pp, "_managed_bridge", None) is None

        mod_dr = DenseRewardModule({"scorer_fn": lambda batch: [(1.0, 1.0, 1.0)] * len(batch)})
        mod_dr.on_mount()
        assert mod_dr._mounted is True
        assert mod_dr._backend == "injected"
        assert getattr(mod_dr, "_managed_bridge", None) is None
    finally:
        PipelineModule.set_test_mode(prev)


def test_managed_sidecar_forwarding_token_attribution_and_rollback(tmp_path):
    from ayase.managed_module import ManagedModuleBridge
    from ayase.models import Sample
    from ayase.modules.phyprobe import PhyProbeModule
    from ayase.pipeline import Pipeline
    from ayase.sidecar import SidecarReader, SidecarRef

    vpath = tmp_path / "dup.mp4"
    vpath.write_bytes(b"stub")
    s1 = Sample(path=vpath, is_video=True, metadata={"candidate_id": "c1"})
    s2 = Sample(path=vpath, is_video=True, metadata={"candidate_id": "c2"})

    mod = PhyProbeModule({"scorer_fn": lambda frames: 0.1})
    sidecar_dir = tmp_path / "sidecars"
    Pipeline([mod], sidecar_dir=sidecar_dir)
    bridge = ManagedModuleBridge.__new__(ManagedModuleBridge)
    bridge.module = mod

    bridge._forward_sidecars(
        {str(id(s2)): s2},
        {
            "sidecars": [
                {
                    "dataset": False,
                    "token": str(id(s1)),
                    "sample_path": str(vpath),
                    "method": "phyprobe",
                    "payload": {"tag": "should_drop_rolled_back"},
                    "summary": {"status": "failed"},
                    "schema_version": 1,
                },
                {
                    "dataset": False,
                    "token": str(id(s2)),
                    "sample_path": str(vpath),
                    "method": "phyprobe",
                    "payload": {"tag": "belongs_to_s2"},
                    "summary": {"status": "ok"},
                    "schema_version": 1,
                },
            ]
        },
        allow_dataset=False,
    )
    assert "sidecar_refs" not in s1.metadata
    ref = SidecarRef(**s2.metadata["sidecar_refs"]["phyprobe"])
    rec = SidecarReader.read(ref, sidecar_dir)
    assert rec.status == "ok" and rec.record is not None
    assert rec.record.payload["tag"] == "belongs_to_s2"
