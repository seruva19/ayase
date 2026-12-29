"""Offline unit and contract tests for DenseRewardModule (G4)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ayase.backend_dependencies import get_backend_dependency, managed_requirements
from ayase.in_memory import RgbVideoInput
from ayase.models import CaptionMetadata, Sample, ValidationSeverity
from ayase.modules.dense_reward import (
    CROP_GEOMETRY_DISJOINT_2X2,
    DEFAULT_WINDOW_OFFSETS,
    DENSEREWARD_CODE_REVISION,
    DenseRewardModule,
    _resolve_precision,
    compute_crop_boxes,
    plan_dense_reward_windows,
)
from ayase.pipeline import AyasePipeline, Pipeline
from ayase.sidecar import SidecarReader, SidecarRef
from tests.modules.conftest import _test_module_basics


def _write_video(
    path: Path,
    *,
    num_frames: int = 120,
    fps: float = 24.0,
    width: int = 64,
    height: int = 64,
    glitch_window: tuple[int, int] | None = None,
    glitch_box: tuple[int, int, int, int] | None = None,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        # Clean neutral grey-blue background in BGR
        frame = np.full((height, width, 3), (120, 120, 120), dtype=np.uint8)
        if glitch_window is not None and glitch_window[0] <= i < glitch_window[1]:
            if glitch_box is not None:
                x0, y0, x1, y1 = glitch_box
                # Bright red patch in BGR -> high R channel in RGB
                frame[y0:y1, x0:x1] = (0, 0, 255)
            else:
                frame[:, :] = (0, 0, 255)
        writer.write(frame)
    writer.release()
    return path


def test_dense_reward_basics_and_backend_contract(tmp_path):
    _test_module_basics(DenseRewardModule, "dense_reward")
    assert DenseRewardModule.supports_in_memory_rgb is False
    assert DenseRewardModule.required_input_capabilities == ("file",)

    # test_mode skips provisioning / downloads cleanly.
    mod = DenseRewardModule({"test_mode": True})
    assert mod.test_mode is True
    mod.setup()
    assert mod._ml_available is False

    # Isolated Python 3.12 backend dependency contract (isolates pandas 3).
    dep = get_backend_dependency("dense_reward")
    assert dep is not None
    assert dep.python_version == "3.12"
    assert dep.source_revision == DENSEREWARD_CODE_REVISION
    reqs = managed_requirements(dep)
    assert any(r.startswith("pandas==3.0.3") for r in reqs)
    assert any(r.startswith("transformers==4.57.1") for r in reqs)
    assert any(r.startswith("decord==0.6.0") for r in reqs)


def test_window_offsets_exact_vs_linspace_and_five_second_plan():
    linspace_offsets = tuple(int(x) for x in np.linspace(0, 23, 8, dtype=int))
    assert DEFAULT_WINDOW_OFFSETS == (0, 3, 7, 10, 13, 16, 20, 23)
    assert DEFAULT_WINDOW_OFFSETS != linspace_offsets

    # 5 seconds at 24 FPS -> 5 windows, 40 unique positions, 0 tail.
    plan = plan_dense_reward_windows(120, 24.0, temporal_alignment="strict_24fps")
    assert plan["status"] == "ok"
    assert plan["num_windows"] == 5
    assert len(plan["unique_frame_indices"]) == 40
    assert plan["unprocessed_tail_frames"] == 0
    assert plan["unprocessed_tail_sec"] == pytest.approx(0.0)
    assert plan["coverage"] == pytest.approx(1.0)
    assert plan["windows"][0]["frame_indices"] == [0, 3, 7, 10, 13, 16, 20, 23]
    assert plan["windows"][4]["frame_indices"] == [96, 99, 103, 106, 109, 112, 116, 119]

    # 2x2 boxes = 1 full frame + 4 disjoint crops -> 25 total inputs over 5 windows.
    boxes = compute_crop_boxes(64, 96, "grid_2x2")
    assert len(boxes) == 5
    assert len(boxes) * plan["num_windows"] == 25
    assert [b["region_id"] for b in boxes] == [
        "full_frame",
        "grid_r0_c0",
        "grid_r0_c1",
        "grid_r1_c0",
        "grid_r1_c1",
    ]
    assert boxes[4]["x0"] == 48 and boxes[4]["y0"] == 32
    assert boxes[4]["x1"] == 96 and boxes[4]["y1"] == 64


def test_strict_24fps_rejects_mismatch_and_vfr_while_resample_and_tail_work():
    # Non-24 FPS rejected in strict_24fps.
    bad_fps = plan_dense_reward_windows(150, 30.0, temporal_alignment="strict_24fps")
    assert bad_fps["status"] == "fps_mismatch"

    # Opt-in resample succeeds on 30 FPS (5.0s -> 5 windows).
    resampled = plan_dense_reward_windows(150, 30.0, temporal_alignment="resample")
    assert resampled["status"] == "ok"
    assert resampled["resampled"] is True
    assert resampled["num_windows"] == 5
    assert resampled["unprocessed_tail_sec"] == pytest.approx(0.0, abs=1e-6)

    # VFR timestamps rejected in strict_24fps, accepted in resample.
    vfr_ts = np.cumsum([0.0] + [0.02 if i % 2 == 0 else 0.0633 for i in range(119)])
    vfr_strict = plan_dense_reward_windows(
        120, 24.0, temporal_alignment="strict_24fps", timestamps=vfr_ts
    )
    assert vfr_strict["status"] == "vfr_rejected"
    assert vfr_strict["vfr_suspected"] is True

    vfr_res = plan_dense_reward_windows(
        120, 24.0, temporal_alignment="resample", timestamps=vfr_ts
    )
    assert vfr_res["status"] == "ok"
    assert vfr_res["resampled"] is True
    assert vfr_res["num_windows"] >= 4

    # Incomplete tail (5.5s = 132 frames @ 24fps) and shifted window (start_frame_offset=12).
    tail_plan = plan_dense_reward_windows(132, 24.0, temporal_alignment="strict_24fps")
    assert tail_plan["num_windows"] == 5
    assert tail_plan["unprocessed_tail_frames"] == 12
    assert tail_plan["unprocessed_tail_sec"] == pytest.approx(0.5)

    shifted = plan_dense_reward_windows(
        132, 24.0, temporal_alignment="strict_24fps", start_frame_offset=12
    )
    assert shifted["num_windows"] == 5
    assert shifted["unprocessed_head_frames"] == 12
    assert shifted["unprocessed_tail_frames"] == 0
    assert shifted["windows"][0]["t0"] == pytest.approx(0.5)
    assert shifted["windows"][0]["frame_indices"][0] == 12


def test_grid_2x2_localizes_distortion_and_matches_single_vs_batch(tmp_path):
    # Inject bright red distortion ONLY in window 2 (frames 48..71), bottom-right quadrant (x>=32, y>=32).
    vid = _write_video(
        tmp_path / "distorted_5s.mp4",
        num_frames=132,  # 5.5s -> 5 full windows + 0.5s tail
        fps=24.0,
        width=64,
        height=64,
        glitch_window=(48, 72),
        glitch_box=(32, 32, 64, 64),
    )

    seen_use_norm = []
    seen_prompts = []

    def sim_scorer(tensors, prompts, *, use_norm):
        seen_use_norm.append(use_norm)
        seen_prompts.extend(prompts)
        vqs, mqs, tas = [], [], []
        for arr in tensors:
            # arr is [T, C, H, W] RGB uint8
            assert arr.ndim == 4 and arr.shape[0] == 8 and arr.shape[1] == 3
            red_excess = float(np.mean(arr[:, 0].astype(np.float32) - arr[:, 1].astype(np.float32)))
            # Higher red_excess -> lower VQ
            vqs.append(3.0 - 0.02 * red_excess)
            mqs.append(1.5 - 0.005 * red_excess)
            tas.append(2.2 if prompts[0] else 0.5)
        return {"VQ": vqs, "MQ": mqs, "TA": tas}

    # Single-input chunking (batch_size=1)
    mod_single = DenseRewardModule(
        {
            "mode": "grid_2x2",
            "batch_size": 1,
            "use_norm": False,
            "scorer_fn": sim_scorer,
        }
    )
    pipe_single = Pipeline([mod_single])
    s1 = Sample(
        path=vid,
        is_video=True,
        caption=CaptionMetadata(text="A neutral grey scene", length=20),
    )
    mod_single.process(s1)

    # Batched chunking (batch_size=8)
    mod_batch = DenseRewardModule(
        {
            "mode": "grid_2x2",
            "batch_size": 8,
            "use_norm": False,
            "scorer_fn": sim_scorer,
        }
    )
    pipe_batch = Pipeline([mod_batch])
    s2 = Sample(
        path=vid,
        is_video=True,
        caption=CaptionMetadata(text="A neutral grey scene", length=20),
    )
    mod_batch.process_batch([s2])

    assert seen_use_norm and all(v is False for v in seen_use_norm)
    assert all(p == "A neutral grey scene" for p in seen_prompts)

    # Single vs batch exact agreement.
    assert s1.quality_metrics is not None and s2.quality_metrics is not None
    assert s1.quality_metrics.dense_reward_vq == pytest.approx(s2.quality_metrics.dense_reward_vq)
    assert s1.quality_metrics.dense_reward_mq == pytest.approx(s2.quality_metrics.dense_reward_mq)
    assert s1.quality_metrics.dense_reward_ta == pytest.approx(s2.quality_metrics.dense_reward_ta)

    # Unprocessed tail INFO issue reported.
    assert any(
        i.severity == ValidationSeverity.INFO and "unprocessed tail" in i.message
        for i in s1.validation_issues
    )

    # Sidecar G0.3 readback and spatial-temporal localization check.
    report_path = tmp_path / "dr_report.json"
    pipe_batch._sidecars.bind(report_path)
    ref = SidecarRef(**s2.metadata["sidecar_refs"]["dense_reward"])
    rec = SidecarReader.read(ref, pipe_batch._sidecars.directory)
    assert rec.status == "ok" and rec.record is not None
    payload = rec.record.payload

    assert payload["status"] == "ok"
    assert payload["use_norm"] is False
    assert payload["unique_decoded_positions"] == 40
    assert payload["num_windows"] == 5
    assert payload["num_model_inputs"] == 25
    assert payload["unprocessed_tail_frames"] == 12
    assert payload["unprocessed_tail_sec"] == pytest.approx(0.5)
    assert payload["crop_geometry_version"] == CROP_GEOMETRY_DISJOINT_2X2

    crop_entries = [e for e in payload["entries"] if e["region_kind"] == "crop_2x2"]
    assert len(crop_entries) == 20
    worst_crop = min(crop_entries, key=lambda e: e["VQ"])
    assert worst_crop["window_index"] == 2
    assert worst_crop["region_id"] == "grid_r1_c1"
    assert (worst_crop["x0"], worst_crop["y0"], worst_crop["x1"], worst_crop["y1"]) == (32, 32, 64, 64)


def test_batch_isolation_rgb_unsupported_and_precision_resolution(tmp_path, monkeypatch):
    good = _write_video(tmp_path / "good.mp4", num_frames=48, fps=24.0)
    bad_fps = _write_video(tmp_path / "fps30.mp4", num_frames=60, fps=30.0)
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"NOT_AN_MP4")

    mod = DenseRewardModule(
        {
            "mode": "full_frame",
            "batch_size": 4,
            "scorer_fn": lambda ts, ps, **_: {
                "VQ": [2.0] * len(ts),
                "MQ": [1.0] * len(ts),
                "TA": [3.0] * len(ts),
            },
        }
    )
    pipe = Pipeline([mod])
    samples = [
        Sample(path=good, is_video=True),
        Sample(path=bad_fps, is_video=True),
        Sample(path=corrupt, is_video=True),
    ]
    mod.process_batch(samples)

    assert samples[0].quality_metrics is not None
    assert samples[0].quality_metrics.dense_reward_vq == pytest.approx(2.0)
    assert samples[1].quality_metrics is None or samples[1].quality_metrics.dense_reward_vq is None
    assert samples[2].quality_metrics is None or samples[2].quality_metrics.dense_reward_vq is None

    # Verify sidecar recorded failure reasons for rejected samples.
    rep = tmp_path / "iso.json"
    pipe._sidecars.bind(rep)
    ref_fps = SidecarRef(**samples[1].metadata["sidecar_refs"]["dense_reward"])
    rec_fps = SidecarReader.read(ref_fps, pipe._sidecars.directory)
    assert rec_fps.record is not None and rec_fps.record.payload["status"] == "fps_mismatch"

    # Explicit UNSUPPORTED_INPUT on pure RGB.
    rgb = np.zeros((24, 32, 32, 3), dtype=np.uint8)
    media = RgbVideoInput(frames=rgb, fps=24.0, content_version="v1")
    ap = AyasePipeline(modules=["dense_reward"])
    out = ap.evaluate_rgb([media])[0]
    assert out.metadata["unsupported_modules"]["dense_reward"] == {
        "status": "UNSUPPORTED_INPUT",
        "required_capabilities": ["file"],
    }

    # Precision resolution for T4 vs L4 vs CPU.
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    assert _resolve_precision("auto", "cuda") == ("float16", (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    assert _resolve_precision("auto", "cuda") == ("bfloat16", (8, 9))
    assert _resolve_precision("auto", "cpu") == ("float32", None)
