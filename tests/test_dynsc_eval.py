"""Offline unit and contract tests for DynSC-Eval dynamic subject consistency."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

from ayase import runtime
from ayase.models import CaptionMetadata, Sample
from ayase.modules.dynsc_eval import (
    DynSCEvalModule,
    SubjectTrack,
    TrackObservation,
    evaluate_tracks,
    extract_subject_crop,
    nms_boxes_xyxy,
    pack_mask,
    smooth_track_embeddings,
)
from ayase.pipeline import Pipeline
from ayase.sidecar import SidecarReader, SidecarRef
from tests.modules.conftest import _test_module_basics
from tests.test_in_memory_rgb_contract import media, media_api
from tests.test_rgb_module_capabilities import forbid_disk


def _make_video(path: Path, frames_rgb: np.ndarray, fps: float = 4.0) -> Path:
    h, w = frames_rgb.shape[1:3]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )
    assert writer.isOpened()
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def _color_encoder(crops: List[np.ndarray]) -> np.ndarray:
    """Deterministic RGB-histogram/mean encoder returning L2-normalized 3D color vectors."""
    feats = []
    for crop in crops:
        # Mean RGB shifted away from neutral gray (124, 116, 104) so colors separate cleanly.
        vec = crop.astype(np.float32).mean(axis=(0, 1)) - np.array(
            [124.0, 116.0, 104.0], dtype=np.float32
        )
        n = float(np.linalg.norm(vec))
        feats.append(vec / n if n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32))
    return np.stack(feats, axis=0)


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_dynsc_eval_module_basics_and_contracts():
    _test_module_basics(DynSCEvalModule, "dynsc_eval")
    meta = DynSCEvalModule.get_metadata()
    assert meta["supports_in_memory_rgb"] is True
    assert meta["required_input_capabilities"] == ["rgb"]
    assert DynSCEvalModule.provenance == "adapted"
    assert set(DynSCEvalModule.metric_groups.keys()) == {
        "dynsc_break_track_ratio",
        "dynsc_events_per_100s",
        "dynsc_adjacent_distance",
        "dynsc_endpoint_drift",
        "dynsc_mean_deviation",
        "dynsc_max_deviation",
    }
    assert all(v == "temporal" for v in DynSCEvalModule.metric_groups.values())


def test_dynsc_eval_test_mode_zero_downloads(tmp_path):
    frames = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
    vpath = _make_video(tmp_path / "noop.mp4", frames, fps=4.0)
    mod = DynSCEvalModule({"test_mode": True})
    mod.setup()
    assert mod._ml_available is False
    sample = Sample(path=vpath, is_video=True)
    out = mod.process(sample)
    assert out is sample
    assert sample.quality_metrics is None


def test_packed_mask_compression_and_crop_background_masking():
    m = _rect_mask(64, 64, 16, 16, 48, 48)
    packed = pack_mask(m)
    assert packed.area == 32 * 32
    assert packed.bbox_xyxy == (16, 16, 48, 48)
    assert packed.unpacked_bytes == 4096
    assert packed.packed_bytes == 512  # Exact 8x bit-packing compression
    assert np.array_equal(packed.unpack(), m)

    frame = np.full((64, 64, 3), 250, dtype=np.uint8)
    frame[16:48, 16:48] = (220, 20, 20)
    crop_masked = extract_subject_crop(
        frame, packed.bbox_xyxy, mask_bool=m, padding_ratio=0.25, mask_background=True
    )
    # Corner pixel outside mask must be filled with neutral bg_fill, not 250.
    assert tuple(crop_masked[0, 0].tolist()) == (124, 116, 104)
    # Center pixel inside mask must retain red subject color.
    ch, cw = crop_masked.shape[:2]
    assert tuple(crop_masked[ch // 2, cw // 2].tolist()) == (220, 20, 20)


def test_nms_boxes_xyxy():
    boxes = [(0, 0, 20, 20), (1, 1, 20, 20), (50, 50, 70, 70)]
    scores = [0.9, 0.7, 0.8]
    phrases = ["person", "person", "dog"]
    kb, ks, kp = nms_boxes_xyxy(boxes, scores, phrases, iou_threshold=0.6)
    assert len(kb) == 2
    assert kp == ["person", "dog"]
    assert ks == [0.9, 0.8]


def test_smoothing_respects_max_gap_boundary():
    e_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    embs = np.stack([e_a, e_a, e_b, e_b], axis=0)
    # Gap of 20 frames between idx 1 and 2 (> max_gap_frames=5) must prevent bleeding.
    sm = smooth_track_embeddings(embs, [0, 1, 22, 23], smoothing_window=3, max_gap_frames=5)
    assert np.allclose(sm[1], e_a, atol=1e-6)
    assert np.allclose(sm[2], e_b, atol=1e-6)


def test_evaluate_tracks_occlusion_without_swap():
    """Occlusion gap <= max_gap_frames with same identity produces 0 breaks and 0 drift."""
    frames = [0, 1, 2, 3, 8, 9, 10, 11]  # 4-frame occlusion gap
    obs = [
        TrackObservation(frame_idx=f, timestamp_sec=f / 4.0, bbox_xyxy=(0, 0, 10, 10))
        for f in frames
    ]
    e = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(frames), 1))
    res = evaluate_tracks(
        [SubjectTrack(track_id=1, label="person", observations=obs)],
        {1: e},
        effective_fps=4.0,
        max_gap_frames=6,
        break_threshold=0.25,
    )
    assert res["status"] == "ok"
    m = res["metrics"]
    assert m["dynsc_break_track_ratio"] == 0.0
    assert m["dynsc_events_per_100s"] == 0.0
    assert m["dynsc_adjacent_distance"] == pytest.approx(0.0, abs=1e-6)
    assert m["dynsc_endpoint_drift"] == pytest.approx(0.0, abs=1e-6)
    assert m["dynsc_mean_deviation"] == pytest.approx(0.0, abs=1e-6)
    assert m["dynsc_max_deviation"] == pytest.approx(0.0, abs=1e-6)
    assert len(res["tracks"][0]["gaps"]) == 1
    assert res["tracks"][0]["gaps"][0]["gap_frames"] == 4


def test_evaluate_tracks_one_of_two_subjects_swapped():
    """Replacing 1 of 2 subjects yields SR=0.5, exact break timestamp, and high drift."""
    n = 16  # 4.0s @ 4fps
    obs1 = [TrackObservation(frame_idx=i, timestamp_sec=i / 4.0, bbox_xyxy=(0, 0, 10, 10)) for i in range(n)]
    obs2 = [TrackObservation(frame_idx=i, timestamp_sec=i / 4.0, bbox_xyxy=(20, 0, 30, 10)) for i in range(n)]
    e1 = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
    # Subject 2 swaps to orthogonal identity at frame 8 (t=2.0s).
    e2 = np.concatenate(
        [
            np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (8, 1)),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1)),
        ],
        axis=0,
    )
    res = evaluate_tracks(
        [
            SubjectTrack(track_id=1, label="left_person", observations=obs1),
            SubjectTrack(track_id=2, label="right_person", observations=obs2),
        ],
        {1: e1, 2: e2},
        effective_fps=4.0,
        smoothing_window=1,
        break_threshold=0.25,
    )
    assert res["status"] == "ok"
    m = res["metrics"]
    assert m["dynsc_break_track_ratio"] == pytest.approx(0.5)
    # 1 event across 2 tracks * 4.0s = 8.0 track-seconds -> 12.5 events per 100s.
    assert m["dynsc_events_per_100s"] == pytest.approx(12.5)
    assert m["dynsc_endpoint_drift"] == pytest.approx(0.5, abs=1e-6)
    assert m["dynsc_max_deviation"] == pytest.approx(0.5, abs=1e-6)
    assert len(res["events"]) == 1
    assert res["events"][0]["track_id"] == 2
    assert res["events"][0]["peak_frame"] == 8
    assert res["events"][0]["timestamp_sec"] == pytest.approx(2.0)


def test_evaluate_tracks_default_smoothing_detects_swap_and_rejects_single_glitch():
    """With default smoothing_window=3, a persistent d~0.56 swap fires while a 1-frame glitch does not."""
    n = 20  # 5.0s @ 4fps
    obs1 = [TrackObservation(frame_idx=i, timestamp_sec=i / 4.0, bbox_xyxy=(0, 0, 10, 10)) for i in range(n)]
    obs2 = [TrackObservation(frame_idx=i, timestamp_sec=i / 4.0, bbox_xyxy=(20, 0, 30, 10)) for i in range(n)]
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # 64-deg rotation -> cosine distance ~0.56
    b = np.array([math.cos(1.117), math.sin(1.117), 0.0], dtype=np.float32)
    # 56-deg single-frame glitch -> cosine distance ~0.44
    glitch = np.array([math.cos(0.98), math.sin(0.98), 0.0], dtype=np.float32)

    e1 = np.tile(a, (n, 1))
    e1[10] = glitch  # 1-frame occlusion/blur artifact
    e2 = np.concatenate([np.tile(a, (10, 1)), np.tile(b, (10, 1))], axis=0)

    res = evaluate_tracks(
        [
            SubjectTrack(track_id=1, label="stable_with_glitch", observations=obs1),
            SubjectTrack(track_id=2, label="swapped_subject", observations=obs2),
        ],
        {1: e1, 2: e2},
        effective_fps=4.0,
        smoothing_window=3,
        break_threshold=0.25,
    )
    assert res["status"] == "ok"
    m = res["metrics"]
    assert m["dynsc_break_track_ratio"] == pytest.approx(0.5)
    assert len(res["events"]) == 1
    assert res["events"][0]["track_id"] == 2
    assert res["events"][0]["peak_frame"] == 10
    assert res["events"][0]["timestamp_sec"] == pytest.approx(2.5)
    assert res["events"][0]["peak_distance"] > 0.50


def test_evaluate_tracks_gradual_viewpoint_drift_no_spike():
    """Smooth gradual rotation triggers global drift (ED/MRD/WFD) without local spikes."""
    n = 20
    angles = np.linspace(0.0, math.pi / 2.0, n)
    embs = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    obs = [TrackObservation(frame_idx=i, timestamp_sec=i / 4.0, bbox_xyxy=(0, 0, 10, 10)) for i in range(n)]
    res = evaluate_tracks(
        [SubjectTrack(track_id=1, label="car", observations=obs)],
        {1: embs},
        effective_fps=4.0,
        smoothing_window=1,
        break_threshold=0.25,
    )
    m = res["metrics"]
    assert m["dynsc_break_track_ratio"] == 0.0
    assert m["dynsc_events_per_100s"] == 0.0
    assert m["dynsc_adjacent_distance"] < 0.01
    assert m["dynsc_endpoint_drift"] == pytest.approx(1.0, abs=1e-5)
    assert m["dynsc_max_deviation"] == pytest.approx(1.0, abs=1e-5)
    assert 0.2 < m["dynsc_mean_deviation"] < 0.7


def test_evaluate_tracks_zero_valid_tracks_not_applicable():
    """0 valid tracks must return None across all 6 metrics and status='not_applicable'."""
    short_obs = [
        TrackObservation(frame_idx=0, timestamp_sec=0.0, bbox_xyxy=(0, 0, 10, 10)),
        TrackObservation(frame_idx=1, timestamp_sec=0.25, bbox_xyxy=(0, 0, 10, 10)),
    ]
    res = evaluate_tracks(
        [SubjectTrack(track_id=1, label="brief", observations=short_obs)],
        {1: np.ones((2, 3), dtype=np.float32)},
        effective_fps=4.0,
        min_track_frames=4,
    )
    assert res["status"] == "not_applicable"
    assert res["reason"] == "no_valid_tracks"
    assert all(v is None for v in res["metrics"].values())
    assert res["tracks"][0]["valid"] is False


def test_pipeline_exit_reappearance_mid_entry_batching_and_sidecar(tmp_path):
    """End-to-end injected run: exit & re-entry Re-ID merge, mid-video entry, batching, sidecar."""
    h, w, t = 64, 64, 24
    frames = np.full((t, h, w, 3), 120, dtype=np.uint8)
    # Subject A (red) visible frames 0..5, exits 6..13, re-appears 14..23 at different x.
    for i in range(0, 6):
        frames[i, 10:30, 5:25] = (230, 30, 30)
    for i in range(14, 24):
        frames[i, 10:30, 35:55] = (230, 30, 30)
    # Subject B (blue) enters mid-video at frame 10..23, swaps to green at frame 18!
    for i in range(10, 18):
        frames[i, 36:56, 10:30] = (30, 30, 230)
    for i in range(18, 24):
        frames[i, 36:56, 10:30] = (30, 230, 30)

    vpath = _make_video(tmp_path / "dynamic_scene.mp4", frames, fps=4.0)

    def fake_tracker(frames_rgb, eff_fps, sample, cfg):
        # Returns 3 raw tracks: track 1 (A part 1), track 2 (A part 2 after exit), track 3 (B mid-entry).
        t1 = SubjectTrack(
            track_id=1,
            label="red_obj",
            observations=[
                TrackObservation(
                    frame_idx=i,
                    timestamp_sec=i / eff_fps,
                    bbox_xyxy=(5, 10, 25, 30),
                    mask=pack_mask(_rect_mask(h, w, 5, 10, 25, 30)),
                    mask_area=400,
                )
                for i in range(0, 6)
            ],
        )
        t2 = SubjectTrack(
            track_id=2,
            label="red_obj",
            observations=[
                TrackObservation(
                    frame_idx=i,
                    timestamp_sec=i / eff_fps,
                    bbox_xyxy=(35, 10, 55, 30),
                    mask=pack_mask(_rect_mask(h, w, 35, 10, 55, 30)),
                    mask_area=400,
                )
                for i in range(14, 24)
            ],
        )
        t3 = SubjectTrack(
            track_id=3,
            label="blue_obj",
            observations=[
                TrackObservation(
                    frame_idx=i,
                    timestamp_sec=i / eff_fps,
                    bbox_xyxy=(10, 36, 30, 56),
                    mask=pack_mask(_rect_mask(h, w, 10, 36, 30, 56)),
                    mask_area=400,
                )
                for i in range(10, 24)
            ],
        )
        return [t1, t2, t3]

    batch_sizes_seen: List[int] = []

    def counting_encoder(crops):
        batch_sizes_seen.append(len(crops))
        return _color_encoder(crops)

    mod = DynSCEvalModule(
        {
            "tracker_fn": fake_tracker,
            "encoder_fn": counting_encoder,
            "encoder_batch_size": 8,
            "eval_fps": 4.0,
            "smoothing_window": 1,
            "break_threshold": 0.25,
            "max_gap_frames": 6,
            "enable_exit_reid": True,
            "reid_max_gap_frames": 12,
            "reid_cosine_threshold": 0.15,
        }
    )
    pipe = Pipeline([mod], allow_provenance=["adapted"])
    pipe.start()
    sample = Sample(
        path=vpath,
        is_video=True,
        caption=CaptionMetadata(text="A red ball and a blue cube", length=26),
    )
    pipe.process_sample(sample)
    report_path = tmp_path / "report.json"
    pipe._sidecars.bind(report_path)

    # 30 total crops (6 + 10 + 14) with batch_size=8 -> [8, 8, 8, 6].
    assert batch_sizes_seen == [8, 8, 8, 6]

    qm = sample.quality_metrics
    assert qm is not None
    # Track 1+2 merged by Re-ID (0 breaks), Track 3 mid-entry swapped at frame 18 (1 break) -> SR=0.5.
    assert qm.dynsc_break_track_ratio == pytest.approx(0.5)
    assert qm.dynsc_events_per_100s > 0.0
    assert qm.dynsc_endpoint_drift > 0.2
    assert sample.metadata["dynsc_eval_provenance"] == "adapted"
    assert sample.metadata["dynsc_eval_status"] == "ok"

    ref = SidecarRef(**sample.metadata["sidecar_refs"]["dynsc_eval"])
    rec = SidecarReader.read(ref, pipe._sidecars.directory)
    assert rec.status == "ok" and rec.record is not None
    p = rec.record.payload
    assert p["provenance"] == "adapted"
    assert p["summary"]["num_valid_tracks"] == 2
    assert p["summary"]["total_break_events"] == 1
    assert p["memory"]["compression_ratio"] == pytest.approx(8.0, abs=0.1)
    assert len(p["tracks"][0]["reid_merges"]) == 1
    assert p["tracks"][1]["first_frame"] == 10
    assert p["events"][0]["peak_frame"] == 18


def test_dynsc_eval_zero_valid_tracks_in_pipeline_sets_none_and_sidecar(tmp_path):
    frames = np.full((8, 48, 48, 3), 80, dtype=np.uint8)
    vpath = _make_video(tmp_path / "empty_scene.mp4", frames, fps=4.0)
    mod = DynSCEvalModule(
        {
            "tracker_fn": lambda *a: [],
            "encoder_fn": _color_encoder,
            "eval_fps": 4.0,
        }
    )
    pipe = Pipeline([mod], allow_provenance=["adapted"])
    pipe.start()
    sample = Sample(path=vpath, is_video=True)
    pipe.process_sample(sample)
    pipe._sidecars.bind(tmp_path / "report.json")

    qm = sample.quality_metrics
    if qm is not None:
        for fname in (
            "dynsc_break_track_ratio",
            "dynsc_events_per_100s",
            "dynsc_adjacent_distance",
            "dynsc_endpoint_drift",
            "dynsc_mean_deviation",
            "dynsc_max_deviation",
        ):
            assert getattr(qm, fname) is None
    assert sample.metadata["dynsc_eval_status"] == "not_applicable"
    assert any("not applicable" in issue.message.lower() for issue in sample.validation_issues)
    ref = SidecarRef(**sample.metadata["sidecar_refs"]["dynsc_eval"])
    rec = SidecarReader.read(ref, pipe._sidecars.directory)
    assert rec.status == "ok" and rec.record is not None
    assert rec.record.payload["status"] == "not_applicable"
    assert rec.record.payload["reason"] == "no_valid_tracks"


def test_dynsc_eval_in_memory_rgb_disk_free(monkeypatch):
    """DynSC-Eval must run completely disk-free when fed InMemoryMedia."""
    h, w, t = 48, 48, 8
    arr = np.full((t, h, w, 3), 110, dtype=np.uint8)
    arr[:, 8:32, 8:32] = (220, 40, 40)

    def fake_tracker(frames_rgb, eff_fps, sample, cfg):
        return [
            SubjectTrack(
                track_id=1,
                label="obj",
                observations=[
                    TrackObservation(
                        frame_idx=i,
                        timestamp_sec=i / eff_fps,
                        bbox_xyxy=(8, 8, 32, 32),
                        mask=pack_mask(_rect_mask(h, w, 8, 8, 32, 32)),
                        mask_area=24 * 24,
                    )
                    for i in range(frames_rgb.shape[0])
                ],
            )
        ]

    mod = DynSCEvalModule(
        {
            "tracker_fn": fake_tracker,
            "encoder_fn": _color_encoder,
            "eval_fps": 4.0,
        }
    )
    pipe = Pipeline([mod], allow_provenance=["adapted"])
    pipe.start()
    entry = media(frames=arr, fps=4.0, sample_id="rgb-dynsc-1")
    with monkeypatch.context() as patch:
        calls = forbid_disk(patch)
        with runtime.pipeline_context(pipe), pipe._scoped_in_memory_inputs([entry]):
            sample = entry.to_sample()
            pipe.process_sample(sample)
        assert calls == []
    assert sample.quality_metrics is not None
    assert sample.quality_metrics.dynsc_break_track_ratio == 0.0
    assert sample.quality_metrics.dynsc_endpoint_drift == pytest.approx(0.0, abs=1e-6)


def test_dinov3_gated_repo_fails_closed_without_silent_fallback(monkeypatch):
    """Requesting dinov3_vitl16 when gated must fail cleanly, never silently swap to DINOv2."""
    import sys
    import types

    class GatedRepoError(RuntimeError):
        pass

    class FakeAutoImageProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise GatedRepoError(
                "401 Client Error: Access to repo facebook/dinov3-vitl16-pretrain-lvd1689m is restricted"
            )

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise AssertionError("Should not reach AutoModel after gated processor error")

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoImageProcessor = FakeAutoImageProcessor  # type: ignore[attr-defined]
    fake_tf.AutoModel = FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    mod = DynSCEvalModule(
        {
            "encoder_variant": "dinov3_vitl16",
            "tracker_fn": lambda *a: [],
            "device": "cpu",
        }
    )
    mod.setup()
    assert mod._ml_available is False
    assert mod._backend is None
    assert mod._dino_model is None
