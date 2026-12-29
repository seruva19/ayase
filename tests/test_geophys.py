"""Offline unit and contract tests for GeoPhys latent-trajectory plausibility."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pytest

from ayase.groups import CandidateGroup, GroupRankingPolicy
from ayase.in_memory import InMemoryMedia
from ayase.models import QualityMetrics, Sample
from ayase.modules.geophys import (
    GEOPHYS_EPS,
    GEOPHYS_SIGNAL_KEYS,
    CalibrationMismatchError,
    CalibrationPoolEntry,
    GeoPhysCalibrationPool,
    GeoPhysModule,
    build_encoder_config,
    compute_anomaly_scores,
    compute_encoder_signature,
    compute_gram_signals,
    compute_gram_signals_from_gram,
    midrank_percentiles,
    preprocess_frames,
    sample_video_frames,
)
from ayase.pipeline import AyasePipeline, Pipeline
from ayase.sidecar import SidecarReader, SidecarRef
from tests.modules.conftest import _test_module_basics


def _write_synthetic_video(path: Path, frames_rgb: List[np.ndarray], fps: float = 8.0) -> Path:
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened()
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def _make_smooth_video_frames(n: int = 12, speed: float = 4.0, seed_offset: int = 0) -> List[np.ndarray]:
    frames = []
    for i in range(n):
        fr = np.full((64, 80, 3), 40, dtype=np.uint8)
        cx = int(12 + (i * speed + seed_offset) % 52)
        cv2.circle(fr, (cx, 32), 8, (220, 120, 60), -1)
        frames.append(fr)
    return frames


def _make_chaotic_video_frames(n: int = 12) -> List[np.ndarray]:
    rng = np.random.default_rng(12345)
    frames = []
    for _ in range(n):
        fr = rng.integers(0, 255, size=(64, 80, 3), dtype=np.uint8)
        frames.append(fr)
    return frames


def _deterministic_frame_encoder(prepped_rgb: np.ndarray) -> np.ndarray:
    """Fast deterministic feature extractor mapping [T, 224, 224, 3] -> [T, 16]."""
    arr = prepped_rgb.astype(np.float64) / 255.0
    # 2x2 spatial grid mean RGB (12 dims) + global std RGB (3 dims) + luma mean (1 dim)
    h2, w2 = arr.shape[1] // 2, arr.shape[2] // 2
    q00 = arr[:, :h2, :w2, :].mean(axis=(1, 2))
    q01 = arr[:, :h2, w2:, :].mean(axis=(1, 2))
    q10 = arr[:, h2:, :w2, :].mean(axis=(1, 2))
    q11 = arr[:, h2:, w2:, :].mean(axis=(1, 2))
    gstd = arr.std(axis=(1, 2))
    luma = arr.mean(axis=(1, 2, 3), keepdims=False)[:, None]
    return np.concatenate([q00, q01, q10, q11, gstd, luma], axis=1)


def _trajectory_encoder_from_tag(tag_to_traj: Dict[int, np.ndarray]):
    """Encode a video whose pixel [0,0,0] carries an integer trajectory ID."""

    def _encode(prepped_rgb: np.ndarray) -> np.ndarray:
        tag = int(round(float(prepped_rgb[0, 0, 0, 0])))
        traj = tag_to_traj[tag]
        return traj[: prepped_rgb.shape[0]]

    return _encode


def _make_tagged_rgb_sample(tag: int, n_frames: int = 12, cid: str = "c0") -> InMemoryMedia:
    arr = np.full((n_frames, 32, 32, 3), tag, dtype=np.uint8)
    return InMemoryMedia(frames=arr, content_version="v1", fps=8.0, candidate_id=cid)


def test_geophys_module_basics_and_test_mode(monkeypatch):
    _test_module_basics(GeoPhysModule, "geophys")
    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    mod = GeoPhysModule()
    mod.setup()
    assert mod._ml_available is False
    assert mod._model is None


def test_sample_video_frames_and_preprocessing_exact():
    frames = [np.full((40, 80, 3), i, dtype=np.uint8) for i in range(130)]
    sampled = sample_video_frames(frames, max_frames=60)
    # Upstream rule: step = 130 // 60 = 2; frames[::2][:60] -> indices 0, 2, ..., 118
    assert len(sampled) == 60
    assert [int(f[0, 0, 0]) for f in sampled[:5]] == [0, 2, 4, 6, 8]
    assert int(sampled[-1][0, 0, 0]) == 118

    direct = preprocess_frames(sampled[:4], prep="direct")
    hf = preprocess_frames(sampled[:4], prep="hf")
    assert direct.shape == (4, 224, 224, 3)
    assert hf.shape == (4, 224, 224, 3)


def test_gram_signals_exact_upstream_math():
    # Straight constant-velocity trajectory -> zero curvature, angle std, speed CV, accel, prederr.
    t = np.arange(16, dtype=np.float64)[:, None]
    u = np.array([[1.0, 2.0, -0.5, 0.25]], dtype=np.float64)
    z_straight = t @ u + np.array([[0.3, -0.2, 0.7, 1.1]])
    sig_straight = compute_gram_signals(z_straight)
    assert sig_straight["curv"] < 1e-3
    assert sig_straight["angcons"] < 1e-6
    assert sig_straight["speedcv"] < 1e-8
    assert sig_straight["accel"] < 1e-10
    assert sig_straight["prederr"] < 1e-5

    # Exact bit-level agreement with upstream geophys/signals.py on random trajectory.
    rng = np.random.default_rng(7)
    z = rng.normal(size=(20, 32))
    g = z @ z.T
    got = compute_gram_signals_from_gram(g)

    gv = g[1:, 1:] - g[1:, :-1] - g[:-1, 1:] + g[:-1, :-1]
    sq = np.diagonal(gv).copy()
    dot = np.diagonal(gv, offset=1).copy()
    s = np.sqrt(np.clip(sq, 0, None))
    cos = dot / (s[:-1] * s[1:] + GEOPHYS_EPS)
    ang = np.arccos(np.clip(cos, -1 + 1e-7, 1 - 1e-7))
    a2 = sq[1:] - 2 * dot + sq[:-1]
    an = np.sqrt(np.clip(a2, 0, None))

    assert got["curv"] == pytest.approx(float(np.nanmean(ang)), abs=1e-12)
    assert got["angcons"] == pytest.approx(float(np.nanstd(ang)), abs=1e-12)
    assert got["speedcv"] == pytest.approx(float(np.nanstd(s) / (np.nanmean(s) + GEOPHYS_EPS)), abs=1e-12)
    assert got["accel"] == pytest.approx(float(np.nanmean(a2)), abs=1e-12)
    assert got["prederr"] == pytest.approx(float(np.nanmean(an / (s[:-1] + GEOPHYS_EPS))), abs=1e-12)

    # Chaotic / zigzag trajectory must have much higher curvature and prediction error.
    z_zig = z_straight.copy()
    z_zig[1::2] += np.array([0.0, 0.0, 8.0, -8.0])
    sig_zig = compute_gram_signals(z_zig)
    assert sig_zig["curv"] > sig_straight["curv"] + 0.5
    assert sig_zig["accel"] > sig_straight["accel"] + 1.0
    assert sig_zig["prederr"] > sig_straight["prederr"] + 0.5


def test_midrank_percentiles_ties_and_permutation_invariance():
    # Exact tie mid-rank check on 1 column: ref = [1, 2, 2, 3]
    r = np.array([[1.0], [2.0], [2.0], [3.0]])
    x = np.array([[0.5], [1.0], [2.0], [3.0], [4.0]])
    p = midrank_percentiles(x, r)[:, 0]
    assert p[0] == pytest.approx(0.0)
    assert p[1] == pytest.approx(1.0 / 8.0)  # (0 + 1) / 8
    assert p[2] == pytest.approx(0.5)  # (1 + 3) / 8
    assert p[3] == pytest.approx(7.0 / 8.0)  # (3 + 4) / 8
    assert p[4] == pytest.approx(1.0)

    # All equal values -> exactly 0.5
    eq = np.full((5, 5), 42.0)
    anom, pct = compute_anomaly_scores(eq, eq)
    assert np.allclose(pct, 0.5)
    assert np.allclose(anom, 0.5)

    # Permutation invariance on both reference and queries
    rng = np.random.default_rng(99)
    ref_mat = rng.normal(size=(15, 5))
    query_mat = rng.normal(size=(7, 5))
    perm_r = rng.permutation(15)
    perm_q = rng.permutation(7)

    a1, p1 = compute_anomaly_scores(query_mat, ref_mat)
    a2, p2 = compute_anomaly_scores(query_mat[perm_q], ref_mat[perm_r])
    inv_q = np.argsort(perm_q)
    assert np.allclose(a1, a2[inv_q], atol=1e-12)
    assert np.allclose(p1, p2[inv_q], atol=1e-12)


def test_calibration_pool_cache_fingerprint_and_encoder_mismatch(tmp_path):
    pool_dir = tmp_path / "cal_pool"
    pool_dir.mkdir()
    for idx in range(4):
        _write_synthetic_video(
            pool_dir / f"ref_{idx}.mp4",
            _make_smooth_video_frames(n=10, speed=2.0 + idx, seed_offset=idx * 5),
        )
    cache_path = tmp_path / "cal_cache.json"

    calls = {"count": 0}

    def counting_encoder(frames_rgb: np.ndarray) -> np.ndarray:
        calls["count"] += 1
        return _deterministic_frame_encoder(frames_rgb)

    mod1 = GeoPhysModule(
        {
            "mode": "rate",
            "encoder_variant": "dinov2_vitl14",
            "calibration_pool_path": str(pool_dir),
            "calibration_cache_path": str(cache_path),
            "encoder_fn": counting_encoder,
        }
    )
    mod1.setup()
    assert cache_path.is_file()
    assert mod1._pool_cache_hit is False
    assert calls["count"] == 4
    fp1 = mod1.calibration_pool.pool_fingerprint

    # Second run with same pool/cache must be a 100% cache hit (0 encoder calls).
    calls["count"] = 0
    mod2 = GeoPhysModule(
        {
            "mode": "rate",
            "encoder_variant": "dinov2_vitl14",
            "calibration_pool_path": str(pool_dir),
            "calibration_cache_path": str(cache_path),
            "expected_pool_fingerprint": fp1,
            "encoder_fn": counting_encoder,
        }
    )
    mod2.setup()
    assert mod2._pool_cache_hit is True
    assert calls["count"] == 0
    assert mod2.calibration_pool.pool_fingerprint == fp1

    # Changing encoder_variant, readout_layer, or preprocessing must reject cached pool.
    for bad_cfg in [
        {"encoder_variant": "dinov3_vitl16"},
        {"encoder_variant": "dinov2_vitl14", "readout_layer": 18},
        {"encoder_variant": "dinov2_vitl14", "preprocessing": "hf"},
        {"encoder_variant": "dinov2_vitl14", "max_frames": 30},
    ]:
        bad_mod = GeoPhysModule(
            {
                **bad_cfg,
                "calibration_cache_path": str(cache_path),
                "encoder_fn": counting_encoder,
            }
        )
        with pytest.raises(CalibrationMismatchError):
            bad_mod.setup()

    # Mutating the calibration pool directory invalidates the immutable cache.
    _write_synthetic_video(pool_dir / "ref_extra.mp4", _make_smooth_video_frames(n=10, speed=9.0))
    mod_mut = GeoPhysModule(
        {
            "encoder_variant": "dinov2_vitl14",
            "calibration_pool_path": str(pool_dir),
            "calibration_cache_path": str(cache_path),
            "encoder_fn": counting_encoder,
        }
    )
    with pytest.raises(CalibrationMismatchError):
        mod_mut.setup()


def test_single_rate_without_pool_rejected_and_preserves_raw_features(tmp_path):
    vpath = _write_synthetic_video(tmp_path / "single.mp4", _make_smooth_video_frames(n=10))
    report_path = tmp_path / "report.json"

    mod = GeoPhysModule(
        {
            "mode": "rate",
            "encoder_variant": "dinov2_vitl14",
            "encoder_fn": _deterministic_frame_encoder,
        }
    )
    pipe = Pipeline([mod])
    pipe._sidecars.bind(report_path)
    mod.setup()

    sample = Sample(path=vpath, is_video=True)
    mod.process(sample)
    mod.post_process([sample])

    assert sample.quality_metrics is not None
    # All 5 raw trajectory features are preserved
    assert sample.quality_metrics.geophys_curvature is not None
    assert sample.quality_metrics.geophys_angular_consistency is not None
    assert sample.quality_metrics.geophys_speed_variation is not None
    assert sample.quality_metrics.geophys_acceleration is not None
    assert sample.quality_metrics.geophys_prediction_error is not None
    # Relative anomaly MUST be None (rejected without external pool)
    assert sample.quality_metrics.geophys_anomaly is None
    assert any("calibration pool" in i.message.lower() for i in sample.validation_issues)

    ref = SidecarRef(**sample.metadata["sidecar_refs"]["geophys"])
    rec = SidecarReader.read(ref, report_path.parent)
    assert rec.status == "ok" and rec.record is not None
    assert rec.record.payload["status"] == "missing_calibration_pool"
    assert rec.record.payload["operation_mode"] == "rate"
    assert rec.record.payload["geophys_anomaly"] is None

    # Direct rate([single]) API also raises ValueError without external pool.
    with pytest.raises(ValueError, match="external immutable calibration pool"):
        mod.rate([sample])


def test_fixed_pool_neighbor_invariance_vs_ingroup_dependence():
    # Create 4 distinct trajectories with strictly increasing irregularity (tags 10, 20, 30, 40)
    t = np.arange(12, dtype=np.float64)[:, None]
    u = np.array([[1.0, 0.5, 0.2, -0.3]])
    rng = np.random.default_rng(42)
    noise = rng.normal(size=(12, 4))

    tag_trajs = {
        10: t @ u + 0.02 * noise,  # very smooth
        20: t @ u + 0.25 * noise,  # moderate
        30: t @ u + 1.20 * noise,  # rough
        40: t @ u + 5.00 * noise,  # extreme anomaly
    }
    enc_cfg = build_encoder_config("dinov2_vitl14")
    pool_entries = [
        CalibrationPoolEntry(
            entry_id=f"pool_{k}",
            content_fingerprint=f"fp_{k}",
            signals=compute_gram_signals(t @ u + (0.05 + 0.3 * k) * noise),
        )
        for k in range(8)
    ]
    pool = GeoPhysCalibrationPool.build(pool_entries, enc_cfg, source_description="synthetic_pool")

    enc_fn = _trajectory_encoder_from_tag(tag_trajs)
    mod_fixed = GeoPhysModule(
        {
            "mode": "rate",
            "encoder_variant": "dinov2_vitl14",
            "calibration_pool": pool,
            "encoder_fn": enc_fn,
        }
    )
    mod_fixed.setup()

    # Fixed external pool: adding neighbors C and D does NOT change scores of A and B.
    pair_only = mod_fixed.rate(
        [_make_tagged_rgb_sample(10, cid="A"), _make_tagged_rgb_sample(20, cid="B")]
    )
    with_neighbors = mod_fixed.rate(
        [
            _make_tagged_rgb_sample(10, cid="A"),
            _make_tagged_rgb_sample(20, cid="B"),
            _make_tagged_rgb_sample(30, cid="C"),
            _make_tagged_rgb_sample(40, cid="D"),
        ]
    )
    assert pair_only[0]["geophys_anomaly"] == pytest.approx(with_neighbors[0]["geophys_anomaly"], abs=1e-12)
    assert pair_only[1]["geophys_anomaly"] == pytest.approx(with_neighbors[1]["geophys_anomaly"], abs=1e-12)
    assert pair_only[0]["geophys_anomaly"] < pair_only[1]["geophys_anomaly"]

    # In-group mode (no external pool): adding high-anomaly neighbors DOES change A & B's percentiles.
    mod_ingroup = GeoPhysModule(
        {
            "mode": "pick",
            "encoder_variant": "dinov2_vitl14",
            "encoder_fn": enc_fn,
        }
    )
    mod_ingroup.setup()
    pick_ab = mod_ingroup.pick(
        [_make_tagged_rgb_sample(10, cid="A"), _make_tagged_rgb_sample(20, cid="B")]
    )
    pick_abcd = mod_ingroup.pick(
        [
            _make_tagged_rgb_sample(10, cid="A"),
            _make_tagged_rgb_sample(20, cid="B"),
            _make_tagged_rgb_sample(30, cid="C"),
            _make_tagged_rgb_sample(40, cid="D"),
        ]
    )
    assert pick_ab.calibration_source == "in_group"
    assert pick_abcd.calibration_source == "in_group"
    # In [A, B], B is rank 2/2 -> percentile 0.75; in [A, B, C, D], B is rank 2/4 -> percentile 0.375!
    assert pick_ab.scores[1] == pytest.approx(0.75, abs=1e-6)
    assert pick_abcd.scores[1] == pytest.approx(0.375, abs=1e-6)
    assert pick_ab.scores[1] != pytest.approx(pick_abcd.scores[1], abs=1e-2)


def test_compare_and_pick_ties_symmetry_and_permutations():
    t = np.arange(12, dtype=np.float64)[:, None]
    u = np.array([[1.0, 0.5, 0.2, -0.3]])
    rng = np.random.default_rng(101)
    noise = rng.normal(size=(12, 4))
    tag_trajs = {
        10: t @ u + 0.01 * noise,
        11: t @ u + 0.01 * noise,  # exact tie with 10
        20: t @ u + 0.60 * noise,
        30: t @ u + 2.50 * noise,
    }
    mod = GeoPhysModule(
        {
            "mode": "compare",
            "encoder_variant": "dinov2_vitl14",
            "encoder_fn": _trajectory_encoder_from_tag(tag_trajs),
        }
    )
    mod.setup()

    # Exact tie in compare
    tie_res = mod.compare(
        _make_tagged_rgb_sample(10, cid="A1"),
        _make_tagged_rgb_sample(11, cid="A2"),
    )
    assert tie_res.winner == "tie"
    assert tie_res.confidence == 0.0
    assert tie_res.score_a == pytest.approx(0.5)
    assert tie_res.score_b == pytest.approx(0.5)

    # Antisymmetry on (A, B) vs (B, A)
    ab = mod.compare(_make_tagged_rgb_sample(10, cid="good"), _make_tagged_rgb_sample(30, cid="bad"))
    ba = mod.compare(_make_tagged_rgb_sample(30, cid="bad"), _make_tagged_rgb_sample(10, cid="good"))
    assert ab.winner == "a" and ab.plausible_id == "good" and ab.implausible_id == "bad"
    assert ba.winner == "b" and ba.plausible_id == "good" and ba.implausible_id == "bad"
    assert ab.margin == pytest.approx(ba.margin, abs=1e-12)

    # Permutation invariance in pick + tie reporting
    cands_1 = [
        _make_tagged_rgb_sample(30, cid="worst"),
        _make_tagged_rgb_sample(10, cid="best_a"),
        _make_tagged_rgb_sample(20, cid="mid"),
    ]
    cands_2 = [
        _make_tagged_rgb_sample(20, cid="mid"),
        _make_tagged_rgb_sample(30, cid="worst"),
        _make_tagged_rgb_sample(10, cid="best_a"),
    ]
    p1 = mod.pick(cands_1)
    p2 = mod.pick(cands_2)
    assert p1.winner_id == "best_a"
    assert p2.winner_id == "best_a"
    assert p1.scores[1] == pytest.approx(p2.scores[2], abs=1e-12)

    # Tied winners both reported
    ptie = mod.pick(
        [
            _make_tagged_rgb_sample(30, cid="worst"),
            _make_tagged_rgb_sample(10, cid="tie1"),
            _make_tagged_rgb_sample(11, cid="tie2"),
        ]
    )
    assert ptie.tied_indices == [1, 2]


def test_geophys_pipeline_evaluate_group_in_memory_rgb_and_sidecar(tmp_path):
    t = np.arange(10, dtype=np.float64)[:, None]
    u = np.array([[1.0, 0.2, -0.4, 0.8]])
    rng = np.random.default_rng(77)
    noise = rng.normal(size=(10, 4))
    tag_trajs = {
        10: t @ u + 0.01 * noise,
        20: t @ u + 0.50 * noise,
        30: t @ u + 3.00 * noise,
    }

    sidecar_dir = tmp_path / "sidecars"
    ap = AyasePipeline(
        profile={
            "name": "geophys_rgb_group_test",
            "modules": ["geophys"],
            "module_config": {
                "geophys": {
                    "mode": "pick",
                    "encoder_variant": "dinov2_vitl14",
                    "encoder_fn": _trajectory_encoder_from_tag(tag_trajs),
                }
            },
        },
        sidecar_dir=sidecar_dir,
    )
    group = CandidateGroup(
        group_id="grp_geophys_rgb",
        candidates=[
            InMemoryMedia(frames=np.full((10, 32, 32, 3), 30, dtype=np.uint8), content_version="v1", fps=8.0, candidate_id="c_bad"),
            InMemoryMedia(frames=np.full((10, 32, 32, 3), 10, dtype=np.uint8), content_version="v1", fps=8.0, candidate_id="c_good"),
            InMemoryMedia(frames=np.full((10, 32, 32, 3), 20, dtype=np.uint8), content_version="v1", fps=8.0, candidate_id="c_mid"),
        ],
    )
    res = ap.evaluate_group(
        group,
        ranking_policy=GroupRankingPolicy(ranking_metric="geophys_anomaly", higher_is_better=False),
    )
    assert res.complete is True
    assert res.winner_id == "c_good"
    scores_by_id = {
        s.metadata["candidate_id"]: s.quality_metrics.geophys_anomaly for s in res.results
    }
    assert scores_by_id["c_good"] < scores_by_id["c_mid"] < scores_by_id["c_bad"]
    for s in res.results:
        ref = SidecarRef(**s.metadata["sidecar_refs"]["geophys"])
        rec = SidecarReader.read(ref, sidecar_dir)
        assert rec.status == "ok" and rec.record is not None
        assert rec.record.payload["calibration_source"] == "in_group"
        assert rec.record.payload["group_size"] == 3


def test_dinov3_gated_fails_closed_without_silent_fallback(monkeypatch):
    import sys
    import types

    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            raise RuntimeError(
                f"401 Client Error: Cannot access gated repo {model_id}"
            )

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    mod = GeoPhysModule({"encoder_variant": "dinov3_vitl16", "device": "cpu"})
    mod.setup()
    assert mod._ml_available is False
    assert mod._model is None
    assert mod.encoder_variant == "dinov3_vitl16"


def test_geophys_published_table_cross_check():
    """Verify published GeoPhys-features MAGI-1 selector table when opt-in CSV is provided."""
    import os

    env_csv = os.environ.get("AYASE_GEOPHYS_META_CSV")
    if not env_csv:
        pytest.skip("AYASE_GEOPHYS_META_CSV not set")
    csv_path = Path(env_csv)
    if not csv_path.is_file():
        pytest.skip("AYASE_GEOPHYS_META_CSV file not found")

    groups: Dict[str, List[dict]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            groups.setdefault(row["scenario_id"], []).append(row)

    assert len(groups) == 198
    uniform_means = []
    geophys_means = []
    geophys_pp_means = []
    for rows in groups.values():
        assert len(rows) == 16
        vals = [float(r["physics_iq_score"]) for r in rows]
        uniform_means.append(sum(vals) / len(vals))
        (g_idx,) = [i for i, r in enumerate(rows) if r["picked_by_geophys"] == "True"]
        (gpp_idx,) = [i for i, r in enumerate(rows) if r["picked_by_geophys_plusplus"] == "True"]
        geophys_means.append(vals[g_idx])
        geophys_pp_means.append(vals[gpp_idx])

    assert sum(uniform_means) / len(uniform_means) == pytest.approx(53.76, abs=0.02)
    assert sum(geophys_means) / len(geophys_means) == pytest.approx(63.59, abs=0.02)
    assert sum(geophys_pp_means) / len(geophys_pp_means) == pytest.approx(65.51, abs=0.02)


def test_geophys_lifecycle_dispose_test_mode_reset_cohort_and_provenance(monkeypatch, tmp_path):
    # 1. Config test_mode=True skips loading even when AYASE_TEST_MODE is unset/0
    monkeypatch.setenv("AYASE_TEST_MODE", "0")
    mod_tm = GeoPhysModule({"encoder_variant": "dinov2_vitl14", "test_mode": True})
    mod_tm.setup()
    assert mod_tm._ml_available is False

    # 2. Adapted variant updates instance provenance & deviations without mutating class defaults
    mod_adapted = GeoPhysModule({"encoder_variant": "dinov2_vitb14", "test_mode": True})
    assert GeoPhysModule.provenance["geophys_anomaly"] == "published"
    assert mod_adapted.provenance["geophys_anomaly"] == "adapted"
    assert "geophys_anomaly" in mod_adapted.deviations

    # 3. reset_cohort clears pending samples while preserving pool; on_dispose resets mount state
    vpath = _write_synthetic_video(tmp_path / "clip.mp4", _make_smooth_video_frames(n=8))
    mod = GeoPhysModule(
        {
            "mode": "pick",
            "encoder_variant": "dinov2_vitl14",
            "encoder_fn": _deterministic_frame_encoder,
        }
    )
    mod.on_mount()
    assert mod._mounted is True and mod._ml_available is True
    mod.process(Sample(path=vpath, is_video=True))
    assert len(mod._pending_samples) == 1
    mod.reset_cohort()
    assert mod._pending_samples == []

    mod.on_dispose()
    assert mod._ml_available is False
    assert mod._backend is None
    assert mod._model is None
    # Re-mounting the same instance works cleanly
    mod.on_mount()
    assert mod._ml_available is True
    res = mod.compare(vpath, vpath)
    assert res.winner == "tie"
