import numpy as np

from tests.modules.conftest import _test_module_basics


def test_chronolock_privacy_basics():
    from ayase.modules.chronolock_privacy import ChronoLockPrivacyModule

    _test_module_basics(ChronoLockPrivacyModule, "chronolock_privacy")
    assert ChronoLockPrivacyModule.resolved_implementation_status() == "approximate"


def test_chronolock_privacy_skips_image_and_missing_ref(image_sample, video_sample):
    from ayase.modules.chronolock_privacy import ChronoLockPrivacyModule

    mod = ChronoLockPrivacyModule()
    assert mod.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None

    assert mod.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None


def test_chronolock_privacy_invariants():
    from ayase.modules.chronolock_privacy import _chronolock_metrics

    rng = np.random.default_rng(7)
    clean = rng.uniform(0.2, 0.8, size=(16, 32, 32, 3)).astype(np.float32)

    # 1. Identical videos: perfect imperceptibility, zero protection.
    imp, temp, bnd, prot = _chronolock_metrics(clean, clean, chunk_size=8)
    assert imp == 1.0
    assert temp == 0.0
    assert bnd == 0.0
    assert prot == 0.0

    # 2. Purely static imperceptible perturbation: low temporal disruption & boundary mismatch.
    static_noise = rng.choice([-0.03, 0.03], size=(1, 32, 32, 3)).astype(np.float32)
    static_prot = np.clip(clean + static_noise, 0.0, 1.0)
    s_imp, s_temp, s_bnd, s_prot = _chronolock_metrics(static_prot, clean, chunk_size=8)
    assert s_imp > 0.65
    assert s_temp < 0.01
    assert s_bnd == 0.0
    assert s_prot < 0.05

    # 3. ChronoLock-style temporally alternating + chunk-boundary modulated perturbation.
    base_pattern = rng.choice([-0.025, 0.025], size=(32, 32, 3)).astype(np.float32)
    chrono_delta = np.empty_like(clean)
    for t in range(16):
        sign = 1.0 if t % 2 == 0 else -1.0
        # Extra polarity flip & amplitude boost at chunk boundary (t=8)
        boost = 2.0 if t >= 8 else 0.5
        chrono_delta[t] = (sign * boost if t == 8 else sign * 0.4) * base_pattern
    chrono_prot = np.clip(clean + chrono_delta, 0.0, 1.0)
    c_imp, c_temp, c_bnd, c_prot = _chronolock_metrics(chrono_prot, clean, chunk_size=8)
    assert c_imp > 0.65
    assert c_temp > 0.5
    assert c_bnd > 0.4
    assert c_prot > s_prot + 0.4

    # 4. Grossly visible distortion ruins imperceptibility and degrades protection score.
    gross = np.clip(clean + rng.uniform(-0.8, 0.8, size=clean.shape).astype(np.float32), 0.0, 1.0)
    g_imp, _, _, g_prot = _chronolock_metrics(gross, clean, chunk_size=8)
    assert g_imp < 0.1
    assert g_prot < c_prot


def test_chronolock_privacy_video_pair(tmp_path):
    import cv2
    from ayase.models import Sample
    from ayase.modules.chronolock_privacy import ChronoLockPrivacyModule

    clean_path = tmp_path / "clean.avi"
    prot_path = tmp_path / "protected.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    w_clean = cv2.VideoWriter(str(clean_path), fourcc, 10.0, (48, 48))
    w_prot = cv2.VideoWriter(str(prot_path), fourcc, 10.0, (48, 48))
    rng = np.random.default_rng(123)
    for t in range(16):
        base = np.full((48, 48, 3), 120 + t, dtype=np.uint8)
        w_clean.write(base)
        delta = (10 if t % 2 == 0 else -10) * (2 if t == 8 else 1)
        perturbed = np.clip(base.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        w_prot.write(perturbed)
    w_clean.release()
    w_prot.release()

    sample = Sample(path=prot_path, reference_path=clean_path, is_video=True)
    mod = ChronoLockPrivacyModule({"chunk_size": 8})
    result = mod.process(sample)
    assert result is sample
    assert sample.quality_metrics is not None
    assert 0.0 <= sample.quality_metrics.chronolock_imperceptibility <= 1.0
    assert sample.quality_metrics.chronolock_temporal_disruption > 0.3
    assert sample.quality_metrics.chronolock_protection_score > 0.3
