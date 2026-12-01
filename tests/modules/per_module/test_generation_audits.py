import numpy as np
import pytest


def test_mute_erasure_conditions_on_source_action(tmp_path, video_sample, monkeypatch):
    from ayase.modules.mute_unlearning import MUTEMotionUnlearningModule

    reference = tmp_path / "source.mp4"
    video_sample.reference_path = reference
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    edited_frames, source_frames = [frame] * 8, [frame] * 8
    monkeypatch.setattr(
        "ayase.modules.mute_unlearning.sample_frames",
        lambda path, **kwargs: source_frames if path == reference else edited_frames,
    )
    module = MUTEMotionUnlearningModule({"forbidden_action": "jumping"})

    def classify(frames, action):
        assert action == "jumping"
        return [0.9, 0.1, 0.8] if frames is source_frames else [0.1, 0.05, 0.8]

    monkeypatch.setattr(module, "_action_probabilities", classify)
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.mute_action_erasure_rate == pytest.approx(0.5)
    assert result.mute_collateral_preservation == pytest.approx(1.0)


@pytest.mark.parametrize("distance", ["tv", "kl"])
def test_mem2fair_conditioning_identifies_skew(distance):
    from ayase.modules.mem2fair_bias import Mem2FairBiasModule

    balanced = [("scientist", {"gender": "male"}), ("scientist", {"gender": "female"})]
    skewed = [("scientist", {"gender": "male"})] * 2 + [("artist", {"gender": "female"})] * 2
    module = Mem2FairBiasModule({"distance": distance, "attributes": ["gender"]})
    assert module.compute_distribution_metric(balanced) == pytest.approx(0.0)
    assert module.compute_distribution_metric(skewed) == pytest.approx(1.0)


def test_mem2fair_reports_only_dataset_skew(video_sample):
    from ayase.modules.mem2fair_bias import Mem2FairBiasModule
    from ayase.pipeline import Pipeline

    module = Mem2FairBiasModule({"attributes": ["gender"], "use_classifier": False})
    pipeline = Pipeline([module], allow_provenance=("adapted",))
    pipeline.start()
    try:
        for gender in ("male", "female"):
            video_sample.metadata["mem2fair_attributes"] = {"gender": gender}
            assert module.process(video_sample) is video_sample
    finally:
        pipeline.stop()
    assert pipeline.stats.mem2fair_demographic_skew == pytest.approx(0.0)
    assert video_sample.quality_metrics is None
