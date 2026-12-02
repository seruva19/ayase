"""Emotion accuracy on evaluable face frames."""

from ayase.modules.acc_emo import AccEmoModule


def test_expected_emotion_skips_missing_faces(image_sample, monkeypatch):
    module = AccEmoModule()
    module._classifier = object()
    monkeypatch.setattr(module, "_labels", lambda path: ["happy", None, "sad"])
    image_sample.metadata["expected_emotion"] = "happiness"
    assert module.process(image_sample).quality_metrics.acc_emo == 0.5


def test_unknown_target_stays_unscored(image_sample, monkeypatch):
    module = AccEmoModule()
    module._classifier = object()
    monkeypatch.setattr(module, "_labels", lambda path: ["happy"])
    image_sample.metadata["expected_emotion"] = "other"
    result = module.process(image_sample)
    assert result.quality_metrics is None or result.quality_metrics.acc_emo is None


def test_acc_emo_basics():
    from ..conftest import _test_module_basics

    _test_module_basics(AccEmoModule, "acc_emo")
