import numpy as np

from tests.modules.conftest import _test_module_basics


def test_prism_iqa_monotone_and_structured_defects():
    from ayase.modules.prism_iqa import _ISSUES, _LEVELS, _ordinal_scores

    logits = np.full((len(_ISSUES), 4), -15.0)
    logits[:, 0] = 15
    index = list(_ISSUES).index("visible_noise")
    scores = []
    for level in range(4):
        logits[index] = -15
        logits[index, level] = 15
        score, defects = _ordinal_scores(logits)
        scores.append(score)
        assert defects["visible_noise"] == _LEVELS[level]
    assert all(before > after for before, after in zip(scores, scores[1:]))
    assert all(0 <= score <= 1 for score in scores)


def test_prism_iqa_reports_severe_and_critical_once(image_sample, monkeypatch):
    from ayase.models import ValidationSeverity
    from ayase.modules.prism_iqa import PrISMIQAModule, _ISSUES

    _test_module_basics(PrISMIQAModule, "prism_iqa")
    module = PrISMIQAModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    logits = np.full((len(_ISSUES), 4), -15.0)
    logits[:, 0] = 15
    for issue, level in (("visible_noise", 2), ("low_clarity", 3)):
        index = list(_ISSUES).index(issue)
        logits[index, 0] = -15
        logits[index, level] = 15
    monkeypatch.setattr(module, "_infer_logits", lambda image: logits)
    for _ in range(2):
        assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.prism_iqa_defects["low_clarity"] == "critical"
    issues = {issue.details["defect"]: issue.severity for issue in image_sample.validation_issues}
    assert issues == {"visible_noise": ValidationSeverity.WARNING, "low_clarity": ValidationSeverity.ERROR}
    assert len(image_sample.validation_issues) == 2

def test_prism_iqa_resolves_conflicting_global_diagnoses():
    from ayase.modules.prism_iqa import _ISSUES, _ordinal_scores

    logits = np.full((len(_ISSUES), 4), -15.0)
    logits[:, 0] = 15
    logits[list(_ISSUES).index("overexposure")] = [-15, -15, 15, -15]
    logits[list(_ISSUES).index("underexposure")] = [-15, -15, -15, 15]
    _, defects = _ordinal_scores(logits)
    assert defects["overexposure"] == "absent"
    assert defects["underexposure"] == "critical"
