"""Offline contract tests for DirectorBench diagnosis reports."""

import pytest

from ayase.models import ValidationSeverity
from tests.modules.conftest import _test_module_basics


@pytest.fixture
def diagnosis_report():
    # Report dimension keys differ from Ayase's metric field names.
    return {
        "dimension_scores": {
            "script": 0.0,
            "video": 0.25,
            "audio": 0.5,
            "cross_modal": 0.75,
            "stability": 0.9,
        },
        "overall_score": 0.61,
        "all_results": [
            {
                "agent_id": "video_eval_agent",
                "metric_name": "temporal_coherence",
                "score": 1.0,
                "checkpoint_results": [
                    {
                        "checkpoint_id": "background_consistency",
                        "raw_value": 5,
                        "normalised": 1.0,
                        "reasoning": "The background stays consistent.",
                        "applicable": True,
                    },
                    {
                        "checkpoint_id": "object_permanence",
                        "raw_value": 0,
                        "normalised": 0.0,
                        "reasoning": "No held objects to evaluate.",
                        "applicable": False,
                    },
                ],
            },
            {
                "agent_id": "video_eval_agent",
                "metric_name": "lighting_consistency",
                "score": 0.25,
                "checkpoint_results": [
                    {
                        "checkpoint_id": "light_direction",
                        "raw_value": 2,
                        "normalised": 0.25,
                        "reasoning": "The key light changes direction between shots.",
                        "applicable": True,
                    },
                ],
            },
        ],
        # A DiagnosisReport need not contain a bottlenecks key. Failed
        # checkpoints must still be read from all_results.
    }


def _module_with_report(monkeypatch, report):
    from ayase.modules.directorbench import DirectorBenchModule

    calls = []

    def fake_evaluate(self, sample):
        calls.append((self, sample))
        return report

    monkeypatch.setattr(DirectorBenchModule, "_evaluate", fake_evaluate)
    return DirectorBenchModule(), calls


def test_directorbench_basics():
    from ayase.modules.directorbench import DirectorBenchModule

    _test_module_basics(DirectorBenchModule, "directorbench")


@pytest.mark.parametrize(("raw_value", "normalised"), [(1, 0.0), (2, 0.25)])
def test_directorbench_maps_report_and_warns_for_failed_checkpoint(
    monkeypatch, video_sample, diagnosis_report, raw_value, normalised
):
    failed_metric = diagnosis_report["all_results"][1]
    failed_metric["score"] = normalised
    failed_metric["checkpoint_results"][0].update(
        raw_value=raw_value, normalised=normalised
    )
    module, calls = _module_with_report(monkeypatch, diagnosis_report)

    result = module.process(video_sample)

    assert result is video_sample
    assert calls == [(module, video_sample)]
    metrics = result.quality_metrics
    assert metrics is not None
    assert metrics.director_script_score == pytest.approx(0.0)
    assert metrics.director_visual_score == pytest.approx(0.25)
    assert metrics.director_audio_score == pytest.approx(0.5)
    assert metrics.director_crossmodal_score == pytest.approx(0.75)
    assert metrics.director_stability_score == pytest.approx(0.9)
    assert metrics.director_overall == pytest.approx(0.61)

    # The passing and non-applicable checkpoints must not create warnings.
    assert len(result.validation_issues) == 1
    issue = result.validation_issues[0]
    assert issue.severity == ValidationSeverity.WARNING
    assert issue.details is not None
    assert issue.details["checkpoint_id"] == "light_direction"


def test_directorbench_skips_non_applicable_checkpoint(
    monkeypatch, video_sample, diagnosis_report
):
    # Only a passing checkpoint and a zero-scored, non-applicable one remain.
    diagnosis_report["all_results"] = diagnosis_report["all_results"][:1]
    diagnosis_report["bottlenecks"] = []
    module, calls = _module_with_report(monkeypatch, diagnosis_report)

    result = module.process(video_sample)

    assert result is video_sample
    assert calls == [(module, video_sample)]
    assert result.quality_metrics is not None
    assert result.quality_metrics.director_overall == pytest.approx(0.61)
    assert result.validation_issues == []
