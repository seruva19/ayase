"""Run DirectorBench's official multi-agent video evaluation and report failed checks.

The upstream evaluation calls its configured model service. A configured
DirectorBench service credential is required for inference.
"""

import json
import logging
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ayase.models import QualityMetrics, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_REVISION = "63174ef2a00df2ae839d74a9af7f91883c790f8b"
_REPOSITORY = "https://github.com/jiaminchen-1031/DirectorBench"
_REQUIREMENT = f"directorbench @ {_REPOSITORY}/archive/{_REVISION}.zip"
_WORKER = """
import json
import sys
from pathlib import Path

from directorbench.config import EvalConfig
from directorbench.main import evaluate_video

request = json.load(sys.stdin)
config = EvalConfig.model_validate(request.pop("config"))
report = evaluate_video(**request, config=config, verbose=False)
Path(sys.argv[1]).write_text(report.model_dump_json(), encoding="utf-8")
"""


def _unit_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else None


class DirectorBenchModule(PipelineModule):
    name = "directorbench"
    description = "DirectorBench multi-agent diagnostics for long-form generated videos"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "published"}
    sources = {"*": _REPOSITORY}
    implementation_notes = 'DirectorBench multi-agent diagnostics for long-form generated videos.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {
        "backend_python": None,
        "backend_timeout": 1800,
        "report_config": {},
        "checkpoint_threshold": 0.5,
    }
    models = [
        {"id": "DirectorBench", "type": "other", "url": _REPOSITORY, "task": "40-checkpoint evaluation"},
        {"id": "gpt-4o", "type": "other", "task": "Default DirectorBench LLM and VLM"},
    ]
    metric_info = {
        "director_script_score": "Script dimension (0–1)",
        "director_visual_score": "Visual dimension (0–1)",
        "director_audio_score": "Audio dimension (0–1)",
        "director_crossmodal_score": "Cross-modal dimension (0–1)",
        "director_stability_score": "Generation stability dimension (0–1)",
        "director_overall": "Profile-weighted native overall score (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "production")

    def __init__(self, config=None):
        super().__init__(config)
        self._python = None

    def _evaluate(self, sample):
        if self.test_mode:
            return None
        report_config = self.config["report_config"]
        llm_settings = report_config.get("llm", {})
        if not (llm_settings.get("api_key") or os.getenv("OPENAI_API_KEY")
                or os.getenv("AZURE_OPENAI_API_KEY")):
            logger.debug("DirectorBench requires a configured evaluation service")
            return None
        if self._python is None:
            override = self.config["backend_python"]
            if override:
                self._python = Path(override).resolve()
            else:
                from ayase.managed_runtime import ensure_managed_environment

                self._python = ensure_managed_environment(
                    "directorbench", (_REQUIREMENT,), python_version="3.11",
                    models_dir=self.config.get("models_dir", "models"),
                )
        metadata = sample.metadata
        audio = metadata.get("director_audio_path")
        work_dir = Path(self.config.get("models_dir", "models")).resolve() / ".ayase"
        work_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="directorbench-", dir=work_dir) as temporary:
            result = Path(temporary) / "result.json"
            request = {
                "video_path": str(sample.path.resolve()),
                "user_prompt": sample.caption.text if sample.caption else "",
                "script_text": metadata.get("director_script", ""),
                "audio_path": str(Path(audio).resolve()) if audio else None,
                "storyboard": metadata.get("director_storyboard"),
                "user_profile": metadata.get("director_profile"),
                "output_dir": temporary,
                "config": report_config,
            }
            subprocess.run(
                [str(self._python), "-c", _WORKER, str(result)],
                input=json.dumps(request), encoding="utf-8", capture_output=True, check=True,
                timeout=float(self.config["backend_timeout"]),
            )
            return json.loads(result.read_text(encoding="utf-8"))

    def _checkpoint_issues(self, report):
        threshold = _unit_score(self.config["checkpoint_threshold"])
        if threshold is None:
            raise ValueError("DirectorBench checkpoint_threshold must be in [0, 1]")
        for metric in report.get("all_results", []):
            for checkpoint in metric.get("checkpoint_results", []):
                if not checkpoint.get("applicable", True):
                    continue
                score = _unit_score(checkpoint.get("normalised"))
                checkpoint_id = checkpoint.get("checkpoint_id")
                if not checkpoint_id or score is None or score >= threshold:
                    continue
                metric_name = metric.get("metric_name", "")
                yield ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    issue_type="directorbench_checkpoint",
                    message=f"DirectorBench checkpoint {checkpoint_id} scored {score:.2f}",
                    details={
                        "checkpoint_id": checkpoint_id, "metric_name": metric_name,
                        "score": score, "reasoning": checkpoint.get("reasoning", ""),
                    },
                )

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            report = self._evaluate(sample)
            if not report or not report.get("dimension_scores"):
                return sample
            dimensions = report["dimension_scores"]
            issues = list(self._checkpoint_issues(report))
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.director_script_score = _unit_score(dimensions.get("script"))
            metrics.director_visual_score = _unit_score(dimensions.get("video"))
            metrics.director_audio_score = _unit_score(dimensions.get("audio"))
            metrics.director_crossmodal_score = _unit_score(
                dimensions.get("crossmodal", dimensions.get("cross_modal"))
            )
            metrics.director_stability_score = _unit_score(dimensions.get("stability"))
            metrics.director_overall = _unit_score(report.get("overall_score"))
            sample.validation_issues.extend(issues)
        except Exception as exc:
            logger.warning("DirectorBench failed for %s: %s", sample.path, exc)
        return sample
