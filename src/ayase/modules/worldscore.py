"""Run WorldScore's evaluator and import its official dataset scorecard."""

import json
import logging
import math
import os
import re
import subprocess
from pathlib import Path

from ayase.models import Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SOURCE = "https://github.com/haoyi-duan/WorldScore"
_STATIC = (
    "camera_control", "object_control", "content_alignment", "3d_consistency",
    "photometric_consistency", "style_consistency", "subjective_quality",
)
_DYNAMIC = ("motion_accuracy", "motion_magnitude", "motion_smoothness")


def _number(payload, field):
    value = payload[field]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"Invalid WorldScore value for {field}")
    return float(value)


def _read_report(path, mode):
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = (*_STATIC, *_DYNAMIC) if mode == "dynamic" else _STATIC
    components = {field: _number(payload, field) for field in fields}
    static = _number(payload, "WorldScore-Static")
    if abs(static - sum(components[field] for field in _STATIC) / len(_STATIC)) > 0.011:
        raise ValueError("WorldScore static aggregate disagrees with its component values")
    scores = {"worldscore_static": static, "worldscore_components": components}
    if mode == "dynamic":
        dynamic = _number(payload, "WorldScore-Dynamic")
        if abs(dynamic - sum(components.values()) / len(components)) > 0.011:
            raise ValueError("WorldScore dynamic aggregate disagrees with its component values")
        scores["worldscore_dynamic"] = dynamic
    scores["worldscore"] = scores[f"worldscore_{mode}"]
    return scores


class WorldScoreModule(PipelineModule):
    name = "worldscore"
    supports_expert_backend = True
    requires_external_backend = True
    implementation_status = "unimplemented"
    implementation_notes = (
        "Consumes native WorldScore reports and can run the official evaluator in a configured environment. "
        "Automatic provisioning of DROID-SLAM and the compiled evaluator stack is pending."
    )
    description = "WorldScore static and dynamic world generation benchmark (ICCV 2025)"
    provenance = "published"
    sources = {"*": _SOURCE}
    default_config = {
        "source_root": None, "python": None, "model_name": None, "benchmark_mode": "static",
        "report_path": None, "dataset_root": None, "runs_root": None, "timeout": 7200,
    }
    models = [
        {"id": "DROID-SLAM", "type": "other", "url": "https://github.com/princeton-vl/DROID-SLAM",
         "task": "Camera trajectory and scene reconstruction"},
        {"id": "Grounded-SAM", "type": "other", "url": "https://github.com/IDEA-Research/Grounded-Segment-Anything",
         "task": "Object grounding and segmentation"},
        {"id": "SEA-RAFT", "type": "other", "url": "https://github.com/princeton-vl/SEA-RAFT",
         "task": "Dense optical flow"},
        {"id": "VFIMamba", "type": "other", "url": "https://github.com/MCG-NJU/VFIMamba",
         "task": "Motion smoothness interpolation"},
    ]
    metric_info = {
        "worldscore": "Native overall score for the configured static or dynamic suite (0-100)",
        "worldscore_static": "Native WorldScore-Static (0-100)",
        "worldscore_dynamic": "Native WorldScore-Dynamic (0-100)",
        "worldscore_components": "Native normalized WorldScore aspect scores (0-100)",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "unavailable"

    def setup(self):
        if self.config["report_path"]:
            self._backend = "report"
        elif not self.test_mode and all(self.config[key] for key in (
            "source_root", "python", "model_name", "dataset_root", "runs_root",
        )):
            self._backend = "official"

    def process(self, sample: Sample) -> Sample:
        return sample

    def extract_features(self, sample: Sample):
        """Compatibility API. The official evaluator operates on benchmark runs."""
        return None

    def _run_native(self):
        import yaml

        root = Path(self.config["source_root"]).resolve()
        name = self.config["model_name"]
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError("Invalid WorldScore model name")
        script = root / "worldscore" / "run_evaluate.py"
        if not script.is_file():
            raise FileNotFoundError(script)
        runs_root = Path(self.config["runs_root"]).resolve()
        dataset = Path(self.config["dataset_root"]).resolve()
        if dataset.name != "WorldScore-Dataset" or not dataset.is_dir():
            raise ValueError("Expected the official WorldScore-Dataset directory")
        env = os.environ.copy()
        env.update(WORLDSCORE_PATH=str(root.parent), DATA_PATH=str(dataset.parent),
                   MODEL_PATH=str(runs_root), PYTHONPATH=str(root))
        base_path = root / "config" / "base_config.yaml"
        model_path = root / "config" / "model_configs" / f"{name}.yaml"
        with base_path.open(encoding="utf-8") as file:
            conf = yaml.safe_load(file)
        with model_path.open(encoding="utf-8") as file:
            conf.update(yaml.safe_load(file))
        model_runs = Path(conf["runs_root"].replace("${oc.env:MODEL_PATH}", str(runs_root)))
        if not model_runs.is_absolute() or "${" in str(model_runs):
            raise ValueError("Unresolved WorldScore run directory in the official model config")
        report = model_runs / conf["output_dir"] / "worldscore.json"
        previous = report.stat().st_mtime_ns if report.is_file() else None
        subprocess.run(
            [str(Path(self.config["python"]).resolve()), str(script), "--model_name", name],
            cwd=root, env=env, check=True, capture_output=True, timeout=float(self.config["timeout"]),
        )
        if previous is not None and report.stat().st_mtime_ns == previous:
            raise ValueError("WorldScore evaluator did not refresh its scorecard")
        return report

    def post_process(self, all_samples):
        if self._backend == "unavailable" or self.pipeline is None:
            return
        try:
            mode = self.config["benchmark_mode"]
            if mode not in {"static", "dynamic"}:
                raise ValueError("WorldScore benchmark_mode must be static or dynamic")
            report = Path(self.config["report_path"]) if self._backend == "report" else self._run_native()
            scores = _read_report(report, mode)
            for name, value in scores.items():
                self.pipeline.add_dataset_metric(name, value)
        except Exception as exc:
            logger.warning("WorldScore failed: %s", exc)
