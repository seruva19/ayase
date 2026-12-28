"""Run WorldScore's evaluator and import its official dataset scorecard."""

import json
import logging
import math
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
    cohort_policy = "rows"
    supports_expert_backend = True
    implementation_status = "implemented"
    implementation_notes = (
        "Consumes native WorldScore reports and automatically provisions the pinned "
        "official WorldScore CUDA 12.8 evaluator stack (DROID-SLAM, Grounded-SAM, "
        "SEA-RAFT, SAM2, VFIMamba/Mamba) and Hugging Face checkpoints on Linux CUDA."
    )
    description = "WorldScore static and dynamic world generation benchmark (ICCV 2025)"
    provenance = "published"
    sources = {"*": _SOURCE}
    implementation_review = 'Official CUDA 12.8 WorldScore evaluator validated end-to-end across static and dynamic aspects on RTX 5090.'
    default_config = {
        "source_root": None, "python": None, "model_name": None, "benchmark_mode": "static",
        "report_path": None, "dataset_root": None, "runs_root": None, "timeout": 7200,
    }
    models = [
        {"id": "AkaneTendo25/ayase-assets", "type": "huggingface",
         "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/worldscore/droid.pth",
         "task": "DROID-SLAM camera trajectory and scene reconstruction"},
        {"id": "AkaneTendo25/ayase-assets", "type": "huggingface",
         "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/worldscore/models.zip",
         "task": "RAFT optical flow checkpoints"},
        {"id": "AkaneTendo25/ayase-assets", "type": "huggingface",
         "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/t2v_compbench/groundingdino_swint_ogc.pth",
         "task": "GroundingDINO object grounding"},
        {"id": "AkaneTendo25/ayase-assets", "type": "huggingface",
         "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/t2v_compbench/sam_vit_h_4b8939.pth",
         "task": "SAM ViT-H segmentation"},
        {"id": "facebook/sam2.1-hiera-base-plus", "type": "huggingface",
         "task": "SAM 2.1 object mask tracking for motion accuracy"},
        {"id": "MemorySlices/Tartan-C-T-TSKH-spring540x960-M", "type": "huggingface",
         "task": "SEA-RAFT dense optical flow"},
        {"id": "MCG-NJU/VFIMamba_ckpts", "type": "huggingface",
         "task": "VFIMamba motion smoothness interpolation"},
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
        elif not self.test_mode and self.config["model_name"] and self.config["runs_root"]:
            self._backend = "official"

    def process(self, sample: Sample) -> Sample:
        return sample

    def extract_features(self, sample: Sample):
        """Compatibility API. The official evaluator operates on benchmark runs."""
        return None

    def _resolve_runtime(self):
        from ayase.managed_worldscore import (
            provision_worldscore_checkpoints,
            provision_worldscore_dataset,
            provision_worldscore_runtime,
        )

        models_dir = self.config.get("models_dir", "models")
        explicit_source = self.config["source_root"]
        explicit_python = self.config["python"]
        if explicit_source and explicit_python:
            root = Path(explicit_source).resolve()
            python_exe = Path(explicit_python).resolve()
            if not (root / "worldscore" / "benchmark" / "metrics" / "checkpoints" / "droid.pth").is_file():
                provision_worldscore_checkpoints(root, models_dir, self.config, python=python_exe)
        else:
            root, python_exe = provision_worldscore_runtime(models_dir, self.config)
            if explicit_source:
                root = Path(explicit_source).resolve()
            if explicit_python:
                python_exe = Path(explicit_python).resolve()

        if self.config["dataset_root"]:
            dataset = Path(self.config["dataset_root"]).resolve()
        else:
            dataset = provision_worldscore_dataset(models_dir)
        return root, python_exe, dataset

    def _run_native(self):
        import yaml
        from ayase.managed_worldscore import worldscore_subprocess_env

        root, python_exe, dataset = self._resolve_runtime()
        name = self.config["model_name"]
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError("Invalid WorldScore model name")
        script = root / "worldscore" / "run_evaluate.py"
        if not script.is_file():
            raise FileNotFoundError(script)
        runs_root = Path(self.config["runs_root"]).resolve()
        if dataset.name != "WorldScore-Dataset" or not dataset.is_dir():
            raise ValueError("Expected the official WorldScore-Dataset directory")
        env = worldscore_subprocess_env(root, python_exe, dataset, runs_root)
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
            [str(python_exe), str(script), "--model_name", name],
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
