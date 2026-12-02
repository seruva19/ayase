"""Diagnose global smartphone-image defects with ordered severity scores.

This PrISM-IQA adaptation uses a frozen CLIP vision encoder instead of the
unreleased trained CoOp/HEX head. Higher overall scores mean fewer defects.
"""

import logging

import numpy as np

from ayase.models import QualityMetrics, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODEL = "openai/clip-vit-large-patch14"
_LEVELS = ("absent", "minor", "severe", "critical")
_ISSUES = {
    "overexposure": "excessive overall brightness",
    "underexposure": "insufficient overall brightness",
    "excessive_contrast": "excessive tonal contrast",
    "low_contrast": "flat or insufficient tonal contrast",
    "clipped_highlights": "clipped white highlights",
    "suppressed_highlights": "dull compressed highlight tones",
    "yellow_cast": "a yellow white-balance cast",
    "blue_cast": "a blue white-balance cast",
    "red_cast": "a red white-balance cast",
    "green_cast": "a green white-balance cast",
    "low_clarity": "blur or loss of fine detail",
    "oversharpening": "oversharpening halos",
    "visible_noise": "visible image noise or grain",
}
_EXCLUSIVE = (
    ("overexposure", "underexposure"),
    ("excessive_contrast", "low_contrast"),
    ("clipped_highlights", "suppressed_highlights"),
    ("yellow_cast", "blue_cast", "red_cast", "green_cast"),
)
_ISSUE_TYPE = "prism_iqa_defect"


def _ordinal_scores(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.shape != (len(_ISSUES), len(_LEVELS)) or not np.isfinite(logits).all():
        raise ValueError("PrISM-IQA logits must have four finite levels per issue")
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = mass / mass.sum(axis=1, keepdims=True)
    # P(level >= k) is a monotone sequence by construction.
    cumulative = np.cumsum(probabilities[:, :0:-1], axis=1)[:, ::-1]
    expected = dict(zip(_ISSUES, cumulative.sum(axis=1)))
    levels = dict(zip(_ISSUES, np.sum(cumulative > 0.5, axis=1)))
    for group in _EXCLUSIVE:
        strongest = max(group, key=expected.__getitem__)
        for issue in group:
            if issue != strongest:
                expected[issue] = 0.0
                levels[issue] = 0
    return float(1 - sum(expected.values()) / (3 * len(_ISSUES))), {
        issue: _LEVELS[level] for issue, level in levels.items()
    }


class PrISMIQAModule(PipelineModule):
    name = "prism_iqa"
    description = "Ordinal smartphone-image defect diagnosis inspired by PrISM-IQA"
    input_type = "image"
    implementation_status = "approximate"
    provenance = {"*": "adapted"}
    sources = {"*": "PrISM-IQA https://arxiv.org/abs/2606.31626"}
    implementation_notes = 'Ordinal smartphone-image defect diagnosis inspired by PrISM-IQA.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Global issues only. Uses zero-shot CLIP severity prompts and "
                       "mutual-exclusion groups instead of the trained CoOp/HEX model."}
    default_config = {"model_id": _MODEL, "device": "auto"}
    models = [{"id": _MODEL, "type": "huggingface", "task": "Frozen image and severity-text encoder"}]
    metric_info = {
        "prism_iqa_overall": "One minus mean normalized expected defect severity (0–1)",
        "prism_iqa_defects": "Per-issue ordinal levels from absent through critical",
    }
    metric_groups = dict.fromkeys(metric_info, "nr_quality")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = self._text = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from torch.nn import functional
            from transformers import CLIPModel, CLIPProcessor

            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device

            model_id = resolve_model_path(self.config["model_id"], self.config.get("models_dir", "models"))
            self._device = resolve_torch_device(self.config["device"])
            self._model = CLIPModel.from_pretrained(model_id).to(self._device).eval()
            self._processor = CLIPProcessor.from_pretrained(model_id)
            prompts = [
                template.format(issue)
                for issue in _ISSUES.values()
                for template in ("a smartphone photo without {}", "a smartphone photo with slight {}",
                                 "a smartphone photo visibly degraded by severe {}",
                                 "an unusable smartphone photo with extreme {}")
            ]
            inputs = self._processor(text=prompts, padding=True, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                features = self._model.get_text_features(**inputs)
                self._text = functional.normalize(getattr(features, "pooler_output", features), dim=-1)
        except Exception as exc:
            logger.warning("PrISM-IQA setup failed: %s", exc)

    def _infer_logits(self, image):
        if self._text is None:
            return None
        import torch
        from torch.nn import functional

        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            features = self._model.get_image_features(**inputs)
            features = functional.normalize(getattr(features, "pooler_output", features), dim=-1)
            logits = self._model.logit_scale.exp() * (features @ self._text.T)
        return logits.float().cpu().numpy().reshape(len(_ISSUES), len(_LEVELS))

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            from PIL import Image

            with Image.open(sample.path) as source:
                logits = self._infer_logits(source.convert("RGB"))
            if logits is None:
                return sample
            overall, defects = _ordinal_scores(logits)
            issues = [
                ValidationIssue(
                    severity=ValidationSeverity.ERROR if level == "critical" else ValidationSeverity.WARNING,
                    message=f"PrISM-IQA detected {level} {_ISSUES[issue]}",
                    issue_type=_ISSUE_TYPE,
                    details={"defect": issue, "level": level},
                )
                for issue, level in defects.items()
                if level in ("severe", "critical")
            ]
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.prism_iqa_overall = overall
            sample.quality_metrics.prism_iqa_defects = defects
            sample.validation_issues[:] = [
                issue for issue in sample.validation_issues if issue.issue_type != _ISSUE_TYPE
            ] + issues
        except Exception as exc:
            logger.warning("PrISM-IQA failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = self._text = None
        super().on_dispose()
