"""Evaluate subject consistency against references and coherence within image sets."""

import json
import logging
from pathlib import Path

from ayase.models import QualityMetrics
from ayase.modules.wise_score import _LocalImageJudgeModule

logger = logging.getLogger(__name__)


def _rating(output):
    if output is None:
        return None
    value = json.loads(output)
    if isinstance(value, dict):
        score = value.get("score")
        if type(score) in (float, int) and 0 <= score <= 1:
            return float(score)
    return None


class OmniContextEvalModule(_LocalImageJudgeModule):
    name = "omnicontext_eval"
    cohort_policy = "rows"
    description = "Reference subject consistency and image-set style coherence"
    input_type = "image"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "OmniContext https://arxiv.org/abs/2506.18871; T2IS https://github.com/chengyou-jia/T2IS"}
    implementation_notes = 'Reference subject consistency and image-set style coherence.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses local visual judgments and averages coherence within explicit image sets."}
    default_config = {**_LocalImageJudgeModule.default_config, "reference_paths": None,
                      "set_key": "image_set_id", "max_images": 8}
    metric_info = {
        "omnicontext_subject_consistency": "Subject consistency compared with reference images (0–1)",
        "t2is_set_coherence": "Mean subject and style coherence of image sets (0–1)",
    }
    metric_groups = {"omnicontext_subject_consistency": "alignment"}

    def _judge_images(self, paths, prompt):
        if self._judge is None or self._judge._model is None:
            return None
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        response = self._judge._ask(images, (
            prompt + ' Return only a single JSON object in this format: {"score":0.0}. '
            "Use a score from 0 to 1."
        ), 128)
        return _rating(response)

    def process(self, sample):
        if sample.is_video:
            return sample
        try:
            paths = self.config["reference_paths"]
            if paths is None:
                paths = [sample.reference_path] if sample.reference_path else []
            elif isinstance(paths, (str, Path)):
                paths = [paths]
            if not paths:
                return sample
            instruction = self._instruction(sample)
            limit = max(2, int(self.config["max_images"]))
            score = self._judge_images([*paths[:limit - 1], sample.path], (
                "Compare the subject identity and distinctive attributes of the last image "
                f"with the references. Instruction: {json.dumps(instruction)}."
            ))
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.omnicontext_subject_consistency = score
        except Exception as exc:
            logger.warning("OmniContext evaluation failed for %s: %s", sample.path, exc)
        return sample

    def post_process(self, all_samples):
        if self.pipeline is None:
            return
        try:
            groups = {}
            key = self.config["set_key"]
            limit = max(2, int(self.config["max_images"]))
            for sample in all_samples:
                if sample.is_video:
                    continue
                group = sample.metadata.get(key) if key else "default"
                if isinstance(group, (str, int)) and group != "":
                    groups.setdefault(group, []).append(sample.path)
            scores = []
            for paths in groups.values():
                set_scores = []
                paths = list(dict.fromkeys(paths))
                for start in range(1, len(paths), limit - 1):
                    score = self._judge_images([paths[0], *paths[start:start + limit - 1]], (
                        "Compare these images as a set. Rate whether the subjects and visual style "
                        "remain consistent, allowing plausible changes in viewpoint and scene."
                    ))
                    if score is not None:
                        set_scores.append(score)
                if set_scores:
                    scores.append(sum(set_scores) / len(set_scores))
            if scores:
                self.pipeline.add_dataset_metric("t2is_set_coherence", sum(scores) / len(scores))
        except Exception as exc:
            logger.warning("T2IS set evaluation failed: %s", exc)
