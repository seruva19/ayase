"""Local VLM adaptation of PhyWorldBench's object, event, and physics-standard rubric.

Each supplied criterion receives a Yes/No answer and the active mode's metric is
one only when every applicable criterion passes. This reuses Ayase's local LLaVA
backend; it is not the benchmark's official Azure evaluation or human-rating aggregation.
"""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Dict, List, Optional, Tuple

from ayase.models import QualityMetrics, Sample
from ayase.modules.vlm_phy import VideoPhyModule

logger = logging.getLogger(__name__)


class PhyWorldBenchModule(VideoPhyModule):
    name = "phyworldbench"
    description = "Local VLM evaluation of physical realism or counterfactual physics adherence"
    input_type = "video"
    implementation_status = "approximate"
    implementation_notes = (
        "Adapts PhyWorldBench's Objects/Event/Key_Standards Yes-No rubric using the local "
        "LLaVA judge; reports a per-sample all-criteria pass."
    )
    implementation_review = "Offline mocked-VLM tests; pretrained inference is not validated."
    provenance = "adapted"
    sources = {
        "phyworld_realism_score": (
            "PhyWorldBench, Gu et al., arXiv:2507.13428; "
            "https://github.com/g-jing/phy-world-bench"
        ),
        "phyworld_anti_physics_adherence": (
            "PhyWorldBench Anti-Physics evaluation, Gu et al., arXiv:2507.13428; "
            "https://github.com/g-jing/phy-world-bench"
        ),
    }
    deviations = {
        "phyworld_realism_score": (
            "Uses a local LLaVA judge and requires all applicable Yes/No criteria to pass; "
            "the official workflow uses an Azure GPT judge and reports dataset success rates."
        ),
        "phyworld_anti_physics_adherence": (
            "Treats the requested impossible event and its listed standards as counterfactual "
            "world rules; it does not apply ordinary real-world physics to those criteria."
        ),
    }
    metric_info = {
        "phyworld_realism_score": (
            "1 only when all supplied Objects, Event, and Key_Standards criteria pass "
            "(local VLM adaptation of overall success)"
        ),
        "phyworld_anti_physics_adherence": (
            "1 only when all requested counterfactual criteria pass (local VLM adaptation)"
        ),
    }
    metric_groups = {
        "phyworld_realism_score": "alignment",
        "phyworld_anti_physics_adherence": "alignment",
    }
    default_config = {
        "model_name": "llava-hf/LLaVA-NeXT-Video-7B-hf",
        "num_frames": 8,
        "backend": "auto",
        "max_new_tokens": 128,
        "models_dir": "models",
        "anti_physics": False,
        "rubric": None,
        "objects": None,
        "event": None,
        "key_standards": None,
    }

    def __init__(self, config=None):
        super().__init__(config)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self.active_backend != "vlm":
            return sample

        try:
            anti_physics = self._anti_physics_mode(sample)
            rubric = self._rubric(sample)
            if not rubric:
                return sample
            frames = self._sample_frames(sample.path, self.num_frames)
            if frames is None:
                return sample
            prompt = self._build_prompt(rubric, anti_physics)
            response = self._ask_vlm(frames, prompt)
            answers = _parse_answers(response, rubric)
            if answers is None:
                return sample
            score = float(all(answers.values()))
        except Exception as exc:
            logger.warning("PhyWorldBench scoring failed for %s: %s", sample.path, exc)
            return sample

        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        if anti_physics:
            sample.quality_metrics.phyworld_realism_score = None
            sample.quality_metrics.phyworld_anti_physics_adherence = round(score, 3)
            metric_name = "phyworld_anti_physics_adherence"
            mode = "anti_physics"
        else:
            sample.quality_metrics.phyworld_anti_physics_adherence = None
            sample.quality_metrics.phyworld_realism_score = round(score, 3)
            metric_name = "phyworld_realism_score"
            mode = "realism"

        sample.metadata["phyworldbench_result"] = {
            "mode": mode,
            "judge": "local_vlm_adaptation",
            "criterion_answers": {
                key: "Yes" if passed else "No" for key, passed in answers.items()
            },
            "score": round(score, 3),
            "score_field": metric_name,
        }
        return sample

    def _anti_physics_mode(self, sample: Sample) -> bool:
        metadata = sample.metadata or {}
        rubric_metadata = metadata.get("phyworldbench")
        if isinstance(rubric_metadata, Mapping) and "anti_physics" in rubric_metadata:
            return _as_bool(rubric_metadata["anti_physics"])
        if "phyworldbench_anti_physics" in metadata:
            return _as_bool(metadata["phyworldbench_anti_physics"])
        return _as_bool(self.config.get("anti_physics", False))

    def _rubric(self, sample: Sample) -> Dict[str, object]:
        metadata = sample.metadata or {}
        nested_metadata = metadata.get("phyworldbench")
        nested_config = self.config.get("rubric")
        nested_metadata = nested_metadata if isinstance(nested_metadata, Mapping) else {}
        nested_config = nested_config if isinstance(nested_config, Mapping) else {}

        fields = (
            ("Objects", "objects"),
            ("Event", "event"),
            ("Key_Standards", "key_standards"),
        )
        rubric: Dict[str, object] = {}
        for official_name, config_name in fields:
            metadata_name = "phyworldbench_" + config_name
            candidates = (
                (nested_metadata, (official_name, config_name)),
                (metadata, (metadata_name,)),
                (nested_config, (official_name, config_name)),
                (self.config, (official_name, config_name)),
            )
            value = _first_value(candidates)
            if official_name == "Key_Standards":
                value = _as_criteria(value) or None
            elif official_name == "Objects":
                value = _as_object_criterion(value)
            else:
                value = _as_text(value)
            if value is not None:
                rubric[official_name] = value

        # With no structured annotation, treat the caption as the requested event.
        if not rubric and sample.caption and sample.caption.text.strip():
            rubric["Event"] = sample.caption.text.strip()
        return rubric

    def _build_prompt(self, rubric: Dict[str, object], anti_physics: bool) -> str:
        criteria = []
        response_keys = {}
        if "Objects" in rubric:
            criteria.append("Objects: are all specified objects visibly present?")
            response_keys["Objects"] = "Yes/No"
        if "Event" in rubric:
            criteria.append("Event: is the specified event visibly depicted?")
            response_keys["Event"] = "Yes/No"
        standards = rubric.get("Key_Standards", [])
        standard_count = len(standards) if isinstance(standards, list) else 0
        for index, standard in enumerate(standards, start=1):
            criteria.append(f"Standard_{index}: does the video satisfy {standard!r}?")
            response_keys[f"Standard_{index}"] = "Yes/No"
        criteria_text = "\n".join(f"- {criterion}" for criterion in criteria)
        response_template = json.dumps(response_keys, ensure_ascii=False, indent=2)

        if anti_physics:
            framing = (
                "This is an anti-physics evaluation. Treat the requested impossible event "
                "and its Key_Standards as stipulated rules of a counterfactual world. Judge "
                "whether the video depicts the requested behavior and remains internally "
                "consistent with those stated rules. Do not mark an event No merely because "
                "it contradicts ordinary real-world physics; do not substitute real-world "
                "laws for the requested counterfactual behavior."
            )
        else:
            framing = (
                "This is a physical-realism evaluation of a generated video. Judge only "
                "what is visually supported across the sampled frames. Apply ordinary "
                "real-world physics to the listed physical standards."
            )

        return (
            "You are evaluating sampled video frames against the supplied PhyWorldBench-style "
            "rubric. Answer each listed criterion independently. For Objects, answer Yes only "
            "when all specified objects are visible. For Event and each Key_Standards item, "
            "answer Yes only when the video visibly satisfies it. Do not infer unseen actions.\n\n"
            f"Criteria:\n{criteria_text}\n\n"
            f"{framing}\n\n"
            f"Rubric: {json.dumps(rubric, ensure_ascii=False)}\n\n"
            "Return only one JSON object with exactly these keys and a Yes or No value for "
            f"each key:\n{response_template}"
        )


def _first_value(candidates: Tuple[Tuple[Mapping, Tuple[str, ...]], ...]):
    for source, keys in candidates:
        for key in keys:
            value = source.get(key)
            if value is not None and value != "":
                return value
    return None


def _as_text(value) -> Optional[str]:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(parts) or None
    return None


def _as_object_criterion(value):
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items or None
    return _as_text(value)


def _as_criteria(value) -> List[str]:
    if isinstance(value, Mapping):
        criteria = [f"{key}: {item}" for key, item in value.items()]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        criteria = list(value)
    elif value is None:
        criteria = []
    else:
        criteria = [value]
    return [str(item).strip() for item in criteria if str(item).strip()]


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "anti_physics", "counterfactual"}
    return False


def _parse_answers(response: str, rubric: Dict[str, object]) -> Optional[Dict[str, bool]]:
    if not isinstance(response, str) or not response.strip():
        return None
    payload = _parse_response_payload(response)
    if not isinstance(payload, Mapping):
        return None

    normalized = {_normalize_key(key): value for key, value in payload.items()}
    basic = payload.get("Basic_Standards")
    basic = basic if isinstance(basic, Mapping) else {}
    answers: Dict[str, bool] = {}

    for name in ("Objects", "Event"):
        if name in rubric:
            value = normalized.get(_normalize_key(name))
            if value is None:
                value = next(
                    (item for key, item in basic.items() if _normalize_key(key) == _normalize_key(name)),
                    None,
                )
            parsed = _yes_no(value)
            if parsed is None:
                return None
            answers[name] = parsed

    standards = rubric.get("Key_Standards", [])
    if isinstance(standards, list):
        returned_standards = normalized.get("keystandards")
        for index in range(1, len(standards) + 1):
            value = normalized.get(f"standard{index}")
            if value is None and isinstance(returned_standards, Sequence):
                value = returned_standards[index - 1] if len(returned_standards) >= index else None
            parsed = _yes_no(value)
            if parsed is None:
                return None
            answers[f"Standard_{index}"] = parsed

    return answers or None


def _parse_response_payload(response: str):
    stripped = response.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1])
    try:
        return json.loads(stripped)
    except (TypeError, ValueError):
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except (TypeError, ValueError):
                pass

    # Accept the simple line-oriented format supported by the official parser.
    fallback = {}
    for line in response.splitlines():
        match = re.match(
            r'^\s*["\']?([A-Za-z_ ]+\d*)["\']?\s*:\s*["\']?(Yes|No)\b', line, flags=re.I
        )
        if match:
            fallback[match.group(1).strip()] = match.group(2)
    return fallback or None


def _normalize_key(key) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _yes_no(value) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        match = re.match(r"^\s*(yes|no)\b", value, flags=re.I)
        if match:
            return match.group(1).lower() == "yes"
    return None
