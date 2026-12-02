"""Evaluate non-rigid video edits for instruction, material and temporal fidelity."""

import logging
import re

import cv2
import numpy as np

from ayase.models import QualityMetrics
from ayase.modules.ivebench import _judge_score, _pairs
from ayase.modules.vlm_phy import VideoPhyModule
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MATERIAL_CRITERIA = {
    "cloth": "Check folds, topology, plausible stretch, and motion at attachment points.",
    "liquid": "Check gravity, continuity, pooling and the motion of the free surface.",
    "smoke": "Check advection, diffusion, buoyancy and coherent dispersion.",
    "soft body": "Check volume, smooth deformation and elastic response to forces.",
}


def _flow_evidence(frames):
    indices = (0, len(frames) // 2, len(frames) - 1)
    panels = []
    for left, right in zip(indices[:-1], indices[1:]):
        a, b = [cv2.cvtColor(frames[index], cv2.COLOR_RGB2GRAY) for index in (left, right)]
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros_like(frames[0])
        hsv[..., 0] = (angle * (90 / np.pi)).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(np.nan_to_num(magnitude) * 32, 0, 255).astype(np.uint8)
        panels.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    return np.stack(panels)


def _likert_fifth(response):
    score = _judge_score(response)
    return (1 + 4 * score) / 5 if score is not None else None


class NRVBenchAccModule(PipelineModule):
    name = "nrvbench_acc"
    description = "NRVE-Acc diagnosis of instruction, physical deformation, and temporal coherence"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "NRVBench https://arxiv.org/abs/2601.18340"}
    implementation_notes = 'NRVE-Acc diagnosis of instruction, physical deformation, and temporal coherence.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Uses local LLaVA and derives the diagnostic question from the supplied "
                       "instruction when benchmark-specific questions are unavailable."}
    default_config = {"num_frames": 8, "frame_size": 224}
    models = [
        {"id": "llava-hf/LLaVA-NeXT-Video-7B-hf", "type": "huggingface",
         "task": "Non-rigid edit diagnostic judge"},
    ]
    metric_info = {
        "nrve_instruction_acc": "Accuracy of the requested change (0, 0.5, or 1)",
        "nrve_deformation_plausibility": "Material-aware physical plausibility (0–1)",
        "nrve_temporal_coherence": "Temporal coherence judged with optical-flow evidence (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")

    def __init__(self, config=None):
        super().__init__(config)
        self._judge = None

    def setup(self):
        if self.test_mode:
            return
        self._judge = VideoPhyModule(self.config)
        self._judge.setup()

    def _videos(self, sample):
        edge = max(32, int(self.config["frame_size"]))
        count = max(3, int(self.config["num_frames"]))
        pairs = [(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), cv2.cvtColor(edit, cv2.COLOR_BGR2RGB))
                 for _, edit, src, selected in _pairs(
                     sample.path, sample.reference_path, count * 2, (edge, edge), count,
                 ) if selected]
        if not pairs:
            return None, None
        source, edited = zip(*pairs)
        return np.stack(source), np.stack(edited)

    def _evaluate(self, sample, instruction, source, edited):
        ask = self._judge._ask_vlm
        paired = np.concatenate((source, edited), axis=2)
        answer = ask(paired, (
            "The original is left and the edited video is right. Which answer describes "
            "the requested non-rigid change? A: fully achieved; B: partial or ambiguous; "
            f"C: missing or incorrect. Return A, B, or C.\nChange: {instruction}"
        ))
        match = re.fullmatch(r"\s*([ABC])[.!]?\s*", answer, re.I)
        instruction_score = {"A": 1.0, "B": 0.5, "C": 0.0}[match[1].upper()] if match else None

        material = str(sample.metadata.get("nrve_material", "")).strip().lower()
        criteria = _MATERIAL_CRITERIA.get(
            material, "Identify the deforming material and rate its shape changes and response to forces."
        )
        region = edited
        mask_path = sample.metadata.get("nrve_mask_path")
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or not np.any(mask):
                raise ValueError(f"Cannot read a nonempty NRVE edit region from {mask_path}")
            mask = cv2.resize(mask, (edited.shape[2], edited.shape[1]), interpolation=cv2.INTER_NEAREST)
            x, y, width, height = cv2.boundingRect(mask)
            if width and height:
                region = edited[:, y:y + height, x:x + width].copy()
        physics = _likert_fifth(ask(region, (
            "Rate physical plausibility of the deforming object from 1 to 5. "
            f"Target change: {instruction}. Material: {material or 'infer from the video'}. "
            f"{criteria} Return one digit."
        )))

        temporal = None
        if len(edited) >= 3:
            evidence = np.concatenate((edited, _flow_evidence(edited)), axis=0)
            temporal = _likert_fifth(ask(evidence, (
                "The final two images visualize motion from first to middle and middle to last. "
                "Rate motion continuity from 1 to 5, penalizing flicker, teleportation, "
                "and abrupt changes in shape. Return one digit."
            )))
        return instruction_score, physics, temporal

    def process(self, sample):
        if not sample.is_video or sample.reference_path is None:
            return sample
        if self._judge is None or self._judge.active_backend != "vlm":
            return sample
        try:
            instruction = sample.caption.text.strip() if sample.caption else ""
            if not instruction:
                return sample
            source, edited = self._videos(sample)
            if edited is None:
                return sample
            scores = self._evaluate(sample, instruction, source, edited)
            if any(score is not None for score in scores):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                metrics = sample.quality_metrics
                metrics.nrve_instruction_acc = scores[0]
                metrics.nrve_deformation_plausibility = scores[1]
                metrics.nrve_temporal_coherence = scores[2]
        except Exception as exc:
            logger.warning("NRVE-Acc failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._judge is not None:
            self._judge.on_dispose()
            self._judge = None
        super().on_dispose()
