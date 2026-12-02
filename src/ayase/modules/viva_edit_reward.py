"""Score V2V instruction fulfillment, edit quality and source motion preservation."""

import logging

import cv2
import numpy as np

from ayase.models import QualityMetrics
from ayase.modules.ivebench import _judge_score, _pairs
from ayase.modules.vlm_phy import VideoPhyModule
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _motion_similarity(source_before, source, edited_before, edited):
    def flow(previous, current):
        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        return cv2.calcOpticalFlowFarneback(
            previous_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0,
        )

    source_flow = flow(source_before, source)
    edited_flow = flow(edited_before, edited)
    difference = np.linalg.norm(source_flow - edited_flow, axis=2)
    magnitude = np.linalg.norm(source_flow, axis=2) + np.linalg.norm(edited_flow, axis=2)
    return float(np.clip(1 - difference.mean() / (magnitude.mean() + 0.25), 0, 1))


class VIVAEditRewardModule(PipelineModule):
    name = "viva_edit_reward"
    description = "VIVA-inspired video edit reward for instruction, quality, and motion preservation"
    input_type = "video"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "VIVA https://arxiv.org/abs/2512.16906"}
    implementation_notes = 'VIVA-inspired video edit reward for instruction, quality, and motion preservation.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Local paired-video rubric replaces CLIP/PickScore; optical flow adds "
                       "a motion-preservation cue to the visual preservation judgment."}
    default_config = {"num_frames": 8, "motion_frames": 32, "frame_size": 224,
                      "weights": (1.0, 1.0, 1.0)}
    models = [
        {"id": "llava-hf/LLaVA-NeXT-Video-7B-hf", "type": "huggingface",
         "task": "Paired video edit reward judge"},
    ]
    metric_info = {
        "viva_edit_score": "Weighted instruction, edit quality and source preservation reward (0–1)",
    }
    metric_groups = {"viva_edit_score": "alignment"}

    def __init__(self, config=None):
        super().__init__(config)
        self._judge = None

    def setup(self):
        if self.test_mode:
            return
        self._judge = VideoPhyModule(self.config)
        self._judge.setup()

    def _evidence(self, sample):
        edge = max(32, int(self.config["frame_size"]))
        judge_limit = max(1, int(self.config["num_frames"]))
        frame_limit = max(judge_limit, 2, int(self.config["motion_frames"]))
        previous = None
        paired, motion = [], []
        for position, edit, source, include in _pairs(
            sample.path, sample.reference_path, frame_limit, (edge, edge), judge_limit,
        ):
            if previous is not None and position == previous[0] + 1:
                motion.append(_motion_similarity(previous[2], source, previous[1], edit))
            if include:
                combined = np.concatenate((source, edit), axis=1)
                paired.append(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
            previous = position, edit, source
        if not paired:
            return None, None
        return np.stack(paired), float(np.mean(motion)) if motion else None

    def _reward(self, frames, instruction, motion):
        rubric = (
            "how completely the edited video follows the requested instruction",
            "how visually seamless, natural, and artifact-free the edited video looks",
            "how well the edited video preserves source content and motion unrelated to the instruction",
        )
        scores = [
            _judge_score(self._judge._ask_vlm(
                frames,
                "The source video is on the left and the edited video is on the right. "
                f"Rate {criterion} from 1 to 5. Return one digit.\nInstruction: {instruction}",
            ))
            for criterion in rubric
        ]
        if any(score is None for score in scores):
            return None
        if motion is not None:
            scores[2] = (scores[2] + motion) / 2
        weights = np.asarray(self.config["weights"], dtype=float)
        if (weights.shape != (3,) or not np.isfinite(weights).all()
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError("VIVA weights must contain three finite nonnegative numbers")
        return float(np.average(scores, weights=weights))

    def process(self, sample):
        if not sample.is_video or sample.reference_path is None:
            return sample
        if self._judge is None or self._judge.active_backend != "vlm":
            return sample
        try:
            instruction = sample.caption.text.strip() if sample.caption else ""
            if not instruction:
                return sample
            frames, motion = self._evidence(sample)
            if frames is None:
                return sample
            score = self._reward(frames, instruction, motion)
            if score is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.viva_edit_score = score
        except Exception as exc:
            logger.warning("VIVA edit reward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._judge is not None:
            self._judge.on_dispose()
            self._judge = None
        super().on_dispose()
