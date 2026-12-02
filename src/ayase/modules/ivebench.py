"""Score long instruction-guided video edits on quality, compliance, and fidelity."""

import logging
import re

import cv2
import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.models import QualityMetrics
from ayase.modules.image_lpips import ImageLPIPSModule
from ayase.modules.vlm_phy import VideoPhyModule

logger = logging.getLogger(__name__)


def _indices(count, limit):
    """Cover the timeline with short contiguous runs for temporal comparisons."""
    if count <= limit:
        return np.arange(count)
    if limit < 4:
        return np.linspace(0, count - 1, limit, dtype=int)
    starts = np.linspace(0, count - 2, limit // 2, dtype=int)
    return np.column_stack((starts, starts + 1)).ravel()


def _pairs(path, reference, limit, size, judge_limit):
    edited = cv2.VideoCapture(str(path))
    source = cv2.VideoCapture(str(reference))
    try:
        count = int(edited.get(cv2.CAP_PROP_FRAME_COUNT))
        source_count = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(count, source_count) <= 0:
            return
        positions = _indices(count, limit)
        judge_positions = set(np.linspace(0, len(positions) - 1,
                                          min(len(positions), judge_limit), dtype=int))
        edited_fps = edited.get(cv2.CAP_PROP_FPS)
        source_fps = source.get(cv2.CAP_PROP_FPS)
        if min(edited_fps, source_fps) <= 0:
            return
        previous = -2
        previous_source = -2
        source_frame = None
        for index, position in enumerate(positions):
            source_index = round(position * source_fps / edited_fps)
            if source_index >= source_count:
                break
            if position != previous + 1:
                edited.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = edited.read()
            if source_index != previous_source:
                if source_index != previous_source + 1:
                    source.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                source_ok, source_frame = source.read()
                if not source_ok:
                    break
            if not ok:
                break
            yield position, cv2.resize(frame, size), cv2.resize(source_frame, size), index in judge_positions
            previous, previous_source = position, source_index
    finally:
        edited.release()
        source.release()


def _similarity_maps(edited, source):
    edited = edited.astype(np.float32) / 255
    source = source.astype(np.float32) / 255
    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mu_a, mu_b = blur(edited), blur(source)
    numerator = (2 * mu_a * mu_b + 0.01**2) * (
        2 * (blur(edited * source) - mu_a * mu_b) + 0.03**2
    )
    denominator = (mu_a**2 + mu_b**2 + 0.01**2) * (
        blur(edited**2) - mu_a**2 + blur(source**2) - mu_b**2 + 0.03**2
    )
    return (edited - source) ** 2, numerator / denominator


def _warp_error(previous_edited, previous_source, edited, source, keep):
    def gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        gray(source), gray(previous_source), None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    y, x = np.indices(keep.shape, dtype=np.float32)
    map_x, map_y = x + flow[..., 0], y + flow[..., 1]
    valid = keep & (cv2.remap(keep.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST) > 0)
    if not valid.any():
        return None

    def residual(current, previous):
        warped = cv2.remap(previous, map_x, map_y, cv2.INTER_LINEAR)
        return current.astype(np.float32) - warped

    difference = residual(edited, previous_edited) - residual(source, previous_source)
    return float(np.mean(np.abs(difference[valid])) / 510)


def _judge_score(response):
    match = re.fullmatch(r"\s*(?:score\s*[:=]\s*)?([1-5])(?:\s*/\s*5)?[.!]?\s*", response, re.I)
    return (int(match[1]) - 1) / 4 if match else None


class IVEBenchModule(ReferenceBasedModule):
    name = "ivebench"
    description = "Video-edit quality, instruction compliance, and preservation of the source"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "IVEBench, arXiv:2510.11647, https://github.com/RyanChenYN/IVEBench"}
    implementation_notes = 'Video-edit quality, instruction compliance, and preservation of the source.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Scores instruction-guided video edits for quality, compliance, and fidelity per clip with local/managed models.'}
    default_config = {
        "max_frames": 1024,
        "frame_size": 256,
        "judge_frames": 8,
        "edit_mask_path": None,
        "weights": (1.0, 1.0, 1.0),
    }
    models = ImageLPIPSModule.models + [{
        "id": "llava-hf/LLaVA-NeXT-Video-7B-hf",
        "type": "huggingface",
        "task": "Video quality and edit-instruction judge",
    }]
    metric_info = {
        "ivebench_video_quality": "Video judge score for visual and temporal quality (0–1)",
        "ivebench_instruction_compliance": "Paired video judge score for the edit instruction (0–1)",
        "ivebench_video_fidelity": "Source preservation outside the configured edit mask (0–1)",
        "ivebench_overall": "Weighted mean when all three benchmark axes are available (0–1)",
    }

    metric_groups = dict.fromkeys(metric_info, "alignment")

    def __init__(self, config=None):
        super().__init__(config)
        self._lpips = None
        self._judge = None

    def setup(self):
        if self.test_mode:
            return
        self._lpips = ImageLPIPSModule(self.config)
        self._lpips.setup()
        self._judge = VideoPhyModule(self.config)
        self._judge.setup()

    def _fidelity(self, path, reference, judge_frames=None):
        limit = min(1024, max(1, int(self.config["max_frames"])))
        edge = max(11, int(self.config["frame_size"]))
        size = (edge, edge)
        keep = np.ones((edge, edge), dtype=bool)
        mask_path = self.config["edit_mask_path"]
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Cannot read edit mask {mask_path}")
            keep = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) == 0
        totals = {"mse": [], "ssim": [], "lpips": [], "warp": []}
        previous = None
        judge_limit = max(1, int(self.config["judge_frames"])) if judge_frames is not None else 0
        for position, edited, source, judge_position in _pairs(
            path, reference, limit, size, judge_limit
        ):
            if judge_position:
                judge_frames.append((position, edited, source))
            if not keep.any():
                continue
            # Neutralize the edited area before evaluating local windows or LPIPS.
            retained = np.where(keep[..., None], edited, source)
            squared_error, structural_similarity = _similarity_maps(retained, source)
            totals["mse"].append(float(squared_error[keep].mean()))
            totals["ssim"].append(float(structural_similarity[keep].mean()))
            if self._lpips is not None and self._lpips._ml_available:
                distance = self._lpips._compute_distance(
                    cv2.cvtColor(retained, cv2.COLOR_BGR2RGB),
                    cv2.cvtColor(source, cv2.COLOR_BGR2RGB),
                )
                if distance is not None and np.isfinite(distance):
                    totals["lpips"].append(float(distance))
            if previous is not None and position == previous[0] + 1:
                error = _warp_error(previous[1], previous[2], edited, source, keep)
                if error is not None:
                    totals["warp"].append(error)
            previous = position, edited, source
        if not totals["mse"]:
            return None
        mse = max(float(np.mean(totals["mse"])), 1e-6)
        scores = [-10 * np.log10(mse) / 60, np.mean(totals["ssim"])]
        scores.extend(1 - np.mean(totals[key]) for key in ("lpips", "warp") if totals[key])
        return float(np.mean(np.clip(scores, 0, 1)))

    def compute_reference_score(self, sample_path, reference_path):
        return self._fidelity(sample_path, reference_path)

    def _video_judgments(self, frames, instruction):
        if not frames or self._judge.active_backend != "vlm":
            return None, None
        count = min(len(frames), max(1, int(self.config["judge_frames"])))
        indices = np.linspace(0, len(frames) - 1, count, dtype=int)
        edited = np.stack([cv2.cvtColor(frames[i][1], cv2.COLOR_BGR2RGB) for i in indices])
        quality = _judge_score(self._judge._ask_vlm(
            edited,
            "Rate the video from 1 to 5 for visual detail, freedom from artifacts, "
            "and temporal consistency. Respond with a single digit.",
        ))
        compliance = None
        if instruction:
            source = np.stack([cv2.cvtColor(frames[i][2], cv2.COLOR_BGR2RGB) for i in indices])
            paired = np.concatenate((source, edited), axis=2)
            compliance = _judge_score(self._judge._ask_vlm(
                paired,
                "The source appears on the left and the edited video on the right. "
                "From 1 to 5, rate how completely the edit fulfills this instruction. "
                f"Respond with a single digit.\nInstruction: {instruction}",
            ))
        return quality, compliance

    def process(self, sample):
        if not sample.is_video or sample.reference_path is None:
            return sample
        try:
            frames = [] if self._judge is not None and self._judge.active_backend == "vlm" else None
            fidelity = self._fidelity(sample.path, sample.reference_path, frames)
            quality = compliance = overall = None
            if frames:
                try:
                    instruction = sample.caption.text.strip() if sample.caption else ""
                    quality, compliance = self._video_judgments(frames, instruction)
                except Exception as exc:
                    logger.warning("IVEBench judge failed for %s: %s", sample.path, exc)
            if all(score is not None for score in (quality, compliance, fidelity)):
                weights = np.asarray(self.config["weights"], dtype=float)
                if (weights.shape == (3,) and np.all(np.isfinite(weights))
                        and np.all(weights >= 0) and weights.sum() > 0):
                    overall = float(np.average([quality, compliance, fidelity], weights=weights))
            if any(score is not None for score in (quality, compliance, fidelity)):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.ivebench_video_quality = quality
                sample.quality_metrics.ivebench_instruction_compliance = compliance
                sample.quality_metrics.ivebench_video_fidelity = fidelity
                sample.quality_metrics.ivebench_overall = overall
        except Exception as exc:
            logger.warning("IVEBench failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._lpips is not None:
            self._lpips.on_dispose()
            self._lpips = None
        if self._judge is not None:
            self._judge.on_dispose()
            self._judge = None
        super().on_dispose()
