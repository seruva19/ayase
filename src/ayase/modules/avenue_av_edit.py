"""Evaluate targeted audiovisual edits and changes to the non-target modality."""

import logging
import math
from pathlib import Path
from threading import Lock

import numpy as np

from ayase.audio import load_audio
from ayase.base_modules import ReferenceBasedModule
from ayase.image import sample_frames
from ayase.models import CaptionMetadata, QualityMetrics, Sample

logger = logging.getLogger(__name__)
_SR = 16000
_FIELDS = {
    "audio": "laion_clap_score",
    "video": "clip_score",
    "sync": "desync_score",
}


class AvenueAVEditModule(ReferenceBasedModule):
    name = "avenue_av_edit"
    description = "AVENUE-style edit execution, preservation, and cross-modal leakage"
    input_type = "video +ref"
    implementation_status = "approximate"
    default_config = {"edit_target": "both", "instruction": None, "max_frames": 12}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2609.04253"}
    implementation_notes = 'AVENUE-style edit execution, preservation, and cross-modal leakage.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Evaluates targeted audiovisual edits and non-target preservation per sample using Ayase-bundled vision/audio encoders.'}
    metric_info = {
        "avenue_edit_execution": "CLAP/CLIP target alignment, also gated by Synchformer for joint edits (0–1)",
        "avenue_non_target_preservation": "Video SSIM or stereo log-mel fidelity in the non-target stream (0–1)",
        "avenue_crossmodal_leakage": "One minus non-target preservation for a single-modality edit (0–1)",
        "avenue_overall": "Geometric mean of target execution and preservation, or execution for joint edits (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "alignment")
    metric_groups["avenue_crossmodal_leakage"] = "audio"

    def __init__(self, config=None):
        super().__init__(config)
        self._scorers = {}
        self._mount_lock = Lock()

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules.av_desync import AVDesyncModule
        from ayase.modules.clap_score import LAIONCLAPScoreModule
        from ayase.modules.semantic_alignment import SemanticAlignmentModule

        types = {"audio": LAIONCLAPScoreModule, "video": SemanticAlignmentModule, "sync": AVDesyncModule}
        self._scorers = {mode: cls(self.config) for mode, cls in types.items()}

    def on_dispose(self):
        for scorer in self._scorers.values():
            scorer.on_dispose()
        self._scorers.clear()
        super().on_dispose()

    def _model_score(self, mode, sample):
        try:
            scorer = self._scorers[mode]
            with self._mount_lock:
                if not scorer._mounted:
                    scorer.on_mount()
            probe = sample.model_copy(update={"quality_metrics": None, "validation_issues": []})
            value = getattr(scorer.process(probe).quality_metrics, _FIELDS[mode], None)
            if value is not None and math.isfinite(value):
                if mode == "sync":
                    return max(0.0, 1.0 - abs(value) / 2.0)
                return (max(-1.0, min(1.0, value)) + 1.0) / 2.0
        except Exception as exc:
            logger.debug("AVENUE %s scoring unavailable: %s", mode, exc)
        return None

    def _video_preservation(self, edited, source):
        import cv2
        from skimage.metrics import structural_similarity

        result = sample_frames(edited, max_frames=self.config["max_frames"])
        reference = sample_frames(source, max_frames=self.config["max_frames"])
        count = min(len(result), len(reference))
        if not count:
            return None
        result_idx = np.rint(np.linspace(0, len(result) - 1, count)).astype(int)
        reference_idx = np.rint(np.linspace(0, len(reference) - 1, count)).astype(int)
        values = []
        for i, j in zip(result_idx, reference_idx):
            frame, baseline = result[i], reference[j]
            height, width = baseline.shape[:2]
            if min(height, width) < 3 or min(frame.shape[:2]) < 3:
                continue
            if frame.shape[:2] != baseline.shape[:2]:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            score = structural_similarity(
                frame, baseline, data_range=255, channel_axis=-1,
                win_size=min(7, 2 * ((min(height, width) - 1) // 2) + 1),
            )
            values.append(max(0.0, min(1.0, float(score))))
        return float(np.mean(values)) if values else None

    @staticmethod
    def _audio_preservation(edited, source):
        from librosa.feature import melspectrogram

        result = load_audio(edited, target_sr=_SR, mono=False)
        reference = load_audio(source, target_sr=_SR, mono=False)
        if result is None or reference is None or not len(result) or not len(reference):
            return None
        if not np.isfinite(result).all() or not np.isfinite(reference).all():
            return None
        count = min(len(result), len(reference))
        drift = []
        for signal in (result, reference):
            mel = melspectrogram(y=signal[:count].T, sr=_SR, n_fft=512, hop_length=160, n_mels=64)
            drift.append(np.log1p(100 * mel))
        difference = float(np.mean(np.abs(drift[0] - drift[1])))
        return math.exp(-difference) * count / max(len(result), len(reference))

    def compute_reference_score(self, sample_path: Path, reference_path: Path):
        sample = Sample(path=sample_path, reference_path=reference_path, is_video=True)
        metrics = self.process(sample).quality_metrics
        return metrics.avenue_overall if metrics else None

    def process(self, sample: Sample) -> Sample:
        target = self.config["edit_target"]
        if not sample.is_video or sample.reference_path is None or target not in ("audio", "video", "both"):
            return sample
        try:
            edited, source = sample.path, sample.reference_path
            if not edited.is_file() or not source.is_file():
                return sample
            preservation = None
            if target == "audio":
                preservation = self._video_preservation(edited, source)
            elif target == "video":
                preservation = self._audio_preservation(edited, source)

            caption = sample.caption.text if sample.caption else ""
            prompt = (self.config["instruction"] or sample.edit_instruction or caption).strip()
            execution = None
            if prompt and self._scorers:
                probe = sample.model_copy(update={"caption": CaptionMetadata(text=prompt, length=len(prompt))})
                axes = ("audio", "video", "sync") if target == "both" else (target,)
                scores = [self._model_score(axis, probe) for axis in axes]
                if all(value is not None for value in scores):
                    execution = math.prod(scores) ** (1 / len(scores))
            if execution is None and preservation is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.avenue_edit_execution = execution
            metrics.avenue_non_target_preservation = preservation
            metrics.avenue_crossmodal_leakage = None if preservation is None else 1 - preservation
            if target == "both":
                metrics.avenue_overall = execution
            else:
                metrics.avenue_overall = (
                    math.sqrt(execution * preservation)
                    if execution is not None and preservation is not None else None
                )
        except Exception as exc:
            logger.warning("AVENUE could not score %s: %s", sample.path, exc)
        return sample
