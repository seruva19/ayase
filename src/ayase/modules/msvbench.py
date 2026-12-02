"""Evaluate global narrative, scene continuity, and shot alignment in multi-shot videos."""

import logging

import cv2
import numpy as np

from ayase.models import QualityMetrics
from ayase.modules.ivebench import _judge_score
from ayase.modules.vlm_phy import VideoPhyModule
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _shot_frames(path, threshold, min_length):
    from scenedetect import ContentDetector, detect

    scenes = detect(str(path), ContentDetector(threshold=threshold, min_scene_len=min_length),
                    start_in_scene=True)
    capture = cv2.VideoCapture(str(path))
    try:
        for start, end in scenes:
            center = (start.get_frames() + end.get_frames() - 1) // 2
            capture.set(cv2.CAP_PROP_POS_FRAMES, center)
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


class MSVBenchModule(PipelineModule):
    name = "msvbench"
    description = "Multi-shot narrative alignment and continuity (adapted MSVBench)"
    implementation_status = "implemented"
    provenance = {"*": "adapted"}
    sources = {"*": "MSVBench, arXiv:2602.23969, https://github.com/HITsz-TMG/MSVBench"}
    implementation_notes = 'Multi-shot narrative alignment and continuity (adapted MSVBench).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Evaluates multi-shot narrative, scene continuity, and shot alignment using automated shot detection and local models.'}
    default_config = {"cut_threshold": 27.0, "min_shot_frames": 15, "judge_frames": 12,
                      "encoder_id": "facebook/dinov2-base", "device": "auto"}
    models = [
        {"id": "facebook/dinov2-base", "type": "huggingface", "task": "Shot representation"},
        {"id": "llava-hf/LLaVA-NeXT-Video-7B-hf", "type": "huggingface", "task": "Narrative judge"},
    ]
    metric_info = {
        "msvbench_global_score": "Global narrative adherence and coherence (0–1)",
        "msvbench_scene_consistency": "DINOv2 similarity of adjacent shots within a scene (0–1)",
        "msvbench_shot_alignment": "Mean alignment of shots to their ordered instructions (0–1)",
        "msvbench_overall": "Mean of the three MSVBench axes when all are available (0–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "temporal")

    def __init__(self, config=None):
        super().__init__(config)
        self._judge = self._encoder = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        self._judge = VideoPhyModule(self.config)
        self._judge.setup()
        try:
            from transformers import AutoImageProcessor, Dinov2Model

            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device, shared_model_weights

            model_id = resolve_model_path(
                self.config["encoder_id"], self.config.get("models_dir", "models")
            )
            self._device = resolve_torch_device(self.config["device"])

            def load():
                return (Dinov2Model.from_pretrained(model_id).to(self._device).eval(),
                        AutoImageProcessor.from_pretrained(model_id))

            self._encoder, self._processor = shared_model_weights(
                self, ("msvbench", model_id, str(self._device)), load,
            )
        except Exception as exc:
            logger.warning("MSVBench encoder unavailable: %s", exc)

    def _shot_embeddings(self, frames):
        if self._encoder is None:
            return None
        import torch

        features = []
        with torch.inference_mode():
            for offset in range(0, len(frames), 16):
                inputs = self._processor(images=frames[offset:offset + 16],
                                         return_tensors="pt").to(self._device)
                features.append(self._encoder(**inputs).last_hidden_state[:, 0].float().cpu())
        return torch.nn.functional.normalize(torch.cat(features), dim=-1).numpy()

    def _judge_scores(self, frames, story, shot_prompts):
        if self._judge is None or self._judge.active_backend != "vlm":
            return None, None
        global_score = None
        alignment = None
        if story:
            count = min(len(frames), max(1, int(self.config["judge_frames"])))
            indices = np.linspace(0, len(frames) - 1, count, dtype=int)
            global_score = _judge_score(self._judge._ask_vlm(
                np.stack([frames[i] for i in indices]),
                "These are ordered shots. Rate overall narrative adherence and coherence "
                f"from 1 to 5. Return one digit.\nStory: {story}",
            ))
        if isinstance(shot_prompts, (list, tuple)) and len(shot_prompts) == len(frames):
            scores = [
                _judge_score(self._judge._ask_vlm(
                    frame[None], "Rate this shot's adherence to the instruction from 1 to 5. "
                    f"Return one digit.\nInstruction: {prompt}",
                ))
                for frame, prompt in zip(frames, shot_prompts)
                if isinstance(prompt, str) and prompt.strip()
            ]
            if len(scores) == len(frames) and all(score is not None for score in scores):
                alignment = float(np.mean(scores))
        return global_score, alignment

    @staticmethod
    def _scene_score(features, scene_ids):
        if features is None or len(features) < 2:
            return None
        similarities = np.sum(features[:-1] * features[1:], axis=1)
        if scene_ids is not None:
            if not isinstance(scene_ids, (list, tuple)) or len(scene_ids) != len(features):
                return None
            same_scene = [left == right for left, right in zip(scene_ids, scene_ids[1:])]
            similarities = similarities[same_scene]
        if len(similarities) == 0 or not np.isfinite(similarities).all():
            return None
        return float(np.mean(np.clip(similarities, 0, 1)))

    def process(self, sample):
        if not sample.is_video:
            return sample
        try:
            frames = list(_shot_frames(sample.path, float(self.config["cut_threshold"]),
                                       int(self.config["min_shot_frames"])))
            if len(frames) < 2:
                return sample
            consistency = global_score = alignment = None
            try:
                consistency = self._scene_score(self._shot_embeddings(frames),
                                                sample.metadata.get("scene_ids"))
            except Exception as exc:
                logger.warning("MSVBench scene scoring failed for %s: %s", sample.path, exc)
            try:
                story = sample.caption.text.strip() if sample.caption else ""
                global_score, alignment = self._judge_scores(
                    frames, story, sample.metadata.get("shot_prompts"),
                )
            except Exception as exc:
                logger.warning("MSVBench narrative scoring failed for %s: %s", sample.path, exc)
            scores = (global_score, consistency, alignment)
            if any(score is not None for score in scores):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.msvbench_global_score = global_score
                sample.quality_metrics.msvbench_scene_consistency = consistency
                sample.quality_metrics.msvbench_shot_alignment = alignment
                sample.quality_metrics.msvbench_overall = (
                    float(np.mean(scores)) if all(score is not None for score in scores) else None
                )
        except Exception as exc:
            logger.warning("MSVBench failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if self._judge is not None:
            self._judge.on_dispose()
            self._judge = None
        self._encoder = self._processor = None
        super().on_dispose()
