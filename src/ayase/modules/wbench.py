"""Score interactive video along the five WBench dimensions.

Uses a local video-language judge and lightweight visual measurements.
Higher scores are better. This adaptation does not reproduce the leaderboard.
"""

import json
import logging
import math

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
AXES = (
    "video_quality", "setting_adherence", "interaction_adherence", "consistency", "physics"
)


class WBenchModule(PipelineModule):
    name = "wbench"
    description = "Five-axis multi-turn video world-model evaluation"
    input_type = "video"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {"*": "WBench, https://arxiv.org/abs/2605.25874"}
    implementation_notes = 'Five-axis multi-turn video world-model evaluation.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {
        "*": "Local VLM and sharpness/appearance proxies replace upstream judges and specialist CV. "
             "Turn boundaries are evenly spaced unless supplied by the caller; the total is configurable."
    }
    default_config = {
        "turns": None,
        "turn_boundaries": None,
        "subsample": 16,
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "device": "auto",
        "weights": dict.fromkeys(AXES, 1.0),
    }
    models = [{
        "id": "Qwen/Qwen2.5-VL-7B-Instruct", "type": "huggingface", "task": "Video judge",
    }]
    metric_info = {f"wbench_{key}": key.replace("_", " ") + " (0–1)" for key in (*AXES, "total")}
    metric_groups = dict.fromkeys(metric_info, "temporal")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device, shared_model_weights

            self._device = resolve_torch_device(self.config["device"])
            model_id = resolve_model_path(
                self.config["model_id"], self.config.get("models_dir", "models")
            )

            def load():
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype="auto"
                ).to(self._device).eval()
                return model, AutoProcessor.from_pretrained(model_id)

            self._model, self._processor = shared_model_weights(
                self, ("wbench", model_id, str(self._device)), load
            )
        except Exception as exc:
            logger.warning("WBench setup failed: %s", exc)

    def _turns(self, sample):
        turns = self.config["turns"]
        if turns is None:
            caption = sample.caption.text.strip() if sample.caption else ""
            if not caption:
                return []
            turns = json.loads(caption) if caption.startswith("[") else [caption]
        if isinstance(turns, str):
            turns = [turns]
        if not isinstance(turns, (list, tuple)) or any(
            not isinstance(turn, str) or not turn.strip() for turn in turns
        ):
            raise ValueError("WBench expects an ordered sequence of nonempty turn instructions")
        return [turn.strip() for turn in turns]

    def _segments(self, frames, count):
        import numpy as np

        configured = self.config["turn_boundaries"]
        if configured is None:
            return np.array_split(np.asarray(frames), count)
        fractions = [float(item) for item in configured]
        if (len(fractions) != count - 1 or any(not 0 < item < 1 for item in fractions)
                or fractions != sorted(set(fractions))):
            raise ValueError("Expected strictly ordered normalized turn boundaries")
        return np.split(np.asarray(frames), [round(item * len(frames)) for item in fractions])

    def _judge(self, segments, turns):
        import torch
        from PIL import Image

        content = [{"type": "text", "text": (
            "Evaluate this chronologically ordered interactive video. Rate visible video quality, "
            "setting adherence, interaction adherence across turns, scene and object consistency, "
            "and physical plausibility. Return a JSON object with exactly these five keys and "
            "numeric values from 0 to 1: " + ", ".join(AXES) + "."
        )}]
        images = []
        for index, (turn, segment) in enumerate(zip(turns, segments), 1):
            content.append({"type": "text", "text": f"Turn {index} instruction: {turn}"})
            for frame in segment:
                image = Image.fromarray(frame)
                image.thumbnail((448, 448), Image.Resampling.BICUBIC)
                images.append(image)
                content.append({"type": "image"})
        prompt = self._processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[prompt], images=images, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=192, do_sample=False)
        answer = self._processor.batch_decode(
            output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]
        start, end = answer.find("{"), answer.rfind("}")
        if start < 0 or end < start:
            raise ValueError("Judge did not return JSON")
        return json.loads(answer[start:end + 1])

    @staticmethod
    def _visual_scores(segments):
        import cv2
        import numpy as np

        frames = [cv2.resize(frame, (192, 192), interpolation=cv2.INTER_AREA)
                  for segment in segments for frame in segment]
        sharpness = np.mean([
            cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()
            for frame in frames
        ])
        continuity = []
        for left, right in zip(segments, segments[1:]):
            a, b = [cv2.resize(item, (32, 32)).astype(np.float32) / 255.0
                    for item in (left[-1], right[0])]
            continuity.append(1.0 - float(np.abs(a - b).mean()))
        return float(sharpness / (sharpness + 100.0)), (
            float(np.mean(continuity)) if continuity else None
        )

    def _aggregate(self, scores):
        weights = self.config["weights"]
        coefficients = [float(weights.get(key, 1.0)) for key in AXES]
        if any(not math.isfinite(value) or value < 0 for value in coefficients) or not sum(coefficients):
            raise ValueError("WBench weights must be finite, nonnegative and not all zero")
        return sum(scores[key] * weight for key, weight in zip(AXES, coefficients)) / sum(coefficients)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self._model is None:
            return sample
        try:
            from ayase.image import sample_frames

            turns = self._turns(sample)
            if not turns:
                return sample
            frames = sample_frames(sample.path, max_frames=max(len(turns), self.config["subsample"]))
            if len(frames) < len(turns):
                return sample
            segments = self._segments(frames, len(turns))
            if any(not len(segment) for segment in segments):
                return sample
            scores = self._judge(segments, turns)
            if set(scores) != set(AXES) or any(
                type(value) not in (int, float) or not 0 <= value <= 1 for value in scores.values()
            ):
                raise ValueError("Judge returned invalid WBench axis scores")
            quality, continuity = self._visual_scores(segments)
            scores["video_quality"] = (scores["video_quality"] + quality) / 2
            if continuity is not None:
                scores["consistency"] = (scores["consistency"] + continuity) / 2
            scores["total"] = self._aggregate(scores)
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            for key, score in scores.items():
                setattr(sample.quality_metrics, f"wbench_{key}", float(score))
        except Exception as exc:
            logger.warning("WBench failed for %s: %s", sample.path, exc)
        return sample

    def teardown(self):
        self._model = self._processor = None
