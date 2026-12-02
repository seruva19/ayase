"""Score image–prompt alignment by reading the prompt back with a frozen VLM.

Higher mean teacher-forced prompt log-likelihood indicates better alignment.
Videos use a representative frame.
"""

import logging
import math

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class SpectraRewardModule(PipelineModule):
    name = "spectra_reward"
    description = "Image-conditioned prompt log-likelihood (SpectraReward)"
    input_type = "img/vid +cap"
    implementation_status = "implemented"
    provenance = "adapted"
    default_config = {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "device": "auto",
        "instruction": "Describe this image.",
    }
    sources = {"spectra_reward_score": "Huang et al., https://arxiv.org/abs/2607.11886"}
    implementation_notes = 'Image-conditioned prompt log-likelihood (SpectraReward).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"spectra_reward_score": "Qwen2.5-VL default; representative frame for video"}
    models = [
        {
            "id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "type": "huggingface",
            "task": "Image-conditioned prompt likelihood",
        },
    ]
    metric_groups = {"spectra_reward_score": "alignment"}
    metric_info = {"spectra_reward_score": "Mean log-likelihood of caption tokens (higher=better)"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = self._processor = None
        self._device = "cpu"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            from ayase.config import resolve_model_path
            from ayase.runtime import resolve_torch_device, shared_model_weights

            self._device = resolve_torch_device(self.config["device"])
            model_id = resolve_model_path(
                self.config["model_id"], self.config.get("models_dir", "models")
            )

            def load():
                model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="auto")
                return model.to(self._device).eval(), AutoProcessor.from_pretrained(model_id)

            self._model, self._processor = shared_model_weights(
                self, ("spectra_reward", model_id, str(self._device)), load
            )
        except Exception as exc:
            logger.warning("SpectraReward setup failed: %s", exc)

    @staticmethod
    def _mean_prompt_log_prob(logits, input_ids, start, end):
        import torch.nn.functional as functional

        # A decoder's position t predicts the token at position t + 1.
        labels = input_ids[0, start:end]
        relevant_logits = logits[0, start - 1:end - 1].float()
        return -functional.cross_entropy(relevant_logits, labels).item()

    def _score(self, frame, text):
        import torch
        from PIL import Image

        processor = self._processor
        tokenizer = processor.tokenizer
        if any(token in text for token in tokenizer.all_special_tokens):
            return None

        image = Image.fromarray(frame)
        user = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": self.config["instruction"]},
            ],
        }]
        conversation = user + [{
            "role": "assistant", "content": [{"type": "text", "text": text}],
        }]
        options = {"tokenize": True, "return_dict": True, "return_tensors": "pt"}
        prefix = processor.apply_chat_template(user, add_generation_prompt=True, **options)
        inputs = processor.apply_chat_template(conversation, add_generation_prompt=False, **options)
        prefix_ids = prefix["input_ids"][0]
        ids = inputs["input_ids"][0]
        start = len(prefix_ids)
        if not start or not torch.equal(prefix_ids, ids[:start]):
            raise ValueError("SpectraReward assistant turn does not start after the generation prefix")

        special_ids = set(tokenizer.all_special_ids)
        end = next(
            (position for position, token in enumerate(ids.tolist()[start:], start)
             if token in special_ids),
            len(ids),
        )
        if end <= start:
            return None

        inputs = inputs.to(self._device)
        with torch.inference_mode():
            output = self._model(**inputs, use_cache=False)
            return self._mean_prompt_log_prob(output.logits, inputs["input_ids"], start, end)

    def process(self, sample: Sample) -> Sample:
        caption = sample.caption.text.strip() if sample.caption and sample.caption.text else ""
        if self._model is None or not caption:
            return sample

        try:
            from ayase.image import load_representative_frame

            frame = load_representative_frame(sample.path, color="rgb")
            if frame is not None:
                score = self._score(frame, caption)
                if score is not None and math.isfinite(score):
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    sample.quality_metrics.spectra_reward_score = score
        except Exception as exc:
            logger.warning("SpectraReward failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
