"""Score reference-free speech tokens with text-conditioned teacher forcing.

The author checkpoints and tokenizers were unpublished at integration.
A compatible local encoder-decoder checkpoint can be paired with phoneme IDs
and pre-extracted HuBERT content or phoneme-pooled FACodec prosody token IDs.
The IDs must already match the predictor vocabularies and special-token scheme.
"""

import logging
import math

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _token_score(model, phonemes, tokens, device):
    import torch

    if not phonemes or not tokens:
        return None
    if any(type(token) is not int or token < 0 for token in (*phonemes, *tokens)):
        raise ValueError("TTScore inputs must contain nonnegative token IDs")
    source = torch.tensor([phonemes], dtype=torch.long, device=device)
    labels = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(input_ids=source, attention_mask=torch.ones_like(source), labels=labels)
    log_probabilities = output.logits.float().log_softmax(dim=-1)
    values = log_probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    result = float(values.mean().item())
    return result if math.isfinite(result) else None


class TTScoreModule(PipelineModule):
    name = "ttscore"
    description = "Text-conditioned content and prosody token log-likelihood"
    input_type = "audio"
    implementation_status = "unimplemented"
    default_config = {"device": "auto", "content_model_path": None, "prosody_model_path": None,
                      "max_tokens": 1024}
    requires_external_backend = True
    implementation_notes = (
        "Teacher-forced scorers are available for compatible local models and tokens. "
        "Author predictors and extraction code were unreleased at integration."
    )
    provenance = "adapted"
    sources = {"*": "https://github.com/rsmlgen/TTScore"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Scores reference-free speech tokens via teacher-forced Seq2Seq likelihood when pre-extracted tokens and a compatible model are supplied.'}
    metric_info = {
        "ttscore_intelligibility": "Mean text-conditioned HuBERT content log-likelihood per token in nats",
        "ttscore_prosody": "Mean text-conditioned FACodec prosody log-likelihood per token in nats",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._models = {}
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        model_paths = {
            "content_ids": self.config["content_model_path"],
            "prosody_ids": self.config["prosody_model_path"],
        }
        if not any(model_paths.values()):
            return
        from ayase.runtime import resolve_torch_device

        try:
            from transformers import AutoModelForSeq2SeqLM

            self._device = resolve_torch_device(self.config["device"])
        except Exception as exc:
            logger.warning("TTScore model runtime unavailable: %s", exc)
            return
        for axis, path in model_paths.items():
            if path:
                try:
                    self._models[axis] = AutoModelForSeq2SeqLM.from_pretrained(
                        path, local_files_only=True, use_safetensors=True,
                    ).to(self._device).eval()
                except Exception as exc:
                    logger.warning("TTScore %s backend failed: %s", axis, exc)

    def process(self, sample: Sample) -> Sample:
        try:
            data = (sample.metadata or {}).get("ttscore_tokens")
            if not self._models or not isinstance(data, dict):
                return sample
            max_tokens = int(self.config["max_tokens"])
            phonemes = data.get("phoneme_ids")
            if not isinstance(phonemes, (tuple, list)) or not 0 < len(phonemes) <= max_tokens:
                return sample
            for axis, model in self._models.items():
                try:
                    labels = data.get(axis)
                    if not isinstance(labels, (tuple, list)) or not 0 < len(labels) <= max_tokens:
                        continue
                    score = _token_score(model, phonemes, labels, self._device)
                    if score is None:
                        continue
                    if sample.quality_metrics is None:
                        sample.quality_metrics = QualityMetrics()
                    if axis == "content_ids":
                        sample.quality_metrics.ttscore_intelligibility = score
                    else:
                        sample.quality_metrics.ttscore_prosody = score
                except Exception as exc:
                    logger.warning("TTScore could not score %s for %s: %s", axis, sample.path, exc)
        except Exception as exc:
            logger.warning("TTScore failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._models.clear()
        super().on_dispose()
