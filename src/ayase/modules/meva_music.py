"""Estimate music quality from MusicGen likelihood, entropy, and sparse latents."""

import logging
import math

import numpy as np

from ayase.audio import load_audio
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MUSICGEN = "facebook/musicgen-small"
_MUSICGEN_REVISION = "4c8334b02c6ec4e8664a91979669a501ec497792"
_EVALUATOR = "Dev4IC/MEva-checkpoints"
_EVALUATOR_REVISION = "c536169ac98b16449f3aa3be6355bf5620c1466b"
_EVALUATOR_FILE = "pooled/small/f07_loss_entropy_sae_cnn_clean_best.pth"
_SAE = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "meva_music/sae_weights.safetensors"
)
_SAMPLE_RATE = 32000
_SEQUENCE_LENGTH = 1500


def _token_curves(logits, targets):
    """Return per-codebook cross entropy and predictive entropy in nats."""
    logp = logits.float().log_softmax(dim=-1)
    loss = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    return loss, entropy


def _build_regressor(nn):
    # The published f07 checkpoint stores these names in its state dict.
    class CurveTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv1d(9, 32, 7, padding=3), nn.ReLU(), nn.BatchNorm1d(32), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2),
                nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(128),
            )

        def forward(self, curves, length):
            return self.cnn(curves)[..., :max(1, length // 4)].mean(dim=-1)

    class SAETower(nn.Module):
        def __init__(self):
            super().__init__()
            self.compress = nn.Sequential(nn.Linear(4096, 256), nn.ReLU(), nn.LayerNorm(256))
            self.cnn = nn.Sequential(
                nn.Conv1d(256, 64, 5, stride=2, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
                nn.Conv1d(64, 128, 5, stride=2, padding=2), nn.ReLU(), nn.BatchNorm1d(128),
            )

        def forward(self, features, length):
            result = self.cnn(self.compress(features).transpose(1, 2))
            return result[..., :max(1, (length + 3) // 4)].mean(dim=-1)

    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.loss_tower = CurveTower()
            self.sae_tower = SAETower()
            self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 1))

        def forward(self, curves, features, curve_length, feature_length):
            import torch

            combined = torch.cat(
                (self.loss_tower(curves, curve_length), self.sae_tower(features, feature_length)),
                dim=-1,
            )
            return self.head(combined).squeeze(-1)

    return Regressor()


class MEvaMusicModule(PipelineModule):
    name = "meva_music"
    description = "MEva reference-free music quality from frozen MusicGen features"
    input_type = "audio"
    implementation_status = "implemented"
    default_config = {"device": "auto", "chunk_seconds": 30.0}
    provenance = "adapted"
    sources = {"*": "https://github.com/YoEv/MEva"}
    implementation_notes = 'MEva reference-free music quality from frozen MusicGen features.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Estimates music quality from MusicGen token likelihood, prediction entropy, and sparse autoencoder latents.'}
    models = [
        {"id": _MUSICGEN, "type": "huggingface", "revision": _MUSICGEN_REVISION,
         "task": "MusicGen-small audio tokenizer and teacher-forced decoder"},
        {"id": _EVALUATOR, "type": "huggingface", "revision": _EVALUATOR_REVISION,
         "task": "MEva pooled f07 loss/entropy/SAE CNN"},
        {"id": "musicdiscovery-sae-small-layer-11", "type": "other", "url": _SAE,
         "task": "Top-32 sparse encoder for MusicGen-small layer 11"},
    ]
    metric_info = {
        "meva_music_score": "Predicted music quality from the pooled MEva f07 CNN",
        "meva_token_loss": "Mean teacher-forced codebook negative log-likelihood in nats",
        "meva_prediction_entropy": "Mean teacher-forced predictive entropy in nats",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._regressor = None
        self._sae = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch
            from safetensors.torch import load_file
            from transformers import MusicgenForConditionalGeneration

            from ayase.config import download_model_file, resolve_assets_url, resolve_model_path
            from ayase.runtime import resolve_torch_device

            directory = str(self.config.get("models_dir", "models"))
            self._device = resolve_torch_device(self.config["device"])
            evaluator_path = download_model_file(
                f"meva/{_EVALUATOR_REVISION}/{_EVALUATOR_FILE}",
                f"https://huggingface.co/{_EVALUATOR}/resolve/{_EVALUATOR_REVISION}/{_EVALUATOR_FILE}",
                directory,
            )
            sae_path = download_model_file(
                "meva/sae-4_k_32_11.safetensors", resolve_assets_url(_SAE, self.config), directory
            )
            regressor = _build_regressor(torch.nn)
            state = torch.load(evaluator_path, map_location="cpu", weights_only=True)
            regressor.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
            sae = load_file(str(sae_path))
            self._sae = {
                name: sae[name].float().to(self._device) for name in ("W_enc", "b_enc", "b_dec")
            }
            self._model = MusicgenForConditionalGeneration.from_pretrained(
                resolve_model_path(_MUSICGEN, directory),
                revision=_MUSICGEN_REVISION, use_safetensors=True,
            ).to(self._device).eval()
            self._regressor = regressor.to(self._device).eval()
        except Exception as exc:
            logger.warning("MEva setup failed: %s", exc)

    def _chunk_features(self, waveform):
        import torch

        model = self._model
        signal = torch.as_tensor(waveform, dtype=torch.float32, device=self._device)[None, None]
        codes = model.audio_encoder.encode(signal).audio_codes
        if codes.ndim != 4 or codes.shape[:3] != (1, 1, 4):
            raise ValueError(f"Unexpected MEva audio code shape {tuple(codes.shape)}")
        codes = codes[0, 0].long()
        frames = codes.shape[-1]
        if frames < 2:
            return None
        pad_id = model.decoder.config.pad_token_id
        delayed = codes.new_full((4, frames + 4), pad_id)
        for book in range(4):
            delayed[book, book + 1:book + frames + 1] = codes[book]
        output = model.decoder(
            input_ids=delayed[:, :-1], output_hidden_states=True, use_cache=False, return_dict=True,
        )
        logits = torch.stack(
            [output.logits[book, book + 1:book + frames] for book in range(4)]
        )
        loss, entropy = _token_curves(logits, codes[:, 1:])
        hidden = output.hidden_states[12][0, :frames].float()
        activations = (hidden - self._sae["b_dec"]) @ self._sae["W_enc"] + self._sae["b_enc"]
        values, indices = activations.topk(32, dim=-1)
        features = torch.zeros_like(activations).scatter_(-1, indices, values.relu())
        return loss, entropy, features

    def _infer(self, waveform):
        import torch

        step = int(float(self.config["chunk_seconds"]) * _SAMPLE_RATE)
        if not 0 < step <= 30 * _SAMPLE_RATE:
            raise ValueError("MEva chunk_seconds must be in (0, 30]")
        with torch.inference_mode():
            curves = torch.zeros((1, 9, _SEQUENCE_LENGTH), device=self._device)
            features = None
            curve_length = feature_length = token_count = 0
            loss_sum = entropy_sum = 0.0
            for start in range(0, len(waveform), step):
                window = waveform[start:start + step]
                if len(window) < _SAMPLE_RATE // 10:
                    continue
                extracted = self._chunk_features(window)
                if extracted is None:
                    continue
                loss, entropy, latents = extracted
                count = min(loss.shape[-1], _SEQUENCE_LENGTH - curve_length)
                span = slice(curve_length, curve_length + count)
                curves[0, :4, span] = loss[:, :count]
                curves[0, 4:8, span] = entropy[:, :count]
                curves[0, 8, span] = 1
                curve_length += count

                if features is None:
                    features = latents.new_zeros((1, _SEQUENCE_LENGTH, latents.shape[-1]))
                count = min(latents.shape[0], _SEQUENCE_LENGTH - feature_length)
                features[0, feature_length:feature_length + count] = latents[:count]
                feature_length += count
                token_count += loss.numel()
                loss_sum += float(loss.sum().item())
                entropy_sum += float(entropy.sum().item())
            if not token_count:
                return None
            score = self._regressor(curves, features, curve_length, feature_length)
            return float(score.item()), loss_sum / token_count, entropy_sum / token_count

    def process(self, sample: Sample) -> Sample:
        if self._model is None or self._regressor is None:
            return sample
        try:
            waveform = load_audio(sample.path, target_sr=_SAMPLE_RATE, mono=True, duration=None)
            if waveform is None or len(waveform) == 0 or not np.isfinite(waveform).all():
                return sample
            scores = self._infer(waveform)
            if scores is None or not all(math.isfinite(value) for value in scores):
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.meva_music_score = scores[0]
            sample.quality_metrics.meva_token_loss = scores[1]
            sample.quality_metrics.meva_prediction_entropy = scores[2]
        except Exception as exc:
            logger.warning("MEva could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._sae = self._regressor = None
        super().on_dispose()
