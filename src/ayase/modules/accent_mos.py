"""Estimate reference-based accent similarity with the VoiceMOS Track 3 baseline."""

import hashlib
import importlib.util
import logging
import math

from ayase.audio import load_audio
from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_REVISION = "f9482fbb81d0429e090b491dd7aa7870a4b040f0"
_ROOT = f"https://raw.githubusercontent.com/voicemos-challenge/vmc2026-baselines/{_REVISION}/track3"
_SOURCE_HASH = "9fd3415563bb865c4d29d70f3d9d19afcea7b65351a9ba7cfd7dccf8fca3387a"
_WEIGHTS = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "accent_mos/model_acc_sim_step20000.pt"
)
_ENCODERS = ("microsoft/wavlm-large", "facebook/wav2vec2-xls-r-300m")


class AccentMOSModule(PipelineModule):
    name = "accent_mos"
    description = "VoiceMOS accent similarity between candidate and reference speech"
    input_type = "audio +ref"
    implementation_status = "implemented"
    default_config = {"device": "auto", "use_ssl_ensemble": True}
    provenance = "adapted"
    sources = {"*": "https://github.com/voicemos-challenge/vmc2026-baselines/tree/main/track3"}
    implementation_notes = 'VoiceMOS accent similarity between candidate and reference speech.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Published ECAPA accent head, optionally averaged with two SSL cosine proxies."}
    models = [
        {"id": "voicemos-2026-acc-sim", "type": "other", "url": _WEIGHTS,
         "task": "Official VoiceMOS accent similarity MOS head"},
        {"id": "speechbrain/spkrec-ecapa-voxceleb", "type": "huggingface", "task": "ECAPA encoder"},
        {"id": _ENCODERS[0], "type": "huggingface", "task": "WavLM speech encoder"},
        {"id": _ENCODERS[1], "type": "huggingface", "task": "XLS-R speech encoder"},
    ]
    metric_info = {"accent_similarity_mos": "Reference speech accent similarity on a 1–5 scale"}
    metric_groups = {"accent_similarity_mos": "audio"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._ssl = []
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch

            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config["device"])
            directory = str(self.config.get("models_dir", "models"))
            source = download_model_file(
                f"accent-mos/{_REVISION}/model.py", f"{_ROOT}/model.py", directory,
            )
            if hashlib.sha256(source.read_bytes()).hexdigest() != _SOURCE_HASH:
                raise ValueError("VoiceMOS Track 3 model source checksum mismatch")
            spec = importlib.util.spec_from_file_location("_ayase_accent_mos_author", source)
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load VoiceMOS Track 3 model")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            weights = download_model_file(
                f"accent-mos/{_REVISION}/model_acc_sim_step20000.pt",
                resolve_assets_url(_WEIGHTS, self.config),
                directory,
            )
            model = module.Model(use_projection=True, freeze_ssl=False, mlp_heads=["acc_sim"])
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self._model = model.to(self._device).eval()
        except Exception as exc:
            logger.warning("VoiceMOS accent baseline setup failed: %s", exc)
            return
        if self.config["use_ssl_ensemble"]:
            from transformers import AutoFeatureExtractor, AutoModel

            for model_id in _ENCODERS:
                try:
                    extractor = AutoFeatureExtractor.from_pretrained(model_id)
                    encoder = AutoModel.from_pretrained(model_id).to(self._device).eval()
                    self._ssl.append((extractor, encoder))
                except Exception as exc:
                    logger.warning("Accent baseline could not load %s: %s", model_id, exc)

    def _infer(self, waveform, reference):
        import torch
        from torch.nn.functional import cosine_similarity

        with torch.inference_mode():
            first = torch.tensor(waveform, device=self._device)[None]
            second = torch.tensor(reference, device=self._device)[None]
            scores = [float(self._model(first, second)["acc_sim"].item())]
            for extractor, encoder in self._ssl:
                embeddings = []
                for audio in (waveform, reference):
                    inputs = extractor(audio, sampling_rate=16000, return_tensors="pt").to(self._device)
                    embeddings.append(encoder(**inputs).last_hidden_state.mean(dim=1))
                similarity = float(cosine_similarity(*embeddings).item())
                if math.isfinite(similarity):
                    scores.append(3.0 + 2.0 * similarity)
        return sum(scores) / len(scores)

    def process(self, sample: Sample) -> Sample:
        if self._model is None or sample.reference_path is None:
            return sample
        try:
            waveform = load_audio(sample.path, target_sr=16000, mono=True)
            reference = load_audio(sample.reference_path, target_sr=16000, mono=True)
            if waveform is None or reference is None or not len(waveform) or not len(reference):
                return sample
            score = float(self._infer(waveform, reference))
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.accent_similarity_mos = max(1.0, min(5.0, score))
        except Exception as exc:
            logger.warning("Accent MOS could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        if isinstance(self._ssl, (dict, list)):
            self._ssl.clear()
        else:
            self._ssl = None
        self._model = None
        super().on_dispose()
