"""Diagnose directional collapse across generated samples with covariance spectra."""

import logging
from threading import Lock

import numpy as np

from ayase.base_modules import BatchMetricModule
from ayase.image import sample_frames
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_DINO = "facebook/dinov2-base"
_CLIP = "openai/clip-vit-base-patch32"


def _spectrum(features):
    points = np.asarray(features, dtype=np.float64)
    if points.ndim != 2 or min(points.shape) == 0 or len(points) < 2 or not np.isfinite(points).all():
        return None
    scale = np.max(np.abs(points))
    if scale == 0:
        return 0.0, 1.0
    points = points / scale
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] == 0:
        return 0.0, 1.0
    energy = np.square(singular / singular[0])
    probability = energy[energy > 0] / energy.sum()
    effective_rank = np.exp(-probability @ np.log(probability))
    return float(effective_rank), float(probability[0])


class ReDiverseCollapseModule(BatchMetricModule):
    name = "rediverse_collapse"
    description = "Directional variance collapse over samples from different generation seeds"
    input_type = "batch"
    implementation_status = "implemented"
    stage_accumulator_safe = True
    default_config = {"feature_source": "auto", "num_frames": 8, "device": "auto"}
    models = [
        {"id": _DINO, "type": "huggingface", "task": "Default image/video frame features"},
        {"id": _CLIP, "type": "huggingface", "task": "Optional CLIP frame features"},
    ]
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2611.18550"}
    implementation_notes = 'Directional variance collapse over samples from different generation seeds.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Computes the centered spectrum of supplied activation vectors or output-image embeddings."}
    metric_info = {
        "rediverse_effective_rank": "Entropy effective rank of feature covariance eigenvalues",
        "rediverse_top1_energy_ratio": "Fraction of feature covariance energy in the leading component",
    }
    metric_groups = dict.fromkeys(metric_info, "dataset")

    def __init__(self, config=None):
        super().__init__(config)
        self._encoder = self._processor = None
        self._attempted = False
        self._encoder_lock = Lock()
        self._device = "cpu"

    def reset_cohort(self) -> None:
        super().reset_cohort()
        self._attempted = False

    def _load_encoder(self, source):
        from transformers import AutoImageProcessor, AutoModel

        from ayase.config import resolve_model_path
        from ayase.runtime import from_pretrained_with_attention, resolve_torch_device

        model_id = _CLIP if source == "clip" else _DINO
        path = resolve_model_path(model_id, str(self.config.get("models_dir", "models")))
        self._device = resolve_torch_device(self.config["device"])
        processor = AutoImageProcessor.from_pretrained(path)
        if source == "clip":
            from transformers import CLIPModel

            model_class = CLIPModel
        else:
            model_class = AutoModel
        model = from_pretrained_with_attention(
            model_class, path, self.config, device=self._device, use_safetensors=True,
        ).to(self._device).eval()
        self._encoder, self._processor = model, processor

    def _encoded(self, sample, source):
        if self.test_mode:
            return None
        with self._encoder_lock:
            if self._encoder is None and not self._attempted:
                self._attempted = True
                self._load_encoder(source)
        if self._encoder is None:
            return None
        import torch

        frames = sample_frames(sample.path, max_frames=max(1, int(self.config["num_frames"])))
        if not frames:
            return None
        inputs = self._processor(images=frames, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            if source == "clip":
                features = self._encoder.get_image_features(**inputs)
                if hasattr(features, "pooler_output"):
                    features = features.pooler_output
            else:
                features = self._encoder(**inputs).last_hidden_state[:, 0]
        return features.mean(dim=0).float().cpu().numpy()

    def extract_features(self, sample):
        try:
            source = self.config["feature_source"]
            embedded = sample.metadata.get("rediverse_activation")
            if source == "activation" or source == "auto" and embedded is not None:
                vector = embedded
                source = "activation"
            elif source == "embedding":
                vector = sample.embedding
            elif source in {"auto", "dinov2", "clip"}:
                source = "dinov2" if source == "auto" else source
                vector = self._encoded(sample, source)
            else:
                raise ValueError(f"Unknown ReDiverse feature source {source}")
            if vector is None:
                return None
            vector = np.asarray(vector, dtype=np.float64)
            if vector.ndim == 1 and vector.size and np.isfinite(vector).all():
                return source, vector.copy()
        except Exception as exc:
            logger.warning("ReDiverse feature extraction failed for %s: %s", sample.path, exc)
        return None

    def extract_reference_features(self, sample):
        return None

    def compute_distribution_metric(self, features, reference_features=None):
        cohorts = {}
        for source, vector in features:
            cohorts.setdefault((source, len(vector)), []).append(vector)
        cohorts = {key: values for key, values in cohorts.items() if len(values) >= 2}
        if not cohorts:
            return None
        # Generator activations take precedence. Never pool encoder spaces or dimensions.
        key = max(cohorts, key=lambda group: (group[0] == "activation", len(cohorts[group])))
        return _spectrum(cohorts[key])

    def on_dispose(self):
        try:
            scores = self.compute_distribution_metric(self._feature_cache)
            if scores is not None and self.pipeline is not None:
                self.pipeline.add_dataset_metric("rediverse_effective_rank", scores[0])
                self.pipeline.add_dataset_metric("rediverse_top1_energy_ratio", scores[1])
        finally:
            self._feature_cache.clear()
            self._reference_cache.clear()
            self._processor = self._encoder = None
            self._attempted = False
            PipelineModule.on_dispose(self)
