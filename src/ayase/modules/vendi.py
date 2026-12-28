"""Measure dataset diversity from the entropy of cosine similarities.

Higher scores indicate more diverse embeddings. Video embeddings pool sampled frames.
"""

import logging
from typing import Optional, List

import numpy as np

from ayase.models import Sample
from ayase.base_modules import BatchMetricModule

logger = logging.getLogger(__name__)


class VendiModule(BatchMetricModule):
    name = "vendi"
    implementation_status = "implemented"
    provenance = "adapted"
    input_type = "any"
    sources = {"vendi": "Friedman & Dieng, TMLR 2023, https://github.com/vertaix/Vendi-Score"}
    deviations = {"vendi": "ImageNet Inception pool features by default, with mean pooling for video"}
    description = "Vendi Score dataset diversity"
    implementation_notes = 'Vendi Score dataset diversity.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    default_config = {
        "max_samples": 1000,
        "num_frames": 8,
        "device": "auto",
        "backbone": "inception_v3",
    }
    models = [
        {"id": "inception_v3", "type": "torchvision", "task": "Default pool3 embeddings"},
        {"id": "openai/clip-vit-base-patch32", "type": "huggingface", "task": "CLIP embeddings"},
        {"id": "facebook/dinov2-base", "type": "huggingface", "task": "DINOv2 embeddings"},
    ]
    metric_info = {
        "vendi": "Vendi Score dataset diversity from similarity-matrix entropy (higher=better)",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._embedder = None
        self._transform = None
        self._device = "cpu"
        self.backbone = self.config["backbone"]
        self.max_samples = self.config.get("max_samples", 1000)
        self.num_frames = self.config.get("num_frames", 8)
        self.device_config = self.config.get("device", "auto")
        self._processed_count = 0

    def reset_cohort(self) -> None:
        super().reset_cohort()
        self._processed_count = 0

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            from ayase.runtime import resolve_torch_device, shared_runtime_resource

            self._device = resolve_torch_device(self.device_config)
            self._embedder, self._transform = shared_runtime_resource(
                self, ("vendi", self.backbone, str(self._device)), self._load_backbone
            )
        except Exception as exc:
            logger.warning("Vendi %s setup failed: %s", self.backbone, exc)

    def _load_backbone(self):
        if self.backbone == "inception_v3":
            from torch.nn import Identity
            from torchvision.models import Inception_V3_Weights, inception_v3

            weights = Inception_V3_Weights.DEFAULT
            model = inception_v3(weights=weights)
            model.fc = Identity()
            return model.to(self._device).eval(), weights.transforms()

        from transformers import AutoImageProcessor, CLIPVisionModelWithProjection, Dinov2Model
        from ayase.config import resolve_model_path

        if self.backbone == "clip":
            model_id = "openai/clip-vit-base-patch32"
            model_class = CLIPVisionModelWithProjection
        elif self.backbone == "dinov2":
            model_id = "facebook/dinov2-base"
            model_class = Dinov2Model
        else:
            raise ValueError(f"Unknown Vendi backbone: {self.backbone}")

        path = resolve_model_path(model_id, self.config.get("models_dir", "models"))
        model = model_class.from_pretrained(path).to(self._device).eval()
        return model, AutoImageProcessor.from_pretrained(path)

    def extract_features(self, sample: Sample) -> Optional[np.ndarray]:
        """Extract a backbone embedding for a sample."""
        if self._embedder is None:
            return None
        if self.max_samples and self._processed_count >= self.max_samples:
            return None

        try:
            from ayase.image import sample_frames, load_representative_frame

            if sample.is_video and self.num_frames > 1:
                frames = list(
                    sample_frames(sample.path, max_frames=self.num_frames, color="rgb")
                )
                feats = [self._embed_frame(f) for f in frames]
                feats = [f for f in feats if f is not None]
                feat = np.mean(feats, axis=0) if feats else None
            else:
                frame = load_representative_frame(sample.path, color="rgb")
                feat = self._embed_frame(frame) if frame is not None else None

            if feat is not None:
                self._processed_count += 1
            return feat
        except Exception as e:
            logger.debug(f"Vendi feature extraction failed for {sample.path}: {e}")
            return None

    def _embed_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        try:
            import torch

            from PIL import Image

            image = Image.fromarray(frame)
            with torch.inference_mode():
                if self.backbone == "inception_v3":
                    tensor = self._transform(image).unsqueeze(0).to(self._device)
                    feat = self._embedder(tensor)
                else:
                    inputs = self._transform(images=image, return_tensors="pt").to(self._device)
                    output = self._embedder(**inputs)
                    feat = output.image_embeds if self.backbone == "clip" else output.last_hidden_state[:, 0]
            return feat.detach().cpu().numpy().reshape(-1).astype(np.float64)
        except Exception as e:
            logger.debug(f"Vendi embedding failed: {e}")
            return None

    def compute_distribution_metric(
        self, features: List[np.ndarray], reference_features: Optional[List[np.ndarray]] = None
    ) -> Optional[float]:
        """Compute Vendi Score from feature set."""
        try:
            return self._compute_vendi_numpy(np.asarray(features, dtype=np.float64))
        except (ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Vendi Score computation failed: %s", exc)
            return None

    def _compute_vendi_numpy(self, features: np.ndarray) -> Optional[float]:
        """Exponentiate the Shannon entropy of the trace-normalized cosine kernel."""
        if features.ndim != 2 or not features.size or not np.isfinite(features).all():
            return None
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            return None

        normalized = features / norms
        kernel = normalized @ normalized.T / len(normalized)
        eigenvalues = np.linalg.eigvalsh(kernel)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        return float(np.exp(-np.sum(eigenvalues * np.log(eigenvalues))))

    def on_dispose(self) -> None:
        """Compute and store Vendi Score after all samples processed."""
        try:
            if not self._feature_cache:
                return
            score = self.compute_distribution_metric(self._feature_cache)
            if score is None:
                logger.warning("Vendi Score could not be computed")
                return
            logger.info(f"Vendi Score: {score:.4f} ({len(self._feature_cache)} samples)")

            if hasattr(self, "pipeline") and self.pipeline:
                if hasattr(self.pipeline, "add_dataset_metric"):
                    self.pipeline.add_dataset_metric("vendi", score)
        except Exception as e:
            logger.error(f"Vendi Score failed: {e}")
        finally:
            self._feature_cache = []
            self._reference_cache = []
            self._processed_count = 0
            self._embedder = None
            self._transform = None
            super().on_dispose()
