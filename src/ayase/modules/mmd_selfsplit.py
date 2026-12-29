"""Within-dataset V-JEPA2 embedding self-consistency measured with MMD.

Each video contributes one feature from up to sixteen resized frames, padded by
repeating the last frame when short. With at least ten videos, insertion order
splits the evaluated set in half and ``mmd_selfsplit`` is Gaussian-kernel MMD between
those halves; lower means the halves have more similar embeddings. No real or
reference dataset is used, so this is not the published two-distribution JEDi
protocol or a direct video-quality score and is sensitive to ordering and mix.

With split_protocol="shuffled", seeded permutations of canonically sorted
features give an order-independent mean and population standard deviation
(ddof=0, zero for one split). The default "order" preserves insertion order.

Model basis: https://huggingface.co/facebook/vjepa2-vitg-fpc64-256
"""

import logging
from typing import Optional, List

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class JEDiModule(PipelineModule):
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    name = "mmd_selfsplit"
    cohort_policy = "replay"
    implementation_status = "implemented"
    implementation_notes = "Own V-JEPA2 embedding self-split RBF MMD path is fully coded; static gap: model-specific pixel normalization/layout compatibility was not runtime verified."
    implementation_review = "Source inspection; confidence medium; pretrained inference not validated."
    provenance = "own"
    sources = {
        "mmd_selfsplit": "name from JEDi (Luo et al., ICLR 2025, arXiv 2410.05203); the protocol is not reproduced — https://arxiv.org/abs/2410.05203",
    }
    description = "V-JEPA embedding self-split MMD (own metric, JEDi-inspired)"
    default_config = {
        "split_protocol": "order",
        "seed": 42,
        "num_splits": 5,
        "num_frames": 16,
        "batch_size": 8,
        "trust_remote_code": True,
        "model_revision": None,
    }
    models = [
        {
            "id": "facebook/vjepa2-vitg-fpc64-256",
            "type": "huggingface",
            "task": "V-JEPA2 video feature extractor for JEDi",
            "notes": "Requires trust_remote_code",
        },
    ]
    metric_info = {
        "mmd_selfsplit": "V-JEPA self-split embedding MMD (own metric, lower=better)",
        "mmd_selfsplit_shuffled": "Mean MMD across seeded shuffled splits",
        "mmd_selfsplit_shuffled_std": "Population standard deviation of shuffled MMD",
    }

    def reset_cohort(self) -> None:
        self._feature_cache.clear()
        self.last_split_report = {}

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._ml_available = False
        self._model = None
        self._device = "cpu"
        self._backend = None
        self.last_split_report: dict = {}
        self._feature_cache: List[np.ndarray] = []

    def setup(self) -> None:
        try:
            from transformers import AutoModel
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config.get("device", "auto"))
            # V-JEPA model for video feature extraction
            model_name = "facebook/vjepa2-vitg-fpc64-256"
            trc = self.config.get("trust_remote_code", True)
            rev = self.config.get("model_revision", None)
            self._model = AutoModel.from_pretrained(
                model_name, trust_remote_code=trc, revision=rev
            ).to(self._device)
            self._model.eval()
            self._ml_available = True
            self._backend = "vjepa2"
            logger.info("V-JEPA model loaded for JEDi on %s", self._device)
        except (ImportError, Exception) as e:
            self._backend = "unavailable"
            logger.warning("JEDi unavailable (V-JEPA not loaded): %s", e)

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        if not self._ml_available:
            return sample
        if not sample.is_video:
            return sample

        try:
            features = self._extract_features(sample)
            if features is not None:
                self._feature_cache.append(features)
        except Exception as e:
            logger.warning("JEDi feature extraction failed: %s", e)
        return sample

    def _extract_features(self, sample: Sample) -> Optional[np.ndarray]:
        import cv2
        import torch

        from ayase.image import sample_frames

        num_frames = self.config.get("num_frames", 16)
        rgb_frames = sample_frames(sample.path, max_frames=num_frames, color="rgb")

        frames = []
        for rgb in rgb_frames:
            frames.append(cv2.resize(np.ascontiguousarray(rgb), (224, 224)))

        if len(frames) < 2:
            return None

        # Pad to num_frames if needed
        while len(frames) < num_frames:
            frames.append(frames[-1])

        video_tensor = (
            torch.from_numpy(np.array(frames))
            .permute(0, 3, 1, 2)
            .float()
            / 255.0
        )
        video_tensor = video_tensor.unsqueeze(0).to(self._device)  # (1, T, C, H, W)

        with torch.no_grad():
            outputs = self._model(video_tensor)
            if hasattr(outputs, "last_hidden_state"):
                features = outputs.last_hidden_state.mean(dim=1).cpu().numpy().squeeze()
            elif hasattr(outputs, "pooler_output"):
                features = outputs.pooler_output.cpu().numpy().squeeze()
            else:
                features = outputs[0].mean(dim=1).cpu().numpy().squeeze()

        return features

    def on_dispose(self) -> None:
        """Compute JEDi score from accumulated features."""
        self.last_split_report = {}
        try:
            if len(self._feature_cache) < 10:
                logger.info("JEDi requires at least ten samples")
                return
            features = np.asarray(self._feature_cache)
            mid = len(features) // 2
            protocol = self.config.get("split_protocol", "order")
            seed = None
            if protocol == "shuffled":
                seed = int(self.config["seed"])
                rng = np.random.default_rng(seed)
                # Sort once so the same seed selects the same rows after a reorder.
                features = np.asarray(sorted(features, key=np.ndarray.tobytes))
                splits = []
                for _ in range(max(1, int(self.config["num_splits"]))):
                    order = rng.permutation(len(features))
                    splits.append(self._compute_mmd(features[order[:mid]], features[order[mid:]]))
                metrics = {
                    "mmd_selfsplit_shuffled": float(np.mean(splits)),
                    "mmd_selfsplit_shuffled_std": float(np.std(splits, ddof=0)),
                }
            elif protocol == "order":
                splits = [self._compute_mmd(features[:mid], features[mid:])]
                metrics = {"mmd_selfsplit": splits[0]}
            else:
                raise ValueError(f"Unknown split protocol {protocol!r}")
            self.last_split_report = {
                "protocol": protocol, "seed": seed, "num_splits": len(splits), "splits": splits,
            }
            if self.pipeline:
                for name, value in metrics.items():
                    self.pipeline.add_dataset_metric(name, value)
        except Exception as e:
            logger.warning("JEDi computation failed: %s", e)
        finally:
            self._feature_cache = []
            self._model = None
            super().on_dispose()

    @staticmethod
    def _compute_mmd(x: np.ndarray, y: np.ndarray) -> float:
        """Compute Maximum Mean Discrepancy with Gaussian kernel."""
        from scipy.spatial.distance import cdist

        sigma = np.median(cdist(x, y, "sqeuclidean"))
        if sigma == 0:
            sigma = 1.0

        xx = np.exp(-cdist(x, x, "sqeuclidean") / (2 * sigma))
        yy = np.exp(-cdist(y, y, "sqeuclidean") / (2 * sigma))
        xy = np.exp(-cdist(x, y, "sqeuclidean") / (2 * sigma))

        mmd = xx.mean() + yy.mean() - 2 * xy.mean()
        return float(max(0, mmd))


class JEDiCompatModule(JEDiModule):
    """Compatibility alias matching filename-based discovery."""

    name = "mmd_selfsplit_metric"
    implementation_status = "implemented"
    implementation_notes = "Inherited complete own V-JEPA2 embedding Gaussian-kernel MMD between dataset halves; explicitly self-split, not the reference-vs-generated JEDi benchmark. Own provenance is appropriate."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
