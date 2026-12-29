"""Image LPIPS — perceptual distance between image pairs and diversity metric.

Computes the Learned Perceptual Image Patch Similarity (LPIPS) between a sample
image and its reference.  Also computes a dataset-level diversity metric via
``post_process()`` by averaging pairwise LPIPS across a random subset of image
pairs.

Outputs:
    image_lpips      — per-sample LPIPS distance vs reference (0-1, lower=more similar)
    lpips_diversity  — dataset-level average pairwise LPIPS between samples
                       that share the same conditioning input
                       (``reference_path``); higher=more diverse

Requires ``sample.reference_path`` for per-sample LPIPS.

Backend: **lpips** library (AlexNet, VGG, or SqueezeNet backbone).
"""

import logging
import random
from math import isqrt
from typing import List, Optional, Tuple

from ayase.image import load_image_array

import cv2
import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _decode_pair(flat_idx: int, n: int) -> Tuple[int, int]:
    """Invert the upper triangle in row-major order by counting from its end."""
    remaining = n * (n - 1) // 2 - 1 - flat_idx
    row = (1 + isqrt(1 + 8 * remaining)) // 2
    return n - 1 - row, n - 1 - (remaining - row * (row - 1) // 2)


class ImageLPIPSModule(PipelineModule):
    supports_in_memory_rgb = True
    required_input_capabilities = ("rgb",)
    name = "image_lpips"
    cohort_policy = "replay"
    implementation_status = "implemented"
    implementation_notes = "Loads official trained LPIPS and computes real normalized image-pair distance and conditional pairwise diversity. Image output clips unbounded LPIPS to [0,1], requiring adapted provenance; diversity uses raw distances."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    provenance = {"*": "published", "image_lpips": "adapted"}
    sources = {
        "image_lpips": "LPIPS (Zhang et al., CVPR 2018) — https://github.com/richzhang/PerceptualSimilarity",
        "lpips_diversity": "LPIPS-diversity (BicycleGAN/MUNIT) — https://arxiv.org/abs/1711.11586",
    }
    description = "LPIPS perceptual distance between image pairs and diversity metric"
    default_config = {
        "net": "alex",  # "alex", "vgg", "squeeze"
        "resize": 256,  # Resize images before computing LPIPS
        "diversity_max_pairs": 500,  # Max pairs for diversity computation
        "diversity_batch_size": 64,  # Pairs stacked per LPIPS forward pass
        # Seed for reproducible pair subsampling in the diversity metric.
        "seed": 42,
        "unconditioned_policy": "skip",  # "pool" forms a separate unconditioned group
        "max_cache_items": 1024,  # Retain the first eligible resized images
    }
    models = [
        {
            "id": "lpips",
            "type": "pip_package",
            "install": "pip install lpips",
            "task": "LPIPS AlexNet/VGG/SqueezeNet perceptual distance model",
        },
    ]
    metric_info = {
        "image_lpips": "Per-sample LPIPS distance to reference image (lower=better)",
        "lpips_diversity": "Mean pairwise LPIPS between outputs sharing a conditioning input (higher=more diverse)",
    }
    metric_groups = {
        "image_lpips": "fr_quality",
    }

    def reset_cohort(self) -> None:
        self._tensor_cache.clear()
        self._skipped_slots.clear()
        self.last_diversity_stats = {}

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._ml_available = False
        self._lpips_model = None
        self._device = "cpu"
        self._backend = None
        self.unconditioned_policy = self.config["unconditioned_policy"]
        if self.unconditioned_policy not in ("skip", "pool"):
            logger.warning("Invalid unconditioned_policy %r, using skip", self.unconditioned_policy)
            self.unconditioned_policy = "skip"
        self.last_diversity_stats: dict = {}
        # Cache (condition key, resized RGB image) for diversity computation
        self._skipped_slots: List[int] = []
        self._tensor_cache: List[Tuple[Optional[str], np.ndarray]] = []

    def setup(self) -> None:
        """Load (or reuse a pipeline-shared) LPIPS model."""
        if self.test_mode:
            return
        try:
            import lpips
            from ayase.runtime import resolve_torch_device, shared_runtime_resource

            net = self.config.get("net", "alex")
            self._device = resolve_torch_device(self.config.get("device", "auto"))

            def load_lpips():
                model = lpips.LPIPS(net=net).to(self._device)
                model.eval()
                return model

            # Share the LPIPS backbone across modules/samples in a pipeline.
            self._lpips_model = shared_runtime_resource(
                self,
                ("lpips", net, str(self._device)),
                load_lpips,
            )
            self._ml_available = True
            self._backend = "lpips"
            logger.info("ImageLPIPS: loaded LPIPS-%s on %s", net, self._device)
        except ImportError:
            self._backend = "unavailable"
            logger.warning("ImageLPIPS: lpips library not installed (pip install lpips)")
        except Exception as e:
            self._backend = "unavailable"
            logger.warning("ImageLPIPS: lpips setup failed: %s", e)

    def process(self, sample: Sample) -> Sample:
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()

        if not self._ml_available:
            return sample

        try:
            # Load sample image
            sample_img = self._load_image(sample.path)
            if sample_img is None:
                return sample

            # Cache for diversity computation — keyed by the conditioning
            # reference so pairs are only formed within one condition.
            ref_path = getattr(sample, "reference_path", None)
            self._cache_for_diversity(str(ref_path) if ref_path is not None else None, sample_img)

            # Per-sample FR LPIPS requires reference_path
            if ref_path is None:
                return sample

            ref_img = self._load_image(ref_path)
            if ref_img is None:
                return sample

            # Compute LPIPS distance
            distance = self._compute_distance(sample_img, ref_img)
            if distance is not None:
                sample.quality_metrics.image_lpips = float(np.clip(distance, 0.0, 1.0))

        except Exception as e:
            logger.warning("ImageLPIPS failed for %s: %s", sample.path, e)

        return sample

    def post_process(self, all_samples: List[Sample]) -> None:
        """Average condition means. Skipped pairs are eligible cached pairs without a score."""
        groups: dict = {}
        for idx, (key, _) in enumerate(self._tensor_cache):
            if key is not None or self.unconditioned_policy == "pool":
                groups.setdefault(key, []).append(idx)

        eligible = sum(len(g) * (len(g) - 1) // 2 for g in groups.values())
        selected = computed = 0
        try:
            limit = max(0, int(self.config["diversity_max_pairs"]))
            batch_size = max(1, int(self.config["diversity_batch_size"]))
            rng = random.Random(int(self.config["seed"]))
            per_condition = []
            for key in sorted(groups, key=lambda ref: (ref is None, ref)):
                indices = groups[key]
                n = len(indices)
                total = n * (n - 1) // 2
                ranks = range(total) if total <= limit else rng.sample(range(total), limit)
                selected += len(ranks)
                distance_sum = 0.0
                count = 0
                for start in range(0, len(ranks), batch_size):
                    pairs = []
                    for rank in ranks[start:start + batch_size]:
                        i, j = _decode_pair(rank, n)
                        pairs.append((indices[i], indices[j]))
                    distances = self._compute_distances_batched(pairs)
                    distance_sum += sum(distances)
                    count += len(distances)
                    computed += len(distances)
                if count:
                    per_condition.append(distance_sum / count)

            if per_condition and self.pipeline:
                self.pipeline.add_dataset_metric("lpips_diversity", float(np.mean(per_condition)))
        except Exception as e:
            logger.warning("ImageLPIPS diversity computation failed: %s", e)
        finally:
            self._tensor_cache.clear()
            self._skipped_slots.clear()
            self.last_diversity_stats = {
                "eligible_pairs": eligible,
                "selected_pairs": selected,
                "computed_pairs": computed,
                "skipped_pairs": eligible - computed,
            }
            logger.info("ImageLPIPS diversity %s", self.last_diversity_stats,
                        extra=self.last_diversity_stats)

    # -- Internal methods -------------------------------------------------------

    def _load_image(self, path) -> Optional[np.ndarray]:
        """Load and resize an image to the configured size."""
        try:
            img = load_image_array(path, color="rgb")
            if img is None:
                return None
            resize = self.config.get("resize", 256)
            return cv2.resize(img, (resize, resize))
        except Exception:
            return None

    def _cache_for_diversity(self, key: Optional[str], img: np.ndarray) -> None:
        """Cache an image for diversity computation under its condition key."""
        skip = key is None and self.unconditioned_policy == "skip"
        if len(self._tensor_cache) < int(self.config["max_cache_items"]):
            if skip:
                # Preserve cohort indices without retaining unused image data.
                self._skipped_slots.append(len(self._tensor_cache))
                img = np.empty(0, dtype=np.uint8)
            self._tensor_cache.append((key, img))
        elif not skip and self._skipped_slots:
            self._tensor_cache[self._skipped_slots.pop()] = (key, img)

    def _to_tensor(self, img_rgb: np.ndarray):
        """RGB uint8 HWC -> LPIPS tensor (1,3,H,W) in [-1, 1]."""
        import torch

        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0

    def _compute_distance(self, img_a: np.ndarray, img_b: np.ndarray) -> Optional[float]:
        """Compute perceptual distance between two RGB images using LPIPS."""
        try:
            import torch

            t_a = self._to_tensor(img_a).to(self._device)
            t_b = self._to_tensor(img_b).to(self._device)

            with torch.no_grad():
                dist = self._lpips_model(t_a, t_b).item()
            return float(dist)
        except Exception as e:
            logger.debug("LPIPS computation failed: %s", e)
            return None

    def _compute_distances_batched(self, pairs: List[Tuple[int, int]]) -> List[float]:
        """Compute LPIPS over many pairs, stacking them into batched forwards."""
        try:
            import torch
        except Exception as e:
            logger.debug("LPIPS batched computation missing torch: %s", e)
            return []

        try:
            a = torch.cat([self._to_tensor(self._tensor_cache[i][1]) for i, _ in pairs])
            b = torch.cat([self._to_tensor(self._tensor_cache[j][1]) for _, j in pairs])
            with torch.no_grad():
                out = self._lpips_model(a.to(self._device), b.to(self._device))
            return [float(v) for v in out.reshape(-1).cpu().tolist() if np.isfinite(v)]
        except Exception as e:
            logger.debug("LPIPS batched forward failed: %s", e)
            return []

    deviations = {"image_lpips": "Official LPIPS distance is computed at218-231; image_lpips is then clipped[0,1] at135, while lpips_diversity averages unclipped pairwise distances at141-192."}
