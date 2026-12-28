"""DOVER (Disentangled Objective Video Quality Evaluator) module.

ICCV 2023 no-reference video quality assessment
that disentangles *technical* quality (noise, blur, compression) from
*aesthetic* quality (composition, colour harmony, content).

Supports two backends:
1. Native DOVER — loads the original model directly (``pip install dover``
   or ``pip install git+https://github.com/VQAssessment/DOVER.git``).
2. ONNX port of the same weights (``onnx_dover.onnx``).

dover_score    — fused overall quality (higher = better, 0-1 sigmoid)
dover_technical — technical sub-score (0-1 sigmoid)
dover_aesthetic — aesthetic sub-score (0-1 sigmoid)
"""

import logging
import os
from typing import Optional

import numpy as np

from ayase.models import Sample, QualityMetrics, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


def _fuse_results(results):
    """Sigmoid rescaling from raw DOVER outputs (official constants from
    DOVER's evaluate_a_set_of_videos.py)."""
    t = (results[1] - 0.1107) / 0.07355
    a = (results[0] + 0.08285) / 0.03774
    x = t * 0.6104 + a * 0.3896
    return {
        "aesthetic": 1.0 / (1.0 + np.exp(-a)),
        "technical": 1.0 / (1.0 + np.exp(-t)),
        "overall": 1.0 / (1.0 + np.exp(-x)),
    }


class DOVERModule(PipelineModule):
    video_decoder = "custom"
    name = "dover"
    implementation_status = "implemented"
    implementation_notes = "Bundled official dual backbone/checkpoint with exact spatial-temporal samplers, normalization and published sigmoid fusion; ONNX path uses same views/fusion."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    provenance = {
        "dover_aesthetic": "published",
        "dover_score": "published",
        "dover_technical": "published",
    }
    sources = {
        "dover_aesthetic": "DOVER (Wu et al., ICCV 2023) — https://github.com/VQAssessment/DOVER/blob/master/evaluate_a_set_of_videos.py",
        "dover_score": "DOVER (Wu et al., ICCV 2023) — https://github.com/VQAssessment/DOVER/blob/master/evaluate_a_set_of_videos.py",
        "dover_technical": "DOVER (Wu et al., ICCV 2023) — https://github.com/VQAssessment/DOVER/blob/master/evaluate_a_set_of_videos.py",
    }
    deviations = {
        "dover_aesthetic": "Sigmoid rescaling now uses the official fuse_results "
        "constants; backends are a vendored port (native) or ONNX export of the "
        "same weights — minor numerical differences vs the upstream repo are possible.",
        "dover_technical": "Sigmoid rescaling now uses the official fuse_results "
        "constants; backends are a vendored port (native) or ONNX export of the "
        "same weights — minor numerical differences vs the upstream repo are possible.",
        "dover_score": "Overall fusion weights (0.6104/0.3896) are official; "
        "computed over the ported sub-scores above.",
    }
    description = "DOVER disentangled technical + aesthetic VQA (ICCV 2023)"
    default_config = {
        "warning_threshold": 0.4,
        "batch_views": False,  # Opt in to packing views across native FP32 videos
        "amp_enabled": False,  # Opt in to CUDA autocast for native inference
        "weights_path": None,  # Explicit path to DOVER.pth (optional)
        "preferred_backend": None,  # "native" or "onnx" — None = auto (native first)
    }
    models = [
        {
            "id": "DOVER.pth",
            "type": "local",
            "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/DOVER.pth",
            "task": "Native DOVER video quality weights",
            "notes": "Resolved from weights_path or models_dir",
        },
        {
            "id": "onnx_dover.onnx",
            "type": "local",
            "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/onnx_dover.onnx",
            "task": "Optional ONNX DOVER backend",
        },
        {
            "id": "convnext_tiny_1k_224_ema.pth",
            "type": "local",
            "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/convnext_tiny_1k_224_ema.pth",
            "task": "ConvNeXt-Tiny aesthetic backbone",
        },
    ]
    metric_info = {
        "dover_score": "DOVER fused overall quality (0-1 sigmoid, higher=better)",
        "dover_technical": "DOVER technical quality sub-score (0-1 sigmoid)",
        "dover_aesthetic": "DOVER aesthetic quality sub-score (0-1 sigmoid)",
    }
    metric_groups = {
        "dover_aesthetic": "aesthetic",
        "dover_score": "nr_quality",
        "dover_technical": "nr_quality",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.warning_threshold = self.config.get("warning_threshold", 0.4)
        self.weights_path = self.config.get("weights_path", None)
        self._device = "cpu"
        self._ml_available = False
        self._backend = None  # "native" | "onnx" | "unavailable"

        # Native backend state
        self._model = None
        self._sample_types = None
        self._mean = None
        self._std = None

    def setup(self) -> None:
        # In test mode, skip all heavy model loading (no metric produced).
        if self.test_mode:
            self._backend = "unavailable"
            logger.debug("DOVER: test mode, skipping ML backends")
            return

        preferred = self.config.get("preferred_backend")

        # If explicit backend requested, try it first
        if preferred == "onnx":
            if self._try_onnx_setup():
                return
        elif preferred == "native":
            if self._try_native_setup():
                return

        # Auto fallback: native → ONNX (pyiqa has no 'dover' metric — that
        # path was removed; a single pyiqa score can never fill all three
        # published sub-fields).
        if not self._ml_available and self._try_native_setup():
            return
        if not self._ml_available and self._try_onnx_setup():
            return

        self._backend = "unavailable"
        logger.warning(
            "DOVER unavailable. Install with: "
            "pip install git+https://github.com/VQAssessment/DOVER.git"
        )

    # ------------------------------------------------------------------ #
    #  Backend 1: Native DOVER                                            #
    # ------------------------------------------------------------------ #

    def _try_native_setup(self) -> bool:
        try:
            import torch  # noqa: F401
            from ayase.third_party.dover.models import DOVER as DOVERModel
            from ayase.third_party.dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition  # noqa: F401
            from ayase.runtime import resolve_torch_device

            self._device = resolve_torch_device(self.config.get("device", "auto"))

            # Resolve weights path
            weights = self._resolve_weights()
            if weights is None:
                logger.debug("DOVER weights not found, skipping native backend.")
                return False

            # Hardcoded config matching the original val-l1080p profile
            self._sample_types = {
                "technical": {
                    "fragments_h": 7, "fragments_w": 7,
                    "fsize_h": 32, "fsize_w": 32,
                    "aligned": 32,
                    "clip_len": 32, "frame_interval": 2, "num_clips": 3,
                },
                "aesthetic": {
                    "size_h": 224, "size_w": 224,
                    "clip_len": 32, "frame_interval": 2,
                    "t_frag": 32, "num_clips": 1,
                },
            }

            model_args = {
                "backbone": {
                    "technical": {"type": "swin_tiny_grpb", "checkpoint": True},
                    "aesthetic": {"type": "conv_tiny"},
                },
                "backbone_preserve_keys": "technical,aesthetic",
                "divide_head": True,
                "vqa_head": {"in_channels": 768, "hidden_channels": 64},
            }

            # Pre-cache ConvNeXt backbone weights to avoid torch.hub download from fbaipublicfiles
            self._ensure_convnext_cached()

            self._model = DOVERModel(**model_args).to(self._device)
            self._model.load_state_dict(
                torch.load(weights, map_location=self._device, weights_only=True)
            )
            self._model.eval()

            self._mean = torch.FloatTensor([123.675, 116.28, 103.53])
            self._std = torch.FloatTensor([58.395, 57.12, 57.375])

            self._ml_available = True
            self._backend = "native"
            logger.info(f"DOVER (native) initialised on {self._device}")
            return True

        except ImportError:
            logger.debug("dover package not installed.")
            return False
        except Exception as e:
            logger.debug(f"Native DOVER setup failed: {e}")
            return False

    # Original: https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth
    _CONVNEXT_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/convnext_tiny_1k_224_ema.pth"
    _CONVNEXT_FILENAME = "convnext_tiny_1k_224_ema.pth"

    def _ensure_convnext_cached(self) -> None:
        """Download ConvNeXt weights to torch hub cache if not present."""
        import torch
        hub_dir = torch.hub.get_dir()
        cache_dir = os.path.join(hub_dir, "checkpoints")
        cached = os.path.join(cache_dir, self._CONVNEXT_FILENAME)
        if os.path.exists(cached):
            return
        os.makedirs(cache_dir, exist_ok=True)
        logger.info("Downloading ConvNeXt backbone for DOVER...")
        from ayase.config import download_model_file, resolve_assets_url
        tmp = download_model_file(
            os.path.join("hub", "checkpoints", self._CONVNEXT_FILENAME),
            resolve_assets_url(self._CONVNEXT_URL, self.config),
            os.path.dirname(hub_dir),  # parent of hub dir
        )
        # Move to torch cache if downloaded elsewhere
        if str(tmp) != cached and os.path.exists(str(tmp)):
            import shutil
            shutil.copy2(str(tmp), cached)

    # Original: https://github.com/VQAssessment/DOVER/releases/download/v0.1.0/DOVER.pth
    _DOVER_WEIGHTS_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/DOVER.pth"

    def _resolve_weights(self) -> Optional[str]:
        """Find DOVER.pth weights file, auto-downloading if needed."""
        if self.weights_path and os.path.exists(self.weights_path):
            return self.weights_path

        models_dir = self.config.get("models_dir", "models")

        candidates = [
            os.path.join(models_dir, "dover", "DOVER.pth"),
            os.path.join(models_dir, "DOVER", "pretrained_weights", "DOVER.pth"),
            os.path.join(models_dir, "DOVER.pth"),
        ]

        # Also check TORCH_HOME
        torch_home = os.environ.get("TORCH_HOME", "")
        if torch_home:
            candidates.append(
                os.path.join(torch_home, "DOVER", "pretrained_weights", "DOVER.pth")
            )

        for path in candidates:
            if os.path.exists(path):
                return path

        # Auto-download
        from ayase.config import download_model_file, resolve_assets_url

        return download_model_file(
            "dover/DOVER.pth",
            resolve_assets_url(self._DOVER_WEIGHTS_URL, self.config),
            models_dir,
        )

    # ------------------------------------------------------------------ #
    #  Backend 2: ONNX                                                    #
    # ------------------------------------------------------------------ #

    # Original: https://github.com/VQAssessment/DOVER (convert_to_onnx.py)
    _ONNX_WEIGHTS_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/onnx_dover.onnx"

    def _try_onnx_setup(self) -> bool:
        try:
            import onnxruntime as ort

            models_dir = self.config.get("models_dir", "models")
            onnx_path = os.path.join(models_dir, "dover", "onnx_dover.onnx")

            if not os.path.exists(onnx_path):
                from ayase.config import download_model_file, resolve_assets_url
                try:
                    download_model_file(
                        "dover/onnx_dover.onnx",
                        resolve_assets_url(self._ONNX_WEIGHTS_URL, self.config),
                        models_dir,
                    )
                except Exception:
                    return False

            if not os.path.exists(onnx_path):
                return False

            import torch
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
            self._onnx_session = ort.InferenceSession(onnx_path, providers=providers)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

            self._sample_types = {
                "technical": {
                    "fragments_h": 7, "fragments_w": 7,
                    "fsize_h": 32, "fsize_w": 32,
                    "aligned": 32,
                    "clip_len": 32, "frame_interval": 2, "num_clips": 3,
                },
                "aesthetic": {
                    "size_h": 224, "size_w": 224,
                    "clip_len": 32, "frame_interval": 2,
                    "t_frag": 32, "num_clips": 1,
                },
            }

            import torch
            self._mean = torch.FloatTensor([123.675, 116.28, 103.53])
            self._std = torch.FloatTensor([58.395, 57.12, 57.375])

            self._ml_available = True
            self._backend = "onnx"
            logger.info("DOVER (ONNX) initialised")
            return True

        except ImportError:
            logger.debug("onnxruntime not installed, skipping ONNX backend.")
            return False
        except Exception as e:
            logger.debug(f"ONNX DOVER setup failed: {e}")
            return False

    # ------------------------------------------------------------------ #
    #  Processing                                                         #
    # ------------------------------------------------------------------ #

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video:
            return sample

        try:
            if self._backend == "native":
                aesthetic, technical, overall = self._process_native(sample)
            elif self._backend == "onnx":
                aesthetic, technical, overall = self._process_onnx(sample)
            else:
                return sample

            self._apply_scores(sample, (aesthetic, technical, overall))

        except Exception as e:
            logger.warning(f"DOVER failed for {sample.path}: {e}")

        return sample

    def _apply_scores(self, sample, scores):
        aesthetic, technical, overall = scores
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()

        sample.quality_metrics.dover_score = overall
        sample.quality_metrics.dover_aesthetic = aesthetic
        sample.quality_metrics.dover_technical = technical

        if overall < self.warning_threshold:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Low DOVER score: {overall:.3f}",
                    details={
                        "dover_score": overall,
                        "dover_technical": technical,
                        "dover_aesthetic": aesthetic,
                    },
                    recommendation=(
                        "Video quality is below threshold. "
                        "Technical issues: noise/blur/compression. "
                        "Aesthetic issues: composition/colour."
                    ),
                )
            )

        logger.debug(
            f"DOVER for {sample.path.name}: "
            f"overall={overall:.3f} tech={technical:.3f} aes={aesthetic:.3f}"
        )

    def process_batch(self, samples: list[Sample]) -> list[Sample]:
        if (
            len(samples) < 2
            or not self._ml_available
            or self._backend != "native"
            or not self.config.get("batch_views", False)
            or self.config.get("amp_enabled", False)
        ):
            return super().process_batch(samples)

        cohorts = {}
        for sample in samples:
            if not sample.is_video:
                continue
            try:
                views = self._prepare_native_views(sample)
                shapes = tuple(view.shape[1:] for view in views.values())
                cohorts.setdefault(shapes, []).append((sample, views))
            except Exception as exc:
                logger.warning("DOVER failed for %s: %s", sample.path, exc)

        for group in cohorts.values():
            scores = None
            if len(group) > 1:
                try:
                    scores = self._infer_native_batch([views for _, views in group])
                except Exception as exc:
                    logger.debug("DOVER view batch failed; retrying per video: %s", exc)

            for index, (sample, views) in enumerate(group):
                try:
                    score = scores[index] if scores is not None else None
                    if score is None or abs(score[2] - self.warning_threshold) <= 0.005:
                        score = self._infer_native_views(
                            {key: view.to(self._device) for key, view in views.items()}
                        )
                    self._apply_scores(sample, score)
                except Exception as exc:
                    logger.warning("DOVER failed for %s: %s", sample.path, exc)
        return samples

    def _infer_native_batch(self, videos):
        import torch
        from ayase.runtime import torch_inference_context

        keys = ("aesthetic", "technical")
        counts = {key: [len(video[key]) for video in videos] for key in keys}
        with torch_inference_context(str(self._device), "fp32", False):
            packed = {
                key: torch.cat([video[key] for video in videos]).to(self._device)
                for key in keys
            }
            outputs = self._model(packed, reduce_scores=False)
            if len(outputs) != len(keys):
                raise ValueError("DOVER did not return both score branches")
            raw_scores = []
            for key, out in zip(keys, outputs):
                if out.ndim == 0 or len(out) != sum(counts[key]):
                    raise ValueError("DOVER did not return one score map per clip")
                split_points = np.cumsum(counts[key])[:-1]
                parts = np.split(out.cpu().numpy(), split_points)
                raw_scores.append([float(np.mean(part)) for part in parts])
        scores = [_fuse_results([aesthetic, technical]) for aesthetic, technical in zip(*raw_scores)]
        return [
            (score["aesthetic"], score["technical"], score["overall"])
            if all(np.isfinite(value) for value in score.values()) else None
            for score in scores
        ]

    def _process_native(self, sample: Sample):
        """Run inference using the native DOVER model."""
        views = self._prepare_native_views(sample)
        return self._infer_native_views({key: view.to(self._device) for key, view in views.items()})

    def _prepare_native_views(self, sample: Sample):
        from ayase.third_party.dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition

        # Build temporal samplers
        temporal_samplers = {}
        for stype, sopt in self._sample_types.items():
            if "t_frag" not in sopt:
                temporal_samplers[stype] = UnifiedFrameSampler(
                    sopt["clip_len"], sopt["num_clips"], sopt["frame_interval"]
                )
            else:
                temporal_samplers[stype] = UnifiedFrameSampler(
                    sopt["clip_len"] // sopt["t_frag"],
                    sopt["t_frag"],
                    sopt["frame_interval"],
                    sopt["num_clips"],
                )

        # Decompose video into views
        views, _ = spatial_temporal_view_decomposition(
            str(sample.path), self._sample_types, temporal_samplers
        )

        # Normalize and reshape
        processed = {}
        for k, v in views.items():
            num_clips = self._sample_types[k].get("num_clips", 1)
            processed[k] = (
                ((v.permute(1, 2, 3, 0) - self._mean) / self._std)
                .permute(3, 0, 1, 2)
                .reshape(v.shape[0], num_clips, -1, *v.shape[2:])
                .transpose(0, 1)
            )

        # Ensure aesthetic-first order for _fuse_results:
        # DOVERModel iterates dict keys, so order depends on self._sample_types.
        # _fuse_results expects [aesthetic, technical].
        return {"aesthetic": processed["aesthetic"], "technical": processed["technical"]}

    def _infer_native_views(self, views):
        from ayase.runtime import resolve_torch_dtype, torch_inference_context
        import torch

        device = str(self._device)
        dtype = self.config.get("dtype", "auto")
        use_amp = (
            self.config.get("amp_enabled", False)
            and device.startswith("cuda")
            and resolve_torch_dtype(device, dtype) in (torch.float16, torch.bfloat16)
        )

        def infer(precision, amp):
            with torch_inference_context(device, precision, amp):
                outputs = self._model(views, reduce_scores=False)
                results = [
                    float(np.mean((out.float() if amp else out).detach().cpu().numpy()))
                    for out in outputs
                ]
            return _fuse_results(results)

        rescaled = None
        if use_amp:
            try:
                scores = infer(dtype, True)
                if (
                    all(np.isfinite(score) for score in scores.values())
                    and abs(scores["overall"] - self.warning_threshold) > 0.005
                ):
                    rescaled = scores
            except Exception as exc:
                logger.debug("DOVER autocast failed; retrying FP32: %s", exc)
        if rescaled is None:
            rescaled = infer("fp32", False)
        return rescaled["aesthetic"], rescaled["technical"], rescaled["overall"]

    def _process_onnx(self, sample: Sample):
        """Run inference using ONNX Runtime."""
        from ayase.third_party.dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition

        temporal_samplers = {}
        for stype, sopt in self._sample_types.items():
            if "t_frag" not in sopt:
                temporal_samplers[stype] = UnifiedFrameSampler(
                    sopt["clip_len"], sopt["num_clips"], sopt["frame_interval"]
                )
            else:
                temporal_samplers[stype] = UnifiedFrameSampler(
                    sopt["clip_len"] // sopt["t_frag"],
                    sopt["t_frag"],
                    sopt["frame_interval"],
                    sopt["num_clips"],
                )

        views, _ = spatial_temporal_view_decomposition(
            str(sample.path), self._sample_types, temporal_samplers
        )

        processed = {}
        for k, v in views.items():
            num_clips = self._sample_types[k].get("num_clips", 1)
            processed[k] = (
                ((v.permute(1, 2, 3, 0) - self._mean) / self._std)
                .permute(3, 0, 1, 2)
                .reshape(v.shape[0], num_clips, -1, *v.shape[2:])
                .transpose(0, 1)
            )

        preds = self._onnx_session.run(
            None,
            {
                "aes_view": processed["aesthetic"].numpy(),
                "tech_view": processed["technical"].numpy(),
            },
        )
        results = [float(np.mean(pred)) for pred in preds]

        rescaled = _fuse_results(results)
        return rescaled["aesthetic"], rescaled["technical"], rescaled["overall"]


