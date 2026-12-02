"""KoNViD-calibrated ResNet-18 embeddings and temporal feature differences."""

import logging
from typing import Optional

import numpy as np

from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


_CNN = "https://huggingface.co/timm/resnet18.tv_in1k/resolve/bbd144b3e5565108aad885f145491d11bc6ce807/model.safetensors"
_SVR = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/resnet_svr_vq/resnet18_konvid_svr.pkl"


class TLVQMModule(PipelineModule):
    name = "resnet_svr_vq"
    supports_expert_backend = True
    implementation_status = "approximate"
    implementation_notes = "Scores eight ImageNet ResNet-18 frame embeddings and four temporal differences with a KoNViD-trained RBF-SVR."
    implementation_review = "Validated on a fixed split of 256 training and 64 held-out KoNViD clips. Held-out SRCC 0.6270."
    provenance = "adapted"
    sources = {"resnet_svr_score": "CNN-TLVQM, Korhonen et al. https://github.com/jarikorhonen/cnn-tlvqm"}
    deviations = {"resnet_svr_score": "Uses ImageNet ResNet-18, four embedding-difference statistics and a newly fitted KoNViD regressor in place of the authors' MATLAB CNN and TLVQM feature set."}
    description = "Sampled ResNet-18 and temporal-feature SVR video quality"
    models = [{"id": "timm/resnet18.tv_in1k", "type": "huggingface", "url": _CNN},
              {"id": "resnet18_konvid_svr.pkl", "type": "local", "url": _SVR}]
    default_config = {"subsample": 8}
    metric_groups = {
        "resnet_svr_score": "nr_quality",
    }

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._cnn_model = None
        self._svr_model = None
        self._ml_available = False
        self._backend = None
        self._device = "cpu"
        self.mos_min = self.config.get("mos_min", 1.0)
        self.mos_max = self.config.get("mos_max", 5.0)

    def setup(self) -> None:
        if getattr(self, "test_mode", False):
            return
        try:
            import torch
            from pathlib import Path
            from ayase.runtime import resolve_torch_device

            models_dir = Path(self.config.get("models_dir", "models")) / "tlvqm"
            cnn_path = models_dir / "cnn_tlvqm.pth"
            svr_path = models_dir / "tlvqm_svr.pkl"

            import joblib
            from safetensors.torch import load_file
            from torchvision.models import resnet18
            from ayase.classical_vqa import checked_asset

            self._device = resolve_torch_device(self.config.get("device", "auto"))
            cnn = resnet18(weights=None)
            if cnn_path.is_file() and svr_path.is_file():
                cnn.fc = torch.nn.Identity()
                state = torch.load(cnn_path, map_location="cpu", weights_only=True)
                cnn.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
            else:
                weights = checked_asset(self, _CNN, "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81")
                cnn.load_state_dict(load_file(str(weights)))
                cnn.fc = torch.nn.Identity()
                svr_path = checked_asset(self, _SVR, "578a0d2ca0f0df245ac0627d3701825373fd9848e76cade5509fecd25ead2842")
            self._cnn_model = cnn.to(self._device).eval()
            self._svr_model = joblib.load(svr_path)
            self._backend = "cnn_svr"
            self._ml_available = True
            logger.info(
                "TLVQM loaded CNN feature extractor + trained SVR on %s",
                self._device,
            )
        except ImportError:
            self._backend = "unavailable"
            logger.info("TLVQM: torch/torchvision/joblib not installed; metric unavailable.")
        except Exception as e:
            self._backend = "unavailable"
            logger.warning("TLVQM CNN-TLVQM loading failed: %s", e)

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available:
            return sample
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        try:
            frames = self._load_frames(sample)
            if not frames:
                return sample

            score = self._process_cnn(frames)
            if score is not None:
                sample.quality_metrics.resnet_svr_score = float(np.clip(score, 0.0, 1.0))
        except Exception as e:
            logger.warning("TLVQM failed: %s", e)
        return sample

    def _process_cnn(self, frames) -> Optional[float]:
        """Extract CNN features per frame and map to MOS via the trained SVR."""
        import torch

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        frame_features = []
        for frame in frames:
            import cv2

            rgb = cv2.resize(np.ascontiguousarray(frame), (224, 224))
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            tensor = (tensor - mean) / std
            tensor = tensor.to(self._device)
            with torch.no_grad():
                features = self._cnn_model(tensor)
            frame_features.append(features.cpu().numpy().flatten())

        avg_features = np.mean(frame_features, axis=0)

        if len(frame_features) >= 2:
            feat_diffs = [
                np.linalg.norm(frame_features[i + 1] - frame_features[i])
                for i in range(len(frame_features) - 1)
            ]
            temporal_stats = np.array(
                [np.mean(feat_diffs), np.std(feat_diffs), np.min(feat_diffs), np.max(feat_diffs)]
            )
        else:
            temporal_stats = np.zeros(4)

        combined = np.concatenate([avg_features, temporal_stats])
        prediction = self._svr_model.predict(combined.reshape(1, -1))[0]
        return float((prediction - self.mos_min) / (self.mos_max - self.mos_min))

    def _load_frames(self, sample: Sample) -> list:
        subsample = self.config.get("subsample", 8)
        try:
            return sample_frames(sample.path, max_frames=subsample, color="rgb")
        except Exception as e:
            logger.debug("TLVQM frame loading failed: %s", e)
            return []
