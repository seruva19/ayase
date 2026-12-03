"""VBench motion smoothness from AMT-S midpoint reconstruction error."""

import logging
import os
import sys
import numpy as np
from pathlib import Path
from typing import List

from ayase.image import sample_frames
from ayase.models import Sample, ValidationIssue, ValidationSeverity, QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class MotionSmoothnessModule(PipelineModule):
    name = "motion_smoothness"
    implementation_status = "implemented"
    implementation_notes = "Default evaluation uses the released AMT-S checkpoint and VBench odd-frame reconstruction protocol."
    implementation_review = "Verified the released AMT-S on a decoded 45-frame clip on Colab T4."
    provenance = "adapted"
    sources = {
        "motion_smoothness": "VBench Motion Smoothness (Huang et al., CVPR 2024) — https://github.com/Vchitect/VBench",
    }
    deviations = {
        "motion_smoothness": "The explicit rife backend uses RIFE HD v3 instead of AMT-S.",
    }
    description = "Motion smoothness via VFI reconstruction error (VBench)"

    default_config = {
        "vfi_error_threshold": 0.08,
        "max_frames": 0,
        "backend": "amt",
    }
    amt_url = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/e67203d261c9f5f87ff9fdcc040a72b2bf08833a/motion_smoothness/amt-s.pth"
    models = [
        {"id": "amt-s.pth", "type": "local", "url": amt_url, "task": "AMT-S interpolation"},
        {
            "id": "flownet.pkl",
            "type": "local",
            "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/motion_smoothness/flownet.pkl",
            "task": "Bundled RIFE HD v3 interpolation weights",
        },
        {
            "id": "rife_model",
            "type": "pip_package",
            "install": "pip install rife-model",
            "task": "Optional external RIFE interpolation fallback",
        },
    ]
    metric_info = {
        "motion_smoothness": "VBench VFI reconstruction smoothness (0-1, higher=better)",
    }
    metric_groups = {
        "motion_smoothness": "motion",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.vfi_error_threshold = self.config.get("vfi_error_threshold", 0.08)
        self.max_frames = self.config.get("max_frames", 0)

        self._rife_model = None
        self._device = "cpu"
        self._rife_available = False
        self._bundled_rife = False
        self._backend = None

    def _configure_bundled_rife_device(self) -> None:
        """Keep the bundled warping-grid cache on the configured inference device."""
        if not self._bundled_rife:
            return
        import torch
        from ayase.third_party.rife import warplayer

        selected = torch.device(self._device)
        if warplayer.device != selected:
            warplayer.device = selected
            warplayer.backwarp_tenGrid.clear()

    def _setup_amt(self):
        import importlib
        import torch
        from ayase.classical_vqa import checked_asset
        from ayase.config import resolve_assets_url
        from .morpheus import _ensure_source

        rev = "70f988fbfc0d3d458beba1ee49caf876e57968fe"
        url = "https://codeload.github.com/MCG-NKU/AMT/zip/" + rev
        cache = Path(self.config.get("models_dir", "models")).resolve()
        root = _ensure_source(resolve_assets_url(url, self.config), rev,
                              cache / ".ayase" / "sources" / ("amt-" + rev), ("networks/AMT-S.py",))
        sys.path.insert(0, str(root))
        try:
            network = importlib.import_module("networks.AMT-S")
            if not Path(network.__file__).resolve().is_relative_to(root):
                raise ImportError("AMT network resolved outside its pinned source tree")
            model = network.Model(corr_radius=3, corr_lvls=4, num_flows=3)
        finally:
            sys.path.remove(str(root))
        weights = checked_asset(self, self.amt_url,
                                "07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77")
        # The digest is checked above. The released pickle uses typing.OrderedDict.
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        self._amt = model.to(self._device).eval()
        self._backend = "amt"

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device
            self._device = resolve_torch_device(self.config.get("device", "auto"))

            if self.config.get("backend", "amt") == "amt":
                self._setup_amt()
                return

            # Try bundled RIFE HD v3 (ayase.third_party.rife)
            try:
                from ayase.third_party.rife.RIFE_HDv3 import Model as RIFEModel
                from ayase.config import download_model_file

                models_dir = self.config.get("models_dir", "models")
                rife_dir = os.path.join(models_dir, "rife")
                weights_path = os.path.join(rife_dir, "flownet.pkl")

                if not os.path.exists(weights_path):
                    from ayase.config import resolve_assets_url

                    download_model_file(
                        "rife/flownet.pkl",
                        resolve_assets_url(
                            "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/motion_smoothness/flownet.pkl",
                            self.config,
                        ),
                        models_dir,
                    )

                self._rife_model = RIFEModel()
                self._rife_model.load_model(rife_dir, rank=-1)
                self._rife_model.flownet.to(self._device)
                self._rife_model.eval()
                self._bundled_rife = True
                self._configure_bundled_rife_device()
                self._rife_available = True
                self._backend = "rife"
                logger.info("RIFE HD v3 loaded on %s", self._device)
                return
            except ImportError:
                pass
            except Exception as exc:
                logger.debug("Bundled RIFE load failed: %s", exc)

            # Fallback: external rife_model package
            try:
                from rife_model import load_rife_model
                self._rife_model = load_rife_model(device=self._device)
                self._rife_available = True
                self._backend = "rife"
                logger.info("RIFE model loaded on %s", self._device)
                return
            except ImportError:
                pass
            except Exception as exc:
                logger.debug("rife_model import failed: %s", exc)

            # Neither import path worked -- disable (VBench motion_smoothness is
            # defined via RIFE VFI; do not approximate with a flow proxy).
            self._backend = "unavailable"
            logger.warning(
                "RIFE VFI model not available (neither bundled 'ayase.third_party.rife' "
                "nor 'rife_model' found); motion_smoothness left unset."
            )

        except ImportError:
            self._backend = "unavailable"
            logger.warning(
                "PyTorch is not installed; RIFE model cannot be loaded. "
                "motion_smoothness left unset."
            )
        except Exception as e:
            self._backend = "unavailable"
            logger.warning("Motion smoothness setup failed: %s; motion_smoothness left unset.", e)

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or not (self._backend == "amt" or self._rife_available):
            return sample

        try:
            if self._backend == "amt":
                self._analyze_amt(sample)
            else:
                self._analyze_rife(sample)
        except Exception as e:
            logger.warning(f"Motion smoothness analysis failed: {e}")

        return sample

    def _analyze_amt(self, sample):
        import torch
        import torch.nn.functional as F

        frames = self._load_frames(sample)
        if len(frames) < 3:
            return
        h, w = frames[0].shape[:2]
        scale = 1.0
        if str(self._device).startswith("cuda"):
            mib = torch.cuda.get_device_properties(self._device).total_memory / 1024**2
            available = 1024 * 512 / (h * w) * np.sqrt((mib - 2500) / 1500)
            scale = 16 / np.floor(16 / np.sqrt(min(1., available)))
        divisor = int(16 / scale)
        dh, dw = -h % divisor, -w % divisor
        pad = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)

        def tensor(frame):
            data = torch.tensor(frame, device=self._device).permute(2, 0, 1)[None] / 255.
            return F.pad(data, pad, mode="replicate")

        time = torch.full((1, 1, 1, 1), .5, device=self._device)
        errors = []
        with torch.inference_mode():
            left = tensor(frames[0])
            for index in range(2, len(frames), 2):
                right = tensor(frames[index])
                pred = self._amt(left, right, time, scale_factor=scale, eval=True)["imgt_pred"]
                crop = pred[0, :, pad[2]:pad[2] + h, pad[0]:pad[0] + w]
                rgb = (crop * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                errors.append(np.abs(rgb.astype(np.int16) - frames[index - 1]).mean())
                left = right
        self._store_error(sample, float(np.mean(errors)))

    def _analyze_rife(self, sample: Sample) -> None:
        """VBench VFI protocol.

        Drop the odd frames, re-synthesise each one at t=0.5 from its even
        neighbours, then ``score = (255 - mean_absdiff) / 255`` on uint8
        pixels, matching VBench's ``vfi_score``/``norm`` computation.
        """
        import torch

        frames = self._load_frames(sample)
        if len(frames) < 3:
            return

        even = frames[0::2]
        odd = frames[1::2][: len(even) - 1]

        h, w = frames[0].shape[:2]
        # Pad to multiple of 32 (RIFE requirement)
        ph = ((h - 1) // 32 + 1) * 32
        pw = ((w - 1) // 32 + 1) * 32
        need_pad = (ph != h or pw != w)

        diffs = []
        self._configure_bundled_rife_device()
        with torch.no_grad():
            for i in range(len(odd)):
                I0 = torch.from_numpy(even[i]).permute(2, 0, 1).float().unsqueeze(0).to(self._device) / 255.0
                I2 = torch.from_numpy(even[i + 1]).permute(2, 0, 1).float().unsqueeze(0).to(self._device) / 255.0

                if need_pad:
                    I0 = torch.nn.functional.pad(I0, (0, pw - w, 0, ph - h))
                    I2 = torch.nn.functional.pad(I2, (0, pw - w, 0, ph - h))

                # RIFE interpolation at t=0.5 -> predicted middle (odd) frame
                pred = self._rife_model.inference(I0, I2)[:, :, :h, :w]
                pred_u8 = (pred.clamp(0, 1) * 255.0).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
                diffs.append(float(np.abs(pred_u8.astype(np.int16) - odd[i].astype(np.int16)).mean()))

        self._store_error(sample, float(np.mean(diffs)))

    def _store_error(self, sample, vfi_error):
        smoothness = max(0.0, min(1.0, (255.0 - vfi_error) / 255.0))

        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.motion_smoothness = smoothness

        if vfi_error > self.vfi_error_threshold * 255.0:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Low motion smoothness (VFI error): {vfi_error:.3f}",
                    details={"vfi_error": vfi_error},
                )
            )

    def _load_frames(self, sample: Sample) -> List[np.ndarray]:
        # VBench evaluates every frame; max_frames > 0 is an explicit cap.
        limit = self.max_frames if self.max_frames > 0 else sys.maxsize
        return sample_frames(sample.path, limit, color="rgb", known_count_only=True)


