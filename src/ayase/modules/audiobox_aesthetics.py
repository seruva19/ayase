"""Predict four per-sample Meta Audiobox Aesthetics axes for general audio.

The ``audiobox_aesthetics`` package consumes the sample media path and returns
raw predictions for production quality (``audiobox_production``/PQ), content
enjoyment (``audiobox_enjoyment``/CE), production complexity
(``audiobox_pc``/PC), and content usefulness (``audiobox_cu``/CU). Higher values
mean more of the named subjective attribute; Ayase does not normalize or clip
them. The source model targets speech, music, and sound, requires no caption or
reference audio, and does no dataset aggregation. If the package/model is
unavailable all four fields remain unset; no heuristic is substituted.
Source and domain details: https://github.com/facebookresearch/audiobox-aesthetics
"""

import logging
from pathlib import Path
from typing import Optional

from ayase.models import Sample, QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class AudioboxAestheticsModule(PipelineModule):
    name = "audiobox_aesthetics"
    implementation_status = "implemented"
    implementation_notes = "Loads official initialize_predictor checkpoint/default and forwards media paths, maps all four official output dimensions directly."
    implementation_review = "Source inspection; confidence medium; pretrained inference not validated."
    provenance = "published"
    sources = {
        "audiobox_cu": "Meta Audiobox Aesthetics (2025), official package — https://github.com/facebookresearch/audiobox-aesthetics",
        "audiobox_enjoyment": "Meta Audiobox Aesthetics (2025), official package — https://github.com/facebookresearch/audiobox-aesthetics",
        "audiobox_pc": "Meta Audiobox Aesthetics (2025), official package — https://github.com/facebookresearch/audiobox-aesthetics",
        "audiobox_production": "Meta Audiobox Aesthetics (2025), official package — https://github.com/facebookresearch/audiobox-aesthetics",
    }
    description = "Meta Audiobox Aesthetics audio quality (2025)"
    default_config = {
        "sample_rate": 16000,
    }
    metric_groups = {
        "audiobox_cu": "audio",
        "audiobox_enjoyment": "audio",
        "audiobox_pc": "audio",
        "audiobox_production": "audio",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._ml_available = False
        self._backend = None
        self.sample_rate = self.config.get("sample_rate", 16000)

    def setup(self) -> None:
        # Tier 1: audiobox_aesthetics package (real model, all 4 axes)
        try:
            from audiobox_aesthetics.infer import initialize_predictor
            ckpt = self.config.get("ckpt")  # None → package default
            self._model = initialize_predictor(ckpt=ckpt)
            self._ml_available = True
            self._backend = "audiobox"
            logger.info("Audiobox Aesthetics initialised (audiobox_aesthetics package)")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"audiobox_aesthetics init failed: {e}")

        # No real Audiobox Aesthetics backend available -> metrics stay None.
        self._backend = "unavailable"
        self._ml_available = False
        logger.warning(
            "Audiobox Aesthetics unavailable: install the `audiobox_aesthetics` package"
        )

    def _score_audiobox(self, path: Path) -> Optional[dict]:
        """Score using audiobox_aesthetics package, returning all 4 axes."""
        try:
            import numpy as np
            import torch

            from ayase.audio import load_audio

            target_sr = int(getattr(self._model, "sample_rate", 16000) or 16000)
            audio = load_audio(path, target_sr=target_sr, mono=True)
            if audio is None or audio.size == 0:
                return None

            wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
            data_col = getattr(self._model, "data_col", "path")
            # Pass pre-decoded tensor + sample_rate to avoid torchaudio>=2.10 torchcodec decoding failures.
            rows = self._model.forward([{data_col: wav, "sample_rate": target_sr}])
            if not rows:
                return None
            row = rows[0]
            return {
                "production": float(row.get("PQ")) if row.get("PQ") is not None else None,
                "enjoyment": float(row.get("CE")) if row.get("CE") is not None else None,
                "pc": float(row.get("PC")) if row.get("PC") is not None else None,
                "cu": float(row.get("CU")) if row.get("CU") is not None else None,
            }
        except Exception as e:
            logger.debug(f"Audiobox package scoring failed: {e}")
            return None

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or self._backend != "audiobox":
            return sample
        try:
            scores = self._score_audiobox(sample.path)
            if scores is None:
                return sample

            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()

            sample.quality_metrics.audiobox_production = scores.get("production")
            sample.quality_metrics.audiobox_enjoyment = scores.get("enjoyment")
            sample.quality_metrics.audiobox_pc = scores.get("pc")
            sample.quality_metrics.audiobox_cu = scores.get("cu")
        except Exception as e:
            logger.error(f"Audiobox Aesthetics failed: {e}")
        return sample
