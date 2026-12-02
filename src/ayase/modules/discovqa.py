"""DisCoVQA — Temporal Distortion-Content Transformers for VQA.

IEEE 2023 — separates temporal distortion extraction from content-aware
temporal attention using transformers.

DisCoVQA is a *trained* transformer model (content/distortion dual-path
networks plus a learned quality head). There is no maintained Python package or
portable set of weights for it, and a randomly-initialised reimplementation
would produce meaningless scores. The metric is therefore left unavailable
until the upstream DisCoVQA weights are wired in.

GitHub: https://github.com/VQAssessment/DisCoVQA

discovqa_score — higher = better quality (0-1); left None when unavailable.

Backend requirements
Metric: DisCoVQA (2023).
Unavailable because: Repo is an explicit "code released later" stub; no weights.
Source: https://github.com/VQAssessment/DisCoVQA
"""

import logging

from ayase.models import Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class DisCoVQAModule(PipelineModule):
    name = "discovqa"
    implementation_status = "unimplemented"
    implementation_notes = "setup only warns, process returns sample; no trained DisCoVQA architecture/weights executed."
    implementation_review = "Verified VQAssessment/DisCoVQA revision 2ddb91028375546d5007a28c0a4bfe944766a7f2. Its only branch contains the README and figures, with no inference code, weights or release assets."
    provenance = "utility"
    sources = {
        "discovqa_score": "DisCoVQA (Wu et al. 2023) — stub — https://github.com/VQAssessment/DisCoVQA",
    }
    requires_external_backend = True  # no turnkey real backend in a standard install
    description = "DisCoVQA temporal distortion-content VQA (2023)"
    default_config = {
        "subsample": 8,
        "frame_size": 224,
    }
    metric_groups = {
        "discovqa_score": "nr_quality",
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.subsample = self.config.get("subsample", 8)
        self.frame_size = self.config.get("frame_size", 224)
        self._ml_available = False
        self._backend = "unavailable"

    def setup(self) -> None:
        if self.test_mode:
            return
        # No maintained package ships the trained DisCoVQA transformer/weights.
        # Refuse to fabricate a score from an untrained proxy network.
        logger.warning(
            "DisCoVQA unavailable: no maintained package provides the trained "
            "DisCoVQA weights (github.com/VQAssessment/DisCoVQA). "
            "discovqa_score left unset."
        )

    def process(self, sample: Sample) -> Sample:
        return sample
