"""Evaluate content-rich generated videos with the authors' CRAVE branch checkpoints.

The released demo evaluates visual harmony, motion fidelity and four
text-alignment configurations separately. It writes one raw score per branch.
Videos need their generation prompt for the text branches.
"""

import logging
import math

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)

_WEIGHTS = {
    "visual": ("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crave/crave_dover.pth",
               "8bc825c4ac203482c82aaff4420ca84c9a81b33d4754620e92606ed0828f8f9b"),
    "motion": ("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crave/crave_motion.pth",
               "999718af35452a73fc21657a01ee58ebec8854b306fedaa42a3109527e1af50c"),
    "text": ("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crave/crave_text.pth",
             "914feef8654f26b8aa7fc3703a1c91bb3e31c8912875b35ff4ad0ec92f69fd19"),
    "global": ("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crave/crave_global.pth",
               "8f9b33675cf70730c93e085a2e4817584facac90102751f7ef04304d78c69370"),
    "individual": ("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/crave/crave_individual.pth",
                   "bb35b81fe52e6262cffb8c0dd2bfe982ff8ba4ec23254cd885f671d44af147af"),
}

_SOURCE = "https://github.com/littlespray/CRAVE/blob/2c4973b73dadef6eb6bcccf50e272c24df8f9c11/infer.py"


class CRAVEModule(PipelineModule):
    name = "crave"
    description = "CRAVE visual harmony, motion fidelity and text alignment for generated video"
    implementation_status = "approximate"
    implementation_notes = (
        "Loads the authors' CRAVE branch networks and trained weights. The official release "
        "writes separate branch scores and supplies no aggregate inference rule."
    )
    implementation_review = "Validated the visual, motion, text, global and individual branch checkpoints on a Colab T4."
    provenance = "adapted"
    deviations = {"*": "Exposes five released branches. The local phrase-alignment variant is omitted. The upstream demo defines no combined score."}
    metric_status = {"crave_score": "unimplemented", "crave_branch_scores": "implemented"}
    sources = {"crave_score": _SOURCE, "crave_branch_scores": _SOURCE}
    metric_groups = {"crave_score": "nr_quality", "crave_branch_scores": "nr_quality"}
    metric_info = {
        "crave_branch_scores": "Raw CRAVE predictions by released branch (higher is better).",
        "crave_score": "Combined CRAVE prediction; upstream supplies separate branch predictions.",
    }
    default_config = {"device": "auto", "branches": list(_WEIGHTS)}
    models = [
        {"id": "google-bert/bert-base-uncased", "type": "huggingface",
         "revision": "86b5e0934494bd15c9632b12f734a8a67f723594", "task": "BLIP tokenizer"},
        {"id": "spacy/en_core_web_sm", "type": "huggingface",
         "revision": "8fb6f8155286360bf5486fe399e2738d1df7ded2", "task": "English phrase extraction"},
    ] + [
        {"id": url.rsplit("/", 1)[1], "type": "local", "url": url,
         "task": f"Pretrained CRAVE {branch} branch"}
        for branch, (url, _) in _WEIGHTS.items()
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._branches = {}
        self._backend = None

    def setup(self):
        if self.test_mode:
            return
        from ayase._crave_runtime import load_branch

        selected = self.config.get("branches", list(_WEIGHTS))
        if isinstance(selected, str):
            selected = [selected]
        if not selected or set(selected).difference(_WEIGHTS):
            raise ValueError(f"CRAVE branches must be selected from {list(_WEIGHTS)}")
        models_dir = self.config.get("models_dir", "models")
        self._device = resolve_torch_device(self.config.get("device", "auto"))
        branches = {}
        for kind in dict.fromkeys(selected):
            url, digest = _WEIGHTS[kind]
            path = download_model_file(
                "crave/" + url.rsplit("/", 1)[1], resolve_assets_url(url, self.config),
                models_dir, sha256=digest,
            )
            branches[kind] = load_branch(kind, path, models_dir)
        self._branches = branches
        self._backend = "crave"

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or not self._branches:
            return sample
        from ayase._crave_runtime import predict_branch

        prompt = sample.caption.text if sample.caption else ""
        scores = {}
        for kind, (model, processor) in self._branches.items():
            if kind not in {"visual", "motion"} and not prompt.strip():
                continue
            try:
                score = predict_branch(kind, model, processor, sample.path, prompt, self._device)
                if math.isfinite(score):
                    scores[kind] = score
            except Exception as exc:
                logger.warning("CRAVE %s failed for %s: %s", kind, sample.path, exc)
        if scores:
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.crave_branch_scores = scores
        return sample

    def teardown(self):
        self._branches.clear()
        self._backend = None
