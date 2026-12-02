"""Score image quality and aesthetics using QUASAR CLIP centroids.

Higher scores indicate closer agreement with the high-quality or aesthetic
anchor. Video scores average uniformly sampled frame scores.
"""

import logging
from pathlib import Path

import numpy as np

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)


class QUASARModule(PipelineModule):
    name = "quasar"
    description = "QUASAR no-reference quality and aesthetics scoring"
    input_type = "img/vid"
    implementation_status = "implemented"
    provenance = "adapted"
    default_config = {"subsample": 8, "device": "auto"}
    metric_groups = {
        "quasar_quality_score": "nr_quality",
        "quasar_aesthetic_score": "aesthetic",
    }
    metric_info = {
        "quasar_quality_score": "PIPAL reference-versus-distorted centroid probability (0–1)",
        "quasar_aesthetic_score": "AVA high-versus-low aesthetic centroid probability (0–1)",
    }
    sources = {"*": "Kastryulin et al., https://github.com/photosynthesis-team/QUASAR"}
    implementation_notes = 'QUASAR no-reference quality and aesthetics scoring.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "OpenCLIP RN50 OpenAI weights; video frame probabilities are averaged"}
    models = [
        {"id": "RN50/openai", "type": "clip", "task": "Image embeddings without position"},
        {
            "id": "quasar_centroids.npz",
            "type": "local",
            "task": "PIPAL and AVA anchors averaged from official no-position embeddings",
            "url": "https://github.com/photosynthesis-team/QUASAR/releases/tag/embeds",
        },
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self._anchors = None
        self._visual = None
        self._preprocess = None
        self._device = "cpu"

    def setup(self) -> None:
        if self.test_mode:
            return

        try:
            from torchvision.transforms import Compose, Normalize, ToTensor
            from ayase.runtime import resolve_torch_device, shared_model_weights

            anchors = self._load_anchors()
            self._device = resolve_torch_device(self.config["device"])
            self._visual = shared_model_weights(
                self,
                ("quasar", "RN50", "openai", str(self._device), self.config.get("models_dir")),
                self._load_visual,
            )
            self._preprocess = Compose([
                ToTensor(),
                Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ])
            self._anchors = anchors
        except Exception as exc:
            logger.warning("QUASAR setup failed: %s", exc)

    @staticmethod
    def _load_anchors() -> np.ndarray:
        with np.load(Path(__file__).with_name("quasar_centroids.npz"), allow_pickle=False) as data:
            anchors = np.stack((data["quality"], data["aesthetics"])).astype(np.float64)
        norms = np.linalg.norm(anchors, axis=-1, keepdims=True)
        if anchors.shape != (2, 2, 1024) or not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid QUASAR centroids")
        return anchors / norms

    def _load_visual(self):
        import open_clip

        model = open_clip.create_model(
            "RN50",
            pretrained="openai",
            device=self._device,
            cache_dir=self.config.get("models_dir"),
        )
        return model.visual.eval()

    def _embed(self, frame: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as functional

        visual = self._visual
        pool = visual.attnpool
        with torch.inference_mode():
            tensor = self._preprocess(frame).unsqueeze(0).to(self._device)
            tensor = visual.stem(tensor)
            for block in (visual.layer1, visual.layer2, visual.layer3, visual.layer4):
                tensor = block(tensor)

            spatial = tensor.flatten(2).permute(2, 0, 1)
            tokens = torch.cat((spatial.mean(dim=0, keepdim=True), spatial), dim=0)
            embedding, _ = functional.multi_head_attention_forward(
                query=tokens[:1],
                key=tokens,
                value=tokens,
                embed_dim_to_check=tokens.shape[-1],
                num_heads=pool.num_heads,
                in_proj_weight=None,
                in_proj_bias=torch.cat((pool.q_proj.bias, pool.k_proj.bias, pool.v_proj.bias)),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=0.0,
                out_proj_weight=pool.c_proj.weight,
                out_proj_bias=pool.c_proj.bias,
                training=False,
                need_weights=False,
                use_separate_proj_weight=True,
                q_proj_weight=pool.q_proj.weight,
                k_proj_weight=pool.k_proj.weight,
                v_proj_weight=pool.v_proj.weight,
            )
        return embedding[0, 0].float().cpu().numpy()

    def _score(self, feature: np.ndarray):
        norm = np.linalg.norm(feature)
        if not np.isfinite(norm) or norm == 0:
            return None
        sims = self._anchors @ (feature / norm)
        return 1.0 / (1.0 + np.exp((sims[:, 1] - sims[:, 0]) / 0.07))

    def process(self, sample: Sample) -> Sample:
        if self._anchors is None:
            return sample

        try:
            from ayase.image import sample_frames

            scores = []
            for frame in sample_frames(sample.path, max_frames=self.config["subsample"], color="rgb"):
                score = self._score(self._embed(frame))
                if score is not None:
                    scores.append(score)
            if scores:
                quality, aesthetics = np.mean(scores, axis=0)
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.quasar_quality_score = float(quality)
                sample.quality_metrics.quasar_aesthetic_score = float(aesthetics)
        except Exception as exc:
            logger.warning("QUASAR processing failed for %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._anchors = self._visual = self._preprocess = None
        super().on_dispose()
