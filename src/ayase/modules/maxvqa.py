"""MaxVQA language-prompted video quality and 16 explanatory axes.

Uses the authors' MaxWell prompt head, OpenAI CLIP-RN50 and DOVER's technical
backbone. The upstream model and its checkpoint are available for
non-commercial use under S-Lab License 1.0; see
``ayase/third_party/maxvqa/LICENSE``. Scores are raw positive-prompt
probabilities, with higher values indicating better quality.

Source: https://github.com/VQAssessment/ExplainableVQA/tree/774d196fae7c25d0ff261ac15cc0672ceb6b2f88
"""

import logging
import math
from pathlib import Path

from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_POSITIVE = (
    "high quality", "good content", "organized composition", "vibrant color",
    "contrastive lighting", "consistent trajectory", "good aesthetics", "sharp",
    "in-focus", "noiseless", "clear-motion", "stable", "well-exposed", "original",
    "fluent", "clear",
)
_NEGATIVE = (
    "low quality", "bad content", "chaotic composition", "faded color", "gloomy lighting",
    "incoherent trajectory", "bad aesthetics", "fuzzy", "out-of-focus", "noisy",
    "blurry-motion", "shaky", "poorly-exposed", "compressed", "choppy", "severely degraded",
)
_CLIP_REPO = "timm/resnet50_clip.openai"
_CLIP_REVISION = "ec3d92cf63a5f9d591f0d611b736895966c73076"


def _make_head():
    """Build the released MaxWell prompt adapter with its original state keys."""
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_ln = nn.Linear(1792, 64, bias=False)
            self.out_ln = nn.Linear(64, 1025, bias=False)
            self.gelu = nn.GELU()
            self.dropout = nn.Dropout(0.5)

        def forward(self, x):
            return self.out_ln(self.dropout(self.gelu(self.in_ln(x))))

    class MaxVQAHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.implicit_mlp = MLP()
            self.ctx = nn.Parameter(torch.empty(1, 1, 512))
            self.register_buffer("prefix", torch.empty(32, 1, 512))
            self.register_buffer("suffix", torch.empty(32, 75, 512))

        def prompts(self):
            return torch.cat((self.prefix, self.ctx.expand(32, -1, -1), self.suffix), dim=1)

        def forward(self, features, text_features):
            visual = self.implicit_mlp(features.float())[..., :1024] + features[..., :1024]
            logits = 2 * visual @ text_features.T
            pairs = logits.float().reshape(*logits.shape[:-1], 2, 16).transpose(-2, -1)
            return pairs.softmax(-1)[..., 0].mean((-3, -2))

    return MaxVQAHead()


def _transformer_expects_seq_first(transformer) -> bool:
    """Detect legacy OpenCLIP (<3.0) sequence-first text transformers.

    OpenCLIP 2.x has no ``transformer.batch_first`` flag and uses
    ``nn.MultiheadAttention(batch_first=False)`` inside ``resblocks``.
    OpenCLIP 3.x sets ``transformer.batch_first = True``.
    OpenCLIP 4.x removed ``transformer.batch_first`` and runs batch-first.
    """
    if hasattr(transformer, "batch_first"):
        return not bool(transformer.batch_first)
    resblocks = getattr(transformer, "resblocks", None)
    if resblocks and len(resblocks) > 0:
        attn = getattr(resblocks[0], "attn", None)
        if attn is not None and hasattr(attn, "batch_first"):
            return not bool(attn.batch_first)
    return False


def _text_features(model, prompts, tokens):
    """Apply CLIP's text transformer to the learned context-token embeddings."""
    import torch

    dtype = model.transformer.get_cast_dtype()
    x = prompts + model.positional_embedding.to(dtype)
    seq_first = _transformer_expects_seq_first(model.transformer)
    if seq_first:
        x = x.permute(1, 0, 2)
    x = model.transformer(x, attn_mask=model.attn_mask)
    if seq_first:
        x = x.permute(1, 0, 2)
    x = model.ln_final(x).to(dtype)
    return x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)] @ model.text_projection


def _local_clip_features(visual, frames):
    """Return the complete CLIP attention pool used by the upstream patch encoder."""
    import torch
    from torch.nn import functional as F

    x = visual.stem(frames)
    for layer in (visual.layer1, visual.layer2, visual.layer3, visual.layer4):
        x = layer(x)
    pool = visual.attnpool
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(2, 0, 1)
    x = torch.cat((x.mean(dim=0, keepdim=True), x), dim=0)
    x = x + pool.positional_embedding[:, None, :].to(x.dtype)
    x, _ = F.multi_head_attention_forward(
        query=x, key=x, value=x, embed_dim_to_check=x.shape[-1], num_heads=pool.num_heads,
        q_proj_weight=pool.q_proj.weight, k_proj_weight=pool.k_proj.weight,
        v_proj_weight=pool.v_proj.weight, in_proj_weight=None,
        in_proj_bias=torch.cat((pool.q_proj.bias, pool.k_proj.bias, pool.v_proj.bias)),
        bias_k=None, bias_v=None, add_zero_attn=False, dropout_p=0.0,
        out_proj_weight=pool.c_proj.weight, out_proj_bias=pool.c_proj.bias,
        use_separate_proj_weight=True, training=pool.training, need_weights=False,
    )
    return x[1:].permute(1, 0, 2)


class MaxVQAModule(PipelineModule):
    name = "maxvqa"
    input_type = "video"
    implementation_status = "implemented"
    implementation_notes = "MaxWell prompt head, CLIP-RN50 and DOVER technical features with the authors' 64-frame and four-clip sampling."
    implementation_review = "Pretrained inference validated on GPU; all 16 scores match the pinned upstream implementation on the same sampled frames."
    provenance = "published"
    sources = {
        "maxvqa_score": "MaxVQA (Wu et al., ACM MM 2023) — https://github.com/VQAssessment/ExplainableVQA/tree/774d196fae7c25d0ff261ac15cc0672ceb6b2f88",
    }
    description = "MaxVQA explainable language-prompted VQA (non-commercial)"
    default_config = {
        "weights_path": None,
        "dover_weights_path": None,
        "clip_weights_path": None,
        "clip_batch_size": 64,
        "technical_batch_size": 4,
    }
    models = [
        {"id": "maxvqa_maxwell.pt", "type": "local", "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/maxvqa/maxvqa_maxwell.pt", "task": "MaxVQA MaxWell prompt adapter", "notes": "S-Lab License 1.0, non-commercial use"},
        {"id": "DOVER.pth", "type": "local", "url": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/DOVER.pth", "task": "MaxVQA technical backbone", "notes": "S-Lab License 1.0, non-commercial use"},
        {"id": "timm/resnet50_clip.openai", "type": "huggingface", "task": "OpenAI CLIP RN50 visual and text encoder", "notes": "Pinned revision ec3d92cf63a5f9d591f0d611b736895966c73076"},
    ]
    metric_info = {"maxvqa_score": "Overall quality prompt probability (0-1, higher=better); 16 axes in sample metadata"}
    metric_groups = {"maxvqa_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._ml_available = False
        self._device = "cpu"
        self._clip = None
        self._technical = None
        self._head = None
        self._text = None

    def setup(self):
        if self.test_mode:
            return
        try:
            self._setup_models()
            self._ml_available = True
        except Exception as exc:
            self._clip = self._technical = self._head = self._text = None
            logger.warning("MaxVQA setup failed: %s", exc)

    def _setup_models(self):
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download

        from ayase.config import download_model_file, resolve_assets_url
        from ayase.runtime import resolve_torch_device
        from ayase.third_party.dover.models.swin_backbone import SwinTransformer3D

        self._device = resolve_torch_device(self.config.get("device", "auto"))
        models_dir = self.config.get("models_dir", "models")
        head_path = self.config.get("weights_path") or download_model_file(
            "maxvqa/maxvqa_maxwell.pt",
            resolve_assets_url("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/maxvqa/maxvqa_maxwell.pt", self.config),
            models_dir,
            sha256="929f45e9f2de1ed2be43f753cd6f9e606f778f5fa81d64287ff286c18987a4b2",
        )
        dover_path = self.config.get("dover_weights_path") or download_model_file(
            "dover/DOVER.pth",
            resolve_assets_url("https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/dover/DOVER.pth", self.config),
            models_dir,
            sha256="f4a42c0bbc94c94dd7409e7f40887d44c5c30314d1d09e7edf03cc35813b4838",
        )
        clip_path = self.config.get("clip_weights_path") or hf_hub_download(
            _CLIP_REPO, "open_clip_model.safetensors", revision=_CLIP_REVISION,
            cache_dir=str(Path(models_dir) / "huggingface"),
        )
        self._clip = open_clip.create_model(
            "RN50", pretrained=str(clip_path), force_quick_gelu=True, device=self._device,
        ).eval()
        self._technical = SwinTransformer3D().to(self._device)
        checkpoint = torch.load(dover_path, map_location="cpu", weights_only=True)
        prefix = "technical_backbone."
        state = {k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)}
        self._technical.load_state_dict(state, strict=True)
        self._technical.eval()
        self._head = _make_head().to(self._device)
        self._head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True), strict=True)
        self._head.eval()
        tokenizer = open_clip.get_tokenizer("RN50")
        tokens = tokenizer([f"a X {desc} photo" for desc in _POSITIVE + _NEGATIVE]).to(self._device)
        with torch.inference_mode():
            self._text = _text_features(self._clip, self._head.prompts(), tokens)

    def _predict(self, path):
        import torch
        from ayase.third_party.dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition

        sample_types = {
            "technical": {"fragments_h": 7, "fragments_w": 7, "fsize_h": 32, "fsize_w": 32, "aligned": 32, "clip_len": 32, "frame_interval": 2, "num_clips": 4},
            "aesthetic": {"size_h": 224, "size_w": 224, "clip_len": 64, "frame_interval": 2, "t_frag": 64, "num_clips": 1},
        }
        samplers = {
            "technical": UnifiedFrameSampler(32, 4, 2),
            "aesthetic": UnifiedFrameSampler(1, 64, 2, 1),
        }
        views, _ = spatial_temporal_view_decomposition(str(path), sample_types, samplers)
        mean = torch.tensor([123.675, 116.28, 103.53]).reshape(3, 1, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).reshape(3, 1, 1, 1)
        aesthetic = ((views["aesthetic"] - mean) / std).permute(1, 0, 2, 3)
        technical = ((views["technical"] - mean) / std).reshape(3, 4, 32, 224, 224).permute(1, 0, 2, 3, 4)
        batch_size = max(1, int(self.config.get("clip_batch_size", 64)))
        technical_batch_size = max(1, int(self.config.get("technical_batch_size", 4)))
        with torch.inference_mode():
            clip_feats = torch.cat([
                _local_clip_features(self._clip.visual, frames.to(self._device))
                for frames in aesthetic.split(batch_size)
            ]).unsqueeze(0)
            fast_feats = torch.cat([
                self._technical(clips.to(self._device))
                for clips in technical.split(technical_batch_size)
            ]).permute(0, 2, 3, 4, 1).reshape(1, 64, 49, 768)
            scores = self._head(torch.cat((clip_feats, fast_feats), dim=-1), self._text)
        return scores[0].cpu().tolist()

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video:
            return sample
        try:
            scores = self._predict(sample.path)
            if len(scores) != 16 or not all(math.isfinite(float(score)) for score in scores):
                raise ValueError("expected 16 finite MaxVQA scores")
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.maxvqa_score = float(scores[0])
            sample.metadata["maxvqa_axes"] = {
                positive: float(value) for positive, value in zip(_POSITIVE, scores)
            }
        except Exception as exc:
            logger.warning("MaxVQA failed for %s: %s", sample.path, exc)
        return sample

    def teardown(self):
        self._text = None
        self._ml_available = False
