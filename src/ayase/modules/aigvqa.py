"""Native AIGVQA scoring with InternVL and temporal fragment streams."""

import hashlib
import logging
import math
from pathlib import Path

from ayase._internvl_regression import _COMMON_SHA256, _atomic_write, load_checkpoint
from ayase.config import download_model_file
from ayase.image import arrays_to_pil, sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SOURCE_REV = "5b2b9e6487892d959883d603a87243a5d96ef09a"
_CHECKPOINT_REPO = "IntMeGroup/ICCVW_mos0_8B"
_CHECKPOINT_REV = "84c33af0671acab43847faf1ace46adbaf1306b2"
_CHECKPOINT = (_CHECKPOINT_REPO, _CHECKPOINT_REV)
_OVERLAY_URL = f"https://huggingface.co/{_CHECKPOINT_REPO}/resolve/{_CHECKPOINT_REV}/lora_weights.pth"
_OVERLAY_SHA = "fc16e14ad22cbb61f95f262bfd50f03aa6e0341641ff90f485ebff34763e5ce7"
_SOURCE_SHA = dict(
    _COMMON_SHA256,
    configuration_internvl_chat="933a630f5c12be816f2814f08dda61670fa73ffe24d627f3d8c1f0d7a3b6ee23",
    modeling_internlm2="cae5f1d600f84de0bcf6815000e3d02e00bbe0a28453034156dd8d2e744e6a8b",
    modeling_internvl_chat="3faf5ec3b3289b97065ed579c3bd534f3177b3dc8c9a9e24f8e5324944a80057",
    swin_backbone="7a58fd50160a285d4715c8b20bb916330345e79905562fd07a581129f7f3e6c1",
)


def _source_tree(models_dir):
    base = f"https://raw.githubusercontent.com/IntMeGroup/AIGVQA/{_SOURCE_REV}/AIGVQA_8B/model"
    stem = f"aigvqa/{_SOURCE_REV}"
    files = {}
    for name, expected in _SOURCE_SHA.items():
        package = "phi3" if name == "configuration_phi3" else "internvl_chat_st2"
        path = download_model_file(f"{stem}/upstream/{name}.py", f"{base}/{package}/{name}.py", models_dir)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"AIGVQA source checksum mismatch: {path}")
        files[name] = data
    name = "configuration_internvl_chat"
    configuration = files[name].replace(
        b"from model.internlm2.configuration_internlm2", b"from .configuration_internlm2",
    ).replace(b"from model.phi3.configuration_phi3", b"from .configuration_phi3")
    start = configuration.index(b"        import json")
    end = configuration.index(b"        if vision_config is None:", start)
    # Use the pinned snapshot config passed to the constructor.
    files[name] = configuration[:start] + configuration[end:]
    name = "modeling_internvl_chat"
    # The published shards already contain the evaluator weights. Inference
    # only consumes the regressor score, so drop the training-label outputs.
    model = files[name].replace(
        b"""        self.evaluator.load_state_dict(torch.load('temporal.pth')["state_dict"], strict=False)""",
        b"",
    )
    start = model.index(b"        return {'loss': loss1,")
    end = model.index(b"}", start) + 1
    files[name] = model[:start] + b"        return {'score1': score1}" + model[end:]
    target = Path(models_dir).resolve() / stem / "aigvqa_v1"
    target.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        _atomic_write(target / f"{name}.py", data)
    return target


def _load_model(config):
    models_dir = config.get("models_dir", "models")
    source = _source_tree(models_dir)
    overlay = download_model_file(f"aigvqa/{_CHECKPOINT[1]}/lora_weights.pth", _OVERLAY_URL, models_dir)
    digest = hashlib.sha256()
    with overlay.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != _OVERLAY_SHA:
        raise ValueError("AIGVQA LoRA checkpoint checksum mismatch")
    return load_checkpoint(source, _CHECKPOINT, config, overlay=overlay)


def _fragments(frames):
    import numpy as np
    import torch
    from torch.nn import functional as F

    indices = np.linspace(0, len(frames) - 1, 32, dtype=int)
    video = torch.from_numpy(np.stack([frames[i] for i in indices])).permute(0, 3, 1, 2).float()
    height, width = video.shape[-2:]
    scale = max(1.0, 224 / min(height, width))
    if scale > 1:
        video = F.interpolate(video, size=(round(height * scale), round(width * scale)),
                              mode="bilinear", align_corners=False)
    height, width = video.shape[-2:]
    tile = 32
    # Use the same cell crop for the entire temporal clip.
    rows = [min((2 * i + 1) * height // 14 - tile // 2, height - tile) for i in range(7)]
    cols = [min((2 * j + 1) * width // 14 - tile // 2, width - tile) for j in range(7)]
    video = torch.cat([
        torch.cat([video[..., y:y + tile, x:x + tile] for x in cols], dim=-1) for y in rows
    ], dim=-2)
    mean = video.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = video.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    return ((video - mean) / std).reshape(4, 8, 3, 224, 224).transpose(1, 2)


def _predict(model, tokenizer, path, caption, subsample):
    import torch
    from torchvision.transforms import InterpolationMode, v2

    spatial = sample_frames(path, max_frames=subsample)
    temporal = sample_frames(path, max_frames=32)
    if not spatial or not temporal:
        return None
    transform = v2.Compose([
        v2.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    parameter = next(model.parameters())
    images = torch.stack([transform(frame) for frame in arrays_to_pil(spatial)]).to(parameter)
    fragments = _fragments(temporal).to(parameter)
    visual = [
        f"Frame{i + 1}: <img>{'<IMG_CONTEXT>' * model.num_image_token}</img>"
        for i in range(len(spatial))
    ]
    visual.append("Motion Feature: " + "<img><IMG_CONTEXT></img>" * 4)
    visual.append(
        "How would you rate the overall quality of the video? Considering the Aesthetic Quality, "
        "Image Quality, Temporal Quality and Text-Video Alignment of this video and its prompt? "
        f"prompt: {caption}"
    )
    template = model.conv_template.copy()
    template.append_message(template.roles[0], "\n".join(visual))
    template.append_message(template.roles[1], "The overall quality of the video is good.")
    inputs = tokenizer(template.get_prompt(), return_tensors="pt").to(parameter.device)
    visual_tokens = (inputs["input_ids"][0] == model.img_context_token_id).nonzero().flatten()
    if visual_tokens.numel() != len(spatial) * model.num_image_token + 4:
        raise ValueError("Unexpected count of AIGVQA visual tokens")
    if visual_tokens[-4:].diff().tolist() != [3, 3, 3]:
        raise ValueError("Unexpected AIGVQA temporal token positions")
    with torch.inference_mode():
        output = model(
            **inputs, pixel_values=images, pixel_values2=fragments,
            mos=parameter.new_zeros(1),
            image_flags=torch.ones((len(spatial), 1), dtype=torch.long, device=parameter.device),
            use_cache=False, output_hidden_states=True,
        )
    return float(output["score1"].item())


class AIGVQAModule(PipelineModule):
    name = "aigvqa"
    description = "AIGVQA overall quality using the published 8B two-stream regressor"
    input_type = "video +cap"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://github.com/IntMeGroup/AIGVQA"}
    implementation_notes = 'AIGVQA overall quality using the published 8B two-stream regressor.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Single 8B checkpoint with deterministic center-cell fragments and uniform clips."}
    default_config = {"subsample": 8, "device": "auto"}
    models = [
        {"id": _CHECKPOINT[0], "type": "huggingface", "revision": _CHECKPOINT[1],
         "task": "AIGVQA overall MOS regression with pretrained temporal evaluator"},
        {"id": "lora_weights.pth", "type": "local", "url": _OVERLAY_URL,
         "task": "Author-published AIGVQA LoRA overlay"},
    ]
    metric_groups = {"aigvqa_score": "nr_quality"}
    metric_info = {"aigvqa_score": "Caption-conditioned overall MOS on the native divided-by-100 scale"}

    def __init__(self, config=None):
        super().__init__(config)
        self._regressor = None

    @property
    def _ml_available(self):
        return self._regressor is not None

    def setup(self):
        if self.test_mode:
            return
        try:
            self._regressor = _load_model(self.config)
        except Exception as exc:
            logger.warning("AIGVQA setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        caption = sample.caption.text if sample.caption else None
        if not sample.is_video or self._regressor is None or not caption:
            return sample
        try:
            score = _predict(*self._regressor, sample.path, caption, int(self.config["subsample"]))
            if score is not None and math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.aigvqa_score = score
        except Exception as exc:
            logger.warning("AIGVQA inference failed: %s", exc)
        return sample

    def on_dispose(self):
        self._regressor = None
        super().on_dispose()
