"""Load InternVideo2 retrieval parameters and evaluate the fixed MTScore prompts."""

import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np

WEIGHTS = "https://huggingface.co/BestWishYsh/ChronoMagic-Bench/resolve/8ed0746ec6b8a54901e13d103a47ee3fcbcbed13/MTScore/InternVideo2-stage2_1b-224p-f4.pt"
DIGEST = "df8cdbe9c3c9f65fbba777afc9ee6fbf58e6d68c4aec2827cac8e2a98d0a8446"


def load_retriever(path, device, prompts):
    import torch
    from accelerate import init_empty_weights
    from torch.nn.functional import normalize
    from transformers import BertConfig, BertModel, BertTokenizer

    root = (Path(__file__).resolve().parents[1] / "vendor/t2v_metrics/models/clipscore_models"
            / "internvideo2/multi_modality")
    backbone = root / "models/backbones/internvideo2"
    # Load the bundled encoder independently of the entire t2v_metrics registry.
    name = "ayase._mtscore_backbone"
    spec = importlib.util.spec_from_file_location(name, backbone / "internvideo2.py",
                                                   submodule_search_locations=[str(backbone)])
    architecture = importlib.util.module_from_spec(spec)
    sys.modules[name] = architecture
    spec.loader.exec_module(architecture)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["module"]
    config = BertConfig.from_json_file(str(root / "configs/config_bert_large.json"))
    # Upstream xbert mode="text" stops at the first fusion layer.
    config.num_hidden_layers = config.fusion_layer
    with init_empty_weights():
        text = BertModel(config, add_pooling_layer=False)
        vision = architecture.PretrainInternVideo2(
            num_frames=4, sep_image_video_pos_embed=True, use_flash_attn=False,
            use_fused_mlp=False, use_fused_rmsnorm=False, clip_return_layer=6,
            clip_student_return_interval=1, clip_teacher_embed_dim=3200,
            clip_teacher_final_dim=768, clip_norm_type="l2",
        )
        text_proj = torch.nn.Linear(1024, 512)
        vision_proj = torch.nn.Linear(768, 512)

    def restore(model, prefix):
        values = {key: state[prefix + key] for key in model.state_dict()}
        model.load_state_dict(values, strict=True, assign=True)
        return model.to(device=device, dtype=torch.float32).eval()

    tokenizer = BertTokenizer.from_pretrained(
        "google-bert/bert-large-uncased", revision="6da4b6a26a1877e173fca3225479512db81a5e5b"
    )
    tokens = tokenizer(prompts, padding="max_length", max_length=40, truncation=True,
                       return_tensors="pt").to(device)
    with torch.inference_mode():
        text = restore(text, "text_encoder.bert.")
        features = text(**tokens).last_hidden_state[:, 0]
        embeddings = normalize(restore(text_proj, "text_proj.")(features), dim=-1)
    del text
    return restore(vision, "vision_encoder."), restore(vision_proj, "vision_proj."), embeddings


def retrieve(frames, prompts, *, model, topk, config, device):
    import torch
    from torch.nn.functional import normalize

    vision, projection, texts = model
    indices = np.arange(4) * (len(frames) // 4)
    rgb = np.stack([cv2.resize(frames[i][:, :, ::-1], (224, 224)) for i in indices]) / 255.
    pixels = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    clip = torch.from_numpy(pixels).permute(3, 0, 1, 2)[None].to(device, torch.float32)
    with torch.inference_mode():
        _, pooled, _, _ = vision(clip)
        probs = (100 * normalize(projection(pooled), dim=-1) @ texts.T).softmax(-1)
        values, ids = probs[0].topk(topk)
    return [prompts[i] for i in ids.tolist()], values.tolist()
