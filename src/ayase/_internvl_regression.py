"""Load two author-published InternVL regressors with verified source files."""

import hashlib
import importlib
import math
import sys
from types import ModuleType
from pathlib import Path
from tempfile import NamedTemporaryFile

from ayase.config import download_model_file
from ayase.image import arrays_to_pil, sample_frames

_COMMON_SHA256 = {
    "configuration_intern_vit": "f9b42f449b004284e8290b590ce3878322ec94b50b407083f1e3819b21544ee7",
    "configuration_internlm2": "9f9e14d64be7b81068e8421fd27e1c466b3fb6aeb67725ca328e56083c3f7a60",
    "configuration_phi3": "708af17dfd7133bad59f97d5ccc934a98583845ed38b055a055fb02513166e6a",
    "conversation": "d6d0a07bc8bafcc075168a45f2b0cc1935239deb37a760ad71d93b350a6996e0",
    "flash_attention": "81c4f08c9dc75668b385b410b67c898973b3d8ddb7d248704d4565959e241cbf",
    "modeling_intern_vit": "a2a3a1be8dd6a10e6b6bfbf8630af9acd7f5d95877318fed740a414a3b9eefc8",
    "modeling_internlm2": "a943f61b53ca1bfc006268e109cb9af0de4125bc0f5dc443d5b0f290cc72ee4c",
    "tokenization_internlm2": "e548dc777a1def2f5339cfe12de8da2d12500d664e3dafa5c585c407e4b806fa",
}
_SOURCES = {
    "AIGV-Assessor": (
        "527473e80f5b08902ebacb3abb5f9439113e20de", "internvl_chat_eval2",
        "a26ee938e71e711d186896b67d5c4ade0be6f4a6d623b20fc0989abb7cf51155",
        "f07c9866b2695a8a08881726907f372873c457b395b389d287c8cf4d3154dddf",
    ),
    "FineVQ": (
        "2dd8bc6a8e1fd01485b887da72bfa2473901365a", "internvl_chat_infer",
        "caf60ed390b0bf2a4c2eb4bfcd9dc445c872476e6d6b5dc3ad1c7e6daa8dcc80",
        "d9373369128871f96649f4f4ba64a1a5a4acf266385c10704b06e5a9105d841b",
    ),
}
_STATIC = ("IntMeGroup/AIGV-Assessor-static_quality", "3cafb873625426bc4f509137d9c1a9ecd5963289")
_FINEVQ = ("IntMeGroup/FineVQ_score", "85ae853cdb6bbd585fa49f3d90bc5a10bd907508")


def _atomic_write(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _verified_source(project, models_dir):
    revision, package, configuration_sha, model_sha = _SOURCES[project]
    stem = f"internvl_regression/{project}-{revision}"
    source = f"https://raw.githubusercontent.com/IntMeGroup/{project}/{revision}/internvl/model"
    manifest = dict(_COMMON_SHA256, configuration_internvl_chat=configuration_sha,
                    modeling_internvl_chat=model_sha)
    content = {}
    for name, digest in manifest.items():
        filename = f"{name}.py"
        upstream_package = "phi3" if name == "configuration_phi3" else package
        path = download_model_file(
            f"{stem}/upstream/{filename}", f"{source}/{upstream_package}/{filename}", models_dir,
        )
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"InternVL source checksum mismatch: {path}")
        content[filename] = data

    # Checkpoint shards already contain the complete SlowFast backbone.
    filename = "modeling_internvl_chat.py"
    model = content[filename]
    model = model.replace(b"slowfast_r50(pretrained=True)", b"slowfast_r50(pretrained=False)")
    model = model.replace(b"if torch.distributed.get_rank() == 0:",
                          b"if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:")
    content[filename] = model
    name = "configuration_internvl_chat.py"
    content[name] = content[name].replace(
        b"from internvl.model.internlm2.configuration_internlm2", b"from .configuration_internlm2",
    ).replace(b"from internvl.model.phi3.configuration_phi3", b"from .configuration_phi3")
    destination = Path(models_dir).resolve() / stem / f"{project.lower().replace('-', '_')}_{revision}_v1"
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in content.items():
        _atomic_write(destination / name, data)
    return destination


def _source_classes(source):
    # The author's Transformers version copies only direct dependencies when
    # dynamic loading is pointed at a local path. Use normal package imports
    # from the complete verified source tree so nested imports resolve.
    _ensure_pytorchvideo_torchvision_compat()
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    package_name = f"_ayase_internvl_{key}"
    package = ModuleType(package_name)
    package.__path__ = [str(source)]
    sys.modules.setdefault(package_name, package)
    model = importlib.import_module(f"{package_name}.modeling_internvl_chat")
    tokenizer = importlib.import_module(f"{package_name}.tokenization_internlm2")
    return model.InternVLChatModel, tokenizer.InternLM2Tokenizer


def _ensure_pytorchvideo_torchvision_compat():
    """Expose the public equivalent of the torchvision module removed in 0.17."""
    name = "torchvision.transforms.functional_tensor"
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        sys.modules[name] = importlib.import_module("torchvision.transforms.functional")


def load_regressor(project, checkpoint, config):
    source = _verified_source(project, config.get("models_dir", "models"))
    return load_checkpoint(source, checkpoint, config)


def load_checkpoint(source, checkpoint, config, *, overlay=None):
    import torch
    from huggingface_hub import snapshot_download

    from ayase.runtime import resolve_torch_device

    repo, revision = checkpoint
    models_dir = config.get("models_dir", "models")
    weights = Path(snapshot_download(
        repo, revision=revision, cache_dir=str(Path(models_dir) / "hf"),
        allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json",
                        "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                        "added_tokens.json"],
    ))
    model_type, tokenizer_type = _source_classes(source)
    # Instantiate the pinned author's class directly, without delegating code resolution to auto_map.
    cls_config = model_type.config_class.from_pretrained(str(weights), local_files_only=True)
    device = resolve_torch_device(config.get("device", "auto"))
    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    model, report = model_type.from_pretrained(
        str(weights), config=cls_config, local_files_only=True, use_safetensors=True,
        use_flash_attn=False, torch_dtype=dtype, output_loading_info=True,
    )
    if overlay is not None:
        state = torch.load(overlay, map_location="cpu", weights_only=True)
        overlay_report = model.load_state_dict(state, strict=False)
        if overlay_report.unexpected_keys:
            raise ValueError(f"Unexpected InternVL overlay keys: {overlay_report.unexpected_keys[:8]}")
    else:
        state = {}
    parameters = dict(model.named_parameters())
    missing = [key for key in report["missing_keys"] if key in parameters and key not in state]
    if missing or report["mismatched_keys"] or report.get("error_msgs"):
        raise ValueError(f"Incomplete InternVL checkpoint: {missing[:8]} {report['mismatched_keys'][:8]}")
    tokenizer = tokenizer_type.from_pretrained(str(weights), local_files_only=True)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    if model.img_context_token_id in (None, tokenizer.unk_token_id):
        raise ValueError("The InternVL image context token is missing")
    return model.to(device).eval(), tokenizer


def predict_regression(model, tokenizer, path, subsample, prompt, answer, *, motion_frames=None):
    import torch
    from torchvision.transforms import InterpolationMode, v2

    spatial = sample_frames(path, max_frames=subsample)
    if not spatial:
        return None
    transform = v2.Compose([
        v2.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    parameter = next(model.parameters())
    dense = sample_frames(path, max_frames=motion_frames) if motion_frames else spatial
    if not dense:
        return None
    # SlowFast's temporal sampling requires at least four source frames.
    if len(dense) < 4:
        dense = [dense[i * len(dense) // 4] for i in range(4)]
    if not motion_frames:
        spatial = dense
    pixels = torch.stack([transform(image) for image in arrays_to_pil(spatial)]).to(parameter)
    template = model.conv_template.copy()
    visual = [
        f"Frame{i + 1}: <img>{'<IMG_CONTEXT>' * model.num_image_token}</img>"
        for i in range(len(spatial))
    ]
    visual.append("Motion Feature: <img><IMG_CONTEXT></img>")
    template.append_message(template.roles[0], "\n".join([*visual, prompt]))
    template.append_message(template.roles[1], answer)
    inputs = tokenizer(template.get_prompt(), return_tensors="pt").to(parameter.device)
    expected = len(spatial) * model.num_image_token + 1
    if (inputs["input_ids"] == model.img_context_token_id).sum().item() != expected:
        raise ValueError("InternVL prompt has an unexpected number of visual tokens")

    kwargs = {"pixel_values": pixels, "image_flags": torch.ones(
        (len(spatial), 1), dtype=torch.long, device=parameter.device,
    )}
    if motion_frames:
        kwargs["pixel_values2"] = torch.stack(
            [transform(image) for image in arrays_to_pil(dense)]
        ).to(parameter)
    else:
        kwargs["mos"] = parameter.new_zeros(1)
    with torch.inference_mode():
        output = model(**inputs, **kwargs, use_cache=False)
    score = float(output["score1"].item())
    if not math.isfinite(score):
        raise ValueError("InternVL regressor returned a non-finite score")
    return score
