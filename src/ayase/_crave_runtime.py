"""Load the authors' CRAVE inference branches inside the private model worker."""

import importlib
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ayase.config import download_model_file
from ayase.managed_runtime import _SetupLock

REVISION = "2c4973b73dadef6eb6bcccf50e272c24df8f9c11"
_SOURCE_SHA = "0702e4a2f5cbb221864037c38152df53142b2dff1602da74550c2bdf6eff2172"
_BRANCHES = {
    "visual": ("tradition", "crave-dover.yml", "DOVER"),
    "motion": ("fidelity", "crave_motion_aware.yml", "DoubleStreamModel"),
    "text": ("text_alignment", "crave_blip_weight_3DConv_v2.yml", "VideoTextAlignmentModel"),
    "global": ("text_alignment", "crave_blip_global.yml", "VideoTextAlignmentModel"),
    "local": ("text_alignment", "crave_blip_local.yml", "VideoTextAlignmentModel"),
    "individual": ("text_alignment", "crave_blip_fine_grained.yml", "VideoTextAlignmentModel"),
}

# Each trained branch checkpoint contains the backbone parameters. Restore them
# together with the heads after construction, avoiding a second pretrained load.
_PATCHES = {
    "models/__init__.py": [('from .network import CRAVEModel', '')],
    "models/tradition.py": [('convnext_3d_tiny(pretrained=True)', 'convnext_3d_tiny(pretrained=False)')],
    "models/fidelity.py": [('uniformerv2_b16(temporal_downsample=', 'uniformerv2_b16(pretrained=False, temporal_downsample=')],
    "models/backbone/StreamFlowT4.py": [
        ("        dic = {k[7:]: v for k, v in torch.load(ckpt)['model'].items()}\n        self.load_state_dict(dic, strict=True)", ""),
    ],
    "models/backbone/uniformer_backbone.py": [
        ("torch.zeros(N, C, T_down, H, W).cuda()", "x.new_zeros(N, C, T_down, H, W)"),
    ],
    "models/backbone/blip.py": [
        ("from blip_models.", "from ...blip_models."),
        ('import spacy\nimport pytextrank\nnlp = spacy.load("en_core_web_sm")\nnlp.add_pipe("textrank")', 'nlp = None'),
        ("med_config='BLIP_configs/med_config.json'", "med_config=os.path.join(os.path.dirname(__file__), 'BLIP_configs/med_config.json')"),
        ("BertTokenizer.from_pretrained('bert-base-uncased')", "BertTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)"),
        ('blip_feature_extractor(pretrained="ckpts/model_large.pth")', 'blip_feature_extractor()'),
    ],
    "preprocess.py": [
        ("import skvideo.io", ""),
        ('        ovideo = skvideo.io.vread', '        import skvideo.io\n        ovideo = skvideo.io.vread'),
        (').unsqueeze(0).cuda()', ').unsqueeze(0)'),
    ],
}


def _source_package(models_dir):
    """Apply device and asset-path adaptations to the checksummed release."""
    import hashlib

    archive = download_model_file(
        f"crave/source-{REVISION}.zip",
        f"https://codeload.github.com/littlespray/CRAVE/zip/{REVISION}", models_dir,
        sha256=_SOURCE_SHA,
    )
    adapter_id = hashlib.sha256(repr(_PATCHES).encode()).hexdigest()[:12]
    name = f"_ayase_crave_{REVISION[:12]}_{adapter_id}"
    root = Path(models_dir).resolve() / ".ayase" / "sources" / name
    with _SetupLock(root.with_suffix(".lock")):
        if not root.is_dir():
            with TemporaryDirectory(dir=root.parent) as temp, ZipFile(archive) as source:
                staged = Path(temp) / name
                staged.mkdir()
                for entry in source.infolist():
                    rel = Path(entry.filename).relative_to("CRAVE-" + REVISION)
                    if entry.is_dir() or rel.suffix not in {".py", ".json", ".yml"}:
                        continue
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError("Invalid CRAVE archive path")
                    dest = staged / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    code = source.read(entry).decode("utf8").replace("\r\n", "\n")
                    for original, replacement in _PATCHES.get(rel.as_posix(), ()):
                        if original not in code:
                            raise ValueError(f"Unexpected CRAVE source in {rel}")
                        code = code.replace(original, replacement)
                    dest.write_text(code, encoding="utf8")
                staged.rename(root)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / "__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return name, root


def load_branch(kind, weights, models_dir):
    import numpy as np
    import torch
    import yaml

    from ayase.config import download_hf_snapshot

    name, root = _source_package(models_dir)
    module_name, config_name, class_name = _BRANCHES[kind]
    module = importlib.import_module(f"{name}.models.{module_name}")
    if module_name == "text_alignment":
        blip = importlib.import_module(f"{name}.models.backbone.blip")
        blip.tokenizer_dir = download_hf_snapshot(
            "google-bert/bert-base-uncased", models_dir,
            revision="86b5e0934494bd15c9632b12f734a8a67f723594", allow_patterns=["vocab.txt", "config.json", "tokenizer_config.json"],
        )
        if kind == "local" and blip.nlp is None:
            import pytextrank  # registers the spaCy factory
            import spacy
            pipeline = download_hf_snapshot(
                "spacy/en_core_web_sm", models_dir,
                revision="8fb6f8155286360bf5486fe399e2738d1df7ded2", ignore_patterns=["*.whl", "*.md", ".gitattributes"],
            )
            blip.nlp = spacy.load(pipeline)
            blip.nlp.add_pipe("textrank")
    options = yaml.safe_load((root / "configs" / config_name).read_text(encoding="utf8"))
    model = getattr(module, class_name)(**options["model"]["args"])
    if module_name == "text_alignment":
        # These two experimental layers have no calls in Block.forward and no
        # weights in the release. Remove them before strict checkpoint loading.
        block = model.time_backbone.model.temporal_block
        del block.temporal_attn_1, block.temporal_attn_2
    # The authors stored NumPy validation statistics alongside the tensors.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    # Training-only layers can be present. Every inference tensor must match.
    model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True, assign=True)
    processor = importlib.import_module(name + ".preprocess").Processor(options["data"]["videoQA"]["args"])
    return model.eval(), processor


def predict_branch(kind, model, processor, path, caption, device):
    import torch

    inputs = processor.preprocess(str(path))
    views = {key: inputs[key].to(device) for key in processor.sample_types}
    args = (views,) if kind == "visual" else (views, caption)
    options = {"reduce_scores": True, "pooled": True}
    with torch.inference_mode():
        if torch.device(device).type == "cpu":
            return model(*args, **options).item()
        # Keep the CPU parameters backed by the checkpoint. Only the branch
        # being evaluated needs device memory, including its positional buffers.
        tensors = {
            key: value.to(device)
            for key, value in (*model.named_parameters(), *model.named_buffers())
        }
        return torch.func.functional_call(model, tensors, args, options).item()
