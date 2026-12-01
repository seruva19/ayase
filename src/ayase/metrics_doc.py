"""Generate METRICS.md from module metadata via PipelineModule.get_metadata().

Produces metric-centric tables grouped by QualityMetrics category, where each
row is a (metric, module) pair with direction, range, speed, GPU, backend,
source links, and description — all in one place.

Integrity issues (field collisions, orphans, static checks) are reported as
stderr warnings during generation, not included in the output.
"""

import ast
import inspect
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .pipeline import ModuleRegistry, PipelineModule, _metadata_tree, _metric_source_fields

# ── pip package mapping ─────────────────────────────────────────────────────
# Maps Python import names to pip install names
_IMPORT_TO_PIP = {
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "colour": "colour-science",
    "joblib": "joblib",
    "matplotlib": "matplotlib",
    "mpi4py": "mpi4py",
    "numba": "numba",
    "pypapi": "pypapi",
    "pyrtools": "pyrtools",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "skvideo": "scikit-video",
    "yaml": "PyYAML",
    "lpips": "lpips",
    "piq": "piq",
    "pyiqa": "pyiqa",
    "torch": "torch",
    "torchvision": "torchvision",
    "torchmetrics": "torchmetrics",
    "transformers": "transformers",
    "qwen_vl_utils": "qwen-vl-utils",
    "clip": "clip (openai)",
    "open_clip": "open-clip-torch",
    "decord": "decord",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "pystoi": "pystoi",
    "pesq": "pesq",
    "cpbd": "cpbd",
    "dreamsim": "dreamsim",
    "ssimulacra2": "ssimulacra2",
    "jxlpy": "jxlpy",
    "rembg": "rembg",
    "easyocr": "easyocr",
    "pytesseract": "pytesseract",
    "scenedetect": "scenedetect",
    "stlpips_pytorch": "stlpips-pytorch",
    "flip_evaluator": "flip-evaluator",
    "visqol": "visqol",
    "deepface": "deepface",
    "mediapipe": "mediapipe",
    "insightface": "insightface",
    "onnxruntime": "onnxruntime",
    "ptlflow": "ptlflow",
    "pywt": "PyWavelets",
    "xgboost": "xgboost",
}

_STDLIB_MODULES = {
    "os",
    "sys",
    "re",
    "json",
    "math",
    "logging",
    "pathlib",
    "typing",
    "collections",
    "functools",
    "itertools",
    "abc",
    "copy",
    "io",
    "tempfile",
    "subprocess",
    "shutil",
    "hashlib",
    "warnings",
    "time",
    "dataclasses",
    "enum",
    "contextlib",
    "textwrap",
    "statistics",
    "struct",
    "base64",
    "threading",
    "ast",
}

# ── VRAM estimate by model pattern ──────────────────────────────────────────
_VRAM_PATTERNS = {
    r"llava.*7b|llava-1\.5-7b": "~14 GB",
    r"llava.*13b": "~28 GB",
    r"clip-vit-large": "~1.5 GB",
    r"clip-vit-base|ViT-B": "~600 MB",
    r"videomae.*large": "~1.5 GB",
    r"videomae.*base": "~400 MB",
    r"dinov2[-_/ ]?giant|dino.*giant": "~4.5 GB",
    r"dino.*vitb|dinov2": "~400 MB",
    r"resnet|r3d_18|inception": "~200 MB",
    r"DOVER|dover": "~800 MB",
    r"q-align|q_align": "~14 GB",
    r"pickscore": "~2.5 GB",
    r"hpsv3": "~16 GB",
    r"videoscore2|VideoScore2": "~16 GB",
}


# ══════════════════════════════════════════════════════════════════════════════
# Source inspection helpers
# ══════════════════════════════════════════════════════════════════════════════


def _get_source(cls) -> str:
    if isinstance(cls, type) and issubclass(cls, PipelineModule):
        return cls._get_metadata_source()
    try:
        return inspect.getsource(cls)
    except (TypeError, OSError):
        return ""


def _looks_like_clip_variant(model_id: str) -> bool:
    """Return True for OpenAI CLIP variant names such as ViT-B/32 or RN50."""
    return model_id.startswith(("ViT-", "RN"))


def _get_group(name: str, input_type: str) -> str:
    if input_type.startswith("audio"):
        return "Audio Quality"
    if input_type == "batch":
        return "Distribution (batch)"
    kw_map = {
        "Motion & Temporal": (
            "motion",
            "temporal",
            "flicker",
            "flow",
            "subject_consist",
            "background_consist",
            "scene_detect",
            "jump_cut",
            "playback",
            "camera_jitter",
            "camera_motion",
            "flow_coherence",
            "object_permanence",
            "stabilized",
            "warping",
            "raft_motion",
            "ptlflow",
            "judder",
            "vfr",
        ),
        "Video Quality Assessment": (
            "dover",
            "fast_vqa",
            "mdtvsfa",
            "svr60_vq",
            "resnet_svr_vq",
            "c3dvqa",
            "cover",
            "finevq_raw",
            "kvq",
            "rqvqa",
            "funque",
            "mscn_entropy",
            "hdr_subband_flicker_score",
            "cgvqm",
            "gabor_flow_vq",
        ),
        "Video Generation": (
            "videoscore",
            "videoscore2",
            "video_reward",
            "aigv",
            "chronomagic",
            "t2v_comp",
            "video_type",
            "video_memor",
            "t2v_generic_score",
        ),
        "Audio-Visual": ("av_sync", "audio_visual"),
        "Full-Reference & Distribution": (
            "vmaf",
            "ssimulacra",
            "butteraugli",
            "flip",
            "psnr",
            "ssim",
            "ciede",
            "pieapp",
            "cw_ssim",
            "nlpd",
            "ahiq",
            "topiq_fr",
            "dreamsim",
            "dmm",
            "wadiqam_fr",
            "ssimc",
            "xpsnr",
            "hdr_vdp",
            "delta_ictcp",
            "ckdn",
            "deepwsd",
            "strred",
            "flolpips",
            "stlpips_selfdist",
            "vif",
            "fvd",
            "fvmd",
            "kvd",
            "mad",
        ),
        "HDR & Color": ("hdr_", "pu_metric", "tonal"),
        "Safety & Content": ("nsfw", "harmful", "deepfake", "watermark", "bias"),
        "Text & Semantic": (
            "semantic",
            "caption",
            "clip_temp",
            "clip_iqa",
            "sd_reference",
            "ocr",
            "vqa_score",
            "tifa",
            "nemo",
            "text_",
            "video_text",
            "ram_tag",
            "promptiqa",
        ),
        "Codec & Technical": ("codec", "compression", "letterbox"),
    }
    for group, keywords in kw_map.items():
        if any(kw in name for kw in keywords):
            return group
    if "face" in name or "identity" in name:
        return "Face & Identity"
    if "depth" in name:
        return "Depth"
    if "i2v" in name:
        return "Image-to-Video Reference"
    return "No-Reference Quality"


def _detect_backends(source: str) -> List[str]:
    backends = []
    patterns = {
        "pyiqa": r"pyiqa\.create_metric",
        "piq": r"import piq|from piq",
        "ffmpeg": r'["\']ffmpeg["\']|subprocess.*ffmpeg',
        "torch": r"import torch|\bshared_hf_clip_resource\(",
        "transformers": r"from transformers|\bshared_hf_clip_resource\(",
        "opencv": r"import cv2",
        "torchvision": r"from torchvision",
        "torchmetrics": r"from torchmetrics",
    }
    for name, pattern in patterns.items():
        if re.search(pattern, source):
            backends.append(name)
    return backends


def _detect_tiered(source: str) -> bool:
    return source.count("self._backend") >= 2


def _detect_fallback_chain(source: str) -> List[str]:
    """Extract tiered fallback chain from backend assignment patterns."""
    chain = []
    for m in re.finditer(r'self\._backend\s*=\s*["\'](\w+)["\']', source):
        label = m.group(1)
        if label not in chain:
            chain.append(label)
    return chain


def _detect_packages(source: str) -> List[str]:
    """Extract third-party pip packages from import statements."""
    pkgs: Set[str] = set()
    for m in re.finditer(r"^\s*(?:from|import)\s+([\w.]+)", source, re.MULTILINE):
        top = m.group(1).split(".")[0]
        # A relative import (``from .sibling import x``) yields an empty top-level
        # name. It is internal by definition, so it names no pip package.
        if not top or top in _STDLIB_MODULES or top.startswith("ayase"):
            continue
        pip_name = _IMPORT_TO_PIP.get(top, top)
        pkgs.add(pip_name)
    if re.search(r"\bshared_hf_clip_resource\(", source):
        pkgs.update(("torch", "transformers"))
    # Remove numpy (always available)
    pkgs.discard("numpy")
    return sorted(pkgs)


def _detect_gpu(source: str) -> bool:
    """Detect CUDA references; a generic tensor device is not evidence of GPU use."""
    for node in ast.walk(_metadata_tree(source)):
        if isinstance(node, ast.Attribute) and node.attr == "cuda":
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "cuda" or node.value.startswith("cuda:"):
                return True
    return False


def _detect_speed_tier(source: str, backends: List[str]) -> str:
    if any(kw in source for kw in ("llava", "q_align", "Q-Align", "LLM", "CausalLM", "Vision2Seq")):
        return "slow"
    if any(b in backends for b in ("pyiqa", "transformers", "torchvision")):
        return "medium"
    if "torch" in backends:
        return "medium"
    return "fast"


def _detect_hf_models(source: str, cls: type = None) -> List[str]:
    """Use the model catalog's loader analysis and explicit HF declarations."""
    # Local import: models_doc also uses shared formatting helpers from this file.
    from .models_doc import _extract_hf_models, _get_model_analysis_source

    if cls is not None:
        source = _get_model_analysis_source(cls) or source
    models = _extract_hf_models(source, getattr(cls, "default_config", None))
    for model in getattr(cls, "models", None) or []:
        candidate = model.get("id")
        if model.get("type") == "huggingface" and candidate and candidate not in models:
            models.append(candidate)
    return models[:3]


_NON_HF_ID_OWNERS = {
    "application",
    "audio",
    "clip",
    "ffmpeg",
    "image",
    "models",
    "multipart",
    "open_clip",
    "pyiqa",
    "song_eval",
    "text",
    "torchvision",
    "video",
}

_NON_HF_REPO_SUFFIXES = {
    ".bin",
    ".json",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".txt",
    ".yaml",
    ".yml",
}


def _is_likely_hf_model_id(candidate: str) -> bool:
    if (
        not candidate
        or "/" not in candidate
        or candidate.count("/") != 1
        or ":" in candidate
        or candidate.startswith(("http", "/", "\\"))
        or _looks_like_clip_variant(candidate)
        or any(x in candidate for x in ("path", "file", "dir", "main/"))
    ):
        return False

    owner, repo = candidate.split("/", 1)
    # Real HF org/repo names are at least two chars each; single-char segments
    # are false positives from prose like "n/a" or "either/or".
    if len(owner) < 2 or len(repo) < 2:
        return False
    if owner.lower() in _NON_HF_ID_OWNERS:
        return False
    if Path(repo).suffix.lower() in _NON_HF_REPO_SUFFIXES:
        return False
    return True


def _estimate_vram(source: str) -> Optional[str]:
    for pattern, estimate in _VRAM_PATTERNS.items():
        if re.search(pattern, source, re.IGNORECASE):
            return estimate
    return None


def _detect_paper(cls) -> Optional[str]:
    """Extract paper citation from docstring."""
    doc = cls.__doc__ or ""
    # Look for common citation patterns
    for m in re.finditer(
        r"(?:References?:?\s*[-–]\s*)?(\w[\w\s&]+?et al\.?\s*\(\d{4}\)[^)\n]*)", doc
    ):
        return m.group(1).strip()
    for m in re.finditer(
        r"((?:CVPR|ICCV|ECCV|NeurIPS|ICML|ICLR|AAAI|WACV|TIP|TPAMI)\s*\d{4})", doc
    ):
        return m.group(1)
    return None


def _detect_fields_read(source: str) -> Set[str]:
    """Find QualityMetrics fields that a module reads (dependencies)."""
    reads, _, _ = _metric_source_fields(source)
    return reads - {"__class__", "model_dump", "non_null_metrics"}


def _detect_fields_written(source: str) -> Set[str]:
    """Find observed writes and literal dynamic-setter field declarations."""
    _, writes, _ = _metric_source_fields(source)
    for node in ast.walk(_metadata_tree(source)):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            if name in {"metric_field", "metric_field_name"}:
                writes.add(value.value)
    return writes


def _detect_dataset_fields_written(source: str) -> Set[str]:
    """Find DatasetStats fields written through pipeline.add_dataset_metric()."""
    return _metric_source_fields(source)[2]


def _module_owned_qm_fields(cls) -> Set[str]:
    """Return the QualityMetrics metric fields a module *owns*.

    Ownership = the union of its ``metric_groups`` keys, its ``metric_info``
    keys, and every ``quality_metrics.FIELD =`` / ``qm.FIELD =`` assignment in
    its source. Used to decide which fields belong exclusively to requires_external_backend
    modules (and are therefore excluded from the documented metric count).
    """
    from .models import QualityMetrics

    qm_fields = set(QualityMetrics.model_fields)
    owned: Set[str] = set()
    owned |= set(getattr(cls, "metric_groups", None) or {})
    owned |= set(getattr(cls, "metric_info", None) or {})
    owned |= _detect_fields_written(_get_source(cls))
    return owned & qm_fields


def compute_external_backend_partition(module_names: Iterable[str]) -> Tuple[Set[str], Set[str]]:
    """Partition modules/fields into delivered vs resolved unimplemented status.

    Returns ``(external_backend_modules, external_only_fields)`` where:

    - ``external_backend_modules`` — names whose resolved readiness is
      ``unimplemented`` among *module_names*.
    - ``external_only_fields`` — QualityMetrics metric fields whose EVERY
      owning provider resolves that field to ``unimplemented``, including
      unavailable outputs of partial modules. These are excluded from the
      documented metric count and moved to the external/unimplemented section.

    Fields with no owner at all (schema orphans) are NOT reported here; they
    stay counted the way they always were.
    """
    external_backend_modules: Set[str] = set()
    field_owners: Dict[str, Set[str]] = defaultdict(set)
    delivered_fields: Set[str] = set()
    for name in module_names:
        cls = ModuleRegistry.get_module(name)
        if cls is None:
            continue
        is_prov = cls.resolved_implementation_status() == "unimplemented"
        if is_prov:
            external_backend_modules.add(name)
        for field in _module_owned_qm_fields(cls):
            field_owners[field].add(name)
            if cls.resolved_metric_status(field) != "unimplemented":
                delivered_fields.add(field)
    external_only_fields = {
        field for field, owners in field_owners.items() if owners and field not in delivered_fields
    }
    return external_backend_modules, external_only_fields


_UTILITY_MODULES = {
    "embedding",
    "dedup",
    "diversity_selection",
    "knowledge_graph",
    "asr_transcribe",
}

# ── Metric category display names and ordering ────────────────────────────
_CATEGORY_DISPLAY = {
    "nr_quality": "No-Reference Quality",
    "fr_quality": "Full-Reference Quality",
    "alignment": "Text-Video Alignment",
    "temporal": "Temporal Consistency",
    "motion": "Motion & Dynamics",
    "pose": "Pose & Gesture",
    "basic": "Basic Visual Quality",
    "aesthetic": "Aesthetics",
    "audio": "Audio Quality",
    "face": "Face & Identity",
    "scene": "Scene & Content",
    "distribution": "Distribution & Generation",
    "hdr": "HDR & Color",
    "codec": "Codec & Technical",
    "spatial": "Depth & Spatial",
    "production": "Production Quality",
    "text": "OCR & Text",
    "safety": "Safety & Ethics",
    "i2v": "Image-to-Video Reference",
    "meta": "Meta & Curation",
}
_CATEGORY_ORDER = list(_CATEGORY_DISPLAY.keys())


def _get_module_file_link(cls: type) -> str:
    """Get relative path to module source file for repo linking."""
    try:
        fpath = Path(inspect.getfile(cls))
        # Walk up to find src/ayase/modules/...
        parts = fpath.parts
        try:
            src_idx = parts.index("src")
            return "/".join(parts[src_idx:])
        except ValueError:
            return fpath.name
    except (TypeError, OSError):
        return ""


def _detect_source_links(source: str, cls: type) -> str:
    """Extract source links (paper, GitHub, HF) as compact markdown."""
    links = []
    # arXiv
    for m in re.finditer(r"(https?://arxiv\.org/abs/[\w.]+)", source):
        links.append(f'<a href="{m.group(1)}" target="_blank">arXiv</a>')
        break
    # GitHub
    for m in re.finditer(r"(https?://github\.com/[\w-]+/[\w.-]+)", source):
        links.append(f'<a href="{m.group(1)}" target="_blank">GitHub</a>')
        break
    # HuggingFace
    models = _detect_hf_models(source, cls)
    if models:
        candidate = models[0]
        declared_url = next(
            (
                model["url"]
                for model in (getattr(cls, "models", None) or [])
                if model.get("type") == "huggingface"
                and model.get("id") == candidate
                and model.get("url")
            ),
            f"https://huggingface.co/{candidate}",
        )
        links.append(f'<a href="{declared_url}" target="_blank">HF</a>')
    # Paper citation from docstring
    if not links:
        doc = cls.__doc__ or ""
        for m_p in re.finditer(
            r"((?:CVPR|ICCV|ECCV|NeurIPS|ICML|ICLR|AAAI|WACV|TIP|TPAMI)\s*\d{4})", doc
        ):
            links.append(m_p.group(1))
            break
    return " · ".join(links) if links else "—"


def _static_checks(source: str, meta: Dict, cls: type = None) -> List[str]:
    warnings = []
    # For compat alias subclasses, include parent source in checks
    full_source = source
    if cls is not None and len(source) < 300:
        for base in cls.__mro__[1:]:
            if base.__module__.startswith("ayase."):
                try:
                    full_source = source + "\n" + inspect.getsource(base)
                    break
                except (TypeError, OSError):
                    pass

    # Skip checks for known utility modules (no quality_metrics by design)
    if meta.get("name") in _UTILITY_MODULES:
        return warnings

    if "def on_mount(" in full_source and "def setup(" not in full_source:
        if "super().on_mount()" not in full_source:
            warnings.append("uses `on_mount()` instead of `setup()`")
    # Caption and media-metadata updates are useful non-metric outputs too.
    from .models import Sample

    sample_fields = set(Sample.model_fields) - {"quality_metrics", "validation_issues"}
    updates_sample = any(
        isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id == "sample"
        and node.attr in sample_fields
        for node in ast.walk(_metadata_tree(full_source))
    )
    # A module "produces output" if it has output_fields, validation_issues,
    # metric_field, add_dataset_metric, or is a batch/dataset-level module.
    has_output = (
        meta["output_fields"]
        or updates_sample
        or meta.get("dataset_output_fields")
        or "validation_issues" in full_source
        or re.search(r'metric_field(?:_name)?\s*=\s*["\']', full_source)
        or "add_dataset_metric" in full_source
        or "BatchMetricModule" in full_source
    )
    if not has_output:
        warnings.append("no output fields and no validation issues")
    # Check that modules declaring output_fields actually write them
    writes_metrics = (
        "quality_metrics" in full_source
        or re.search(r'metric_field(?:_name)?\s*=\s*["\']', full_source)
        or re.search(r"\bqm\s*=\s*\w*\.?quality_metrics", full_source)
    )
    # A module may intentionally declare ownership of a metric (via
    # metric_groups/metric_info) while writing nothing because its real backend
    # is unavailable — the no-heuristic policy. Only warn when the module has
    # neither a write nor an honest unavailability marker (a likely mistake).
    declares_ownership = bool(
        getattr(cls, "metric_groups", None) or getattr(cls, "metric_info", None)
    )
    honestly_unavailable = (
        '_backend = "unavailable"' in full_source or "_ml_available = False" in full_source
    )
    if (
        meta["output_fields"]
        and not writes_metrics
        and not (declares_ownership and honestly_unavailable)
    ):
        warnings.append("declares output fields but never assigns quality_metrics")
    return warnings


# ── Chart helpers ───────────────────────────────────────────────────────────


def _generate_charts(
    cat_items: List[Tuple[str, Dict]],
    input_counts: "Counter",
    speed_counts: "Counter",
    all_backends: "Counter",
    output_dir: Path,
    all_packages: Optional["Counter"] = None,
    metrics_per_cat: Optional[Dict[str, int]] = None,
) -> Dict[str, str]:
    """Generate PNG charts using seaborn/matplotlib.

    Returns dict of chart_name -> relative path to PNG file.
    """
    paths: Dict[str, str] = {}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        output_dir.mkdir(parents=True, exist_ok=True)
        _colors = [
            "#6C5CE7",
            "#00B894",
            "#FD79A8",
            "#0984E3",
            "#FDCB6E",
            "#E17055",
            "#00CEC9",
            "#636E72",
            "#A29BFE",
            "#FAB1A0",
            "#55EFC4",
            "#DFE6E9",
            "#74B9FF",
        ]

        _W = 5  # uniform width for all charts (paired 2-per-row)

        def _save_bar(items, fname, palette=None):
            sns.set_theme(style="whitegrid", font_scale=0.9)
            labels = [label for label, _ in items]
            values = [value for _, value in items]
            cols = (palette or _colors)[: len(items)]
            fig, ax = plt.subplots(figsize=(_W, max(2.5, len(items) * 0.32)))
            bars = ax.barh(
                labels[::-1], values[::-1], color=cols[::-1], height=0.65, edgecolor="none"
            )
            ax.bar_label(bars, padding=4, fontsize=9, color="#333")
            ax.set_xlim(0, max(values) * 1.12)
            ax.xaxis.set_visible(False)
            for spine in ("top", "right", "bottom"):
                ax.spines[spine].set_visible(False)
            ax.grid(axis="x", alpha=0.3)
            ax.grid(axis="y", visible=False)
            plt.tight_layout()
            p = output_dir / fname
            plt.savefig(str(p), dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            return f"docs/{p.name}"

        def _save_pie(items, fname, colors=None):
            sns.set_theme(style="white", font_scale=0.85)
            labels = [label for label, _ in items]
            values = [value for _, value in items]
            palette = colors or sns.color_palette("husl", len(items))
            fig, ax = plt.subplots(figsize=(_W, _W * 0.6))
            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels,
                autopct="%1.0f%%",
                colors=palette,
                wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
                textprops=dict(fontsize=10),
                pctdistance=0.75,
                startangle=90,
            )
            for t in autotexts:
                t.set_fontsize(9)
            plt.tight_layout()
            p = output_dir / fname
            plt.savefig(str(p), dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            return f"docs/{p.name}"

        # 1. Modules by category
        paths["categories"] = _save_bar(
            [(g, s["modules"]) for g, s in cat_items], "chart_categories.png"
        )

        # 2. Input types
        paths["input_types"] = _save_bar(input_counts.most_common(), "chart_input_types.png")

        # 3. Speed tiers
        tier_map = {
            "fast": "Fast (estimated)",
            "medium": "Medium (estimated)",
            "slow": "Slow (estimated)",
        }
        tier_colors = {"fast": "#00B894", "medium": "#FDCB6E", "slow": "#E17055"}
        s_items = speed_counts.most_common()
        paths["speed"] = _save_bar(
            [(tier_map.get(t, t), c) for t, c in s_items],
            "chart_speed.png",
            palette=[tier_colors.get(t, "#74B9FF") for t, _ in s_items],
        )

        # 4. Backend usage
        paths["backends"] = _save_bar(
            all_backends.most_common(10), "chart_backends.png", palette=["#74B9FF"] * 10
        )

        # 5. Top packages
        if all_packages:
            paths["packages"] = _save_bar(
                all_packages.most_common(12), "chart_packages.png", palette=["#A29BFE"] * 12
            )

        # 6. Metrics per category
        if metrics_per_cat:
            mc_items = sorted(metrics_per_cat.items(), key=lambda x: -x[1])
            mc_display = [(_CATEGORY_DISPLAY.get(k, k), v) for k, v in mc_items]
            paths["metrics_per_cat"] = _save_bar(
                mc_display, "chart_metrics_per_cat.png", palette=["#00B894"] * len(mc_items)
            )

    except ImportError as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Chart generation skipped: matplotlib/seaborn not installed (%s). "
            "Install with `pip install matplotlib seaborn` to embed charts.",
            exc,
        )
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(f"Chart generation failed: {exc}")

    return paths


def _collect_test_coverage(module_names: Iterable[str]) -> Dict[str, List[str]]:
    """Map module names to repository test files that reference them.

    This is deterministic and does not execute pytest, so METRICS.md can always
    include test coverage links even when regenerated with ``--no-tests``.
    """
    project_root = Path(__file__).parent.parent.parent
    tests_root = project_root / "tests"
    coverage: Dict[str, Set[str]] = {name: set() for name in module_names}
    if not tests_root.exists():
        return {}

    module_names_set = set(module_names)
    for test_path in tests_root.rglob("test_*.py"):
        rel = test_path.relative_to(project_root).as_posix()
        stem = test_path.stem
        if stem.startswith("test_"):
            stem_name = stem[5:]
            if stem_name in module_names_set:
                coverage[stem_name].add(rel)

        try:
            text = test_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for m in re.finditer(r"ayase\.modules\.([a-zA-Z0-9_]+)", text):
            mod_name = m.group(1)
            if mod_name in module_names_set:
                coverage[mod_name].add(rel)

        # Fallback for tests that assert registry names without importing the
        # exact module path. Require quoted names to keep false positives low.
        for mod_name in module_names_set:
            if f'"{mod_name}"' in text or f"'{mod_name}'" in text:
                coverage[mod_name].add(rel)

    return {name: sorted(paths) for name, paths in coverage.items() if paths}


def _collect_test_status(run_tests: bool = True) -> Dict[str, Dict[str, bool]]:
    """Collect test pass/fail status for modules by running pytest in light mode.

    Args:
        run_tests: If True, actually run pytest. If False, return empty dict.

    Returns dict: module_name -> {"light": True/False}
    """
    if not run_tests:
        return {}

    import subprocess

    result: Dict[str, Dict[str, bool]] = {}
    project_root = str(Path(__file__).parent.parent.parent)

    try:
        # Run per-module basics tests (ultra-fast, ~1s for all 312)
        import os as _os

        env = {**_os.environ, "AYASE_TEST_MODE": "1"}
        proc = subprocess.run(
            [
                "python",
                "-m",
                "pytest",
                "tests/modules/per_module/",
                "-k",
                "basics",
                "--tb=no",
                "--no-header",
                "-v",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=project_root,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        for line in proc.stdout.splitlines():
            if "PASSED" not in line and "FAILED" not in line:
                continue
            # Format: tests/modules/test_x.py::test_name PASSED  [ 10%]
            passed = " PASSED" in line

            # Extract test function name from path::test_name
            if "::" not in line:
                continue
            test_func = line.split("::")[1].split()[0]  # get "test_name" before PASSED/FAILED

            # Strip test_ prefix
            if not test_func.startswith("test_"):
                continue
            name = test_func[5:]  # remove "test_"

            # Strip known suffixes to get module name
            suffixes = [
                "_basics",
                "_image",
                "_video",
                "_no_reference",
                "_with_reference",
                "_no_metadata",
                "_with_metadata",
                "_image_skipped",
                "_is_batch",
                "_extract",
                "_fields_exist",
                "_fields",
                "_no_pointcloud",
                "_config",
            ]
            mod_name = name
            for suffix in sorted(suffixes, key=len, reverse=True):
                if name.endswith(suffix):
                    mod_name = name[: -len(suffix)]
                    break

            if not mod_name:
                continue

            if mod_name not in result:
                result[mod_name] = {"light": True}
            if not passed:
                result[mod_name]["light"] = False

    except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as exc:
        import logging

        logging.getLogger(__name__).debug(f"Test collection failed: {exc}")

    return result


def _format_test_status(module_name: str, test_results: Dict) -> str:
    """Format test status as emoji checkmarks.

    Icons: ✅ = pass, ❌ = fail, ⏳ = not run yet
    Two columns: light (heuristic) | full (ML models)
    """
    if module_name not in test_results:
        return "\u2014"
    info = test_results[module_name]
    light = "\u2705" if info.get("light") else "\u274c"
    full = "\u2705" if info.get("full") else "\u23f3"  # hourglass = not run
    return f"{light}{full}"


def _format_test_coverage(
    module_name: str,
    test_coverage: Dict[str, List[str]],
    test_results: Dict,
) -> str:
    """Format deterministic test coverage links plus optional live status."""
    paths = test_coverage.get(module_name, [])
    if paths:
        links = []
        for path in paths[:3]:
            label = Path(path).name
            links.append(f"[`{label}`]({path})")
        if len(paths) > 3:
            links.append(f"+{len(paths) - 3} more")
        coverage = "covered by " + ", ".join(links)
    else:
        coverage = "no dedicated test reference found"

    status = _format_test_status(module_name, test_results)
    if status != "\u2014":
        return f"{coverage} · live: {status}"
    return coverage


# ══════════════════════════════════════════════════════════════════════════════
# QualityMetrics introspection
# ══════════════════════════════════════════════════════════════════════════════


def _get_quality_metrics_fields() -> Dict[str, Dict]:
    """Extract all QualityMetrics fields with metadata and inline comments."""
    from .models import QualityMetrics

    fields_info = {}
    groups = QualityMetrics._FIELD_GROUPS
    if not isinstance(groups, dict):
        groups = getattr(groups, "default", {}) or {}

    # Extract inline comments from source (e.g. "blur_score: Optional[float] = None  # Laplacian variance")
    inline_comments: Dict[str, str] = {}
    try:
        src = inspect.getsource(QualityMetrics)
        for m in re.finditer(r"(\w+):\s*Optional\[.*?\]\s*=\s*None\s*#\s*(.*)", src):
            inline_comments[m.group(1)] = m.group(2).strip()
    except (TypeError, OSError):
        pass

    non_metric = getattr(QualityMetrics, "_NON_METRIC_FIELDS", frozenset())
    for name, field_info in QualityMetrics.model_fields.items():
        if name in non_metric:
            continue
        annotation = field_info.annotation
        type_str = "float"
        if annotation is not None:
            ann_str = str(annotation)
            if "int" in ann_str:
                type_str = "int"
            elif "str" in ann_str:
                type_str = "str"

        desc = field_info.description or ""
        group = groups.get(name, "other")
        comment = inline_comments.get(name, "")
        fields_info[name] = {
            "type": type_str,
            "group": group,
            "description": desc,
            "comment": comment,
        }

    return fields_info


def _get_dataset_stats_fields() -> Dict[str, Dict]:
    """Extract DatasetStats fields with type metadata and inline comments."""
    from .models import DatasetStats

    fields_info = {}
    inline_comments: Dict[str, str] = {}
    try:
        src = inspect.getsource(DatasetStats)
        for m in re.finditer(r"(\w+):\s*Optional\[.*?\]\s*=\s*None\s*#\s*(.*)", src):
            inline_comments[m.group(1)] = m.group(2).strip()
    except (TypeError, OSError):
        pass

    for name, field_info in DatasetStats.model_fields.items():
        if name == "metric_provenance":
            continue  # bookkeeping, not a metric
        annotation = field_info.annotation
        type_str = "object"
        if annotation is not None:
            ann_str = str(annotation)
            if "int" in ann_str:
                type_str = "int"
            elif "float" in ann_str:
                type_str = "float"
            elif "str" in ann_str:
                type_str = "str"
            elif "Dict" in ann_str or "dict" in ann_str:
                type_str = "dict"
            elif "List" in ann_str or "list" in ann_str:
                type_str = "list"

        fields_info[name] = {
            "type": type_str,
            "description": field_info.description or "",
            "comment": inline_comments.get(name, ""),
        }

    return fields_info


def _get_score_direction(field_name: str, desc: str) -> str:
    """Determine score direction from field name and description."""
    desc_lower = (desc or "").lower()
    name_lower = field_name.lower()
    # Explicit markers
    if re.search(r"\blower\s*=\s*worse\b", desc_lower):
        return "↑ higher=better"
    if re.search(r"\bhigher\s*=\s*worse\b", desc_lower):
        return "↓ lower=better"
    if re.search(r"\blower\s*=\s*better\b", desc_lower):
        return "↓ lower=better"
    if re.search(r"\bhigher\s*=\s*better\b", desc_lower):
        return "↑ higher=better"
    # Common patterns
    if any(kw in name_lower for kw in ("error", "distortion", "distance", "loss", "jitter")):
        return "↓ lower=better"
    if any(kw in desc_lower for kw in ("lower", "error", "distortion", "distance")):
        return "↓ lower=better"
    if any(
        kw in name_lower for kw in ("score", "quality", "consistency", "fidelity", "similarity")
    ):
        return "↑ higher=better"
    return "—"


# ══════════════════════════════════════════════════════════════════════════════
# Main generator
# ══════════════════════════════════════════════════════════════════════════════


def generate_metrics_doc(run_tests: bool = True, include_plugins: bool = False) -> str:
    """Generate METRICS.md content with charts, test status, and version header.

    Args:
        run_tests: If True, run pytest to collect test pass/fail status
                   for each module. Adds checkmark emojis to module tables.
        include_plugins: If True, include plugin/test modules currently
                         registered in addition to packaged ayase modules.
    """
    ModuleRegistry.discover_modules()
    all_modules = ModuleRegistry.list_modules(packaged_only=not include_plugins)
    # External-backend modules (no turnkey real backend) are excluded from the
    # delivered/documented set and rendered separately in an External backend required
    # section. ``external_only_fields`` are metric fields owned exclusively
    # by requires_external_backend modules — excluded from the headline metric count.
    external_backend_modules, external_only_fields = compute_external_backend_partition(all_modules)
    delivered_modules = [n for n in all_modules if n not in external_backend_modules]
    qm_fields = _get_quality_metrics_fields()
    ds_fields = _get_dataset_stats_fields()
    # Metric fields that belong to the delivered set (used for headline counts).
    delivered_qm_fields = {fn for fn in qm_fields if fn not in external_only_fields}

    # ── Collect module data ──────────────────────────────────────────────
    results: List[Dict] = []
    all_backends: Counter = Counter()
    all_warnings: List[Tuple[str, List[str]]] = []
    all_packages: Counter = Counter()
    field_writers: Dict[str, List[str]] = defaultdict(list)  # field → [module names]
    field_readers: Dict[str, List[str]] = defaultdict(list)  # field → [module names]
    dataset_field_writers: Dict[str, List[str]] = defaultdict(list)
    speed_counts: Counter = Counter()
    readiness_counts: Counter = Counter()
    gpu_count = 0

    for name in delivered_modules:
        cls = ModuleRegistry.get_module(name)
        if cls is None or cls.name == "unnamed_module":
            continue
        readiness_counts[cls.resolved_implementation_status()] += 1
        meta = cls.get_metadata()
        source = _get_source(cls)

        meta["group"] = _get_group(meta["name"], meta["input_type"])
        meta["backends"] = _detect_backends(source)
        meta["tiered"] = _detect_tiered(source)
        meta["fallback_chain"] = _detect_fallback_chain(source)
        meta["packages"] = _detect_packages(source)
        meta["gpu"] = _detect_gpu(source)
        meta["speed"] = _detect_speed_tier(source, meta["backends"])
        meta["hf_models"] = _detect_hf_models(source, cls)
        meta["vram"] = _estimate_vram(source)
        meta["paper"] = _detect_paper(cls)

        declared_metric_info = getattr(cls, "metric_info", None) or {}
        if declared_metric_info:
            enriched = {}
            for fname, desc in meta.get("output_fields", {}).items():
                enriched[fname] = declared_metric_info.get(fname, desc)
            for fname, desc in declared_metric_info.items():
                if fname in qm_fields and fname not in enriched:
                    enriched[fname] = desc
            meta["output_fields"] = enriched

            dataset_enriched = {}
            for fname, desc in meta.get("dataset_output_fields", {}).items():
                dataset_enriched[fname] = declared_metric_info.get(fname, desc)
            for fname, desc in declared_metric_info.items():
                if fname in ds_fields and fname not in dataset_enriched:
                    dataset_enriched[fname] = desc
            meta["dataset_output_fields"] = dataset_enriched

        # A module's ``metric_groups`` is an ownership declaration: it claims a
        # metric even when (being unavailable under the no-heuristic policy) it
        # currently writes no value. Document those fields too, describing them
        # from the model's own field comment, so METRICS.md stays complete and
        # revivable modules keep their schema slot.
        declared_groups = getattr(cls, "metric_groups", None) or {}
        if declared_groups:
            of = dict(meta.get("output_fields", {}))
            for fname in declared_groups:
                if fname in qm_fields and fname not in of:
                    info = qm_fields[fname]
                    of[fname] = info.get("comment") or info.get("description") or ""
            meta["output_fields"] = of
            dof = dict(meta.get("dataset_output_fields", {}))
            for fname in declared_groups:
                if fname in ds_fields and fname not in dof:
                    info = ds_fields[fname]
                    dof[fname] = info.get("comment") or info.get("description") or ""
            meta["dataset_output_fields"] = dof

        # A delivered module may expose reserved outputs whose backend is absent.
        # Keep those in metadata/catalogs, but not in delivered output statistics.
        for output_key in ("output_fields", "dataset_output_fields"):
            meta[output_key] = {
                field: description
                for field, description in meta.get(output_key, {}).items()
                if cls.resolved_metric_status(field) != "unimplemented"
            }

        for b in meta["backends"]:
            all_backends[b] += 1
        for pkg in meta["packages"]:
            all_packages[pkg] += 1
        speed_counts[meta["speed"]] += 1
        if meta["gpu"]:
            gpu_count += 1

        # Track field writes/reads
        written = _detect_fields_written(source)
        for f in written:
            if cls.resolved_metric_status(f) != "unimplemented":
                field_writers[f].append(name)
        dataset_written = set(
            meta.get("dataset_output_fields", {})
        ) | _detect_dataset_fields_written(source)
        for f in dataset_written:
            if f in ds_fields and cls.resolved_metric_status(f) != "unimplemented":
                dataset_field_writers[f].append(name)
        read = _detect_fields_read(source)
        for f in read:
            field_readers[f].append(name)

        warnings = _static_checks(source, meta, cls)
        if warnings:
            all_warnings.append((name, warnings))

        results.append(meta)

    results.sort(key=lambda x: (x["group"], x["name"]))

    # ── Compute stats ────────────────────────────────────────────────────
    total_modules = len(results)
    total_outputs = sum(
        len(r["output_fields"]) + len(r.get("dataset_output_fields", {})) for r in results
    )
    unique_outputs: Set[str] = set()
    for r in results:
        unique_outputs.update(r["output_fields"].keys())
        unique_outputs.update(r.get("dataset_output_fields", {}).keys())

    group_stats = defaultdict(lambda: {"modules": 0, "fields": 0})
    for r in results:
        group_stats[r["group"]]["modules"] += 1
        group_stats[r["group"]]["fields"] += len(r["output_fields"]) + len(
            r.get("dataset_output_fields", {})
        )

    input_counts: Counter = Counter()
    for r in results:
        it = r["input_type"]
        if "+ref" in it:
            input_counts["full-reference"] += 1
        elif "+cap" in it:
            input_counts["caption-required"] += 1
        elif it == "batch":
            input_counts["batch/dataset-level"] += 1
        elif "audio" in it:
            input_counts["audio"] += 1
        elif "vid" in it and "img" not in it:
            input_counts["video-only"] += 1
        else:
            input_counts["image+video"] += 1

    tiered_count = sum(1 for r in results if r["tiered"])

    written_fields = set(field_writers.keys())
    declared_output_fields = {
        field
        for result in results
        for field in result.get("output_fields", {})
        if field in qm_fields
    }
    all_qm_field_names = set(qm_fields.keys())
    # Fields owned only by requires_external_backend modules are intentionally undocumented in
    # the delivered body (they live in the External backend required section), so they are
    # NOT orphans — don't flag them as declared-but-never-written.
    orphaned = all_qm_field_names - written_fields - declared_output_fields - external_only_fields
    collisions = {f: writers for f, writers in field_writers.items() if len(writers) > 1}

    # Module dependencies (modules that read fields written by other modules)
    deps: List[Tuple[str, str, str]] = []  # (consumer, field, producer)
    for r in results:
        source = _get_source(ModuleRegistry.get_module(r["name"]))
        reads = _detect_fields_read(source)
        writes = _detect_fields_written(source)
        for field in reads - writes:  # reads a field it doesn't write
            if field in field_writers:
                for producer in field_writers[field]:
                    if producer != r["name"]:
                        deps.append((r["name"], field, producer))

    # ── Collect test coverage (always) and live status (optional) ─────────
    test_coverage = _collect_test_coverage(all_modules.keys())
    covered_modules = sum(1 for r in results if r["name"] in test_coverage)
    test_results = _collect_test_status(run_tests=run_tests)

    # ── Generate charts ──────────────────────────────────────────────────
    cat_items = sorted(group_stats.items(), key=lambda x: -x[1]["modules"])
    docs_dir = Path(__file__).parent.parent.parent / "docs"

    metrics_per_cat_count: Dict[str, int] = defaultdict(int)
    for field_name, info in qm_fields.items():
        if field_writers.get(field_name) or field_name in declared_output_fields:
            metrics_per_cat_count[info["group"]] += 1

    chart_paths = _generate_charts(
        cat_items,
        input_counts,
        speed_counts,
        all_backends,
        docs_dir,
        all_packages=all_packages,
        metrics_per_cat=dict(metrics_per_cat_count),
    )

    # ══════════════════════════════════════════════════════════════════════
    # BUILD DOCUMENT
    # ══════════════════════════════════════════════════════════════════════
    L = []  # output lines
    a = L.append  # shorthand

    # ── Header with version + date ────────────────────────────────────────
    from datetime import datetime

    try:
        from ayase import __version__
    except ImportError:
        __version__ = "dev"
    a("# Ayase Metrics Reference")
    a("")
    a(
        f"> **Version {__version__}** · Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} "
        f"· **{total_modules} modules** · **{len(delivered_qm_fields)} metrics**"
    )
    a(">")
    a("> `ayase modules docs -o METRICS.md` to regenerate")
    a(">")
    a(
        f"> Tests: **{covered_modules}/{total_modules} modules** have static test references · "
        "test references do not establish pretrained inference coverage"
    )
    a("")
    a("> [!NOTE]")
    a(
        "> Coverage links identify tests that reference each module. "
        "Test execution results are reported by the test runner."
    )

    # ── 1. Summary ─────────────────────────────────────────────────────
    # Count categories that will actually be rendered (metric sections + utility).
    rendered_cat_keys = {qm_fields[fn]["group"] for fn in field_writers if fn in qm_fields}
    has_dataset_outputs = bool(dataset_field_writers)
    no_output_count = sum(
        1 for r in results if not r["output_fields"] and not r.get("dataset_output_fields")
    )
    total_categories = (
        len(rendered_cat_keys) + (1 if has_dataset_outputs else 0) + (1 if no_output_count else 0)
    )

    a("")
    a("## Summary")
    a("")
    a(
        f"**{total_modules}** modules · **{len(unique_outputs)}** output fields "
        f"· **{len(delivered_qm_fields)}** metrics · **{tiered_count}** tiered "
        f"· **{gpu_count}** with GPU code detected · **{total_categories}** categories"
    )
    a("")
    a(
        f"Readiness: **{readiness_counts.get('implemented', 0)}** `implemented` "
        f"· **{readiness_counts.get('approximate', 0)}** `approximate` "
        f"· **{len(external_backend_modules)}** `unimplemented` "
        "(excluded from delivered counts above)"
    )
    a("")
    a(
        "Speed and memory values are source-based estimates, not benchmarks. GPU detection indicates code paths, not a GPU requirement. Imports and backend labels do not verify successful inference."
    )

    a("")
    a("## Provenance")
    a("")
    a("Classification applies to each output field, independently of backend availability.")
    a("")
    a("Readiness is a separate module-level classification:")
    a("")
    a(
        "- `implemented`: the declared backend and computation are wired, including complete Ayase-defined methods."
    )
    a(
        "- `approximate`: a material substitute or partial protocol is implemented; consult the readiness notes and field deviations."
    )
    a(
        "- `unimplemented`: no supported complete backend is available in a standard install; excluded from delivered counts. Inert implementations never mount. Existing expert adapters may try a real externally provided backend, as indicated in their entries."
    )
    a("")
    a(
        "Source review checks method fidelity and backend wiring. Its confidence describes static evidence, not successful inference with pretrained weights or numerical validation. Runtime requirements such as model downloads, reference inputs and API credentials still apply."
    )
    a("")
    a("| Class | Meaning |")
    a("|---|---|")
    a("| `published` | Implements the cited definition and protocol. |")
    a(
        "| `adapted` | Uses a published definition with the stated model, preprocessing, sampling or aggregation deviations. |"
    )
    a("| `own` | Ayase-defined quantity without a matching published definition. |")
    a("| `utility` | Metadata, coverage, detection or other non-quality output. |")
    a("")
    a(
        "Default selections allow `published` and `utility`; explicit module selection opts "
        "into `adapted` and `own`. A source citation does not establish numerical "
        "interchangeability. Protocol deviations and backend requirements are listed "
        "with each metric. Migration changes are documented in [MIGRATION.md](MIGRATION.md)."
    )

    # ── 2. Charts ─────────────────────────────────────────────────────
    chart_titles = {
        "categories": "Modules by Category",
        "input_types": "Input Types",
        "speed": "Speed Tiers",
        "backends": "Backend Usage",
        "packages": "Top Packages",
        "metrics_per_cat": "Metrics per Category",
    }
    chart_order = [
        k
        for k in ("categories", "input_types", "speed", "backends", "packages", "metrics_per_cat")
        if k in chart_paths
    ]
    for i in range(0, len(chart_order), 2):
        pair = chart_order[i : i + 2]
        if len(pair) == 2:
            t1, t2 = chart_titles[pair[0]], chart_titles[pair[1]]
            p1, p2 = chart_paths[pair[0]], chart_paths[pair[1]]
            a("")
            a('<table width="100%"><tr>')
            a(f'<td width="50%" valign="top"><h4>{t1}</h4><img src="{p1}" width="100%"/></td>')
            a(f'<td width="50%" valign="top"><h4>{t2}</h4><img src="{p2}" width="100%"/></td>')
            a("</tr></table>")
        else:
            a("")
            a(f"<h4>{chart_titles[pair[0]]}</h4>")
            a("")
            a(f"![]({chart_paths[pair[0]]})")

    # ── Integrity warnings (stderr only, not in output) ────────────────
    import sys

    # Filter out guarded collisions (writer checks `if field is None` before writing)
    real_collisions = {}
    for field, writers in collisions.items():
        unguarded = []
        for w in writers:
            w_cls = ModuleRegistry.get_module(w)
            if w_cls is None:
                unguarded.append(w)
                continue
            w_src = _get_source(w_cls)
            if f"{field} is None" not in w_src:
                unguarded.append(w)
        if len(unguarded) > 1:
            real_collisions[field] = unguarded
    if real_collisions:
        print(f"WARNING: {len(real_collisions)} field collision(s):", file=sys.stderr)
        for field, writers in sorted(real_collisions.items()):
            print(f"  {field}: {', '.join(writers)}", file=sys.stderr)
    real_orphans = {f for f in orphaned if qm_fields.get(f, {}).get("type") == "float"}
    if real_orphans:
        print(f"WARNING: {len(real_orphans)} orphaned QualityMetrics field(s):", file=sys.stderr)
        for f in sorted(real_orphans):
            print(f"  {f}", file=sys.stderr)
        a("")
        a("> [!WARNING]")
        a(
            f"> **{len(real_orphans)} orphaned QualityMetrics field(s)** — declared "
            "in `QualityMetrics` but never written by any module. Either wire a "
            "module to populate them or drop the field from the model:"
        )
        a(">")
        a("> " + ", ".join(f"`{f}`" for f in sorted(real_orphans)))

    if all_warnings:
        print(f"WARNING: {len(all_warnings)} module(s) with static health issues:", file=sys.stderr)
        for mod_name, warns in sorted(all_warnings):
            for w in warns:
                print(f"  {mod_name}: {w}", file=sys.stderr)

    # ══════════════════════════════════════════════════════════════════════
    # METRIC INFO PANELS (grouped by _FIELD_GROUPS category)
    # ══════════════════════════════════════════════════════════════════════

    mod_lookup: Dict[str, Dict] = {r["name"]: r for r in results}
    speed_badges = {"fast": "\u26a1", "medium": "\u23f1\ufe0f", "slow": "\U0001f40c"}

    # Pre-compute per-module: source links, file paths, packages
    mod_extra: Dict[str, Dict] = {}
    for name in all_modules:
        cls = ModuleRegistry.get_module(name)
        if cls is None:
            continue
        src = _get_source(cls)
        mod_extra[name] = {
            "source_links": _detect_source_links(src, cls),
            "file_path": _get_module_file_link(cls),
        }

    # Build field readers: which modules READ each field (dependencies)
    field_reader_names: Dict[str, List[str]] = defaultdict(list)
    for consumer, field, producer in deps:
        if consumer not in field_reader_names[field]:
            field_reader_names[field].append(consumer)

    # Fields any module claims via declaration (metric_groups/metric_info),
    # even without a runtime write — documented as owned-but-currently-None
    # under the no-heuristic policy so METRICS.md stays complete.
    field_declarers: Dict[str, list] = defaultdict(list)
    for r in results:
        for fname in r["output_fields"]:
            if fname in qm_fields and r["name"] not in field_declarers[fname]:
                field_declarers[fname].append(r["name"])

    # Group metrics by category
    metrics_by_cat: Dict[str, list] = defaultdict(list)
    for field_name in sorted(qm_fields.keys()):
        if field_name in external_only_fields:
            continue
        group = qm_fields[field_name]["group"]
        if field_writers.get(field_name) or field_declarers.get(field_name):
            metrics_by_cat[group].append(field_name)

    # ── Category navigation ─────────────────────────────────────────────
    a("")
    a('<a id="categories"></a>')
    a("")
    nav_parts = []
    for cat_key in _CATEGORY_ORDER:
        fields = metrics_by_cat.get(cat_key)
        if not fields:
            continue
        display = _CATEGORY_DISPLAY.get(cat_key, cat_key)
        # GitHub heading anchor: lowercase, spaces→hyphens, strip non-alnum except hyphens
        anchor = re.sub(r"[^a-z0-9 -]", "", display.lower()).replace(" ", "-")
        anchor = f"{anchor}-{len(fields)}-metrics"
        nav_parts.append(f"[{display}](#{anchor}) ({len(fields)})")
    dataset_field_count = len(dataset_field_writers)
    if dataset_field_count:
        nav_parts.append(
            f"[Dataset-Level Metrics](#dataset-level-metrics-{dataset_field_count}-fields) "
            f"({dataset_field_count})"
        )
    no_out_count = len(
        [r for r in results if not r["output_fields"] and not r.get("dataset_output_fields")]
    )
    if no_out_count:
        nav_parts.append(
            f"[Utility & Validation](#utility--validation-{no_out_count}-modules) ({no_out_count})"
        )
    a(" · ".join(nav_parts))
    a("")
    a("---")
    a("")

    for cat_key in list(_CATEGORY_ORDER) + ["other"]:
        fields = metrics_by_cat.get(cat_key)
        if not fields:
            continue
        display = _CATEGORY_DISPLAY.get(cat_key, "Other")
        a(f"## {display} ({len(fields)} metrics)")
        a("")

        for field_name in fields:
            # Fall back to declaring modules when no module writes the field at
            # runtime (real backend unavailable), so it still attributes an owner.
            writers = field_writers.get(field_name) or field_declarers.get(field_name, [])
            qm = qm_fields[field_name]
            field_comment = qm.get("comment", "")
            field_type = qm.get("type", "float")

            # Get output_fields description from first writer module
            out_desc = ""
            for r in results:
                if field_name in r["output_fields"]:
                    out_desc = r["output_fields"][field_name]
                    break

            direction = _get_score_direction(field_name, out_desc or field_comment)

            # Extract range, stripping direction keywords to avoid duplication
            range_str = ""
            range_src = out_desc or field_comment
            if range_src:
                range_match = re.search(
                    r"\(([^)]*(?:higher|lower|dB|MOS|0-\d+|\d+-\d+)[^)]*)\)", range_src
                )
                if range_match:
                    raw = range_match.group(1)
                    # Strip direction text to avoid "↑ higher=better · higher=better"
                    raw = re.sub(
                        r",?\s*(?:higher|lower)\s*=\s*(?:better|worse)",
                        "",
                        raw,
                    ).strip(" ,")
                    range_str = raw
                else:
                    # Try bare range like "0-10" or "1-5"
                    bare = re.search(r"(\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?)", range_src)
                    if bare:
                        range_str = bare.group(1)

            # Build tagline: field comment (or module desc) + direction + range
            tagline_parts = []
            if field_comment:
                tagline_parts.append(field_comment)
            if direction != "—":
                tagline_parts.append(direction)
            if range_str:
                tagline_parts.append(range_str)
            if field_type != "float":
                tagline_parts.append(f"type: {field_type}")
            tagline = " · ".join(tagline_parts)

            a(f"### `{field_name}` [↑](#categories)")
            if tagline:
                a(f"> {tagline}")
            a("")

            # Show which modules read this field
            readers = field_reader_names.get(field_name, [])
            if readers:
                reader_links = []
                for rn in sorted(readers):
                    rextra = mod_extra.get(rn, {})
                    rpath = rextra.get("file_path", "")
                    reader_links.append(f"[`{rn}`]({rpath})" if rpath else f"`{rn}`")
                a(f"Used by: {', '.join(reader_links)}")
                a("")

            # One info block per writer module
            for mod_name in sorted(writers):
                mod = mod_lookup.get(mod_name)
                if mod is None:
                    continue
                extra = mod_extra.get(mod_name, {})
                file_path = extra.get("file_path", "")
                source_links = extra.get("source_links", "—")
                chain = " → ".join(mod["fallback_chain"]) if mod["fallback_chain"] else ""
                badge = speed_badges.get(mod["speed"], "")
                test_coverage_text = _format_test_coverage(mod_name, test_coverage, test_results)
                pkgs = ", ".join(mod["packages"]) if mod["packages"] else ""
                vram = mod["vram"] or ""

                if file_path:
                    mod_link = f"[`{mod_name}`]({file_path})"
                else:
                    mod_link = f"`{mod_name}`"

                a(f"**{mod_link}** — {mod['description']}")
                a("")

                # Info as bullet list
                speed_str = f"{badge} {mod['speed']}"
                if mod["gpu"]:
                    speed_str += " · GPU code detected"
                a(f"- **Input**: {mod['input_type']} · **Estimated speed**: {speed_str}")
                readiness = mod.get("implementation_status", "implemented")
                readiness_notes = mod.get("implementation_notes", "")
                readiness_text = f"`{readiness}`"
                if readiness_notes:
                    readiness_text += f" — {readiness_notes}"
                a(f"- **Readiness**: {readiness_text}")
                a(
                    f"- **Field readiness**: `{mod.get('metric_status', {}).get(field_name, readiness)}`"
                )
                a(f"- **Review evidence**: {mod.get('implementation_review', 'unreviewed')}")
                if chain:
                    a(f"- **Backend**: {chain}")
                prov = (mod.get("provenance") or {}).get(field_name)
                if prov:
                    prov_parts = [f"`{prov}`"]
                    dev = (mod.get("deviations") or {}).get(field_name)
                    if dev:
                        prov_parts.append(dev)
                    cite = (mod.get("sources") or {}).get(field_name)
                    if cite:
                        prov_parts.append(f"source: {cite}")
                    a(f"- **Provenance**: {' — '.join(prov_parts)}")
                if pkgs:
                    a(f"- **Packages**: {pkgs}")
                if vram:
                    a(f"- **VRAM**: {vram}")
                if source_links != "—":
                    a(f"- **Source**: {source_links}")
                a(f"- **Tests**: {test_coverage_text}")

                cfg = mod.get("default_config", {})
                cfg_items = {
                    k: v
                    for k, v in cfg.items()
                    if k not in ("weights_path", "preferred_backend", "models_dir")
                    and v is not None
                }
                if cfg_items:
                    cfg_str = ", ".join(f"`{k}={v}`" for k, v in cfg_items.items())
                    a(f"- **Config**: {cfg_str}")
                a("")

        a("")

    # ── Dataset-level metrics (DatasetStats fields) ───────────────────
    if dataset_field_writers:
        a(f"## Dataset-Level Metrics ({len(dataset_field_writers)} fields)")
        a("")
        a(
            "Fields stored on `DatasetStats` via `pipeline.add_dataset_metric()` "
            "after batch/post-processing."
        )
        a("")

        for field_name in sorted(dataset_field_writers):
            ds = ds_fields.get(field_name, {})
            field_comment = ds.get("comment", "")
            field_type = ds.get("type", "object")
            tagline_parts = []
            if field_comment:
                tagline_parts.append(field_comment)
            direction = _get_score_direction(field_name, field_comment)
            if direction != "—":
                tagline_parts.append(direction)
            tagline_parts.append(f"type: {field_type}")
            tagline = " · ".join(tagline_parts)

            a(f"### `{field_name}` [↑](#categories)")
            if tagline:
                a(f"> {tagline}")
            a("")

            for mod_name in sorted(dataset_field_writers[field_name]):
                mod = mod_lookup.get(mod_name)
                if mod is None:
                    continue
                extra = mod_extra.get(mod_name, {})
                file_path = extra.get("file_path", "")
                mod_link = f"[`{mod_name}`]({file_path})" if file_path else f"`{mod_name}`"
                desc = mod.get("dataset_output_fields", {}).get(field_name, "")
                if not desc:
                    desc = mod["description"]
                badge = speed_badges.get(mod["speed"], "")
                speed_str = f"{badge} {mod['speed']}"
                if mod["gpu"]:
                    speed_str += " · GPU code detected"
                a(f"**{mod_link}** — {desc}")
                a("")
                a(f"- **Input**: {mod['input_type']} · **Estimated speed**: {speed_str}")
                readiness = mod.get("implementation_status", "implemented")
                readiness_notes = mod.get("implementation_notes", "")
                readiness_text = f"`{readiness}`"
                if readiness_notes:
                    readiness_text += f" — {readiness_notes}"
                a(f"- **Readiness**: {readiness_text}")
                a(f"- **Review evidence**: {mod.get('implementation_review', 'unreviewed')}")
                a(
                    f"- **Field readiness**: `{mod.get('metric_status', {}).get(field_name, readiness)}`"
                )
                prov = (mod.get("provenance") or {}).get(field_name)
                if prov:
                    prov_parts = [f"`{prov}`"]
                    dev = (mod.get("deviations") or {}).get(field_name)
                    if dev:
                        prov_parts.append(dev)
                    cite = (mod.get("sources") or {}).get(field_name)
                    if cite:
                        prov_parts.append(f"source: {cite}")
                    a(f"- **Provenance**: {' — '.join(prov_parts)}")
                test_coverage_text = _format_test_coverage(mod_name, test_coverage, test_results)
                a(f"- **Tests**: {test_coverage_text}")
                a("")

    # ── Utility & Validation Modules (no metric output) ───────────────
    no_output = [
        r for r in results if not r["output_fields"] and not r.get("dataset_output_fields")
    ]
    if no_output:
        a(f"## Utility & Validation ({len(no_output)} modules)")
        a("")
        a(
            "Modules that perform validation, embedding, deduplication, or dataset-level "
            "analysis without writing individual QualityMetrics fields."
        )
        a("")
        for r in sorted(no_output, key=lambda x: x["name"]):
            extra = mod_extra.get(r["name"], {})
            file_path = extra.get("file_path", "")
            mod_link = f"[`{r['name']}`]({file_path})" if file_path else f"`{r['name']}`"
            badge = speed_badges.get(r["speed"], "")
            items = [f"Input: {r['input_type']}", f"Estimated speed: {badge} {r['speed']}"]
            readiness = f"Readiness: `{r.get('implementation_status', 'implemented')}`"
            if r.get("implementation_notes"):
                readiness += f" — {r['implementation_notes']}"
            items.append(readiness)
            items.append(f"Review evidence: {r.get('implementation_review', 'unreviewed')}")
            if r["gpu"]:
                items.append("GPU code detected")
            items.append(f"Tests: {_format_test_coverage(r['name'], test_coverage, test_results)}")
            a(f"- **{mod_link}** — {r['description']} · {' · '.join(items)}")
        a("")

    # ── External backend required — pending real backend (requires_external_backend modules) ─────
    # These modules are registered placeholders or wrappers, but have no
    # turnkey real backend in a standard install (uninstallable dep, unreleased
    # weights, needs training/native build, or architecturally impossible).
    # They are EXCLUDED from every count above and produce no values today.
    if external_backend_modules:
        prov_sorted = sorted(external_backend_modules)
        a("---")
        a("")
        a(f"## External backend required — pending real backend ({len(prov_sorted)} modules)")
        a("")
        a(
            "These modules ship in the package and stay registered, but currently "
            "have **no turnkey real backend** in a standard `pip install ayase` + "
            "network environment (uninstallable dependency, unreleased weights, "
            "needs training or a native build, or architecturally impossible). "
            "They are **excluded from the module/metric/category counts above** and "
            "produce no values until a real backend is wired. The "
            f"**{len(external_only_fields)}** metric field(s) below stay in the "
            "`QualityMetrics` schema, reserved for that revival."
        )
        a("")
        for name in prov_sorted:
            cls = ModuleRegistry.get_module(name)
            if cls is None:
                continue
            extra = mod_extra.get(name, {})
            file_path = extra.get("file_path", "")
            mod_link = f"[`{name}`]({file_path})" if file_path else f"`{name}`"
            owned = sorted(_module_owned_qm_fields(cls) & external_only_fields)
            src = _get_source(cls)
            pkgs = _detect_packages(src)
            parts = [f"**{mod_link}** — {cls.description}"]
            readiness = cls.resolved_implementation_status()
            readiness_notes = str(getattr(cls, "implementation_notes", "") or "")
            readiness_text = f"Readiness: `{readiness}`"
            if readiness_notes:
                readiness_text += f" — {readiness_notes}"
            parts.append(readiness_text)
            parts.append(f"Review evidence: {cls.implementation_review}")
            if cls.supports_expert_backend:
                parts.append(
                    "Expert adapter: may try a real externally provided backend; standard-install readiness remains unimplemented"
                )
            if owned:
                parts.append("Metrics: " + ", ".join(f"`{f}`" for f in owned))
            else:
                parts.append("Metrics: — (dataset-level / none)")
            if pkgs:
                parts.append("Needs: " + ", ".join(pkgs))
            a(f"- " + " · ".join(parts))
            meta = cls.get_metadata()
            for field, classification in sorted(meta.get("provenance", {}).items()):
                details = [f"`{field}`: `{classification}`", "backend unavailable"]
                source = meta.get("sources", {}).get(field)
                deviation = meta.get("deviations", {}).get(field)
                if source:
                    details.append(f"source: {source}")
                if deviation:
                    details.append(deviation)
                a("  - " + " — ".join(details))
        a("")

    partial_unavailable = []
    for name in delivered_modules:
        cls = ModuleRegistry.get_module(name)
        if cls is None:
            continue
        for field in sorted(_module_owned_qm_fields(cls)):
            if cls.resolved_metric_status(field) == "unimplemented":
                partial_unavailable.append((name, field, cls))
    if partial_unavailable:
        a("## Unimplemented outputs in partial modules")
        a("")
        a(
            "These reserved fields are excluded from delivered metric counts; other outputs of their modules remain available."
        )
        a("")
        for name, field, cls in partial_unavailable:
            a(f"- `{field}` — **unimplemented**, module `{name}`: {cls.implementation_notes}")
        a("")

    return "\n".join(L)
