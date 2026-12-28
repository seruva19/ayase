"""Runtime acceleration helpers for Ayase pipelines.

The helpers in this module are intentionally optional and lightweight. They
avoid importing heavy ML packages until a caller asks for torch-specific
behavior, and they provide graceful fallbacks when a backend is unavailable.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

_CURRENT_PIPELINE: ContextVar[Optional[Any]] = ContextVar(
    "ayase_current_pipeline",
    default=None,
)
_MISSING = object()
_HFClipKey = Union[str, tuple[Any, ...]]


@contextmanager
def pipeline_context(pipeline: Any) -> Iterator[None]:
    """Make *pipeline* discoverable to utility functions for this call stack."""

    token = _CURRENT_PIPELINE.set(pipeline)
    try:
        yield
    finally:
        _CURRENT_PIPELINE.reset(token)


def current_pipeline() -> Optional[Any]:
    """Return the pipeline currently processing a sample, if any."""

    return _CURRENT_PIPELINE.get()


def readonly_view(frame: np.ndarray) -> np.ndarray:
    """Return a fresh, read-only view over *frame* without copying pixels.

    Each call yields a distinct ndarray object (so callers can hold several)
    while sharing the underlying buffer with the frame cache. The WRITEABLE
    flag is cleared, so an accidental in-place mutation raises instead of
    silently poisoning every module that shares the cached frame.
    """

    if not hasattr(frame, "view"):
        return frame
    view = frame.view()
    try:
        view.flags.writeable = False
    except (ValueError, AttributeError):
        pass
    return view


def clone_frames(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Return fresh read-only views of *frames* (no pixel copy).

    Historically this made defensive copies; it now returns zero-copy
    read-only views. Callers that need a writable array must copy explicitly
    (``frame.copy()``). This keeps the shared per-sample frame cache immutable.
    """

    return [readonly_view(frame) if hasattr(frame, "view") else frame for frame in frames]


def runtime_module_config(config: Optional[Any]) -> Dict[str, Any]:
    """Return global runtime config values injected into module configs."""

    if config is None or not getattr(config, "general", None):
        return {}

    general = config.general
    pipeline_cfg = getattr(config, "pipeline", None)
    return {
        "models_dir": str(general.models_dir),
        "assets_repo": general.assets_repo,
        "parallel_jobs": general.parallel_jobs,
        "device": general.device,
        "dtype": general.dtype,
        "amp_enabled": general.amp_enabled,
        "attention_backend": general.attention_backend,
        "cache_enabled": general.cache_enabled,
        "content_hash_keys": getattr(general, "content_hash_keys", False),
        "frame_cache_enabled": general.frame_cache_enabled,
        "prefetch_workers": general.prefetch_workers,
        "video_decoder": general.video_decoder,
        "timing_enabled": general.timing_enabled,
        "sample_batch_size": general.sample_batch_size,
        "staged_cohort_size": general.staged_cohort_size,
        "video_decode_timeout": general.video_decode_timeout,
        "profile_resources": general.profile_resources,
        "max_clip_images_per_forward": general.max_clip_images_per_forward,
        "allow_provenance": list(getattr(pipeline_cfg, "allow_provenance", []) or []),
    }


def opt_in_all_provenance(params: Dict[str, Any]) -> Dict[str, Any]:
    """Mark a module config as opted in to every provenance class.

    Explicitly selecting a module (by ``--modules``, a pipeline string, a
    profile, or ``AyasePipeline(modules=[...])``) is itself the opt-in the
    provenance gate requires, so callers that instantiate an explicitly
    requested module merge ``adapted`` and ``own`` into the config's
    ``allow_provenance``. Default module selection passes the same configs
    through unchanged, so an unrequested ``adapted``/``own`` module still
    does not run.
    """

    extra = params.get("allow_provenance")
    if isinstance(extra, str):
        merged = {extra}
    elif isinstance(extra, (list, tuple, set)):
        merged = {str(c).strip() for c in extra if str(c).strip()}
    else:
        merged = set()
    merged.update({"adapted", "own"})
    params["allow_provenance"] = sorted(merged)
    return params


def shared_runtime_resource(owner: Any, key: tuple[Any, ...], factory: Any) -> Any:
    """Return a pipeline-scoped shared resource, or build one without a pipeline."""

    pipeline = getattr(owner, "pipeline", None)
    if pipeline is not None and hasattr(pipeline, "get_runtime_resource"):
        return pipeline.get_runtime_resource(key, factory)
    return factory()


def shared_model_weights(owner: Any, key: tuple[Any, ...], factory: Any) -> Any:
    """Share inference-only weights across runs when the facade owns a weight pool."""
    pipeline = getattr(owner, "pipeline", None)
    config = _runtime_config(owner)
    key = ("weights", config.get("model_revision"), config.get("revision"), *key)
    if pipeline is not None and hasattr(pipeline, "get_model_weights"):
        return pipeline.get_model_weights(key, factory)
    return shared_runtime_resource(owner, key, factory)


def shared_dinov2_backbone(owner: Any, model_name: str, checkpoint: Any, device: str) -> Any:
    """Share eval-only Torch Hub DINOv2 weights within a pipeline run."""
    import torch

    repo = "facebookresearch/dinov2"
    key = ("torch_hub_dinov2", repo, model_name, str(device), media_state_key(checkpoint))

    def load() -> Any:
        model = torch.hub.load(repo, model_name, pretrained=False, verbose=False)
        model.load_state_dict(torch.load(str(checkpoint), map_location="cpu", weights_only=False))
        return model.to(device).eval()

    return shared_runtime_resource(owner, key, load)


def shared_hf_clip_resource(
    owner: Any,
    model_name: str,
    device: str,
    *,
    allow_legacy_weights: bool = False,
    cache_dir: Optional[str] = None,
) -> tuple[Any, Any, tuple[Any, ...]]:
    """Load CLIP and its processor under a key that identifies the weight policy."""
    from pathlib import Path

    from transformers import CLIPModel, CLIPProcessor

    from .config import resolve_model_path

    config = _runtime_config(owner)
    resolved = resolve_model_path(model_name, config.get("models_dir", "models"))
    cache_options = {"cache_dir": cache_dir} if cache_dir is not None else {}
    revision = config.get("model_revision") or config.get("revision")
    if revision:
        cache_options["revision"] = revision
    resource = (
        "hf_clip", resolved, str(device), str(config.get("attention_backend", "auto")),
        cache_dir, revision,
    )

    def load(use_safetensors: bool):
        key = (*resource, "safetensors" if use_safetensors else "default")

        def build():
            weight_options = {"use_safetensors": True} if use_safetensors else {}
            model = from_pretrained_with_attention(
                CLIPModel, resolved, config, device=device, **cache_options, **weight_options
            ).to(device).eval()
            processor = CLIPProcessor.from_pretrained(resolved, **cache_options)
            return model, processor, key

        # Local checkpoints can be edited in place between runs.
        if Path(resolved).exists():
            return shared_runtime_resource(owner, key, build)
        return shared_model_weights(owner, key, build)

    try:
        model, processor, key = load(use_safetensors=True)
    except OSError:
        if not allow_legacy_weights:
            raise
        model, processor, key = load(use_safetensors=False)
    feature_key = (
        *key, str(config.get("dtype", "auto")), bool(config.get("amp_enabled", True)),
        _max_clip_images_per_forward(owner),
    )
    return model, processor, feature_key


def shared_runtime_value(owner: Any, key: tuple[Any, ...], factory: Any) -> Any:
    """Return a per-sample cached value, or build one without a pipeline."""

    pipeline = getattr(owner, "pipeline", None)
    if pipeline is not None and hasattr(pipeline, "get_runtime_value"):
        return pipeline.get_runtime_value(key, factory)
    return factory()


def cached_runtime_value(owner: Any, key: tuple[Any, ...], default: Any = _MISSING) -> Any:
    """Return a cached runtime value without constructing it."""

    pipeline = getattr(owner, "pipeline", None)
    if pipeline is not None and hasattr(pipeline, "peek_runtime_value"):
        return pipeline.peek_runtime_value(key, default)
    return default


def store_runtime_value(owner: Any, key: tuple[Any, ...], value: Any) -> None:
    """Store a value in the active pipeline runtime cache, when present."""

    pipeline = getattr(owner, "pipeline", None)
    if pipeline is not None and hasattr(pipeline, "set_runtime_value"):
        pipeline.set_runtime_value(key, value)


def _normalize_torch_features(features: Any) -> Any:
    """Extract and L2-normalize a torch feature tensor."""

    from ayase.compat import extract_features

    features = extract_features(features)
    return features / features.norm(p=2, dim=-1, keepdim=True)


def _runtime_config(owner: Any) -> Dict[str, Any]:
    config = getattr(owner, "config", {})
    return config if isinstance(config, dict) else {}


def _max_clip_images_per_forward(owner: Any) -> int:
    config = _runtime_config(owner)
    try:
        return max(1, int(config.get("max_clip_images_per_forward", 64)))
    except (TypeError, ValueError):
        return 64


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message and (
        "cuda" in message or "cublas" in message or "cudnn" in message
    )


def _empty_cuda_cache(device: Any) -> None:
    if not str(device).startswith("cuda"):
        return
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def cached_clip_text_features(
    owner: Any,
    model: Any,
    processor: Any,
    texts: Sequence[str],
    *,
    model_key: _HFClipKey,
    device: Any,
    cache_key: Optional[tuple[Any, ...]] = None,
    normalize: bool = True,
    truncation: bool = True,
) -> Any:
    """Return cached Hugging Face CLIP text features for a text sequence."""

    text_values = tuple(str(text) for text in texts)
    key = (
        "clip_text_features",
        "transformers",
        model_key,
        str(device),
        bool(normalize),
        bool(truncation),
        cache_key or text_values,
    )

    def compute() -> Any:
        inputs = processor(
            text=list(text_values),
            return_tensors="pt",
            padding=True,
            truncation=truncation,
        ).to(device)
        with torch_inference_context(
            str(device),
            getattr(owner, "config", {}).get("dtype", "auto"),
            bool(getattr(owner, "config", {}).get("amp_enabled", True)),
        ):
            features = model.get_text_features(**inputs)
            if normalize:
                return _normalize_torch_features(features)
            from ayase.compat import extract_features

            return extract_features(features)

    return shared_runtime_value(owner, key, compute)


def clip_image_features_cache_key(
    model_key: _HFClipKey,
    device: Any,
    cache_key: tuple[Any, ...],
    *,
    normalize: bool = True,
) -> tuple[Any, ...]:
    """Return the canonical runtime cache key for CLIP image features."""

    return (
        "clip_image_features",
        "transformers",
        model_key,
        str(device),
        bool(normalize),
        cache_key,
    )


def cached_clip_image_features(
    owner: Any,
    model: Any,
    processor: Any,
    images: Sequence[Any],
    *,
    model_key: _HFClipKey,
    device: Any,
    cache_key: tuple[Any, ...],
    normalize: bool = True,
    full_precision: bool = False,
) -> Any:
    """Return cached Hugging Face CLIP image features for an image sequence."""

    key = clip_image_features_cache_key(
        model_key,
        device,
        cache_key,
        normalize=normalize,
    )
    if full_precision:
        key = (*key, "full_precision")

    def compute() -> Any:
        image_values = list(images)
        chunk_size = len(image_values) if full_precision else _max_clip_images_per_forward(owner)
        return _encode_clip_image_chunks(
            owner,
            model,
            processor,
            image_values,
            device=device,
            normalize=normalize,
            chunk_size=chunk_size,
            full_precision=full_precision,
        )

    return shared_runtime_value(owner, key, compute)


def _encode_clip_image_chunks(
    owner: Any,
    model: Any,
    processor: Any,
    images: Sequence[Any],
    *,
    device: Any,
    normalize: bool,
    chunk_size: int,
    full_precision: bool,
) -> Any:
    import torch
    from ayase.compat import extract_features

    image_values = list(images)
    if not image_values:
        return torch.empty((0, 0), device=device)

    chunk_size = max(1, int(chunk_size))
    outputs = []
    start = 0
    while start < len(image_values):
        chunk = image_values[start : start + chunk_size]
        try:
            inputs = processor(images=chunk, return_tensors="pt").to(device)
            context = (
                torch.no_grad()
                if full_precision
                else torch_inference_context(
                    str(device),
                    _runtime_config(owner).get("dtype", "auto"),
                    bool(_runtime_config(owner).get("amp_enabled", True)),
                )
            )
            with context:
                features = model.get_image_features(**inputs)
                if normalize:
                    features = _normalize_torch_features(features)
                else:
                    features = extract_features(features)
                outputs.append(features)
            start += len(chunk)
        except RuntimeError as exc:
            if chunk_size <= 1 or not _is_cuda_oom(exc):
                raise
            _empty_cuda_cache(device)
            chunk_size = max(1, chunk_size // 2)

    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


def cached_clip_image_feature_groups(
    owner: Any,
    model: Any,
    processor: Any,
    image_groups: Sequence[Sequence[Any]],
    *,
    model_key: _HFClipKey,
    device: Any,
    cache_keys: Sequence[tuple[Any, ...]],
    normalize: bool = True,
    full_precision: bool = False,
) -> List[Any]:
    """Return CLIP image features for multiple samples using one forward pass.

    Cached per-sample groups are reused. Missing groups are flattened, encoded
    together, split back into their original groups, and stored under the same
    per-sample keys used by ``cached_clip_image_features()``.
    """

    if len(image_groups) != len(cache_keys):
        raise ValueError("image_groups and cache_keys must have the same length")

    results: List[Any] = [None] * len(image_groups)
    missing_indices: List[int] = []
    flattened_images: List[Any] = []
    spans: List[tuple[int, int]] = []

    for idx, (images, cache_key) in enumerate(zip(image_groups, cache_keys)):
        key = clip_image_features_cache_key(
            model_key,
            device,
            cache_key,
            normalize=normalize,
        )
        if full_precision:
            key = (*key, "full_precision")
        cached = cached_runtime_value(owner, key, _MISSING)
        if cached is not _MISSING:
            results[idx] = cached
            continue
        if not images:
            continue
        start = len(flattened_images)
        flattened_images.extend(images)
        spans.append((start, len(flattened_images)))
        missing_indices.append(idx)

    if flattened_images:
        batch_key = (
            "batch",
            tuple(cache_keys[idx] for idx in missing_indices),
        )
        batch_features = cached_clip_image_features(
            owner,
            model,
            processor,
            flattened_images,
            model_key=model_key,
            device=device,
            cache_key=batch_key,
            normalize=normalize,
            full_precision=full_precision,
        )

        for idx, (start, end) in zip(missing_indices, spans):
            features = batch_features[start:end]
            key = clip_image_features_cache_key(
                model_key,
                device,
                cache_keys[idx],
                normalize=normalize,
            )
            if not full_precision:
                store_runtime_value(owner, key, features)
            results[idx] = features

    return results


def shared_openai_clip_resource(
    owner: Any,
    model_name: str,
    *,
    device: Any,
) -> tuple[Any, Any]:
    """Return a shared OpenAI ``clip`` package model/preprocess pair."""

    def load_clip() -> tuple[Any, Any]:
        import clip

        model, preprocess = clip.load(model_name, device=str(device))
        model.eval()
        return model, preprocess

    return shared_runtime_resource(
        owner,
        ("openai_clip", model_name, str(device)),
        load_clip,
    )


def cached_openai_clip_text_features(
    owner: Any,
    model: Any,
    texts: Sequence[str],
    *,
    model_key: str,
    device: Any,
    cache_key: Optional[tuple[Any, ...]] = None,
    normalize: bool = True,
) -> Any:
    """Return cached OpenAI ``clip`` package text features."""

    text_values = tuple(str(text) for text in texts)
    key = (
        "clip_text_features",
        "openai_clip",
        model_key,
        str(device),
        bool(normalize),
        cache_key or text_values,
    )

    def compute() -> Any:
        import clip
        import torch

        tokens = clip.tokenize(list(text_values)).to(device)
        with torch_inference_context(
            str(device),
            _runtime_config(owner).get("dtype", "auto"),
            bool(_runtime_config(owner).get("amp_enabled", True)),
        ):
            features = model.encode_text(tokens)
            features = features.float()
            if normalize:
                features = features / features.norm(dim=-1, keepdim=True)
            return features

    return shared_runtime_value(owner, key, compute)


def openai_clip_image_features_cache_key(
    model_key: str,
    device: Any,
    cache_key: tuple[Any, ...],
    *,
    normalize: bool = True,
) -> tuple[Any, ...]:
    """Return the canonical runtime cache key for OpenAI CLIP image features."""

    return (
        "clip_image_features",
        "openai_clip",
        model_key,
        str(device),
        bool(normalize),
        cache_key,
    )


def cached_openai_clip_image_features(
    owner: Any,
    model: Any,
    preprocess: Any,
    images: Sequence[Any],
    *,
    model_key: str,
    device: Any,
    cache_key: tuple[Any, ...],
    normalize: bool = True,
) -> Any:
    """Return cached OpenAI ``clip`` package image features."""

    key = openai_clip_image_features_cache_key(
        model_key,
        device,
        cache_key,
        normalize=normalize,
    )

    def compute() -> Any:
        image_values = list(images)
        chunk_size = _max_clip_images_per_forward(owner)
        return _encode_openai_clip_image_chunks(
            owner,
            model,
            preprocess,
            image_values,
            device=device,
            normalize=normalize,
            chunk_size=chunk_size,
        )

    return shared_runtime_value(owner, key, compute)


def _encode_openai_clip_image_chunks(
    owner: Any,
    model: Any,
    preprocess: Any,
    images: Sequence[Any],
    *,
    device: Any,
    normalize: bool,
    chunk_size: int,
) -> Any:
    import torch

    image_values = list(images)
    if not image_values:
        return torch.empty((0, 0), device=device)

    chunk_size = max(1, int(chunk_size))
    outputs = []
    start = 0
    while start < len(image_values):
        chunk = image_values[start : start + chunk_size]
        try:
            inputs = torch.stack([preprocess(image) for image in chunk]).to(device)
            with torch_inference_context(
                str(device),
                _runtime_config(owner).get("dtype", "auto"),
                bool(_runtime_config(owner).get("amp_enabled", True)),
            ):
                features = model.encode_image(inputs).float()
                if normalize:
                    features = features / features.norm(dim=-1, keepdim=True)
                outputs.append(features)
            start += len(chunk)
        except RuntimeError as exc:
            if chunk_size <= 1 or not _is_cuda_oom(exc):
                raise
            _empty_cuda_cache(device)
            chunk_size = max(1, chunk_size // 2)

    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


def cached_openai_clip_image_feature_groups(
    owner: Any,
    model: Any,
    preprocess: Any,
    image_groups: Sequence[Sequence[Any]],
    *,
    model_key: str,
    device: Any,
    cache_keys: Sequence[tuple[Any, ...]],
    normalize: bool = True,
) -> List[Any]:
    """Return OpenAI CLIP image features for multiple samples in one pass."""

    if len(image_groups) != len(cache_keys):
        raise ValueError("image_groups and cache_keys must have the same length")

    results: List[Any] = [None] * len(image_groups)
    missing_indices: List[int] = []
    flattened_images: List[Any] = []
    spans: List[tuple[int, int]] = []

    for idx, (images, cache_key) in enumerate(zip(image_groups, cache_keys)):
        key = openai_clip_image_features_cache_key(
            model_key,
            device,
            cache_key,
            normalize=normalize,
        )
        cached = cached_runtime_value(owner, key, _MISSING)
        if cached is not _MISSING:
            results[idx] = cached
            continue
        if not images:
            continue
        start = len(flattened_images)
        flattened_images.extend(images)
        spans.append((start, len(flattened_images)))
        missing_indices.append(idx)

    if flattened_images:
        batch_key = (
            "batch",
            tuple(cache_keys[idx] for idx in missing_indices),
        )
        batch_features = cached_openai_clip_image_features(
            owner,
            model,
            preprocess,
            flattened_images,
            model_key=model_key,
            device=device,
            cache_key=batch_key,
            normalize=normalize,
        )

        for idx, (start, end) in zip(missing_indices, spans):
            features = batch_features[start:end]
            key = openai_clip_image_features_cache_key(
                model_key,
                device,
                cache_keys[idx],
                normalize=normalize,
            )
            store_runtime_value(owner, key, features)
            results[idx] = features

    return results


def content_digest(path: Any, max_bytes: int = 8_388_608) -> Optional[str]:
    """Hash the entire file. The legacy max_bytes argument now bounds each read."""
    import hashlib
    import os
    from pathlib import Path

    def version(stat: os.stat_result) -> tuple[int, ...]:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    try:
        digest = hashlib.blake2b(digest_size=16)
        chunk_size = max(1, min(max_bytes, 1024 * 1024))
        with open(path, "rb") as handle:
            before = os.fstat(handle.fileno())
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
            if handle.tell() != before.st_size or version(before) != version(Path(path).stat()):
                return None
        digest.update(str(before.st_size).encode())
        return digest.hexdigest()
    except OSError:
        return None


def media_state_key(path: Any, *, strict: Optional[bool] = None) -> tuple[Any, ...]:
    """Media identity for frames and features, independent of row annotations.

    Fast mode cannot detect rewrites preserving size and modification time.
    A failed strict read gets a unique key so no pixels or features are reused.
    """
    from pathlib import Path

    if strict is None:
        strict = bool(getattr(current_pipeline(), "_content_hash_keys", False))
    path = Path(path)
    resolved = str(path.resolve())
    try:
        stat = path.stat()
        base: tuple[Any, ...] = (resolved, stat.st_size, stat.st_mtime_ns)
    except OSError:
        base = (resolved, None, None)
    if strict:
        return base + (content_digest(path) or object(),)
    return base


def resolve_torch_device(device_config: str = "auto") -> str:
    """Resolve a torch device string without importing torch at module import time."""

    if device_config and device_config != "auto":
        return str(device_config)

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def resolve_torch_dtype(device: str, dtype_config: str = "auto") -> Any:
    """Resolve the configured torch dtype.

    Returns ``None`` for fp32/default behavior so callers can omit dtype kwargs.
    """

    try:
        import torch
    except Exception:
        return None

    normalized = str(dtype_config or "auto").lower()
    if normalized in ("fp32", "float32"):
        return torch.float32
    if normalized in ("fp16", "float16", "half"):
        return torch.float16
    if normalized in ("bf16", "bfloat16"):
        return torch.bfloat16
    if normalized in ("none", "default"):
        return None

    if str(device).startswith("cuda"):
        return torch.float16
    return None


@contextmanager
def torch_inference_context(
    device: str,
    dtype_config: str = "auto",
    amp_enabled: bool = True,
) -> Iterator[None]:
    """Return an inference context with autocast when it is safe and useful."""

    try:
        import torch
    except Exception:
        yield
        return

    dtype = resolve_torch_dtype(device, dtype_config)
    with torch.inference_mode():
        if (
            amp_enabled
            and dtype in (torch.float16, torch.bfloat16)
            and str(device).startswith("cuda")
        ):
            with torch.autocast("cuda", dtype=dtype):
                yield
        else:
            yield


def attention_kwargs(config: Dict[str, Any], device: str = "cpu") -> Dict[str, Any]:
    """Build safe Hugging Face ``from_pretrained`` attention kwargs."""

    backend = str(config.get("attention_backend", "auto") or "auto").lower()
    if backend in ("auto", "", "default", "none"):
        return {}
    if backend == "flash":
        backend = "flash_attention_2"
    if backend == "flash2":
        backend = "flash_attention_2"

    allowed = {"sdpa", "flash_attention_2", "flash_attention_3", "eager"}
    if backend not in allowed:
        return {}
    if backend.startswith("flash_attention") and not str(device).startswith("cuda"):
        return {}
    return {"attn_implementation": backend}


def from_pretrained_with_attention(
    model_cls: Any,
    model_id: str,
    config: Dict[str, Any],
    device: str = "cpu",
    **kwargs: Any,
) -> Any:
    """Load a Hugging Face model with optional attention backend fallback."""

    extra = attention_kwargs(config, device=device)
    if not extra:
        return model_cls.from_pretrained(model_id, **kwargs)
    try:
        return model_cls.from_pretrained(model_id, **kwargs, **extra)
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()
        if (
            "attn_implementation" not in message
            and "attention" not in lowered
            and "flash" not in lowered
        ):
            raise
        return model_cls.from_pretrained(model_id, **kwargs)


@contextmanager
def maybe_sdpa_kernel(config: Dict[str, Any]) -> Iterator[None]:
    """Optionally force PyTorch SDPA to a selected backend for a small scope."""

    backend = str(config.get("attention_backend", "auto") or "auto").lower()
    if backend not in ("flash", "flash2", "flash_attention_2"):
        yield
        return

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            yield
    except Exception:
        yield
