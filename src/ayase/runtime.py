"""Runtime acceleration helpers for Ayase pipelines.

The helpers in this module are intentionally optional and lightweight. They
avoid importing heavy ML packages until a caller asks for torch-specific
behavior, and they provide graceful fallbacks when a backend is unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import math
import stat
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

_CURRENT_PIPELINE: ContextVar[Optional[Any]] = ContextVar(
    "ayase_current_pipeline",
    default=None,
)
_MISSING = object()
_HFClipKey = Union[str, tuple[Any, ...]]


@dataclass
class PhaseTimings:
    """Elapsed milliseconds for one evaluation.

    Total includes input transfer and synchronization measured before evaluation.
    Background prefetch is summed worker time and may overlap owner queue waits
    and batch computation, so the phases are not additive.
    """

    transfer_ms: float = 0.0
    cuda_sync_ms: float = 0.0
    prefetch_ms: float = 0.0
    queue_ms: float = 0.0
    compute_ms: float = 0.0
    total_ms: float = 0.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(v) or v < 0 for v in self.to_dict().values()):
            raise ValueError("Phase durations must be finite and nonnegative")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def merge(self, other: PhaseTimings) -> None:
        combined = PhaseTimings(**{
            key: value + getattr(other, key) for key, value in self.to_dict().items()
        })
        self.__dict__.update(combined.to_dict())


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
        "prefetch_min_samples": general.prefetch_min_samples,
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


def local_model_fingerprint(
    path: Union[str, Path], *, content_hash: bool = False
) -> tuple[Any, ...]:
    """Version a local checkpoint, including nested tokenizer and processor assets."""
    def digest(file: Path) -> str:
        result = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()

    def files(directory: Path) -> Iterator[tuple[Any, ...]]:
        for child in directory.iterdir():
            if child.name.startswith(".") or child.name == "__pycache__" or child.suffix.lower() in (
                ".part", ".tmp"
            ):
                continue
            info = child.stat()
            if stat.S_ISDIR(info.st_mode):
                if not child.is_symlink():
                    yield from files(child)
            elif stat.S_ISREG(info.st_mode):
                yield (child.relative_to(root).as_posix(), info.st_size,
                       digest(child) if content_hash else info.st_mtime_ns)

    try:
        root = Path(path).resolve(strict=True)
        info = root.stat()
        if stat.S_ISDIR(info.st_mode):
            return (str(root), tuple(sorted(files(root))))
        if stat.S_ISREG(info.st_mode):
            if content_hash:
                return (str(root), "sha256", digest(root))
            return (str(root), info.st_size, info.st_mtime_ns)
    except (OSError, RuntimeError, ValueError):
        pass
    return ("missing", str(path), object())


@dataclass(eq=False)
class _WeightEntry:
    value: Any
    identity: Any
    generation: int
    owners: int = 0
    retired: bool = False


class ModelWeightPool:
    """Share immutable weights, pinning each version once per active run."""

    def __init__(self) -> None:
        self._changed = threading.Condition(threading.RLock())
        self._local = threading.local()
        self._entries: Dict[Any, _WeightEntry] = {}
        # Pinned retired versions remain observable, but cannot satisfy new loads.
        self._retired: Dict[_WeightEntry, Any] = {}
        self._loading: Dict[Any, int] = {}
        self._generation = 0
        self._released_through = 0

    @contextmanager
    def acquire_run(self) -> Iterator[None]:
        previous = getattr(self._local, "owned", None)
        owned: Dict[_WeightEntry, Any] = {}
        self._local.owned = owned
        try:
            yield
        finally:
            self._local.owned = previous
            with self._changed:
                for entry, key in owned.items():
                    entry.owners -= 1
                    if entry.retired and not entry.owners:
                        self._retired.pop(entry, None)
                        if self._entries.get(key) is entry:
                            del self._entries[key]

    def _retire(self, key: Any) -> None:
        entry = self._entries.pop(key)
        entry.retired = True
        if entry.owners:
            self._retired[entry] = key

    def _pin(self, key: Any, entry: _WeightEntry) -> Any:
        owned = getattr(self._local, "owned", None)
        if owned is not None and entry not in owned:
            owned[entry] = key
            entry.owners += 1
            if entry.retired:
                self._retired[entry] = key
        return entry.value

    def get_or_load(self, key: Any, factory: Callable[[], Any], *, identity_key: Any = None) -> Any:
        with self._changed:
            while key in self._loading:
                if self._loading[key] == threading.get_ident():
                    raise RuntimeError("Recursive load of the same model weights")
                self._changed.wait()
            if key in self._entries:
                return self._pin(key, self._entries[key])
            self._loading[key] = threading.get_ident()
            self._generation += 1
            generation = self._generation

        try:
            entry = _WeightEntry(factory(), identity_key, generation)
            with self._changed:
                entry.retired = generation <= self._released_through
                # A slower, older load must never evict a newer completed version.
                if identity_key is not None:
                    for old_key, old in list(self._entries.items()):
                        if old.identity != identity_key:
                            continue
                        if old.generation > generation:
                            entry.retired = True
                        else:
                            self._retire(old_key)
                value = self._pin(key, entry)
                if not entry.retired:
                    self._entries[key] = entry
                return value
        finally:
            with self._changed:
                del self._loading[key]
                self._changed.notify_all()

    def release(self) -> None:
        """Drop idle weights and defer disposal of pinned weights until run exit."""
        with self._changed:
            self._released_through = self._generation
            for key in list(self._entries):
                self._retire(key)

    clear = release

    def __len__(self) -> int:
        with self._changed:
            return len(self._entries) + len(self._retired)

    def __contains__(self, key: Any) -> bool:
        with self._changed:
            return key in self._entries or key in self._retired.values()

    contains = __contains__

    def active_owners(self, key: Any) -> int:
        with self._changed:
            return self._entries[key].owners if key in self._entries else 0

    def stats(self) -> Dict[str, int]:
        with self._changed:
            return {
                "entries": len(self),
                "loading": len(self._loading),
                "active_owners": sum(e.owners for e in self._entries.values())
                + sum(e.owners for e in self._retired),
                "retired": len(self._retired),
            }


def shared_model_weights(
    owner: Any, key: tuple[Any, ...], factory: Any, *, identity_key: Any = None
) -> Any:
    """Share inference-only weights across runs when the facade owns a weight pool."""
    pipeline = getattr(owner, "pipeline", None)
    config = _runtime_config(owner)
    policy = (
        "weights", config.get("model_revision"), config.get("revision"),
        str(config.get("device", "auto")), str(config.get("attention_backend", "auto")),
        str(config.get("dtype", "auto")), bool(config.get("amp_enabled", True)),
        config.get("cache_dir"), config.get("use_safetensors"),
    )
    key = (*policy, *key)
    if pipeline is not None and hasattr(pipeline, "get_model_weights"):
        if identity_key is not None:
            return pipeline.get_model_weights(key, factory, identity_key=(policy, identity_key))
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
    from transformers import CLIPModel, CLIPProcessor

    from .config import resolve_model_path

    config = _runtime_config(owner)
    resolved = resolve_model_path(str(model_name), config.get("models_dir", "models"))
    if cache_dir is None:
        cache_dir = config.get("cache_dir")
    cache_options = {"cache_dir": cache_dir} if cache_dir is not None else {}
    revision = config.get("model_revision") or config.get("revision")
    if revision:
        cache_options["revision"] = revision
    if Path(resolved).is_absolute() or Path(resolved).exists():
        version = local_model_fingerprint(
            resolved, content_hash=bool(config.get("content_hash_keys", False))
        )
        if version[0] != "missing":
            resolved = version[0]
    else:
        version = ("hf_repo", revision)
    resource = (
        "hf_clip", resolved, str(device), str(config.get("attention_backend", "auto")),
        cache_dir, revision,
    )

    def load(use_safetensors: bool):
        identity = (*resource, "safetensors" if use_safetensors else "default")
        key = (*identity, version)

        def build():
            weight_options = {"use_safetensors": True} if use_safetensors else {}
            model = from_pretrained_with_attention(
                CLIPModel, resolved, config, device=device, **cache_options, **weight_options
            ).to(device).eval()
            processor = CLIPProcessor.from_pretrained(resolved, **cache_options)
            return model, processor, key

        return shared_model_weights(owner, key, build, identity_key=identity)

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


class _ClipFeatureCache:
    """One runtime value owns all retained frame tensors for this sample or batch."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self.bytes_used = 0
        self.rows: OrderedDict[tuple, Any] = OrderedDict()
        self.totals: dict[tuple, int] = {}
        self.reset_stats()

    def clear(self):
        self.rows.clear()
        self.totals.clear()
        self.bytes_used = 0

    def reset_stats(self):
        self.hits = self.misses = self.evictions = 0
        self.encoder_calls = self.encoded_frames = 0

    def snapshot(self):
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                    encoder_calls=self.encoder_calls, encoded_frames=self.encoded_frames,
                    bytes_used=self.bytes_used, max_bytes=self.max_bytes, entries=len(self.rows))

    def get(self, key):
        if key not in self.rows:
            self.misses += 1
            return None
        self.hits += 1
        self.rows.move_to_end(key)
        return self.rows[key]

    def put(self, key, row):
        size = row.element_size() * row.nelement()
        if not size or size > self.max_bytes:
            return
        value = row.detach().clone()
        if key in self.rows:
            old = self.rows.pop(key)
            self.bytes_used -= old.element_size() * old.nelement()
        while self.bytes_used + size > self.max_bytes:
            _, old = self.rows.popitem(last=False)
            self.bytes_used -= old.element_size() * old.nelement()
            self.evictions += 1
        self.rows[key] = value
        self.bytes_used += size


def _clip_feature_cache(owner):
    pipeline = current_pipeline() or getattr(owner, "pipeline", owner)
    if pipeline is None or not hasattr(pipeline, "get_runtime_value") or not getattr(
        pipeline, "_cache_enabled", True
    ):
        return _ClipFeatureCache(0)

    def create():
        # A shared cache must respect the tightest explicit module budget.
        budgets = [
            int(module.config["clip_feature_cache_max_bytes"])
            for module in getattr(pipeline, "modules", ())
            if "clip_feature_cache_max_bytes" in module.config
        ]
        default = _runtime_config(owner).get("clip_feature_cache_max_bytes", 64 * 1024 * 1024)
        return _ClipFeatureCache(min(budgets, default=default))

    return pipeline.get_runtime_value(("clip_frame_features",), create)


def clip_feature_cache_stats(owner, *, reset=False):
    """Snapshot counters, optionally starting a fresh interval without evicting rows."""
    cache = _clip_feature_cache(owner)
    result = cache.snapshot()
    if reset:
        cache.reset_stats()
    return result


def _freeze_config(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_config(v)) for k, v in value.items()))
    if isinstance(value, np.ndarray):
        return _freeze_config(value.tolist())
    if isinstance(value, (set, frozenset)):
        items = sorted(map(_freeze_config, value), key=lambda v: (type(v).__qualname__, repr(v)))
        return (type(value).__name__, tuple(items))
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze_config, value))
    if hasattr(value, "to_dict"):
        return _freeze_config(value.to_dict())
    if hasattr(value, "__dict__") and type(value).__hash__ is None:
        return _freeze_config(vars(value))
    return value


def clip_processor_signature(processor):
    """Identify image transforms without including tokenizer state or call counters."""
    image = getattr(processor, "image_processor", processor)
    fields = (
        "size", "crop_size", "image_mean", "image_std", "mean", "std", "resample",
        "rescale_factor", "do_resize", "do_rescale", "do_center_crop", "do_normalize",
        "do_convert_rgb", "data_format", "input_data_format", "config",
    )

    def signature(obj):
        cls = type(obj)
        return (cls.__module__, cls.__qualname__,
                tuple((k, _freeze_config(getattr(obj, k))) for k in fields if hasattr(obj, k)))

    return (signature(processor), signature(image),
            _freeze_config(image.to_dict()) if hasattr(image, "to_dict") else None)


def clip_frame_feature_cache_key(
    media_state_key, timeline_policy, frame_position, *, model_key, processor_signature,
    device, dtype, amp_mode, model_revision=None, color="rgb", resolution=None,
    normalize=True, full_precision=False,
):
    """Identify a single embedding independently of grid size, order and sample batch."""
    if model_revision is None and isinstance(model_key, tuple) and model_key[:1] == ("hf_clip",):
        model_revision = model_key[5] if len(model_key) > 5 else None
    return (
        "clip_frame", media_state_key, timeline_policy, frame_position, model_key,
        model_revision, processor_signature, color, resolution, bool(normalize),
        str(device), str(dtype), amp_mode, bool(full_precision),
    )


def _clip_frame_groups(
    owner, model, processor, groups, *, model_key, device, normalize, full_precision,
    color, resolution, model_revision,
):
    """Pin hits locally, then encode unique misses across groups before publishing any."""
    import torch

    from .image import arrays_to_pil, sample_frames

    config = _runtime_config(owner)
    model_config = getattr(model, "config", None)
    revision = (
        model_revision or config.get("model_revision") or config.get("revision"),
        getattr(model_config, "_commit_hash", None),
        getattr(model_config, "revision", None),
    )
    dtype = resolve_torch_dtype(str(device), config.get("dtype", "auto"))
    amp = (not full_precision and bool(config.get("amp_enabled", True))
           and str(device).startswith("cuda") and dtype in (torch.float16, torch.bfloat16))
    identity = dict(
        model_key=model_key, model_revision=revision,
        processor_signature=clip_processor_signature(processor),
        device=device, dtype=(getattr(model, "dtype", None), dtype),
        amp_mode=(amp, dtype if amp else None), color=color, resolution=resolution,
        normalize=normalize, full_precision=full_precision,
    )
    cache = _clip_feature_cache(owner)
    shared = getattr(current_pipeline(), "_shared_clip_rows", {})
    rows = {}
    orders = []
    pending = {}
    for state, policy, positions, images, path in groups:
        order = []
        missing = {}
        for index, position in enumerate(positions):
            key = clip_frame_feature_cache_key(state, policy, position, **identity)
            order.append(key)
            if key in rows or key in pending:
                continue
            row = shared.get(key)
            if row is None:
                row = cache.get(key)
            if row is not None:
                rows[key] = row
            else:
                pending[key] = None
                missing[key] = index
        if missing:
            if images is None:
                ordinals = [positions[i] for i in missing.values()]
                try:
                    decoded = arrays_to_pil(sample_frames(path, color=color, ordinals=ordinals))
                except Exception as exc:
                    logger.warning("CLIP frame read failed for %s: %s", path, exc)
                    decoded = []
                if len(decoded) != len(missing):
                    # An incomplete decode cannot safely be mapped to ordinals.
                    for key in missing:
                        del pending[key]
                    orders.append([])
                    continue
                pending.update(zip(missing, decoded))
            else:
                for key, index in missing.items():
                    pending[key] = images[index]
        orders.append(order)

    if pending:
        features = _encode_clip_image_chunks(
            owner, model, processor, list(pending.values()), device=device,
            normalize=normalize, chunk_size=_max_clip_images_per_forward(owner),
            full_precision=full_precision, stats=cache,
        )
        rows.update(zip(pending, features))
    results = [torch.stack([rows[key] for key in order]) if order else None for order in orders]
    for key in pending:
        cache.put(key, rows[key])
    return results


def cached_clip_video_frame_feature_groups(
    owner, model, processor, samples, *, model_key, device, max_frames=32,
    ordinals=None, normalize=True, full_precision=False, model_revision=None,
    color="rgb", resolution=None, load_images=None,
):
    """Use verified video counts when available and let the normal sampler verify cold grids."""
    from .image import _video_indices, arrays_to_pil, sample_frames

    pipeline = current_pipeline() or getattr(owner, "pipeline", None)
    if pipeline is not None and current_pipeline() is None:
        context = pipeline_context(pipeline)
    else:
        context = nullcontext()
    with context:
        groups = []
        totals = getattr(getattr(pipeline, "_frame_cache", None), "_totals", {})
        verified = _clip_feature_cache(owner).totals
        ordinal_videos = set()
        decoder = getattr(pipeline, "_video_decoder", "opencv")
        for sample in samples:
            state = media_state_key(sample.path)
            video = (*state, 0, decoder)
            if state[0] == "in_memory":
                total = pipeline._memory_input(sample.path).num_frames
            else:
                total = totals.get(video, verified.get(video, 0))
            images = None
            policy = "ordinals"
            if sample.is_video and ordinals is not None:
                positions = tuple(ordinals)
            elif sample.is_video and total > 0:
                positions = tuple(_video_indices(total, max_frames))
            else:
                try:
                    images = (load_images(sample) if load_images else arrays_to_pil(
                        sample_frames(sample.path, color=color, max_frames=max_frames)
                    ))
                except Exception as exc:
                    logger.warning("CLIP frame read failed for %s: %s", sample.path, exc)
                    images = []
                total = totals.get(video, 0)
                positions = tuple(_video_indices(total, max_frames)) if total > 0 else ()
                if not sample.is_video or len(positions) != len(images):
                    # Never infer ordinals from a capped stream with an unknown count.
                    policy = ("grid", max_frames) if sample.is_video else "image"
                    positions = range(len(images))
            if policy == "ordinals":
                ordinal_videos.add(video)
            # File-backed candidates can share paths across different generations.
            # Keep decoder totals path-based and scope only feature reuse to the row.
            metadata = getattr(sample, "metadata", {})
            if state[0] != "in_memory":
                scope = tuple(
                    (name, str(metadata[name]))
                    for name in ("group_id", "candidate_id", "condition", "input_protocol", "content_version")
                    if metadata.get(name) not in (None, "")
                )
                if scope:
                    policy = (policy, scope, getattr(sample, "input_version", None))
            groups.append((state, policy, positions, images, sample.path))
        results = _clip_frame_groups(
            owner, model, processor, groups, model_key=model_key, device=device,
            normalize=normalize, full_precision=full_precision, color=color,
            resolution=resolution, model_revision=model_revision,
        )
        # Explicit ordinal reads can also verify a count during the miss pass.
        for video in ordinal_videos:
            if totals.get(video, 0) > 0:
                verified[video] = totals[video]
        return results


def cached_clip_video_frame_features(owner, model, processor, sample, **kwargs):
    return cached_clip_video_frame_feature_groups(owner, model, processor, [sample], **kwargs)[0]


def clip_image_features_cache_key(
    model_key: _HFClipKey,
    device: Any,
    cache_key: tuple[Any, ...],
    *,
    normalize: bool = True,
    full_precision: bool = False,
) -> tuple[Any, ...]:
    """Return the canonical runtime cache key for CLIP image features."""

    key = (
        "clip_image_features",
        "transformers",
        model_key,
        str(device),
        bool(normalize),
        cache_key,
    )
    return (*key, "full_precision") if full_precision else key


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
    frame_positions: Optional[Sequence[Any]] = None,
    timeline_policy: str = "ordinals",
    color: str = "rgb",
    resolution: Optional[tuple[int, int]] = None,
    model_revision: Optional[str] = None,
) -> Any:
    """Return cached Hugging Face CLIP image features for an image sequence."""

    if frame_positions is not None:
        return cached_clip_image_feature_groups(
            owner, model, processor, [images], model_key=model_key, device=device,
            cache_keys=[cache_key], frame_positions=[frame_positions],
            timeline_policy=timeline_policy, color=color, resolution=resolution,
            normalize=normalize, full_precision=full_precision, model_revision=model_revision,
        )[0]

    key = clip_image_features_cache_key(
        model_key,
        device,
        cache_key,
        normalize=normalize,
        full_precision=full_precision,
    )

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
    stats: Optional[_ClipFeatureCache] = None,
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
                if stats is not None:
                    stats.encoder_calls += 1
                features = model.get_image_features(**inputs)
                if normalize:
                    features = _normalize_torch_features(features)
                else:
                    features = extract_features(features)
                if len(features) != len(chunk):
                    raise ValueError("CLIP returned an unexpected number of image features")
                if stats is not None:
                    stats.encoded_frames += len(chunk)
                outputs.append(features)
            start += len(chunk)
        except RuntimeError as exc:
            cuda_oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ()))
            if len(chunk) <= 1 or not (cuda_oom or _is_cuda_oom(exc)):
                raise
            chunk_size = max(1, len(chunk) // 2)
            inputs = features = None
        else:
            continue
        # Release the failed forward's traceback before reclaiming CUDA memory.
        _empty_cuda_cache(device)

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
    frame_positions: Optional[Sequence[Sequence[Any]]] = None,
    timeline_policy: str = "ordinals",
    color: str = "rgb",
    resolution: Optional[tuple[int, int]] = None,
    model_revision: Optional[str] = None,
) -> List[Any]:
    """Return CLIP image features for multiple samples using one forward pass.

    Cached per-sample groups are reused. Missing groups are flattened, encoded
    together, split back into their original groups, and stored under the same
    per-sample keys used by ``cached_clip_image_features()``.
    """

    if len(image_groups) != len(cache_keys):
        raise ValueError("image_groups and cache_keys must have the same length")

    if frame_positions is not None:
        if len(frame_positions) != len(image_groups):
            raise ValueError("Expected one position grid per image group")
        groups = []
        for state, positions, images in zip(cache_keys, frame_positions, image_groups):
            if len(positions) != len(images):
                raise ValueError("Expected one position per image")
            groups.append((state, timeline_policy, positions, images, None))
        return _clip_frame_groups(
            owner, model, processor, groups, model_key=model_key, device=device,
            normalize=normalize, full_precision=full_precision, color=color,
            resolution=resolution, model_revision=model_revision,
        )

    results: List[Any] = [None] * len(image_groups)
    missing_indices: List[int] = []
    flattened_images: List[Any] = []
    spans: List[tuple[int, int]] = []

    for idx, (images, cache_key) in enumerate(zip(image_groups, cache_keys)):
        key = clip_image_features_cache_key(
            model_key,
            device,
            cache_key,
            normalize=normalize, full_precision=full_precision,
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

    from .in_memory import _memory_path

    memory_path = _memory_path(path)
    if memory_path is not None:
        media = getattr(current_pipeline(), "_in_memory_inputs", {}).get(memory_path)
        if media is not None:
            return media.cache_state_key()
        return ("unregistered_rgb", str(memory_path), object())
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
