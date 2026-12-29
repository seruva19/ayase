"""PhyProbe physical consistency violation scorer using frozen PE-Core-G14-448.

Scores generated videos without text prompts or reference continuations on a
[0, 1] physical violation scale (lower is better; 0 = no violation, 1 = strong
physical consistency violation).

Follows the published ``pecore_paper`` protocol: resample to 16 FPS, optionally
restrict to the first ``clip_sec`` seconds, uniformly sample 48 frames (padding
short clips by repeating the last frame), and letterbox with gray padding (128)
to 480x480 before feeding into PE-Core-G14-448 + the PhyProbe stats quality head.
"""

from __future__ import annotations

import contextlib
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ayase.in_memory import is_in_memory_path
from ayase.models import QualityMetrics, Sample, ValidationIssue, ValidationSeverity
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

PHYPROBE_REPO_ID = "vinesmsuic/PhyProbe"
PHYPROBE_HEAD_FILENAME = "pecore_paper.pt"
PHYPROBE_HEAD_REVISION = "b71eb8b91724e2954858730ae0ea39eed54cf426"
PHYPROBE_HEAD_SHA256 = "09f167dac9c2d09826755bd3d8ac89730ee33c801abc71788aa12502cf14a569"

PE_CORE_REPO_ID = "facebook/PE-Core-G14-448"
PE_CORE_FILENAME = "PE-Core-G14-448.pt"
PE_CORE_REVISION = "a6046680086f67d1f24d4b465a240de0578dfc0b"

PERCEPTION_MODELS_REVISION = "3e352cca660658d4b5c90f42a7808b11469e4c66"
PHYPROBE_CODE_REVISION = "30e78e35ca25586f48fa19ecf0dd153741003338"

DEFAULT_VARIANT = "pecore_paper"
DEFAULT_NUM_FRAMES = 48
DEFAULT_IMAGE_SIZE = 480
DEFAULT_TARGET_FPS = 16.0


def compute_phyprobe_frame_indices(
    total_frames: int,
    native_fps: float,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    target_fps: float = DEFAULT_TARGET_FPS,
    clip_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact upstream PhyProbe frame indices and temporal metadata.

    Matches ``phyprobe._preprocess.load_video``:
    1. Resample ``total_frames`` from ``native_fps`` to ``target_fps`` (16 FPS).
    2. If ``clip_sec`` is set, truncate the resampled pool to the first
       ``round(clip_sec * target_fps)`` frames.
    3. Uniformly sample ``num_frames`` (48) frames using ``int(round(p))`` over
       ``np.linspace(0, n_pool - 1, num_frames)``; if the pool is shorter than
       ``num_frames``, repeat the last frame in the pool.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if target_fps <= 0 or not math.isfinite(target_fps):
        raise ValueError("target_fps must be finite and positive")
    if clip_sec is not None and (not math.isfinite(clip_sec) or clip_sec <= 0):
        raise ValueError("clip_sec must be None or a finite positive number")

    effective_fps = float(native_fps) if (native_fps and math.isfinite(native_fps) and native_fps > 0) else 30.0
    duration_sec = total_frames / effective_fps

    n_resampled = max(1, int(round(duration_sec * target_fps)))
    resampled_indices = [
        min(total_frames - 1, int(round((i / target_fps) * effective_fps)))
        for i in range(n_resampled)
    ]

    truncated_by_clip_sec = False
    if clip_sec is not None:
        max_frames = max(1, int(round(clip_sec * target_fps)))
        truncated_by_clip_sec = len(resampled_indices) > max_frames
        resampled_indices = resampled_indices[:max_frames]

    pool = resampled_indices
    n_pool = len(pool)
    if n_pool >= num_frames:
        positions = np.linspace(0, n_pool - 1, num_frames)
        sample_indices = [pool[int(round(float(p)))] for p in positions]
        padded_frames = 0
    else:
        padded_frames = num_frames - n_pool
        sample_indices = pool + [pool[-1]] * padded_frames

    covered_frames = (sample_indices[-1] - sample_indices[0] + 1) if sample_indices else 0
    coverage = min(1.0, max(0.0, covered_frames / float(total_frames)))
    return {
        "total_frames": int(total_frames),
        "native_fps": float(effective_fps),
        "duration_sec": float(duration_sec),
        "target_fps": float(target_fps),
        "window_mode": "clip_prefix" if clip_sec is not None else "full_duration",
        "clip_sec": float(clip_sec) if clip_sec is not None else None,
        "truncated_by_clip_sec": bool(truncated_by_clip_sec),
        "effective_duration_sec": float(min(duration_sec, clip_sec) if clip_sec is not None else duration_sec),
        "resampled_pool_len": int(n_pool),
        "num_frames": int(num_frames),
        "short_clip_padded": bool(padded_frames > 0),
        "padded_frames": int(padded_frames),
        "unique_sampled_frames": int(len(set(sample_indices))),
        "coverage": float(coverage),
        "sample_indices": sample_indices,
    }


def inspect_video_sampling(
    path: Path,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    target_fps: float = DEFAULT_TARGET_FPS,
    clip_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Inspect video metadata and detect VFR/PTS drift against upstream Decord indices."""
    total_frames = 0
    native_fps = 0.0
    decoder_used = "unknown"
    vfr_suspected = False
    max_pts_drift_sec: Optional[float] = None
    pts_matched_indices: Optional[List[int]] = None

    try:
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), ctx=cpu(0))
        total_frames = len(reader)
        native_fps = float(reader.get_avg_fps()) or 30.0
        decoder_used = "decord"
        timestamps = None
        try:
            ts_pair = reader.get_frame_timestamp(list(range(total_frames)))
            if ts_pair is not None and len(ts_pair) == total_frames:
                timestamps = np.asarray(ts_pair[:, 0], dtype=np.float64)
        except Exception:
            timestamps = None
        del reader
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Unable to open video: {path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
            decoder_used = "opencv"
            timestamps = None
            if total_frames <= 0:
                counted = 0
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    counted += 1
                total_frames = counted
        finally:
            cap.release()

    if total_frames <= 0:
        raise ValueError(f"No readable frames in video: {path}")

    info = compute_phyprobe_frame_indices(
        total_frames,
        native_fps,
        num_frames=num_frames,
        target_fps=target_fps,
        clip_sec=clip_sec,
    )
    info["decoder_inspected"] = decoder_used

    if timestamps is not None and len(timestamps) >= 2:
        t0 = float(timestamps[0])
        rel_ts = timestamps - t0
        deltas = np.diff(rel_ts)
        positive_deltas = deltas[deltas > 0]
        if len(positive_deltas) >= 2:
            median_dt = float(np.median(positive_deltas))
            if median_dt > 0:
                rel_spread = float((np.max(positive_deltas) - np.min(positive_deltas)) / median_dt)
                vfr_suspected = rel_spread > 0.15
        if vfr_suspected:
            effective_dur = float(rel_ts[-1]) if rel_ts[-1] > 0 else info["duration_sec"]
            target_dur = min(effective_dur, clip_sec) if clip_sec is not None else effective_dur
            target_times = np.linspace(0.0, max(0.0, target_dur), num_frames)
            pts_matched_indices = [
                int(np.argmin(np.abs(rel_ts - t))) for t in target_times
            ]
            sampled_pts = [float(rel_ts[idx]) for idx in info["sample_indices"]]
            max_pts_drift_sec = float(
                max(abs(a - b) for a, b in zip(sampled_pts, target_times))
            )

    info["vfr_suspected"] = bool(vfr_suspected)
    info["max_pts_drift_sec"] = max_pts_drift_sec
    info["pts_index_mismatch_count"] = (
        int(sum(1 for a, b in zip(info["sample_indices"], pts_matched_indices) if a != b))
        if pts_matched_indices is not None
        else 0
    )
    return info


def _torch_dtype_from_name(precision: str) -> Any:
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if precision not in mapping:
        raise ValueError(f"Unsupported PhyProbe precision: {precision!r}")
    return mapping[precision]


def _make_vision_only_clip_shim(visual: Any, *, locked_dtype: Any = None) -> Any:
    """Wrap a standalone PE VisionTransformer with the CLIP.encode_image API."""
    import torch.nn as nn
    import torch.nn.functional as F

    class _VisionOnlyCLIPShim(nn.Module):
        def __init__(self, vis: nn.Module, dtype_lock: Any = None) -> None:
            super().__init__()
            self.visual = vis
            self._locked_dtype = dtype_lock

        def encode_image(self, image: Any, normalize: bool = False) -> Any:
            if self._locked_dtype is not None and getattr(image, "dtype", None) != self._locked_dtype:
                image = image.to(dtype=self._locked_dtype)
            x = self.visual(image)
            return F.normalize(x, dim=-1) if normalize else x

        def to(self, *args: Any, **kwargs: Any) -> Any:
            if self._locked_dtype is None:
                return super().to(*args, **kwargs)
            import torch

            filtered_args = []
            for arg in args:
                if isinstance(arg, torch.dtype):
                    filtered_args.append(self._locked_dtype)
                else:
                    filtered_args.append(arg)
            filtered_kwargs = dict(kwargs)
            if "dtype" in filtered_kwargs and filtered_kwargs["dtype"] is not None:
                filtered_kwargs["dtype"] = self._locked_dtype
            return super().to(*filtered_args, **filtered_kwargs)

    return _VisionOnlyCLIPShim(visual, dtype_lock=locked_dtype)


def _load_pe_vision_low_mem(
    pe_mod: Any,
    pe_cfg: Any,
    name: str,
    encoder_ckpt: Path,
    *,
    device: str,
    precision: str,
) -> Any:
    """Stream only visual weights from PE-Core checkpoint into target device/dtype.

    Upstream ``PEModel`` instantiates full fp32 CLIP (9.68 GB including 2.15 GB
    unused text tower) on CPU and loads the checkpoint without ``mmap=True``,
    spiking to ~19.4 GB host RAM and ~14.5 GB VRAM. PhyProbe only calls
    ``CLIP.encode_image(frames)`` (identical to ``self.visual(frames)``), so
    streaming ``visual.*`` via ``mmap=True`` keeps CPU RAM <0.5 GB and VRAM
    ~3.8 GB on T4 fp16 without altering numerical outputs.
    """
    from dataclasses import asdict
    import torch

    if name not in pe_cfg.PE_VISION_CONFIG:
        raise RuntimeError(f"{name} not found in PE_VISION_CONFIG.")

    target_device = torch.device(device)
    target_dtype = _torch_dtype_from_name(precision)
    vis_args = asdict(pe_cfg.PE_VISION_CONFIG[name])

    prev_dtype = torch.get_default_dtype()
    try:
        if target_device.type == "cuda":
            torch.set_default_dtype(target_dtype)
            with torch.device(target_device):
                visual = pe_mod.VisionTransformer(**vis_args)
        else:
            visual = pe_mod.VisionTransformer(**vis_args).to(dtype=target_dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    try:
        raw_sd = torch.load(str(encoder_ckpt), map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        raw_sd = torch.load(str(encoder_ckpt), map_location="cpu", weights_only=True)

    if isinstance(raw_sd, dict):
        if "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        elif "weights" in raw_sd:
            raw_sd = raw_sd["weights"]

    cleaned: Dict[str, Any] = {}
    has_visual_prefix = any(k.replace("module.", "").startswith("visual.") for k in raw_sd)
    for k, v in raw_sd.items():
        nk = k.replace("module.", "")
        if has_visual_prefix:
            if not nk.startswith("visual."):
                continue
            nk = nk[len("visual.") :]
        cleaned[nk] = v

    missing: List[str] = []
    with torch.no_grad():
        for key, dst in visual.state_dict().items():
            src = cleaned.get(key)
            if src is None:
                missing.append(key)
                continue
            dst.copy_(src.to(device=target_device, dtype=dst.dtype))

    del cleaned
    del raw_sd

    param_names = {k for k, _ in visual.named_parameters()}
    missing_params = [k for k in missing if k in param_names]
    if missing_params:
        raise RuntimeError(
            f"PE-Core visual checkpoint missing {len(missing_params)} parameters: "
            f"{missing_params[:5]}"
        )

    visual.eval()
    return _make_vision_only_clip_shim(visual, locked_dtype=target_dtype)


@contextlib.contextmanager
def _pinned_pe_checkpoint(
    encoder_ckpt: Optional[Path],
    *,
    device: str = "cpu",
    precision: str = "float32",
):
    """Temporarily route perception_models loading to a pinned low-memory loader."""
    if encoder_ckpt is None:
        yield
        return
    import core.vision_encoder.config as pe_cfg
    import core.vision_encoder.pe as pe_mod

    orig_cfg_fn = getattr(pe_cfg, "fetch_pe_checkpoint", None)
    orig_pe_fn = getattr(pe_mod, "fetch_pe_checkpoint", None)
    orig_clip_from_config = getattr(pe_mod.CLIP, "from_config", None)

    def _override(name: str, path: Optional[str] = None) -> str:
        if path is None and name == "PE-Core-G14-448":
            return str(encoder_ckpt)
        if orig_cfg_fn is not None:
            return orig_cfg_fn(name, path)
        return str(encoder_ckpt)

    def _clip_from_config_override(
        cls: Any,
        name: str,
        pretrained: bool = False,
        checkpoint_path: Optional[str] = None,
    ) -> Any:
        if pretrained and name == "PE-Core-G14-448":
            ckpt = Path(checkpoint_path) if checkpoint_path else encoder_ckpt
            return _load_pe_vision_low_mem(
                pe_mod,
                pe_cfg,
                name,
                ckpt,
                device=device,
                precision=precision,
            )
        assert orig_clip_from_config is not None
        return orig_clip_from_config(name, pretrained=pretrained, checkpoint_path=checkpoint_path)

    pe_cfg.fetch_pe_checkpoint = _override
    if orig_pe_fn is not None:
        pe_mod.fetch_pe_checkpoint = _override
    if orig_clip_from_config is not None:
        pe_mod.CLIP.from_config = classmethod(_clip_from_config_override)
    try:
        yield
    finally:
        if orig_cfg_fn is not None:
            pe_cfg.fetch_pe_checkpoint = orig_cfg_fn
        if orig_pe_fn is not None:
            pe_mod.fetch_pe_checkpoint = orig_pe_fn
        if orig_clip_from_config is not None:
            pe_mod.CLIP.from_config = orig_clip_from_config


def _resolve_precision(requested: str, device: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Resolve inference precision for the target device without breaking SM<8.0 GPUs."""
    req = str(requested or "auto").lower()
    if req not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported PhyProbe dtype: {requested!r}")
    if not str(device).startswith("cuda"):
        return ("float32" if req == "auto" else req), None
    try:
        import torch

        cap = torch.cuda.get_device_capability(torch.device(device))
    except Exception:
        cap = None
    if req == "auto":
        if cap is not None and cap[0] < 8:
            return "float16", cap
        return "bfloat16", cap
    return req, cap


def _score_batch_with_precision(
    scorer: Any,
    paths: Sequence[Path],
    *,
    fps: float,
    clip_sec: Optional[float],
    batch_size: int,
    precision: str,
    frame_batch_size: int = 16,
) -> List[float]:
    """Score a batch of video paths with bounded frame-chunk VRAM and SM<8.0 fp16 support."""
    if not hasattr(scorer, "_model"):
        raw_scores = scorer.score_batch(
            [str(p) for p in paths],
            fps=fps,
            clip_sec=clip_sec,
            batch_size=batch_size,
        )
        return [float(s) for s in raw_scores]

    import torch
    from phyprobe._preprocess import load_video

    model = scorer._model
    device = scorer.device
    target_dtype = _torch_dtype_from_name(precision)
    use_cuda = device.type == "cuda"
    use_autocast = use_cuda and precision in {"float16", "bfloat16"}
    f_chunk = max(1, int(frame_batch_size))

    if precision == "float16" and not getattr(scorer, "_ayase_fp16_converted", False):
        model.pe_model = model.pe_model.to(device=device, dtype=torch.float16).eval()
        scorer._ayase_fp16_converted = True

    scores: List[float] = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            tensors = [
                load_video(
                    p,
                    num_frames=scorer._frames,
                    height=scorer._height,
                    width=scorer._width,
                    fps=fps,
                    clip_sec=clip_sec,
                )
                for p in chunk
            ]
            batch = torch.cat(tensors, dim=0)
            b_size, channels, t_len, height, width = batch.shape
            frames_cpu = batch.transpose(1, 2).contiguous().view(b_size * t_len, channels, height, width)

            feat_chunks: List[Any] = []
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=target_dtype)
                if use_autocast
                else contextlib.nullcontext()
            )
            with amp_ctx:
                for f_start in range(0, b_size * t_len, f_chunk):
                    sub = frames_cpu[f_start : f_start + f_chunk].to(
                        device=device, dtype=target_dtype, non_blocking=use_cuda
                    )
                    if getattr(model, "_is_vision_only", False):
                        sub_feats = model.pe_model(sub)
                        if sub_feats.dim() == 3:
                            sub_feats = sub_feats.mean(dim=1)
                    else:
                        sub_feats = model.pe_model.encode_image(sub)
                    feat_chunks.append(sub_feats.float())
                feats = torch.cat(feat_chunks, dim=0).view(b_size, t_len, -1)
                pooled = model._pool_features(feats)
                raw = model.quality_head(pooled).squeeze(-1)
            clamped = torch.clamp(raw.float(), 0.0, 1.0)
            scores.extend(float(v) for v in clamped.cpu().tolist())
    return scores


class PhyProbeModule(PipelineModule):
    """Physical consistency violation scorer based on PhyProbe (PE-Core-G14-448)."""

    name = "phyprobe"
    description = "PhyProbe physical consistency violation scorer (PE-Core-G14-448)"
    input_type = "video"
    supports_in_memory_rgb = False
    required_input_capabilities = ("file",)
    borrowed_config_keys = ("scorer", "scorer_fn")
    implementation_status = "implemented"
    provenance = {"phyprobe_violation": "published"}
    metric_groups = {"phyprobe_violation": "motion"}
    metric_info = {
        "phyprobe_violation": (
            "Physical consistency violation score from PhyProbe PE-Core-G14-448 "
            "(0-1, lower=better; uncalibrated — do not apply a universal threshold)"
        ),
    }
    sources = {
        "phyprobe_violation": "PhyProbe (2026) — https://arxiv.org/abs/2609.38377",
    }
    implementation_notes = (
        "Pinned PE-Core-G14-448 + pecore_paper head in an isolated managed environment "
        "(16 FPS resampling, 48 frames, 480x480 gray letterbox)."
    )
    implementation_review = (
        "Offline unit/contract tests and GPU inference verified."
    )
    models = [
        {
            "id": PHYPROBE_REPO_ID,
            "type": "huggingface",
            "task": "PhyProbe stats quality head (pecore_paper.pt)",
            "size": "4.07 MB",
            "auto_download": True,
            "notes": f"Pinned revision {PHYPROBE_HEAD_REVISION}; MIT license",
        },
        {
            "id": PE_CORE_REPO_ID,
            "type": "huggingface",
            "task": "Frozen PE-Core-G14-448 vision encoder",
            "size": "9.68 GB",
            "auto_download": True,
            "notes": f"Pinned revision {PE_CORE_REVISION}; Apache-2.0 license",
        },
    ]
    default_config = {
        "variant": DEFAULT_VARIANT,
        "num_frames": DEFAULT_NUM_FRAMES,
        "image_size": DEFAULT_IMAGE_SIZE,
        "target_fps": DEFAULT_TARGET_FPS,
        "clip_sec": None,
        "batch_size": 4,
        "frame_batch_size": 16,
        "device": "auto",
        "dtype": "auto",
        "checkpoint_path": None,
        "encoder_checkpoint_path": None,
        "head_repo": PHYPROBE_REPO_ID,
        "head_filename": PHYPROBE_HEAD_FILENAME,
        "head_revision": PHYPROBE_HEAD_REVISION,
        "encoder_repo": PE_CORE_REPO_ID,
        "encoder_filename": PE_CORE_FILENAME,
        "encoder_revision": PE_CORE_REVISION,
        "warning_threshold": None,
        "scorer": None,
        "scorer_fn": None,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.variant = str(self.config.get("variant", DEFAULT_VARIANT))
        self.num_frames = int(self.config.get("num_frames", DEFAULT_NUM_FRAMES))
        self.image_size = int(self.config.get("image_size", DEFAULT_IMAGE_SIZE))
        self.target_fps = float(self.config.get("target_fps", DEFAULT_TARGET_FPS))
        raw_clip = self.config.get("clip_sec", None)
        self.clip_sec: Optional[float] = float(raw_clip) if raw_clip is not None else None
        self.batch_size = max(1, int(self.config.get("batch_size", 4)))
        self.frame_batch_size = max(1, int(self.config.get("frame_batch_size", 16)))
        raw_thresh = self.config.get("warning_threshold", None)
        self.warning_threshold: Optional[float] = (
            float(raw_thresh) if raw_thresh is not None else None
        )
        self._scorer: Any = self.config.get("scorer")
        self._scorer_fn: Optional[Callable[..., Any]] = self.config.get("scorer_fn")
        self._device: Optional[str] = None
        self._precision: str = "float32"
        self._cuda_capability: Optional[Tuple[int, int]] = None
        self._backend: Optional[str] = None
        self._ml_available: bool = False
        if self._scorer is not None or self._scorer_fn is not None:
            self._backend = "injected"
            self._ml_available = True

    def on_mount(self) -> None:
        if self._scorer is not None or self._scorer_fn is not None:
            self.setup()
            self._mounted = True
            return
        super().on_mount()

    def setup(self) -> None:
        if self._scorer is not None or self._scorer_fn is not None:
            self._backend = "injected"
            self._ml_available = True
            return
        if self.test_mode:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from phyprobe import PhyProbe

            device = str(self.config.get("device", "auto"))
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._precision, self._cuda_capability = _resolve_precision(
                str(self.config.get("dtype", "auto")), device
            )

            models_dir = self.config.get("models_dir")
            cache_dir = str(Path(models_dir).resolve()) if models_dir else None

            head_override = self.config.get("checkpoint_path")
            if head_override:
                head_path = Path(str(head_override))
            else:
                head_path = Path(
                    hf_hub_download(
                        repo_id=str(self.config.get("head_repo", PHYPROBE_REPO_ID)),
                        filename=str(self.config.get("head_filename", PHYPROBE_HEAD_FILENAME)),
                        revision=str(self.config.get("head_revision", PHYPROBE_HEAD_REVISION)),
                        cache_dir=cache_dir,
                    )
                )

            encoder_override = self.config.get("encoder_checkpoint_path")
            if encoder_override:
                encoder_path: Optional[Path] = Path(str(encoder_override))
            else:
                encoder_path = Path(
                    hf_hub_download(
                        repo_id=str(self.config.get("encoder_repo", PE_CORE_REPO_ID)),
                        filename=str(self.config.get("encoder_filename", PE_CORE_FILENAME)),
                        revision=str(self.config.get("encoder_revision", PE_CORE_REVISION)),
                        cache_dir=cache_dir,
                    )
                )

            with _pinned_pe_checkpoint(
                encoder_path,
                device=device,
                precision=self._precision,
            ):
                self._scorer = PhyProbe(
                    variant=self.variant,
                    checkpoint=head_path,
                    device=device,
                    download=False,
                )
            if self._precision == "float16":
                self._scorer._ayase_fp16_converted = True
            self._backend = f"phyprobe:{self.variant}:{self._precision}"
            self._ml_available = True
        except Exception as exc:
            logger.warning("PhyProbe setup failed: %s", exc)
            self._scorer = None
            self._backend = None
            self._ml_available = False

    def _invoke_batch(self, paths: Sequence[Path]) -> List[float]:
        if self._scorer_fn is not None:
            result = self._scorer_fn(
                list(paths),
                fps=self.target_fps,
                clip_sec=self.clip_sec,
                batch_size=self.batch_size,
            )
            if isinstance(result, (int, float)):
                return [float(result)]
            return [float(v) for v in result]
        if self._scorer is None:
            raise RuntimeError("PhyProbe scorer is not initialized")
        return _score_batch_with_precision(
            self._scorer,
            paths,
            fps=self.target_fps,
            clip_sec=self.clip_sec,
            batch_size=self.batch_size,
            precision=self._precision,
            frame_batch_size=self.frame_batch_size,
        )

    def _record_diag(
        self,
        sample: Sample,
        *,
        status: str,
        score: Optional[float],
        sampling: Optional[Mapping[str, Any]] = None,
        error: Optional[str] = None,
        batch_index: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> None:
        if self.pipeline is None:
            return
        diag: Dict[str, Any] = {
            "variant": self.variant,
            "head_repo": str(self.config.get("head_repo", PHYPROBE_REPO_ID)),
            "head_revision": str(self.config.get("head_revision", PHYPROBE_HEAD_REVISION)),
            "encoder_repo": str(self.config.get("encoder_repo", PE_CORE_REPO_ID)),
            "encoder_revision": str(self.config.get("encoder_revision", PE_CORE_REVISION)),
            "code_revision": PHYPROBE_CODE_REVISION,
            "perception_models_revision": PERCEPTION_MODELS_REVISION,
            "device": self._device or str(self.config.get("device", "auto")),
            "precision": self._precision,
            "cuda_capability": list(self._cuda_capability) if self._cuda_capability else None,
            "batch_size": self.batch_size,
            "chunk_size": chunk_size,
            "batch_index": batch_index,
            "num_frames": self.num_frames,
            "image_size": self.image_size,
            "target_fps": self.target_fps,
            "window_mode": "clip_prefix" if self.clip_sec is not None else "full_duration",
            "clip_sec": self.clip_sec,
            "status": status,
            "score": score,
            "error": error,
        }
        coverage: Optional[float] = None
        if sampling is not None:
            coverage = float(sampling.get("coverage", 0.0))
            diag["sampling"] = {
                k: v for k, v in sampling.items() if k != "sample_indices"
            }
            diag["sample_indices"] = list(sampling.get("sample_indices", ()))
        self.pipeline.record_sidecar(
            sample,
            self.name,
            diag,
            summary={"status": status, "score": score, "window_mode": diag["window_mode"]},
            coverage=coverage,
        )

    def _apply_score(
        self,
        sample: Sample,
        raw_score: float,
        *,
        sampling: Optional[Mapping[str, Any]],
        batch_index: int,
        chunk_size: int,
    ) -> None:
        if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool) or not math.isfinite(raw_score):
            self._apply_failure(
                sample,
                f"non-finite PhyProbe score: {raw_score!r}",
                sampling=sampling,
                batch_index=batch_index,
                chunk_size=chunk_size,
            )
            return
        clamped = float(min(1.0, max(0.0, float(raw_score))))
        if sample.quality_metrics is None:
            sample.quality_metrics = QualityMetrics()
        sample.quality_metrics.phyprobe_violation = clamped
        if self.warning_threshold is not None and clamped > self.warning_threshold:
            sample.validation_issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"High PhyProbe physical violation: {clamped:.3f} "
                        f"(threshold {self.warning_threshold:.3f})"
                    ),
                )
            )
        self._record_diag(
            sample,
            status="ok",
            score=clamped,
            sampling=sampling,
            batch_index=batch_index,
            chunk_size=chunk_size,
        )

    def _apply_failure(
        self,
        sample: Sample,
        reason: str,
        *,
        sampling: Optional[Mapping[str, Any]] = None,
        batch_index: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> None:
        logger.warning("PhyProbe failed on %s: %s", sample.path, reason)
        sample.validation_issues.append(
            ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message=f"PhyProbe skipped unreadable/failed video: {reason}",
            )
        )
        self._record_diag(
            sample,
            status="failed",
            score=None,
            sampling=sampling,
            error=reason,
            batch_index=batch_index,
            chunk_size=chunk_size,
        )

    def _score_chunk(self, chunk: Sequence[Tuple[int, Sample]]) -> None:
        chunk_size = len(chunk)
        valid_items: List[Tuple[int, Sample, Dict[str, Any]]] = []
        for pos, sample in chunk:
            if not sample.path.is_file():
                self._apply_failure(
                    sample,
                    f"video file not found: {sample.path}",
                    batch_index=pos,
                    chunk_size=chunk_size,
                )
                continue
            try:
                sampling = inspect_video_sampling(
                    sample.path,
                    num_frames=self.num_frames,
                    target_fps=self.target_fps,
                    clip_sec=self.clip_sec,
                )
            except Exception as exc:
                self._apply_failure(
                    sample,
                    str(exc),
                    batch_index=pos,
                    chunk_size=chunk_size,
                )
                continue
            valid_items.append((pos, sample, sampling))

        if not valid_items:
            return

        paths = [sample.path for _, sample, _ in valid_items]
        try:
            scores = self._invoke_batch(paths)
            if len(scores) != len(valid_items):
                raise RuntimeError(
                    f"PhyProbe score_batch returned {len(scores)} scores for {len(valid_items)} videos"
                )
            for (pos, sample, sampling), score in zip(valid_items, scores):
                self._apply_score(
                    sample,
                    score,
                    sampling=sampling,
                    batch_index=pos,
                    chunk_size=chunk_size,
                )
            return
        except Exception as batch_exc:
            if len(valid_items) == 1:
                pos, sample, sampling = valid_items[0]
                self._apply_failure(
                    sample,
                    str(batch_exc),
                    sampling=sampling,
                    batch_index=pos,
                    chunk_size=chunk_size,
                )
                return
            logger.warning(
                "PhyProbe batch failed (%s); isolating %d samples individually",
                batch_exc,
                len(valid_items),
            )

        # Isolate corrupt/failing items without losing valid positions in the chunk.
        for pos, sample, sampling in valid_items:
            try:
                single_scores = self._invoke_batch([sample.path])
                if len(single_scores) != 1:
                    raise RuntimeError(
                        f"PhyProbe single fallback returned {len(single_scores)} scores"
                    )
                self._apply_score(
                    sample,
                    single_scores[0],
                    sampling=sampling,
                    batch_index=pos,
                    chunk_size=chunk_size,
                )
            except Exception as item_exc:
                self._apply_failure(
                    sample,
                    str(item_exc),
                    sampling=sampling,
                    batch_index=pos,
                    chunk_size=chunk_size,
                )

    def process_batch(self, samples: List[Sample]) -> List[Sample]:
        if not self._ml_available:
            return samples
        eligible: List[Tuple[int, Sample]] = []
        for idx, sample in enumerate(samples):
            if not sample.is_video or is_in_memory_path(sample.path):
                continue
            eligible.append((idx, sample))

        for start in range(0, len(eligible), self.batch_size):
            self._score_chunk(eligible[start : start + self.batch_size])
        return samples

    def process(self, sample: Sample) -> Sample:
        if not self._ml_available or not sample.is_video or is_in_memory_path(sample.path):
            return sample
        self._score_chunk([(0, sample)])
        return sample
