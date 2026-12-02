"""MM-PCQA point-cloud quality using projected color and PointNet++ patches."""

import hashlib
import importlib
import logging
import math
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from ayase._internvl_regression import _atomic_write
from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_REV = "ec982c16619f2fd9264820de795d47c1addaf7fb"
_SOURCE = f"https://raw.githubusercontent.com/zzc-1998/MM-PCQA/{_REV}"
_WEIGHT_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/mm_pcqa/WPC.pth"
_WEIGHT_SHA256 = "52c2dc33a0d8f1c92841a54935e63d0b38c0d079e8b6b70b541670d36ae383bc"
_SOURCE_FILES = {
    "models/backbones.py": "747df6b1538107079490d7942e4b4328e97963cc1b9465f3267af43e20d8a01e",
    "models/multimodal_pcqa.py": "6dcb71f4ce913e4a037848295080e8348a8dbe70288982e3392da53c6213f62f",
    "models/transformer.py": "54470f35d5d410f96cef6158bc11346dc605c39198d22508577c4e38fbdfd034",
    "utils/pointnet2_utils.py": "69fde82faa0885c42849920555b5f0896c22caeadf48ef60479e8a1c00f396f3",
}


def _load_native(models_dir, checkpoint, device):
    import torch

    stem = f"mm_pcqa/{_REV}"
    target = Path(models_dir).expanduser().resolve() / stem / "source"
    key = hashlib.sha256(str(target).encode()).hexdigest()[:16]
    package_name = f"_ayase_mm_pcqa_{key}"
    for name, digest in _SOURCE_FILES.items():
        path = download_model_file(f"{stem}/upstream/{name}", f"{_SOURCE}/{name}", models_dir)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"MM-PCQA source checksum mismatch: {path}")
        data = re.sub(rb"\bfrom (models|utils)\.", rb"from " + package_name.encode() + rb".\1.", data)
        if name == "models/multimodal_pcqa.py":
            data = data.replace(b"resnet50(pretrained=True)", b"resnet50(pretrained=False)")
        output = target / name
        output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(output, data)
    package = ModuleType(package_name)
    package.__path__ = [str(target)]
    sys.modules.setdefault(package_name, package)
    source = importlib.import_module(f"{package_name}.models.multimodal_pcqa")
    model = source.MM_PCQAnet()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = weights.get("state_dict", weights)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    return model.to(device).eval()


def _normalized(points):
    centered = points - np.mean(points, axis=0)
    scale = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Degenerate MM-PCQA point cloud")
    return centered / scale


def _patches(points):
    from scipy.spatial import cKDTree

    count = min(len(points), 2048)
    distance = np.full(len(points), np.inf)
    anchor = int(np.argmin(np.sum(points * points, axis=1)))
    anchors = []
    for _ in range(6):
        anchors.append(anchor)
        distance = np.minimum(distance, np.sum((points - points[anchor]) ** 2, axis=1))
        anchor = int(np.argmax(distance))
    _, indices = cKDTree(points).query(points[anchors], k=count)
    patches = points[indices]
    if count < 2048:
        patches = patches[:, np.arange(2048) % count]
    return np.ascontiguousarray(patches.transpose(0, 2, 1), dtype=np.float32)


def _projections(points, colors, n_views, size):
    images = []
    for angle in np.linspace(0, 2 * np.pi, n_views, endpoint=False):
        cos, sin = np.cos(angle), np.sin(angle)
        xy = np.column_stack((cos * points[:, 0] + sin * points[:, 2], -points[:, 1]))
        depth = -sin * points[:, 0] + cos * points[:, 2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        coords = np.rint(((xy - (low + high) / 2) / max(float((high - low).max()), 1e-8) + 0.5)
                         * (size - 1)).astype(int)
        coords = np.clip(coords, 0, size - 1)
        pixels = coords[:, 1] * size + coords[:, 0]
        order = np.lexsort((depth, pixels))
        first = np.r_[True, np.diff(pixels[order]) != 0]
        image = np.ones((size * size, 3), dtype=np.float32)
        nearest = order[first]
        image[pixels[nearest]] = colors[nearest]
        images.append(image.reshape(size, size, 3))
    return np.stack(images).transpose(0, 3, 1, 2)


def _read_cloud(path):
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path), remove_nan_points=True, remove_infinite_points=True)
    points = np.asarray(cloud.points)
    if len(points) < 3:
        raise ValueError("MM-PCQA needs at least three finite points")
    colors = np.asarray(cloud.colors) if cloud.has_colors() else np.full(points.shape, 0.5)
    return points, colors


class MMPCQAModule(PipelineModule):
    name = "mm_pcqa"
    description = "MM-PCQA multimodal point-cloud quality with trained WPC fusion"
    input_type = "point cloud"
    supports_expert_backend = True
    implementation_status = "implemented"
    implementation_notes = "Source and both modalities wired with mirrored author WPC checkpoint."
    provenance = "adapted"
    sources = {"*": "https://github.com/zzc-1998/MM-PCQA"}
    implementation_review = 'Official WPC.pth MM_PCQAnet checkpoint validated end-to-end on CPU/GPU.'
    deviations = {"*": "CPU orthographic rasterization and deterministic patch anchors."}
    default_config = {"n_views": 4, "render_size": 224, "checkpoint": None, "device": "auto"}
    models = [{"id": "mm_pcqa/WPC.pth", "type": "huggingface", "url": _WEIGHT_URL, "auto_download": True,
               "size": "202 MB", "task": "Author-trained MM-PCQA WPC regression model"}]
    metric_groups = {"mm_pcqa_score": "nr_quality"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._device = "cpu"

    @property
    def _ml_available(self):
        return self._model is not None

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device

            root = Path(self.config.get("models_dir", "models")).expanduser()
            override = self.config.get("checkpoint")
            if override:
                path = Path(override).expanduser()
                if not path.is_file():
                    logger.warning("MM-PCQA checkpoint override not found: %s", path)
                    return
            else:
                url = resolve_assets_url(_WEIGHT_URL, self.config)
                path = download_model_file("mm_pcqa/WPC.pth", url, str(root))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != _WEIGHT_SHA256:
                    raise ValueError(f"MM-PCQA checkpoint checksum mismatch: {path}")
            self._device = resolve_torch_device(self.config["device"])
            self._model = _load_native(root, path, self._device)
        except Exception as exc:
            logger.warning("MM-PCQA setup failed: %s", exc)

    def process(self, sample: Sample) -> Sample:
        if self._model is None or sample.path.suffix.lower() not in {".ply", ".pcd"}:
            return sample
        try:
            import torch

            points, colors = _read_cloud(sample.path)
            points = _normalized(points)
            views = _projections(points, colors, max(1, int(self.config["n_views"])),
                                 max(32, int(self.config["render_size"])))
            images = torch.from_numpy(views).float().unsqueeze(0).to(self._device)
            patches = torch.from_numpy(_patches(points)).unsqueeze(0).to(self._device)
            mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
            std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
            with torch.inference_mode():
                score = float(self._model(((images - mean) / std).contiguous(), patches).item())
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.mm_pcqa_score = score
        except Exception as exc:
            logger.warning("MM-PCQA failed: %s", exc)
        return sample

    def on_dispose(self):
        self._model = None
        super().on_dispose()
