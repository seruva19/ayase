"""Score 3D Gaussian scene aesthetics with the render-free Aes3DGSNet."""

import hashlib
import importlib.util
import logging
import math
from pathlib import Path

import numpy as np

from ayase.config import download_model_file
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_GS_EXTENSIONS = {".ply", ".splat"}
_SH_C0 = 0.28209479177387814
_REV = "5f973a40cbdd162695f24c86a46773f3bee13189"
_SOURCE = f"https://raw.githubusercontent.com/LouckXu/Aes3D/{_REV}/model.py"
_SOURCE_HASH = "31592f890af1fb9a578209f9102f24f3ce886390a37a275bab53fc7daa5970b0"
_SPLAT = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3),
                   ("rgba", "u1", 4), ("rotation", "u1", 4)])


def _read_gaussians(path):
    if path.suffix.lower() == ".splat":
        if path.stat().st_size % _SPLAT.itemsize:
            raise ValueError("Invalid 32-byte .splat record stream")
        splats = np.memmap(path, mode="r", dtype=_SPLAT)
        coords, scale, rgba = splats["xyz"], splats["scale"], splats["rgba"].astype(np.float32) / 255
        rotation = (splats["rotation"].astype(np.float32) - 128) / 128
        return _valid_arrays(coords, rgba[:, :3], scale, rgba[:, 3], rotation)

    from plyfile import PlyData
    from scipy.special import expit

    vertices = PlyData.read(str(path), mmap="r")["vertex"].data
    fields = set(vertices.dtype.names or ())
    required = {*(f"f_dc_{i}" for i in range(3)), *(f"scale_{i}" for i in range(3)), "opacity", "x", "y", "z"}
    if not required <= fields:
        raise ValueError("PLY has no standard 3DGS vertex attributes")
    coords = np.column_stack([vertices[axis] for axis in "xyz"])
    sh = np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)])
    scale = np.column_stack([vertices[f"scale_{i}"] for i in range(3)])
    quaternion_fields = [f"rot_{i}" for i in range(4)]
    if all(name in fields for name in quaternion_fields):
        rotation = np.column_stack([vertices[name] for name in quaternion_fields])
    else:
        rotation = np.tile([1, 0, 0, 0], (len(coords), 1))
    return _valid_arrays(
        coords, np.clip(0.5 + _SH_C0 * sh, 0, 1),
        np.exp(np.clip(scale, -25, 15)), expit(vertices["opacity"]), rotation,
    )


def _valid_arrays(coords, colors, scale, opacity, rotation):
    rotation = np.asarray(rotation, dtype=np.float64)
    norm = np.linalg.norm(rotation, axis=1)
    rotation[norm == 0] = [1, 0, 0, 0]
    norm[norm == 0] = 1
    rotation /= norm[:, None]
    valid = (
        np.isfinite(coords).all(axis=1) & np.isfinite(colors).all(axis=1)
        & np.isfinite(scale).all(axis=1) & (scale > 0).all(axis=1)
        & np.isfinite(opacity) & np.isfinite(rotation).all(axis=1)
    )
    if not valid.any():
        raise ValueError("Scene contains no valid Gaussians")
    return tuple(np.asarray(values[valid], dtype=np.float32) for values in (coords, colors, scale, opacity, rotation))


def _farthest_points(points, count, candidate_limit=32768):
    rng = np.random.default_rng(42)
    pool = np.arange(len(points))
    if len(pool) <= count:
        return pool
    if len(pool) > candidate_limit:
        pool = np.sort(rng.choice(pool, candidate_limit, replace=False))
    locations = points[pool]
    best = np.full(len(pool), np.inf)
    result = []
    current = int(np.argmax(np.sum((locations - locations.mean(axis=0)) ** 2, axis=1)))
    for _ in range(count):
        result.append(pool[current])
        distances = np.sum((locations - locations[current]) ** 2, axis=1)
        np.minimum(best, distances, out=best)
        best[current] = -1
        current = int(np.argmax(best))
    return np.asarray(result)


class Aes3DGSModule(PipelineModule):
    name = "aes3d_gs"
    description = "Aes3DGSNet Gaussian scene aesthetics without rendering"
    input_type = "3d"
    implementation_status = "unimplemented"
    requires_external_backend = True
    implementation_notes = "Published model architecture is available; trained author weights could not be located."
    default_config = {"model_path": None, "cameras_path": None, "extrinsic_convention": "w2c",
                      "max_points": 2048, "max_views": 32, "device": "auto"}
    models = [{"id": "Aes3DGSNet", "type": "local", "auto_download": False,
               "task": "Aesthetic assessment from Gaussian centers, colors and camera geometry"}]
    provenance = "adapted"
    sources = {"*": "https://github.com/LouckXu/Aes3D"}
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Render-free Aes3DGSNet architecture is wired for .ply/.splat inputs; trained author weights are not publicly released.'}
    metric_info = {"aes3d_score": "Aesthetic rating from Gaussian centers and SH-DC colors (0–1)"}
    metric_groups = {"aes3d_score": "aesthetic"}

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode or not self.config["model_path"]:
            return
        try:
            import torch

            from ayase.runtime import resolve_torch_device

            source = download_model_file(
                f"aes3d/{_REV}/model.py", _SOURCE, str(self.config.get("models_dir", "models")),
            )
            if hashlib.sha256(source.read_bytes()).hexdigest() != _SOURCE_HASH:
                raise ValueError("Aes3D architecture source checksum mismatch")
            spec = importlib.util.spec_from_file_location("_ayase_aes3d", source)
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load Aes3D architecture")
            author = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(author)
            weights = torch.load(self.config["model_path"], map_location="cpu", weights_only=True)
            model = author.Aes3DGSNet()
            model.load_state_dict(weights.get("model_state", weights))
            self._device = resolve_torch_device(self.config["device"])
            self._model = model.to(self._device).eval()
        except Exception as exc:
            logger.warning("Aes3D setup failed: %s", exc)

    def _infer(self, coords, colors, cameras_path):
        import torch

        if cameras_path.suffix.lower() == ".npz":
            with np.load(cameras_path, allow_pickle=False) as data:
                extrinsics = np.asarray(data["extrinsic"], dtype=np.float32)
                intrinsics = np.asarray(data["intrinsic"], dtype=np.float32)
        else:
            data = torch.load(cameras_path, map_location="cpu", weights_only=True)
            extrinsics = np.asarray(data["extrinsic"], dtype=np.float32)
            intrinsics = np.asarray(data["intrinsic"], dtype=np.float32)
        if (
            extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4)
            or intrinsics.shape != (len(extrinsics), 3, 3) or not len(extrinsics)
            or not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all()
        ):
            raise ValueError("Aes3D expects paired normalized camera extrinsics and intrinsics")
        convention = self.config["extrinsic_convention"]
        if convention == "c2w":
            extrinsics = np.linalg.inv(extrinsics)
        elif convention != "w2c":
            raise ValueError("Aes3D extrinsic_convention must be w2c or c2w")
        center = coords.mean(axis=0)
        scale = max(float(np.quantile(np.linalg.norm(coords - center, axis=1), 0.95)), 1e-4)
        coords = (coords - center) / scale
        extrinsics = extrinsics.copy()
        extrinsics[:, :3, 3] = (extrinsics[:, :3, 3] + extrinsics[:, :3, :3] @ center) / scale
        count = min(len(extrinsics), max(1, int(self.config["max_views"])))
        indices = np.rint(np.linspace(0, len(extrinsics) - 1, count)).astype(int)
        batch = {
            "coords": coords, "colors": colors, "point_mask": np.ones(len(coords), dtype=bool),
            "extrinsics": extrinsics[indices], "intrinsics": intrinsics[indices],
            "view_mask": np.ones(count, dtype=bool),
        }
        tensors = {name: torch.as_tensor(value, device=self._device)[None] for name, value in batch.items()}
        with torch.inference_mode():
            return float(self._model(tensors)["pred"].item())

    def process(self, sample: Sample) -> Sample:
        if self._model is None or sample.path.suffix.lower() not in _GS_EXTENSIONS:
            return sample
        try:
            configured = sample.metadata.get("aes3d_cameras", self.config["cameras_path"])
            cameras = Path(configured) if configured else sample.path.with_suffix(".cameras.npz")
            if not cameras.is_file() and not configured:
                cameras = sample.path.parent / "cameras.pt"
            if not cameras.is_file():
                return sample
            coords, colors, *_ = _read_gaussians(sample.path)
            points = _farthest_points(coords, max(1, min(2048, int(self.config["max_points"]))))
            score = self._infer(coords[points], colors[points], cameras)
            if math.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.aes3d_score = max(0.0, min(1.0, score))
        except Exception as exc:
            logger.warning("Aes3D could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = None
        super().on_dispose()
