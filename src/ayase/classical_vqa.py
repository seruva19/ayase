"""Run published MATLAB video feature extractors with a private Octave fallback."""

import logging
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.managed_native import ensure_managed_native_environment, managed_native_executable
from ayase.managed_runtime import _SetupLock
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_PACKAGES = "pkg load image; pkg load signal; pkg load statistics;"


def checked_asset(module, url, checksum):
    filename = url.rsplit("/", 1)[-1]
    return download_model_file(
        f"{module.name}/{filename}", resolve_assets_url(url, module.config),
        module.config.get("models_dir", "models"), sha256=checksum,
    )


def unpack_asset(module, url, checksum):
    archive = checked_asset(module, url, checksum)
    target = archive.parent / checksum
    with _SetupLock(archive.parent / (checksum + ".lock")):
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
                root = Path(tmp) / "files"
                root.mkdir()
                with zipfile.ZipFile(archive) as z:
                    for member in z.infolist():
                        if root.resolve() not in (root / member.filename).resolve().parents:
                            raise ValueError("Invalid asset archive path")
                    z.extractall(root)
                root.replace(target)
    return target


def octave_runtime(models_dir):
    system = shutil.which("octave-cli")
    if system and subprocess.run(
        [system, "--no-init-file", "--quiet", "--eval", _PACKAGES],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
    ).returncode == 0:
        return system, {}
    python = ensure_managed_native_environment(
        "vqa-octave", ("octave=10.3", "octave-image=2.20", "octave-signal=1.4",
                       "octave-statistics=1.8"), models_dir,
    )
    executable = managed_native_executable(python, "octave-cli")
    prefix = executable.parent.parent
    return str(executable), {"OCTAVE_HOME": str(prefix),
                             "PATH": str(executable.parent) + os.pathsep + os.environ.get("PATH", "")}


def video_features(module, path, expression):
    import cv2
    import imageio_ffmpeg
    from scipy.io import loadmat

    cap = cv2.VideoCapture(str(path))
    try:
        w, h = (int(cap.get(field)) for field in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps < 1 or min(w, h) < 32 or w % 2 or h % 2:
        raise ValueError("Feature extraction requires even frame dimensions and a known frame rate")
    with tempfile.TemporaryDirectory(prefix="ayase-vqa-") as tmp:
        yuv = Path(tmp, "input.yuv")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path),
                        "-map", "0:v:0", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                        "-f", "rawvideo", str(yuv)], check=True, timeout=1800)
        output = Path(tmp, "features.mat")
        # All media paths enter Octave as environment values, never as expressions.
        program = ("warning('off','all');" + _PACKAGES + "addpath(genpath(pwd));rng(42);"
                   "p=getenv('AYASE_VQA_YUV');" + f"w={w};h={h};fps={round(fps)};"
                   + expression + ";save('-mat',getenv('AYASE_VQA_RESULT'),'v');")
        with tempfile.TemporaryFile() as errors:
            result = subprocess.run(
                [module._octave, "--no-init-file", "--quiet", "--eval", program], cwd=module._source,
                env={**os.environ, **module._octave_env, "AYASE_VQA_YUV": str(yuv), "AYASE_VQA_RESULT": str(output)},
                stdout=subprocess.DEVNULL, stderr=errors, timeout=3600,
            )
            if result.returncode:
                errors.seek(max(0, errors.tell() - 1600))
                raise RuntimeError(errors.read().decode(errors="replace"))
        return np.asarray(loadmat(output)["v"], dtype=np.float64)


def predict_rbf(parameters, features):
    """Evaluate a portable scaled RBF-SVR without deserializing sklearn objects."""
    x = np.asarray(features, dtype=np.float64).reshape(-1)
    if x.shape != parameters["scale"].shape:
        raise ValueError("Features do not match the released regressor dimensions")
    x = np.nan_to_num(x, nan=0, posinf=0, neginf=0) * parameters["scale"] + parameters["offset"]
    weights = np.exp(-parameters["gamma"] * np.sum((parameters["sv"] - x)**2, axis=1))
    return float((weights @ parameters["alpha"] + parameters["bias"]).item())

class OctaveVideoQualityModule(PipelineModule):
    """Shared lifecycle for published video features and their calibrated predictor."""

    def setup(self):
        if self.test_mode:
            return
        self._source = unpack_asset(self, *self.feature_archive)
        with np.load(checked_asset(self, *self.parameters)) as data:
            self._parameters = dict(data)
        self._octave, self._octave_env = octave_runtime(self.config.get("models_dir", "models"))

    def process(self, sample):
        if not sample.is_video or not getattr(self, "_octave", None):
            return sample
        try:
            features = video_features(self, sample.path, self.expression)
            score = self.score_features(features, sample.path)
            if score is not None and np.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                setattr(sample.quality_metrics, self.metric_field, float(score))
        except Exception as exc:
            logger.warning("%s failed for %s: %s", self.name, sample.path, exc)
        return sample


def frame_embeddings(path, fps_offset, encoder, device, *, tiled=False):
    """Average pretrained CNN features at the published per-second frame offsets."""
    import cv2
    import torch

    cap = cv2.VideoCapture(str(path))
    try:
        rate = round(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if rate <= 0:
            raise ValueError("Missing video cadence")
        if tiled:
            indices = [i + offset for i in range(0, count-rate+1, rate) for offset in (0, rate//2)]
        else:
            indices = range(int(rate*fps_offset), count-1, rate)
        vectors = []
        with torch.inference_mode():
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i}")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if tiled:
                    patches = (rgb[y:y+299, x:x+299] for y in range(0, rgb.shape[0]-298, 299)
                               for x in range(0, rgb.shape[1]-298, 299))
                else:
                    patches = [cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)]
                activation = []
                for patch in patches:
                    image = torch.from_numpy(np.ascontiguousarray(patch)).to(device).permute(2,0,1)[None].float() / 255
                    mean = image.new_tensor([.485,.456,.406])[None,:,None,None]
                    std = image.new_tensor([.229,.224,.225])[None,:,None,None]
                    activation.append(encoder((image-mean)/std).flatten().cpu().numpy())
                if not activation:
                    raise ValueError("NDNetGaming needs a complete 299-pixel patch")
                vectors.append(np.mean(activation, axis=0))
        if not vectors:
            raise ValueError("Video contains no complete sampling interval")
        return np.mean(vectors, axis=0)
    finally:
        cap.release()
