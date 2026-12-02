"""HDR-VDP-3 quality and JOD scores through the official Octave implementation."""

import hashlib
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from ayase._hdr_frames import HDRFrameReader, paired_times
from ayase.base_modules import ReferenceBasedModule
from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample

logger = logging.getLogger(__name__)
_TOOLBOX = "hdrvdp-3.0.7"
_TOOLBOX_URL = f"https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/hdr_vdp/{_TOOLBOX}.zip"
_TOOLBOX_SHA = "baa5c25cca2e38176345a2a5423793459fbf571282396640c5e4ac85bf8381b3"
_WIN_OCTAVE = "octave-9.4.0-w64.zip"
_WIN_OCTAVE_URL = f"https://ftp.gnu.org/gnu/octave/windows/{_WIN_OCTAVE}"
_SCRIPT = r"""args = argv();
pkg load statistics;
pkg load image;
addpath(args{1});
load(args{2});
res = hdrvdp3('quality', distorted, reference, args{3}, str2double(args{4}), ...
              {'use_gpu', false, 'quiet', true});
fprintf('AYASE_HDRVDP %.17g %.17g\n', res.Q, res.Q_JOD);
"""


def _extract(archive, target, required):
    from ayase.managed_runtime import _SetupLock

    root = target.parent
    with _SetupLock(root / (target.name + ".lock")):
        existing = sorted(target.rglob(required))
        if existing:
            return existing[0]
        with TemporaryDirectory(prefix=target.name + "-", dir=root) as work:
            scratch = Path(work) / "tree"
            scratch.mkdir()
            with zipfile.ZipFile(archive) as bundle:
                for name in bundle.namelist():
                    if not (scratch / name).resolve().is_relative_to(scratch):
                        raise ValueError(f"Unsafe archive member: {name}")
                bundle.extractall(scratch)
            candidates = sorted(scratch.rglob(required))
            if not candidates:
                raise ValueError(f"Archive does not contain {required}")
            relative = candidates[0].relative_to(scratch)
            scratch.replace(target)
        return target / relative


def _resolve_octave(config):
    override = config.get("octave")
    if override is not None:
        executable = shutil.which(os.fspath(override))
        if not executable:
            raise FileNotFoundError(f"Octave executable not found: {override}")
        return Path(executable)
    executable = shutil.which("octave-cli") or shutil.which("octave")
    if executable:
        return Path(executable)
    models_dir = config.get("models_dir", "models")
    if os.name == "nt":
        archive = download_model_file(f"hdrvdp/{_WIN_OCTAVE}", _WIN_OCTAVE_URL, models_dir)
        return _extract(archive, archive.parent / _WIN_OCTAVE.removesuffix(".zip"), "octave-cli.exe")
    from ayase.managed_native import ensure_managed_native_environment, managed_native_executable

    interpreter = ensure_managed_native_environment(
        "hdrvdp-octave", ("octave=10.3.0", "octave-image", "octave-statistics"), models_dir,
    )
    return managed_native_executable(interpreter, "octave-cli")


def _toolbox(config):
    models_dir = config.get("models_dir", "models")
    archive = download_model_file(f"hdrvdp/{_TOOLBOX}.zip", resolve_assets_url(_TOOLBOX_URL, config), models_dir)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != _TOOLBOX_SHA:
        raise ValueError("HDR-VDP toolbox checksum mismatch")
    return _extract(archive, archive.parent / _TOOLBOX, "hdrvdp3.m").parent


def _pq_nits(signal):
    m1, m2 = 2610 / 16384, 2523 / 32
    c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
    power = signal ** (1 / m2)
    return 10000 * (np.maximum(power - c1, 0) / (c2 - c3 * power)) ** (1 / m1)


def _display_input(rgb48, stream):
    rgb = rgb48.astype(np.float64) / 65535
    if stream.transfer == "smpte2084":
        if stream.primaries != "bt2020":
            raise ValueError("HDR-VDP PQ inputs require BT.2020 primaries")
        return _pq_nits(rgb), "rgb-bt.2020"
    if stream.transfer not in {"unknown", "bt709", "iec61966-2-1", "smpte170m"}:
        raise ValueError(f"Unsupported HDR-VDP transfer function: {stream.transfer}")
    if stream.primaries not in {"unknown", "bt709"}:
        raise ValueError(f"Unsupported HDR-VDP SDR primaries: {stream.primaries}")
    return rgb, "sRGB-display"


def _measure(octave, toolbox, distorted, reference, encoding, ppd, work_dir):
    from scipy.io import savemat

    with TemporaryDirectory(prefix="hdrvdp-", dir=work_dir) as work:
        root = Path(work)
        script = root / "score.m"
        script.write_text(_SCRIPT, encoding="utf-8")
        data = root / "input.mat"
        savemat(data, {"distorted": distorted, "reference": reference})
        result = subprocess.run(
            [str(octave), "--quiet", "--no-init-file", "--no-site-file",
             str(script), str(toolbox), str(data), encoding, str(ppd)],
            capture_output=True, check=True, text=True, timeout=180,
        )
    for line in result.stdout.splitlines():
        if line.startswith("AYASE_HDRVDP "):
            _, raw, jod = line.split()
            scores = float(raw), float(jod)
            if all(math.isfinite(value) for value in scores):
                return scores
    raise ValueError("HDR-VDP did not return finite quality scores")


class HDRVDPModule(ReferenceBasedModule):
    name = "hdr_vdp"
    description = "HDR-VDP-3 visual difference and quality (higher is better)"
    input_type = "image+video +ref"
    implementation_status = "implemented"
    provenance = "adapted"
    sources = {"*": "https://hdrvdp.sourceforge.net/wiki/"}
    implementation_notes = 'HDR-VDP-3 visual difference and quality (higher is better).'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Arithmetic pooling of image scores over matched video timestamps."}
    metric_field = "hdr_vdp"
    default_config = {"subsample": 5, "pixels_per_degree": 60, "octave": None}
    models = [{"id": _TOOLBOX, "type": "other", "url": _TOOLBOX_URL,
               "task": "Official HDR-VDP-3 Octave toolbox"}]
    metric_groups = {"hdr_vdp": "hdr", "hdr_vdp_jod": "hdr"}
    metric_info = {"hdr_vdp": "HDR-VDP-3 quality correlate",
                   "hdr_vdp_jod": "HDR-VDP-3 quality correlate on its JOD scale"}

    def __init__(self, config=None):
        super().__init__(config)
        self._reader = self._octave = self._toolbox = self._work_dir = None
        self._ml_available = False
        self._backend = "unavailable"

    def setup(self):
        if self.test_mode:
            self._ml_available = False
            self._backend = "unavailable"
            return
        try:
            models_dir = self.config.get("models_dir", "models")
            work_dir = Path(models_dir).resolve() / "hdrvdp" / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            octave, toolbox = _resolve_octave(self.config), _toolbox(self.config)
            self._reader = HDRFrameReader(models_dir)
            self._octave, self._toolbox, self._work_dir = octave, toolbox, work_dir
            self._ml_available = True
            self._backend = "octave"
        except Exception as exc:
            self._ml_available = False
            self._backend = "unavailable"
            logger.warning("HDR-VDP setup failed: %s", exc)

    def _scores(self, path, reference_path):
        if self._reader is None:
            return None
        dist, ref = self._reader.probe(path), self._reader.probe(reference_path)
        width, height = min(dist.width, ref.width), min(dist.height, ref.height)
        ppd = float(self.config["pixels_per_degree"])
        if not math.isfinite(ppd) or ppd <= 0:
            raise ValueError("pixels_per_degree must be positive and finite")
        scores = []
        for seconds in paired_times(dist, ref, int(self.config["subsample"])):
            distorted, encoding = _display_input(self._reader.frame(path, seconds, width, height), dist)
            reference, reference_encoding = _display_input(
                self._reader.frame(reference_path, seconds, width, height), ref,
            )
            if encoding != reference_encoding:
                raise ValueError("HDR-VDP quality inputs must share display encoding")
            scores.append(_measure(
                self._octave, self._toolbox, distorted, reference, encoding, ppd, self._work_dir,
            ))
        raw, jod = np.mean(scores, axis=0)
        return float(raw), float(jod)

    def compute_reference_score(self, sample_path, reference_path):
        result = self._scores(sample_path, reference_path)
        return result[0] if result is not None else None

    def process(self, sample: Sample) -> Sample:
        reference = sample.reference_path
        if self._reader is None or reference is None or not reference.is_file():
            return sample
        try:
            scores = self._scores(sample.path, reference)
            if scores is not None:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.hdr_vdp, sample.quality_metrics.hdr_vdp_jod = scores
        except Exception as exc:
            logger.warning("HDR-VDP failed: %s", exc)
        return sample
