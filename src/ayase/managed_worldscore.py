"""Automatic provisioning for the official WorldScore CUDA evaluator stack.

Provisions pinned upstream sources (WorldScore, DROID-SLAM/lietorch/eigen,
Grounded-Segment-Anything, SEA-RAFT, SAM2, and Mamba), a private micromamba
Linux CUDA 12.8 environment, and Hugging Face mirrored checkpoints under
``models_dir/.ayase/worldscore``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ayase.config import download_model_file, resolve_assets_url
from ayase.managed_native import _micromamba
from ayase.managed_runtime import _SetupLock

logger = logging.getLogger(__name__)

WORLDSCORE_COMMIT = "096c75fc4ada9c7d92e03140c3c1f0c8f383b61f"
DROID_SLAM_COMMIT = "8016d2b9b72b101a3e9ac804ebf20b4c654dc291"
DROID_EIGEN_COMMIT = "3d4ba855e014987cad86d62a8dff533492255695"
LIETORCH_COMMIT = "0fa9ce8ffca86d985eca9e189a99690d6f3d4df6"
LIETORCH_EIGEN_COMMIT = "824272cde8ca2541e8b67b0887f5ded92b128d1f"
GROUNDED_SAM_COMMIT = "126abe633ffe333e16e4a0a4e946bc1003caf757"
SEA_RAFT_COMMIT = "f41d0a7ebff0e09def0f8ba9ebfd961686013b41"
SAM2_COMMIT = "acdad3204d4aeeecee6db7dc0d3444af4507eec6"
MAMBA_COMMIT = "10b5d6358f27966f6a40e4bf0baa17a460688128"
WORLDSCORE_DATASET_REPO = "Howieeeee/WorldScore"

_ARCHIVE_LAYOUT: Tuple[Tuple[str, str, str], ...] = (
    (
        "worldscore",
        f"https://github.com/haoyi-duan/WorldScore/archive/{WORLDSCORE_COMMIT}.tar.gz",
        "",
    ),
    (
        "droid_slam",
        f"https://github.com/princeton-vl/DROID-SLAM/archive/{DROID_SLAM_COMMIT}.tar.gz",
        "thirdparty/DROID-SLAM",
    ),
    (
        "droid_eigen",
        f"https://gitlab.com/libeigen/eigen/-/archive/{DROID_EIGEN_COMMIT}/eigen-{DROID_EIGEN_COMMIT}.tar.gz",
        "thirdparty/DROID-SLAM/thirdparty/eigen",
    ),
    (
        "lietorch",
        f"https://github.com/princeton-vl/lietorch/archive/{LIETORCH_COMMIT}.tar.gz",
        "thirdparty/DROID-SLAM/thirdparty/lietorch",
    ),
    (
        "lietorch_eigen",
        f"https://gitlab.com/libeigen/eigen/-/archive/{LIETORCH_EIGEN_COMMIT}/eigen-{LIETORCH_EIGEN_COMMIT}.tar.gz",
        "thirdparty/DROID-SLAM/thirdparty/lietorch/eigen",
    ),
    (
        "grounded_sam",
        f"https://github.com/IDEA-Research/Grounded-Segment-Anything/archive/{GROUNDED_SAM_COMMIT}.tar.gz",
        "thirdparty/Grounded-Segment-Anything",
    ),
    (
        "sea_raft",
        f"https://github.com/princeton-vl/SEA-RAFT/archive/{SEA_RAFT_COMMIT}.tar.gz",
        "thirdparty/SEA-RAFT",
    ),
    (
        "sam2",
        f"https://github.com/haoyi-duan/sam2/archive/{SAM2_COMMIT}.tar.gz",
        "thirdparty/sam2",
    ),
    (
        "mamba",
        f"https://github.com/state-spaces/mamba/archive/{MAMBA_COMMIT}.tar.gz",
        "thirdparty/mamba",
    ),
)

WORLDSCORE_CHECKPOINTS: Dict[str, Tuple[str, Optional[str]]] = {
    "droid.pth": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/worldscore/droid.pth",
        "46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526",
    ),
    "models.zip": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/worldscore/models.zip",
        "4be6101b271f58ec49866da5cf609fd17e86e9cae2483f70630ef4a295dc66bd",
    ),
    "groundingdino_swint_ogc.pth": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/t2v_compbench/groundingdino_swint_ogc.pth",
        None,
    ),
    "sam_vit_h_4b8939.pth": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/t2v_compbench/sam_vit_h_4b8939.pth",
        None,
    ),
    "sam2.1_hiera_base_plus.pt": (
        "https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt",
        None,
    ),
    "VFIMamba.pkl": (
        "https://huggingface.co/MCG-NJU/VFIMamba_ckpts/resolve/main/ckpt/VFIMamba.pkl",
        None,
    ),
}
SEA_RAFT_SAFETENSORS_URL = (
    "https://huggingface.co/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/resolve/main/model.safetensors"
)

_CONDA_PACKAGES: Tuple[str, ...] = (
    "python=3.10",
    "pip",
    "wheel",
    "setuptools=75.8.2",
    "ninja",
    "cmake",
    "suitesparse",
    "cuda-toolkit=12.8",
    "cuda-nvcc=12.8",
    "gcc_linux-64=13",
    "gxx_linux-64=13",
    "ffmpeg=7.1.1",
)

_TORCH_PACKAGES: Tuple[str, ...] = (
    "torch==2.7.1+cu128",
    "torchvision==0.22.1+cu128",
    "torchaudio==2.7.1+cu128",
)

_PYTHON_PACKAGES: Tuple[str, ...] = (
    "numpy==1.26.4",
    "scipy",
    "opencv-python",
    "tqdm",
    "matplotlib",
    "pyyaml",
    "open3d",
    "tensorboard",
    "gdown",
    "yacs",
    "loguru",
    "einops",
    "timm",
    "imageio",
    "spacy",
    "catalogue",
    "pyiqa",
    "torchmetrics",
    "pytorch_lightning",
    "cvxpy",
    "av",
    "python-dotenv",
    "omegaconf",
    "submitit",
    "structlog",
    "pyfiglet",
    "fire",
    "hydra-core",
    "requests",
    "safetensors",
    "huggingface-hub==0.36.2",
    "transformers==4.51.3",
    "iopath",
    "pycocotools",
    "supervision",
    "addict",
    "yapf",
    "evo",
    "cython",
    "packaging<25",
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
)


def _assert_supported_platform() -> None:
    machine = platform.machine().lower()
    if sys.platform != "linux" or machine not in {"x86_64", "amd64"}:
        raise RuntimeError(
            "Automatic WorldScore CUDA evaluator provisioning requires Linux x86_64 with an NVIDIA GPU; "
            f"current platform is {sys.platform}/{machine}"
        )


def _extract_tarball_strip_top(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as bundle:
        members = bundle.getmembers()
        if not members:
            raise RuntimeError(f"Empty archive: {archive}")
        top = members[0].name.split("/", 1)[0]
        dest_resolved = destination.resolve()
        for member in members:
            parts = member.name.split("/", 1)
            if parts[0] != top or len(parts) == 1 or not parts[1]:
                continue
            rel = parts[1]
            target = (dest_resolved / rel).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Unsafe archive member path: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = bundle.extractfile(member)
                if extracted is not None:
                    with extracted, target.open("wb") as out:
                        shutil.copyfileobj(extracted, out)


def _download_archive(url: str, target_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="ayase-ws-src-") as tmp:
        archive = Path(tmp) / "archive.tar.gz"
        with urllib.request.urlopen(url, timeout=300) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        _extract_tarball_strip_top(archive, target_dir)


def patch_worldscore_sources(source_root: Path, cuda_arch: str = "8.0;8.6;8.9;9.0;12.0+PTX") -> int:
    """Patch pinned WorldScore C++/CUDA sources for PyTorch 2.7+ and target CUDA arch."""
    patched = 0
    gencode_flags: list[str] = []
    for entry in cuda_arch.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        with_ptx = entry.endswith("+PTX")
        digits = entry.replace("+PTX", "").replace(".", "")
        if not digits.isdigit():
            continue
        gencode_flags.append(f"-gencode=arch=compute_{digits},code=sm_{digits}")
        if with_ptx:
            gencode_flags.append(f"-gencode=arch=compute_{digits},code=compute_{digits}")

    droid_setup = source_root / "thirdparty" / "DROID-SLAM" / "setup.py"
    if droid_setup.is_file() and gencode_flags:
        txt = droid_setup.read_text(encoding="utf-8")
        cleaned = re.sub(r"'-gencode=arch=compute_\d+,code=(?:sm|compute)_\d+',?\s*", "", txt)
        flag_literal = ", ".join(repr(flag) for flag in gencode_flags) + ","
        updated = cleaned.replace("'nvcc': ['-O3',", f"'nvcc': ['-O3', {flag_literal}")
        updated = updated.replace("'nvcc': ['-O2',", f"'nvcc': ['-O2', {flag_literal}")
        if updated != txt:
            droid_setup.write_text(updated, encoding="utf-8")
            patched += 1

    mamba_setup = source_root / "thirdparty" / "mamba" / "setup.py"
    if mamba_setup.is_file() and gencode_flags:
        txt = mamba_setup.read_text(encoding="utf-8")
        cleaned = re.sub(r'"-gencode",\s*"arch=compute_\d+,code=(?:sm|compute)_\d+",?', "", txt)
        pair_items = []
        for flag in gencode_flags:
            spec = flag.removeprefix("-gencode=")
            pair_items.append(f'"-gencode", "{spec}"')
        replacement = f"cc_flag = [{', '.join(pair_items)}]"
        updated = re.sub(r"cc_flag\s*=\s*\[[^\]]*\]", replacement, cleaned, count=1)
        if updated != txt:
            mamba_setup.write_text(updated, encoding="utf-8")
            patched += 1

    for sub in (
        source_root / "thirdparty" / "DROID-SLAM",
        source_root / "thirdparty" / "Grounded-Segment-Anything" / "GroundingDINO",
    ):
        if not sub.is_dir():
            continue
        for path in sub.rglob("*"):
            if path.suffix not in {".cu", ".cpp", ".h", ".cuh"} or "eigen" in path.parts:
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            updated = re.sub(r"(AT_DISPATCH_[A-Z0-9_]+\s*\(\s*[^,\)]+?)\.type\(\)", r"\1.scalar_type()", txt)
            updated = re.sub(r"\.type\(\)\.is_cuda\(\)", ".is_cuda()", updated)
            if "lietorch" in path.parts:
                updated = re.sub(r"\.type\(\)(?=\s*,)", ".scalar_type()", updated)
            if updated != txt:
                path.write_text(updated, encoding="utf-8")
                patched += 1
    return patched


def _detect_cuda_arch(python: Path) -> str:
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import torch; print(f'{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}+PTX' if torch.cuda.is_available() else '')",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    detected = probe.stdout.strip()
    return detected if probe.returncode == 0 and detected else "8.0;8.6;8.9;9.0;12.0+PTX"


def _build_env(env_dir: Path, cuda_arch: str) -> Dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{env_dir / 'bin'}:{env.get('PATH', '')}"
    env["CUDA_HOME"] = str(env_dir)
    cpath = f"{env_dir / 'targets' / 'x86_64-linux' / 'include'}:{env_dir / 'include'}"
    if env.get("CPATH"):
        cpath = f"{cpath}:{env['CPATH']}"
    env["CPATH"] = cpath
    env["CPLUS_INCLUDE_PATH"] = cpath
    lib_path = f"{env_dir / 'targets' / 'x86_64-linux' / 'lib'}:{env_dir / 'lib'}"
    env["LIBRARY_PATH"] = f"{lib_path}:{env['LIBRARY_PATH']}" if env.get("LIBRARY_PATH") else lib_path
    env["LD_LIBRARY_PATH"] = f"{lib_path}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_path
    env["CC"] = str(env_dir / "bin" / "x86_64-conda-linux-gnu-gcc")
    env["CXX"] = str(env_dir / "bin" / "x86_64-conda-linux-gnu-g++")
    env["CUDAHOSTCXX"] = env["CXX"]
    env["TORCH_CUDA_ARCH_LIST"] = cuda_arch
    env["MAX_JOBS"] = str(min(16, max(2, os.cpu_count() or 4)))
    env["FORCE_CUDA"] = "1"
    env["AM_I_DOCKER"] = "False"
    env["BUILD_WITH_CUDA"] = "True"
    env["SAM2_BUILD_CUDA"] = "1"
    env["MAMBA_FORCE_BUILD"] = "TRUE"
    return env


def _run_step(cmd: Sequence[str], log_path: Path, *, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n$ {' '.join(cmd)}\n")
        stream.flush()
        result = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"WorldScore provisioning command failed ({result.returncode}); log: {log_path}\n{tail}")


def provision_worldscore_checkpoints(
    source_root: Path,
    models_dir: str | os.PathLike[str] = "models",
    config: Optional[Mapping[str, Any]] = None,
    *,
    python: Optional[Path] = None,
) -> Path:
    """Download and materialize all WorldScore evaluator checkpoints from Hugging Face."""
    ckpt_dir = source_root / "worldscore" / "benchmark" / "metrics" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with _SetupLock(ckpt_dir / ".checkpoints.lock"):
        for filename, (url, expected_sha) in WORLDSCORE_CHECKPOINTS.items():
            dst = ckpt_dir / filename
            if not dst.is_file() or dst.stat().st_size < 1024:
                resolved_url = resolve_assets_url(url, config)
                cached = download_model_file(f"worldscore/{filename}", resolved_url, str(models_dir))
                if expected_sha is not None:
                    actual = hashlib.sha256(cached.read_bytes()).hexdigest()
                    if actual != expected_sha:
                        raise ValueError(f"WorldScore checkpoint SHA-256 mismatch for {filename}: {actual}")
                shutil.copy2(cached, dst)

        raft_marker = ckpt_dir / "models" / "raft-things.pth"
        if not raft_marker.is_file():
            with zipfile.ZipFile(ckpt_dir / "models.zip") as bundle:
                bundle.extractall(ckpt_dir)

        sea_raft_pth = ckpt_dir / "Tartan-C-T-TSKH-spring540x960-M.pth"
        if not sea_raft_pth.is_file():
            sf_path = download_model_file(
                "worldscore/Tartan-C-T-TSKH-spring540x960-M.safetensors",
                resolve_assets_url(SEA_RAFT_SAFETENSORS_URL, config),
                str(models_dir),
            )
            converter = str(python) if python else sys.executable
            subprocess.run(
                [
                    converter,
                    "-c",
                    "import sys, torch; from safetensors.torch import load_file; torch.save(load_file(sys.argv[1]), sys.argv[2])",
                    str(sf_path),
                    str(sea_raft_pth),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
    return ckpt_dir


def provision_worldscore_dataset(models_dir: str | os.PathLike[str] = "models") -> Path:
    """Download and unpack the official WorldScore-Dataset archive from Hugging Face."""
    from huggingface_hub import hf_hub_download

    root = Path(models_dir).expanduser().resolve() / ".ayase" / "worldscore" / "dataset"
    dataset_dir = root / "WorldScore-Dataset"
    root.mkdir(parents=True, exist_ok=True)
    with _SetupLock(root / "dataset.lock"):
        if dataset_dir.is_dir() and any(dataset_dir.iterdir()):
            return dataset_dir
        archive = Path(
            hf_hub_download(
                repo_id=WORLDSCORE_DATASET_REPO,
                filename="WorldScore-Dataset.zip",
                repo_type="dataset",
            )
        )
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
    if not dataset_dir.is_dir():
        raise RuntimeError(f"Expected unpacked WorldScore-Dataset directory under {root}")
    return dataset_dir


def worldscore_subprocess_env(source_root: Path, python: Path, dataset_root: Path, runs_root: Path) -> Dict[str, str]:
    """Build subprocess environment for running official WorldScore evaluation."""
    env = os.environ.copy()
    env_dir = python.resolve().parent.parent
    lib_candidates = [env_dir / "targets" / "x86_64-linux" / "lib", env_dir / "lib"]
    libs = [str(p) for p in lib_candidates if p.is_dir()]
    if libs:
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(libs + ([existing_ld] if existing_ld else []))
    py_paths = [
        str(source_root),
        str(source_root / "worldscore" / "benchmark" / "metrics" / "third_party" / "droid_slam"),
        str(source_root / "worldscore" / "benchmark" / "metrics" / "third_party" / "SEA-RAFT"),
    ]
    env["WORLDSCORE_PATH"] = str(source_root.parent)
    env["DATA_PATH"] = str(dataset_root.parent)
    env["MODEL_PATH"] = str(runs_root)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env


def provision_worldscore_runtime(
    models_dir: str | os.PathLike[str] = "models",
    config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Provision pinned WorldScore sources, CUDA 12.8 environment, and checkpoints.

    Returns ``(source_root, python_executable)``.
    """
    _assert_supported_platform()
    models_root = Path(models_dir).expanduser().resolve()
    ws_root = models_root / ".ayase" / "worldscore"
    fingerprint_payload = {
        "schema": 1,
        "commits": [
            WORLDSCORE_COMMIT, DROID_SLAM_COMMIT, DROID_EIGEN_COMMIT,
            LIETORCH_COMMIT, LIETORCH_EIGEN_COMMIT, GROUNDED_SAM_COMMIT,
            SEA_RAFT_COMMIT, SAM2_COMMIT, MAMBA_COMMIT,
        ],
        "conda": list(_CONDA_PACKAGES),
        "torch": list(_TORCH_PACKAGES),
    }
    digest = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    install_root = ws_root / f"stack-{digest}"
    source_root = install_root / "WorldScore"
    env_dir = install_root / "env"
    python = env_dir / "bin" / "python"
    manifest = install_root / "ayase-worldscore.json"
    log_path = ws_root / f"install-{digest}.log"

    ws_root.mkdir(parents=True, exist_ok=True)
    with _SetupLock(ws_root / f"install-{digest}.lock"):
        if manifest.is_file() and python.is_file() and (source_root / "worldscore" / "run_evaluate.py").is_file():
            try:
                if json.loads(manifest.read_text(encoding="utf-8")).get("digest") == digest:
                    provision_worldscore_checkpoints(source_root, models_dir, config, python=python)
                    return source_root, python
            except (OSError, json.JSONDecodeError):
                pass

        install_root.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")
        logger.info("Provisioning WorldScore CUDA stack under %s; log: %s", install_root, log_path)

        for _, url, rel_dir in _ARCHIVE_LAYOUT:
            target = source_root / rel_dir if rel_dir else source_root
            if not target.is_dir() or not any(target.iterdir()):
                _download_archive(url, target)

        if not python.is_file():
            mamba = _micromamba(models_root)
            mamba_env = os.environ.copy()
            mamba_env["MAMBA_ROOT_PREFIX"] = str(models_root / ".ayase" / "mamba")
            mamba_env["CONDA_PKGS_DIRS"] = str(models_root / ".ayase" / "conda-packages")
            _run_step(
                [str(mamba), "create", "-y", "-p", str(env_dir), "-c", "conda-forge", "--override-channels", *_CONDA_PACKAGES],
                log_path,
                env=mamba_env,
            )

        _run_step(
            [str(python), "-m", "pip", "install", "--extra-index-url", "https://download.pytorch.org/whl/cu128", *_TORCH_PACKAGES],
            log_path,
        )
        cuda_arch = _detect_cuda_arch(python)
        patch_worldscore_sources(source_root, cuda_arch=cuda_arch)
        build_env = _build_env(env_dir, cuda_arch)

        uv_bin = shutil.which("uv")
        if uv_bin:
            _run_step([uv_bin, "pip", "install", "--python", str(python), "--no-upgrade", *_PYTHON_PACKAGES], log_path, env=build_env)
        else:
            _run_step([str(python), "-m", "pip", "install", *_PYTHON_PACKAGES], log_path, env=build_env)

        _run_step([str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "torch-scatter==2.1.2"], log_path, env=build_env)
        _run_step([str(python), "setup.py", "install"], log_path, cwd=source_root / "thirdparty" / "DROID-SLAM", env=build_env)
        _run_step(
            [str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "segment_anything"],
            log_path,
            cwd=source_root / "thirdparty" / "Grounded-Segment-Anything",
            env=build_env,
        )
        _run_step(
            [str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "GroundingDINO"],
            log_path,
            cwd=source_root / "thirdparty" / "Grounded-Segment-Anything",
            env=build_env,
        )
        _run_step(
            [str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "."],
            log_path,
            cwd=source_root / "thirdparty" / "sam2",
            env=build_env,
        )
        _run_step(
            [str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "."],
            log_path,
            cwd=source_root / "thirdparty" / "mamba",
            env=build_env,
        )
        _run_step(
            [str(python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "."],
            log_path,
            cwd=source_root,
            env=build_env,
        )

        provision_worldscore_checkpoints(source_root, models_dir, config, python=python)
        manifest.write_text(json.dumps({"digest": digest, "cuda_arch": cuda_arch}, indent=2), encoding="utf-8")
        return source_root, python
