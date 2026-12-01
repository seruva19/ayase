"""Provision and invoke the P.1204-compatible legacy build of videoparser-ng."""

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from ayase.config import download_model_file
from ayase.managed_runtime import _SetupLock

VERSION = "0.18.1"
BASE_URL = f"https://github.com/aveq-research/videoparser-ng/releases/download/v{VERSION}"
_DIGESTS = {
    "linux-x86_64": "2c8c86f5ba4e66adfead5a805720e324c4929badccc50d2267b4a39e16f051ab",
    "linux-aarch64": "132a62c0e01d384064f4477bb3364af0b1b627d752424396355fafc85daeb624",
    "darwin-x86_64": "dc08fe4ca929bb9e535a2bce011500320a225f7922f3f03beb7fb685e4e582ec",
    "darwin-arm64": "2535cac62c939d70b5170cc54b7a75c4326a279607d860917bc37027da43e8f7",
}


def _wsl_path(prefix, path):
    return subprocess.run(
        [*prefix, "wslpath", "-a", Path(path).resolve().as_posix()],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()


def provision_parser(models_dir, distro=None):
    """Return a parser command and the WSL prefix used for input path mapping."""
    prefix = []
    machine = platform.machine().lower()
    system = sys.platform
    if system == "win32":
        wsl = shutil.which("wsl.exe")
        if wsl is None:
            raise RuntimeError("The published P.1204 parser requires WSL on Windows")
        prefix = [wsl, *(["--distribution", distro] if distro else []), "--exec"]
        try:
            machine = subprocess.run(
                [*prefix, "uname", "-m"], check=True, capture_output=True, text=True, timeout=30,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("No usable WSL distribution for the P.1204 parser") from exc
        system = "linux"
    machine = {"amd64": "x86_64", "arm64": "aarch64" if system == "linux" else "arm64"}.get(machine, machine)
    platform_id = f"{system}-{machine}"
    expected = _DIGESTS.get(platform_id)
    if expected is None:
        raise RuntimeError(f"No P.1204 parser build for {platform_id}")

    release = f"video-parser-{VERSION}-{platform_id}-legacy"
    root = Path(models_dir).expanduser().resolve() / "p1204" / release
    root.mkdir(parents=True, exist_ok=True)
    executable = root / "video-parser"
    with _SetupLock(root / "install.lock"):
        if not executable.is_file():
            archive = download_model_file(
                f"p1204/{release}/{release}.tar.gz", f"{BASE_URL}/{release}.tar.gz", models_dir,
            )
            if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise ValueError(f"P.1204 parser checksum mismatch: {archive}")
            with tarfile.open(archive, "r:gz") as bundle:
                member = bundle.getmember(f"{release}/video-parser")
                if not member.isfile():
                    raise ValueError("P.1204 parser archive does not contain a regular executable")
                with bundle.extractfile(member) as source, NamedTemporaryFile(dir=root, delete=False) as target:
                    temporary = Path(target.name)
                    shutil.copyfileobj(source, target)
            try:
                temporary.chmod(0o755)
                temporary.replace(executable)
            finally:
                temporary.unlink(missing_ok=True)
    return [*prefix, _wsl_path(prefix, executable) if prefix else str(executable)], prefix


def parse_legacy(command, prefix, video_path):
    path = _wsl_path(prefix, video_path) if prefix else str(Path(video_path).resolve())
    result = subprocess.run(
        [*command, path], check=True, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
