"""Build the pinned peaqb-fast BASIC audio evaluator in Ayase's private cache."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from ayase.config import download_model_file, resolve_assets_url
from ayase.managed_runtime import _SetupLock

_REVISION = "2fa1c8ddf6f4ee30a0ca206944fd7b180f059400"
_SOURCE = "https://codeload.github.com/akinori-ito/peaqb-fast/zip/2fa1c8ddf6f4ee30a0ca206944fd7b180f059400"
_SHA256 = "ef2c8de9e247aaadd4336f27066f4f967e5583eda2f72f54283c3d2d52545d6c"


def provision_peaq(config):
    if sys.platform not in ("linux", "darwin"):
        raise RuntimeError("The managed peaqb-fast build supports Linux and macOS")
    models_dir = config.get("models_dir", "models")
    root = Path(models_dir).expanduser().resolve() / ".ayase" / "peaq" / _REVISION
    directory = root / (sys.platform + "-" + platform.machine())
    executable = directory / "peaqb"
    with _SetupLock(directory / "build.lock"):
        if executable.is_file():
            return executable
        archive = download_model_file(f"peaq/{_REVISION}.zip", resolve_assets_url(_SOURCE, config),
                                      models_dir, sha256=_SHA256)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    path = Path(bundle.extract(member, temporary))
                    if member.external_attr >> 16 & 0o111:
                        path.chmod(0o755)
            source = Path(temporary) / f"peaqb-fast-{_REVISION}"
            # This release includes the older FFTW ABI used by the auditory model.
            flags = "-O2 -std=gnu89 -fcommon"
            for command in (["sh", "configure", f"CFLAGS={flags}"],
                            ["make", f"CFLAGS={flags}", f"OPT={flags}"]):
                result = subprocess.run(command, cwd=source, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, timeout=300)
                if result.returncode:
                    raise RuntimeError(f"peaqb-fast build failed: {result.stdout[-1500:]}")
            built = source / "src" / "peaqb"
            if not os.access(built, os.X_OK):
                raise RuntimeError("peaqb-fast build produced no executable")
            shutil.move(str(built), executable)
    return executable
