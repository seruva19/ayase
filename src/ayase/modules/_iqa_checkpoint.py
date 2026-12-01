"""Download and verify cached public IQA checkpoint artifacts."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from ayase.config import download_model_file


def cached_checkpoint(directory, relative_path, url, size):
    """Check the published byte count and record or verify a local SHA-256."""
    checkpoint = download_model_file(relative_path, url, directory)
    if checkpoint.stat().st_size != size:
        raise ValueError(f"Unexpected checkpoint size for {checkpoint.name}")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
    if sidecar.exists():
        if sidecar.read_text(encoding="ascii").strip() != value:
            raise ValueError(f"Checkpoint checksum mismatch for {checkpoint.name}")
    else:
        with NamedTemporaryFile(mode="w", encoding="ascii", dir=sidecar.parent, delete=False) as out:
            out.write(value + "\n")
        Path(out.name).replace(sidecar)
    return checkpoint
