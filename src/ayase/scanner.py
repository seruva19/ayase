"""Dataset scanning and file discovery."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

from .models import CaptionMetadata, Sample

logger = logging.getLogger(__name__)

# Supported file extensions
VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
_CAPTION_PRIORITY = (".txt", ".json", ".caption")
CAPTION_EXTENSIONS = set(_CAPTION_PRIORITY)
_CaptionMap = Dict[str, List[Path]]
_Directory = Tuple[List[Tuple[Path, bool]], _CaptionMap]
_ScanCache = Dict[Path, _Directory]


class DatasetScanner:
    """Scanner for discovering files in a dataset."""

    def __init__(
        self,
        dataset_path: Path,
        include_videos: bool = True,
        include_images: bool = True,
        recursive: bool = True,
        parallel_jobs: int = 1,
    ):
        """Initialize the scanner.

        Args:
            dataset_path: Root path of the dataset
            include_videos: Whether to include video files
            include_images: Whether to include image files
            recursive: Whether to scan recursively
            parallel_jobs: Maximum concurrent sidecar reads
        """
        self.dataset_path = dataset_path
        self.include_videos = include_videos
        self.include_images = include_images
        self.recursive = recursive
        self.parallel_jobs = max(1, parallel_jobs)

    def scan(self, *, _cache: Optional[_ScanCache] = None) -> Iterator[Sample]:
        """Scan the dataset and yield samples.

        Yields:
            Sample objects for each discovered file
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.dataset_path}")

        if not self.dataset_path.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_path}")

        logger.info(f"Scanning dataset: {self.dataset_path}")

        files = self._walk(self.dataset_path, _cache)
        with ThreadPoolExecutor(
            max_workers=self.parallel_jobs, thread_name_prefix="ayase-scan"
        ) as pool:
            while group := list(islice(files, self.parallel_jobs)):
                reads = [
                    pool.submit(self._find_caption, sample, candidates)
                    if candidates and self.parallel_jobs > 1
                    else None
                    for sample, candidates in group
                ]
                for (sample, candidates), read in zip(group, reads):
                    yield read.result() if read else self._find_caption(sample, candidates)

    def _walk(
        self, directory: Path, cache: Optional[_ScanCache]
    ) -> Iterator[Tuple[Sample, List[Path]]]:
        """Sort one directory at a time, keeping exact sidecars and global path order."""
        children, captions = self._build_caption_map(directory, cache)
        for path, is_directory in sorted(children):
            if is_directory:
                if self.recursive:
                    yield from self._walk(path, cache)
                continue
            is_video = path.suffix.lower() in VIDEO_EXTENSIONS
            if (is_video and self.include_videos) or (not is_video and self.include_images):
                yield Sample(path=path, is_video=is_video), captions.get(path.stem, [])

    @staticmethod
    def _build_caption_map(directory: Path, cache: Optional[_ScanCache]) -> _Directory:
        """Index exact stems within one directory, sharing listings only for this input pass."""
        if cache is not None and directory in cache:
            return cache[directory]

        if not directory.is_dir():
            return [], {}
        children = []
        captions: _CaptionMap = {}
        for path in directory.iterdir():
            try:
                if path.is_dir():
                    if not path.is_symlink():
                        children.append((path, True))
                    continue
                if not path.is_file():
                    continue
            except OSError:
                continue
            suffix = path.suffix.lower()
            if suffix in CAPTION_EXTENSIONS:
                captions.setdefault(path.stem, []).append(path)
            elif suffix in VIDEO_EXTENSIONS or suffix in IMAGE_EXTENSIONS:
                children.append((path, False))

        for candidates in captions.values():
            candidates.sort(key=lambda p: (_CAPTION_PRIORITY.index(p.suffix.lower()), p.name))
        if cache is not None:
            cache[directory] = children, captions
        return children, captions

    def _find_caption(self, sample: Sample, candidates: List[Path]) -> Sample:
        """Keep explicit captions, otherwise try .txt, .json, then legacy .caption.

        Extensions ignore case. Ties use case-sensitive filename order. Skip unreadable
        or empty captions and record competing paths without invalidating the sample.
        """
        if sample.caption is not None or not candidates:
            return sample
        for path in candidates:
            caption = self._load_caption(path)
            if caption is not None:
                sample.caption = caption
                break
        if len(candidates) > 1:
            sample.metadata["caption_conflict"] = [str(path) for path in candidates]
            logger.warning(
                "Caption conflict for %s: %s; selected %s",
                sample.path,
                sample.metadata["caption_conflict"],
                sample.caption.source_file if sample.caption else None,
            )
        return sample

    def _load_caption(self, caption_path: Path) -> Optional[CaptionMetadata]:
        """Load caption metadata from text/caption/json sidecar."""
        try:
            suffix = caption_path.suffix.lower()
            text = ""

            if suffix in {".txt", ".caption"}:
                text = caption_path.read_text(encoding="utf-8").strip()
            elif suffix == ".json":
                data = json.loads(caption_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for key in ("text", "caption", "prompt", "description"):
                        value = data.get(key)
                        if isinstance(value, str) and value.strip():
                            text = value.strip()
                            break
                elif isinstance(data, str):
                    text = data.strip()

            if not text:
                logger.warning("No usable text in caption file %s", caption_path)
                return None

            return CaptionMetadata(
                text=text,
                length=len(text),
                source_file=caption_path,
            )
        except Exception as e:
            logger.warning(f"Failed to parse caption file {caption_path}: {e}")
            return None


def scan_dataset(
    dataset_path: Path,
    include_videos: bool = True,
    include_images: bool = True,
    recursive: bool = True,
) -> List[Sample]:
    """Convenience function to scan a dataset.

    Args:
        dataset_path: Root path of the dataset
        include_videos: Whether to include video files
        include_images: Whether to include image files
        recursive: Whether to scan recursively

    Returns:
        List of discovered samples
    """
    scanner = DatasetScanner(
        dataset_path=dataset_path,
        include_videos=include_videos,
        include_images=include_images,
        recursive=recursive,
    )

    return list(scanner.scan())


def sample_from_path(
    path: Union[Path, Sample], *, _cache: Optional[_ScanCache] = None
) -> Optional[Sample]:
    """Prepare a file or enrich an existing sample, preserving its explicit caption."""
    if isinstance(path, Sample):
        sample = path
        if sample.caption is not None:
            return sample
    else:
        suffix = path.suffix.lower()
        is_video = suffix in VIDEO_EXTENSIONS
        if not path.is_file() or (not is_video and suffix not in IMAGE_EXTENSIONS):
            return None
        sample = Sample(path=path, is_video=is_video)

    scanner = DatasetScanner(sample.path.parent, recursive=False)
    _, captions = scanner._build_caption_map(sample.path.parent, _cache)
    return scanner._find_caption(sample, captions.get(sample.path.stem, []))
