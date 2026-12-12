"""Dataset scanning and file discovery."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .models import CaptionMetadata, Sample

logger = logging.getLogger(__name__)

# Supported file extensions
VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
CAPTION_EXTENSIONS = {".txt", ".caption", ".json"}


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

    def scan(self) -> Iterator[Sample]:
        """Scan the dataset and yield samples.

        Yields:
            Sample objects for each discovered file
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.dataset_path}")

        if not self.dataset_path.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_path}")

        logger.info(f"Scanning dataset: {self.dataset_path}")

        files = self._walk(self.dataset_path)
        with ThreadPoolExecutor(
            max_workers=self.parallel_jobs, thread_name_prefix="ayase-scan"
        ) as pool:
            while group := list(islice(files, self.parallel_jobs)):
                reads = [
                    (
                        pool.submit(self._load_caption, caption)
                        if caption and self.parallel_jobs > 1
                        else None
                    )
                    for _, caption in group
                ]
                for (path, caption), read in zip(group, reads):
                    metadata = None
                    if caption is not None:
                        metadata = read.result() if read else self._load_caption(caption)
                    yield Sample(
                        path=path,
                        is_video=path.suffix.lower() in VIDEO_EXTENSIONS,
                        caption=metadata,
                    )

    def _walk(self, directory: Path) -> Iterator[Tuple[Path, Optional[Path]]]:
        """Sort one directory at a time, keeping exact sidecars and global path order."""
        children = []
        captions: Dict[str, Path] = {}
        for path in directory.iterdir():
            if path.is_symlink():
                continue
            if path.is_dir():
                if self.recursive:
                    children.append((path, True))
                continue
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in CAPTION_EXTENSIONS:
                captions[path.stem] = path
            elif (self.include_videos and suffix in VIDEO_EXTENSIONS) or (
                self.include_images and suffix in IMAGE_EXTENSIONS
            ):
                children.append((path, False))
        children.sort()
        for path, is_directory in children:
            if is_directory:
                yield from self._walk(path)
            else:
                yield path, captions.get(path.stem)

    def _build_caption_map(self) -> Tuple[Dict[str, Path], Dict[str, List[Path]]]:
        """Build a map of media files to caption files.

        Returns:
            Tuple of:
            - exact map of dataset-relative stem path to caption file
            - fallback map of filename stem to caption file candidates
        """
        caption_map: Dict[str, Path] = {}
        caption_stem_map: Dict[str, List[Path]] = {}
        pattern = "**/*" if self.recursive else "*"

        for file_path in self.dataset_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in CAPTION_EXTENSIONS:
                # Primary key: full dataset-relative path without extension.
                rel_stem = file_path.relative_to(self.dataset_path).with_suffix("").as_posix()
                caption_map[rel_stem] = file_path

                # Fallback key: basename stem for legacy/simple layouts.
                stem = file_path.stem
                caption_stem_map.setdefault(stem, []).append(file_path)

        logger.debug(f"Found {len(caption_map)} caption files")
        return caption_map, caption_stem_map

    def _find_caption(
        self,
        media_file: Path,
        caption_map: Dict[str, Path],
        caption_stem_map: Dict[str, List[Path]],
    ) -> Optional[Path]:
        """Find caption file for a media file.

        Args:
            media_file: Path to media file
            caption_map: Map of dataset-relative stems to caption paths
            caption_stem_map: Unused; retained for signature compatibility

        Returns:
            Path to caption file if found, None otherwise

        Caption matching is restricted to a same-directory sidecar (same
        relative path, differing only in extension). The previous cross-tree
        fallback -- which adopted a same-stem caption from anywhere in the tree
        when exactly one candidate existed -- silently attached wrong captions
        and skewed every text-alignment metric, so it has been removed.
        """
        rel_stem = media_file.relative_to(self.dataset_path).with_suffix("").as_posix()
        return caption_map.get(rel_stem)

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


def sample_from_path(path: Path) -> Optional[Sample]:
    """Build a single sample from a media file, including any matching sidecar caption."""
    suffix = path.suffix.lower()
    is_video = suffix in VIDEO_EXTENSIONS
    is_image = suffix in IMAGE_EXTENSIONS
    if not path.is_file() or (not is_video and not is_image):
        return None

    scanner = DatasetScanner(
        dataset_path=path.parent,
        include_videos=True,
        include_images=True,
        recursive=False,
    )
    caption_map, caption_stem_map = scanner._build_caption_map()
    caption_path = scanner._find_caption(path, caption_map, caption_stem_map)
    caption = scanner._load_caption(caption_path) if caption_path else None
    return Sample(path=path, is_video=is_video, caption=caption)
