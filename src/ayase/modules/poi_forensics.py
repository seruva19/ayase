"""POI-Forensics audio-visual identity distance to reference recordings of a single speaker."""

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ayase.classical_vqa import unpack_asset
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SOURCE = "https://codeload.github.com/grip-unina/poi-forensics/zip/8f6864f918da6dc0dd827b76ba533aae469da35e"
_REV = "8f6864f918da6dc0dd827b76ba533aae469da35e"
_WEIGHTS = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/poi_forensics/poiforensics_resources.zip"
_SHA = "2e484e1ba2fc066168ef4392fa202933bc774864648baf7314a7bd8e190bbb19"


class POIForensicsModule(PipelineModule):
    name = "poi_forensics"
    implementation_status = "implemented"
    implementation_notes = "Runs the authors' face tracking, audio-visual embeddings and minimum track-distance pooling. Supply reference_path and additional recordings in metadata.poi_reference_paths for reference-set normalization."
    implementation_review = "Verified both the released normalized multiple-reference and unnormalized single-reference modes through the managed backend on Colab."
    description = "Audio-visual person-of-interest identity distance"
    provenance = "published"
    sources = {"poi_forensics_score": "Cozzolino et al., CVPRW 2023. https://github.com/grip-unina/poi-forensics"}
    requires_reference = True
    default_config = {"device": "auto", "stride": 16}
    models = [{"id": "poiforensics_resources.zip", "type": "local", "url": _WEIGHTS}]
    metric_info = {"poi_forensics_score": "Audio-visual identity distance, normalized with multiple references (lower is closer)."}
    metric_groups = {"poi_forensics_score": "face"}

    def setup(self):
        if self.test_mode:
            return
        from ayase.config import resolve_assets_url
        from ayase.modules.morpheus import _ensure_source
        from ayase.runtime import resolve_torch_device

        root = Path(self.config.get("models_dir", "models")).resolve() / ".ayase" / "sources"
        self._source = _ensure_source(resolve_assets_url(_SOURCE, self.config), _REV,
                                      root / ("poi-forensics-" + _REV), ("app_code/main_test.py",)) / "app_code"
        self._resources = unpack_asset(self, _WEIGHTS, _SHA) / "resources"
        device = str(resolve_torch_device(self.config["device"]))
        self._gpu = device.split(":")[-1] if ":" in device else ("0" if device == "cuda" else "-1")

    def _run(self, script, args):
        env = {**os.environ, "PYTHONPATH": str(self._source / "pythonlib")}
        cmd = [sys.executable, str(self._source / script), *map(str, args),
               "--resources_path", str(self._resources), "--gpu", self._gpu,
               "--stride", str(self.config["stride"]), "--verbose", "0"]
        result = subprocess.run(cmd, cwd=self._source, env=env, capture_output=True,
                                text=True, errors="replace", timeout=1800)
        if result.returncode:
            raise RuntimeError(result.stderr[-1200:])

    def process(self, sample):
        if not getattr(self, "_resources", None) or not sample.is_video:
            return sample
        try:
            paths = sample.metadata.get("poi_reference_paths", ())
            if isinstance(paths, (str, Path)):
                paths = [paths]
            paths = ([sample.reference_path] if sample.reference_path else []) + list(paths)
            references = list(dict.fromkeys(Path(p).resolve() for p in paths))
            if not references or not all(p.is_file() for p in references):
                return sample
            with tempfile.TemporaryDirectory(prefix="poi-forensics-") as directory:
                work = Path(directory)
                database = work / "poi"
                for i, path in enumerate(references):
                    ref = database / f"reference_{i}"
                    self._run("main_feat_extractor.py", [
                        "--video_input", path, "--model", "poiforensics",
                        "--file_boxes", work / f"boxes_{i}.npz", "--file_spec", work / f"spec_{i}.npy",
                        "--dir_ref", ref, "--file_opt", database / "opt.yaml",
                    ])
                    if len(list(ref.glob("embs_track*.npz"))) != 1:
                        return sample
                out = work / "distances.npz"
                self._run("main_test.py", [
                    "--file_video_input", Path(sample.path).resolve(), "--dir_poi", database,
                    "--file_output", out, "--modality", "audiovideo", "--dist_normalization", int(len(references) > 1),
                    "--create_plot", "0", "--create_videoout", "0",
                ])
                with np.load(out) as result:
                    score = float(result["global_score"].item())
            if np.isfinite(score):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.poi_forensics_score = score
        except Exception as exc:
            logger.warning("POI-Forensics failed for %s: %s", sample.path, exc)
        return sample
