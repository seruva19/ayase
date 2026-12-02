"""Score musicality and compositional instruction alignment with CMI-RM."""

import hashlib
import importlib.util
import logging
import math
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from ayase.audio import load_audio
from ayase.config import download_hf_snapshot, download_model_file
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_MODEL = "HaiwenXia/CMI-RM"
_MODEL_REV = "704f2dc3a11a1d867cc9a683a49c17d9cc7d50e4"
_SOURCE_REV = "9235ef5c34106b63669958adfaa2eab61bd0e2cd"
_SOURCE_URL = f"https://codeload.github.com/Haiwen-Xia/CMI-RewardBench/zip/{_SOURCE_REV}"
_SOURCE_SHA256 = "f0afb2b550029603dc0c4725fbcd39ac42df49da5ca603d15c57a1b8a857657b"
_SR = 24000


def _source_tree(models_dir):
    from ayase.managed_runtime import _SetupLock

    root = Path(models_dir).resolve() / ".ayase" / "sources" / f"cmi-rm-{_SOURCE_REV}"
    root.parent.mkdir(parents=True, exist_ok=True)
    entry = Path("baselines/inference.py")
    with _SetupLock(root.with_suffix(".lock")):
        if (root / entry).is_file():
            return root
        archive = download_model_file(f"cmi-rm/{_SOURCE_REV}.zip", _SOURCE_URL, models_dir)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != _SOURCE_SHA256:
            raise ValueError("CMI-RM source checksum mismatch")
        with tempfile.TemporaryDirectory(prefix="cmi-rm-", dir=root.parent) as tmp:
            tree = Path(tmp) / "tree"
            with zipfile.ZipFile(archive) as source:
                for name in source.namelist():
                    parts = PurePosixPath(name).parts[1:]
                    if not parts or ".." in parts or not name.endswith(".py"):
                        continue
                    relative = Path(*parts)
                    if relative != entry and parts[:4] != ("models", "cmi-rm", "src", "muq"):
                        continue
                    destination = tree / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read(name))
            if not (tree / entry).is_file():
                raise FileNotFoundError("CMI-RM archive has no inference entry point")
            tree.replace(root)
    return root


class CMIRMModule(PipelineModule):
    name = "cmi_rm"
    description = "CMI-RM musicality and compositionally conditioned music alignment"
    input_type = "audio"
    implementation_status = "implemented"
    default_config = {"lyrics": "", "device": "auto", "max_duration": 30.0}
    provenance = {"*": "published", "cmi_rm_overall": "adapted"}
    sources = {"*": "https://github.com/Haiwen-Xia/CMI-RewardBench"}
    implementation_notes = 'CMI-RM musicality and compositionally conditioned music alignment.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Scores musicality and compositional instruction alignment using Ayase-managed CMI-RM inference rather than the full benchmark runner.'}
    models = [
        {"id": _MODEL, "type": "huggingface", "revision": _MODEL_REV,
         "task": "Native CMI-RM musicality and alignment rewards"},
        {"id": "OpenMuQ/MuQ-MuLan-large", "type": "huggingface", "task": "Frozen music-text encoder"},
    ]
    metric_info = {
        "cmi_rm_musicality": "Native CMI-RM musicality reward",
        "cmi_rm_text_align": "Native alignment reward conditioned on text alone",
        "cmi_rm_instruction_adherence": "Native alignment reward conditioned on all supplied instructions",
        "cmi_rm_overall": "Mean of musicality and the alignment reward for all supplied instructions",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from ayase.runtime import resolve_torch_device

            directory = str(self.config.get("models_dir", "models"))
            root = _source_tree(directory)
            checkpoint = download_hf_snapshot(
                _MODEL, directory, revision=_MODEL_REV,
                allow_patterns=["config.yaml", "model.safetensors"],
            )
            # Upstream imports its fork of MuQ under the original package name.
            # The managed worker keeps it isolated from other Ayase metrics.
            source = root / "models" / "cmi-rm" / "src"
            sys.path.insert(0, str(source))
            spec = importlib.util.spec_from_file_location(
                "_ayase_cmi_rm_inference", root / "baselines" / "inference.py"
            )
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load CMI-RM inference")
            implementation = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(implementation)
            self._model = implementation.RewardModelInference(
                str(checkpoint / "model.safetensors"),
                config=str(checkpoint / "config.yaml"),
                device=str(resolve_torch_device(self.config["device"])),
                mode="final",
                sr=_SR,
            )
        except Exception as exc:
            logger.warning("CMI-RM setup failed: %s", exc)

    @staticmethod
    def _audio(path, max_duration):
        import torch

        waveform = load_audio(path, target_sr=_SR, mono=True, duration=max_duration)
        if waveform is None or len(waveform) == 0:
            return None
        return torch.tensor(waveform, dtype=torch.float32)

    def process(self, sample: Sample) -> Sample:
        if self._model is None:
            return sample
        try:
            text = sample.caption.text.strip() if sample.caption and sample.caption.text else ""
            lyrics = self.config["lyrics"].strip()
            duration = float(self.config["max_duration"])
            if not math.isfinite(duration) or duration <= 0:
                return sample
            waveform = self._audio(sample.path, duration)
            if waveform is None:
                return sample
            reference = None
            if sample.reference_path is not None:
                reference = self._audio(sample.reference_path, duration)
                if reference is None:
                    return sample
            result = self._model.score(
                waveform, text=text, lyrics=lyrics, ref_audio=reference, max_dur=duration,
            )
            quality, alignment = float(result["quality"]), float(result["alignment"])
            if not math.isfinite(quality) or not math.isfinite(alignment):
                return sample

            text_alignment = alignment if text else None
            if text and (lyrics or reference is not None):
                text_result = self._model.score(waveform, text=text, max_dur=duration)
                value = float(text_result["alignment"])
                text_alignment = value if math.isfinite(value) else None

            instruction = alignment if text or lyrics or reference is not None else None
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.cmi_rm_musicality = quality
            metrics.cmi_rm_text_align = text_alignment
            metrics.cmi_rm_instruction_adherence = instruction
            metrics.cmi_rm_overall = quality if instruction is None else (quality + instruction) / 2
        except Exception as exc:
            logger.warning("CMI-RM could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = None
        super().on_dispose()
