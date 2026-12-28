"""Compare a generated speech corpus to reference speech using TTSDS2.

The official suite supplies its four noise anchors and category weights.
After dataset evaluation each participating recording receives the same
system score and a breakdown of the benchmark predictions in metadata.
"""

import hashlib
import logging
import math
import os
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_ALLOSAURUS = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/ttsds/allosaurus-uni2005.tar.gz"
)
_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".opus"}


def _speech_dataset(paths, name):
    """Match TTSDS WAV normalization without writing caches alongside input files."""
    import librosa
    import numpy as np
    from ttsds.util.dataset import WavListDataset

    class SpeechDataset(WavListDataset):
        def __getitem__(self, index):
            if self.indices is not None:
                index = self.indices[index]
            audio, _ = librosa.load(self.wavs[index], sr=self.sample_rate)
            if audio.size == 0 or not np.isfinite(audio).all():
                raise ValueError(f"Invalid speech recording: {self.wavs[index]}")
            return audio / (np.max(np.abs(audio)) + 1e-6), None

        def __hash__(self):
            return self.content_hash ^ super().__hash__()

    dataset = SpeechDataset(wavs=paths, name=name)
    digest = hashlib.sha256()
    for path in dataset.wavs:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    dataset.content_hash = int.from_bytes(digest.digest(), "big")
    return dataset


def _phone_benchmark(archive, directory):
    """Use the published Allosaurus recognizer and keep WAV handles portable."""
    import tarfile
    from argparse import Namespace

    import numpy as np
    import soundfile as sf
    from allosaurus.app import Recognizer, read_am, read_lm, read_pm
    from ttsds.benchmarks.benchmark import Benchmark, BenchmarkCategory, BenchmarkDimension
    from ttsds.benchmarks.prosody.allosaurus import AllosaurusSRBenchmark

    with tarfile.open(archive, "r:gz") as model_tar:
        # Extract only regular files from the verified release into a private directory.
        for member in model_tar.getmembers():
            if member.isfile():
                target = (directory / member.name).resolve()
                target.relative_to(directory)
                target.parent.mkdir(parents=True, exist_ok=True)
                with model_tar.extractfile(member) as source:
                    target.write_bytes(source.read())

    class PhoneRate(AllosaurusSRBenchmark):
        def __init__(self):
            Benchmark.__init__(
                self,
                name="Allosaurus SR",
                category=BenchmarkCategory.PROSODY,
                dimension=BenchmarkDimension.ONE_DIMENSIONAL,
                description="Allosaurus phone count per second.",
                version="0.0.1",
            )
            config = Namespace(
                model="uni2005", device_id=-1, lang="ipa", approximate=False, prior=None
            )
            path = directory / config.model
            self.model = Recognizer(
                read_pm(path, config), read_am(path, config), read_lm(path, config), config
            )

        def _get_distribution(self, dataset):
            rates = []
            with TemporaryDirectory(dir=directory) as scratch:
                path = str(Path(scratch) / "utterance.wav")
                for wav, _ in dataset.iter_with_progress(self):
                    sf.write(path, wav, dataset.sample_rate)
                    phones = self.model.recognize(path, timestamp=True).strip().splitlines()
                    rates.append(len(phones) * dataset.sample_rate / len(wav))
            return np.asarray(rates)

    return PhoneRate()


class TTSDS2Module(PipelineModule):
    name = "tts_system_dist"
    cohort_policy = "rows"
    implementation_status = "implemented"
    implementation_notes = "Corpus evaluation uses the managed ttsds 2.1.3 BenchmarkSuite with its published noise anchors and weighted OVERALL result."
    implementation_review = (
        "Verified all 11 pretrained benchmarks on four generated and four reference speech recordings on CPU."
    )
    _backend = None
    provenance = "published"
    description = "TTSDS2 speech system distribution score"
    sources = {
        "tts_system_dist_score": "Minixhofer et al., TTSDS2 — https://github.com/ttsds/ttsds"
    }
    metric_groups = {"tts_system_dist_score": "audio"}
    metric_info = {
        "tts_system_dist_score": "Corpus-level TTSDS2 aggregate (0–100, higher is better)"
    }
    models = [
        {"id": "ttsds", "type": "pip_package", "task": "TTSDS2 ensemble and bundled d-vector weights"},
        {"id": "facebook/hubert-base-ls960", "type": "huggingface", "task": "HuBERT representations and speaking rate"},
        {"id": "facebook/hubert-large-ls960-ft", "type": "huggingface", "task": "HuBERT feature extractor configuration"},
        {"id": "facebook/wav2vec2-base", "type": "huggingface", "task": "Wav2Vec2 representations"},
        {"id": "facebook/wav2vec2-base-960h", "type": "huggingface", "task": "Wav2Vec2 intelligibility features"},
        {"id": "microsoft/wavlm-base-plus", "type": "huggingface", "task": "WavLM representations"},
        {"id": "microsoft/wavlm-base-plus-sv", "type": "huggingface", "task": "WavLM feature extractor configuration"},
        {"id": "cdminix/masked_prosody_model", "type": "huggingface", "task": "Prosody features"},
        {"id": "pyannote/wespeaker-voxceleb-resnet34-LM", "type": "huggingface", "task": "Speaker embeddings"},
        {"id": "openai/whisper-small.en", "type": "huggingface", "task": "English intelligibility features"},
        {
            "id": "allosaurus-uni2005.tar.gz",
            "type": "other",
            "url": _ALLOSAURUS,
            "task": "Allosaurus universal phone recognizer",
        },
    ]
    default_config = {"enabled": True, "n_workers": 1, "managed_operation_timeout": 7200}

    def setup(self):
        if self.test_mode or not self.config["enabled"]:
            return
        if self.config.get("_ayase_managed_worker"):
            directory = Path(self.config.get("models_dir", "models")).resolve()
            os.environ.setdefault("TTSDS_CACHE_DIR", str(directory / ".ayase" / "ttsds"))
        from ttsds import BenchmarkSuite

        self._backend = "ttsds" if callable(BenchmarkSuite) else None

    def process(self, sample: Sample) -> Sample:
        return sample

    def _evaluate(self, paths, references):
        import torch
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        from ttsds import BenchmarkSuite
        from ttsds.ttsds import BENCHMARKS

        cache = Path(self.config.get("models_dir", "models")).resolve() / ".ayase" / "ttsds"
        cache.mkdir(parents=True, exist_ok=True)
        real = _speech_dataset(references, "reference")
        # Dataset.sample mutates the input. Keep the full reference corpus for scoring.
        cluster_reference = copy(real).sample(min(len(real), 100))
        archive = download_model_file(
            "ttsds/allosaurus-uni2005.tar.gz",
            resolve_assets_url(_ALLOSAURUS, self.config),
            self.config.get("models_dir", "models"),
            sha256="7ccf374aba1dde19b527a988709c59ed9697ab1c1df231f2b2428dd81784a316",
        )
        # The released WeSpeaker checkpoint also contains these task descriptors.
        descriptors = [torch.torch_version.TorchVersion, Problem, Resolution, Specifications]
        with (
            TemporaryDirectory(dir=cache) as scratch,
            torch.serialization.safe_globals(descriptors),
        ):
            benchmarks = dict(BENCHMARKS)
            benchmarks["allosaurus_sr"] = _phone_benchmark(archive, Path(scratch))
            suite = BenchmarkSuite(
                benchmarks=benchmarks,
                datasets=[_speech_dataset(paths, "generated")],
                reference_datasets=[real],
                n_workers=self.config["n_workers"],
                cache_dir=str(cache),
                benchmark_kwargs={
                    name: {"cluster_datasets": [cluster_reference]}
                    for name in ("hubert_token", "hubert_token_sr")
                },
                device=str(resolve_torch_device(self.config.get("device", "auto"))).split(":")[0],
                skip_errors=False,
            )
            rows = suite.run()
        if rows.empty or rows.score.isna().any() or len(rows) != len(suite.benchmarks):
            raise ValueError("TTSDS2 returned incomplete benchmark results")
        breakdown = dict(zip(rows.benchmark_name, map(float, rows.score)))
        aggregate = suite.get_aggregated_results()
        overall = aggregate.loc[
            (aggregate.dataset == "generated") & (aggregate.benchmark_category == "OVERALL"),
            "score_mean",
        ].item()
        if not all(math.isfinite(value) for value in [overall, *breakdown.values()]):
            raise ValueError("TTSDS2 returned a non-finite score")
        return float(overall), breakdown

    def post_process(self, samples):
        if self.test_mode or not self.config["enabled"]:
            return
        eligible = [s for s in samples if s.path.suffix.lower() in _AUDIO and s.path.is_file()]
        references = sorted(
            {
                s.reference_path
                for s in eligible
                if s.reference_path
                and s.reference_path.suffix.lower() in _AUDIO
                and s.reference_path.is_file()
            }
        )
        if len(eligible) < 2 or len(references) < 2:
            return
        try:
            score, details = self._evaluate([s.path for s in eligible], references)
            for sample in eligible:
                sample.quality_metrics = sample.quality_metrics or QualityMetrics()
                sample.quality_metrics.tts_system_dist_score = score
                sample.metadata["tts_system_dist"] = {
                    "benchmarks": details.copy(),
                    "generated_count": len(eligible),
                    "reference_count": len(references),
                }
        except Exception as exc:
            logger.warning("TTSDS2 corpus evaluation failed: %s", exc)
