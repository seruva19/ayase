"""Provide cached speech transcription for ASR-dependent callers.

Transcripts come from an explicit config value, an ``.asr.txt`` sidecar, or an
available faster-whisper/OpenAI Whisper backend, and model results are cached by
file identity and model name. This support module does not emit
``QualityMetrics`` or perform validation; CER, WER, and other callers own all
comparison, scoring, and issue semantics.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from ayase.models import Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_TRANSCRIPT_CACHE: Dict[Tuple[str, int, int, str], str] = {}


class ASRTranscribeModule(PipelineModule):
    name = "asr_transcribe"
    implementation_status = "implemented"
    implementation_notes = "Complete utility: faster-whisper/Whisper model loading, real transcription, sidecars and stat-keyed shared cache; edit-distance helpers are executable."
    implementation_review = "Source inspection; confidence high; pretrained inference not validated."
    provenance = "utility"
    description = "Shared Whisper ASR transcription cache"
    default_config = {
        "model_name": "large-v3",
        "device": "auto",
        "language": None,
        "duration": None,
    }
    models = [
        {
            "id": "faster-whisper",
            "type": "pip_package",
            "install": "pip install faster-whisper",
            "task": "Preferred ASR backend",
        },
        {
            "id": "openai-whisper",
            "type": "pip_package",
            "install": "pip install openai-whisper",
            "task": "Fallback ASR backend",
        },
    ]

    def __init__(self, config=None):
        super().__init__(config)
        self.model_name = self.config.get("model_name", "large-v3")
        self.device = self.config.get("device", "auto")
        self.language = self.config.get("language", None)
        self.duration = self.config.get("duration", None)
        self._backend = None
        self._model = None

    def setup(self) -> None:
        self._setup_backend()

    def process(self, sample: Sample) -> Sample:
        try:
            transcribe_sample(sample.path, self.config, model_holder=self)
        except Exception as e:
            logger.debug("ASR transcription skipped for %s: %s", sample.path, e)
        return sample

    def _setup_backend(self) -> None:
        if self.test_mode:
            return
        if self._backend is not None:
            return
        try:
            from faster_whisper import WhisperModel

            device = self._resolve_device()
            compute_type = "float16" if device == "cuda" else "int8"
            self._model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
            self._backend = "faster_whisper"
            logger.info("ASR transcription initialised with faster-whisper %s", self.model_name)
            return
        except ImportError:
            pass
        except Exception as e:
            logger.debug("faster-whisper setup failed: %s", e)

        try:
            import whisper

            self._model = whisper.load_model(self.model_name, device=self._resolve_device())
            self._backend = "whisper"
            logger.info("ASR transcription initialised with whisper %s", self.model_name)
        except ImportError:
            logger.warning("ASR transcription requires faster-whisper or openai-whisper")
        except Exception as e:
            logger.warning("ASR transcription setup failed: %s", e)

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


def transcribe_sample(
    path: Path,
    config: Optional[dict] = None,
    model_holder: Optional[ASRTranscribeModule] = None,
) -> Optional[str]:
    """Return cached transcript text for *path* or run an available ASR backend."""
    config = config or {}
    explicit = config.get("transcript")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    sidecar = Path(config.get("transcript_path", "")) if config.get("transcript_path") else None
    if sidecar is None:
        sidecar = Path(path).with_suffix(".asr.txt")
    try:
        if sidecar.exists():
            return sidecar.read_text(encoding="utf-8").strip()
    except Exception:
        logger.debug("Failed to read ASR sidecar %s", sidecar)

    try:
        stat = Path(path).stat()
        key = (str(Path(path).resolve()), int(stat.st_mtime_ns), int(stat.st_size), str(config.get("model_name", "large-v3")))
    except OSError:
        return None
    if key in _TRANSCRIPT_CACHE:
        return _TRANSCRIPT_CACHE[key]

    holder = model_holder or ASRTranscribeModule(config)
    if holder._backend is None:
        holder._setup_backend()
    if holder._backend is None or holder._model is None:
        return None

    transcript = _run_backend(holder, path)
    if transcript:
        _TRANSCRIPT_CACHE[key] = transcript
    return transcript


def _decode_asr_audio(path: Path, duration: Optional[float] = None):
    import numpy as np

    from ayase.audio import load_audio

    audio = load_audio(path, target_sr=16000, mono=True, duration=duration)
    if audio is None:
        return None
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return None
    return np.ascontiguousarray(audio, dtype=np.float32)


def _run_backend(holder: ASRTranscribeModule, path: Path) -> Optional[str]:
    try:
        audio = _decode_asr_audio(path, duration=holder.duration)
        if holder._backend == "faster_whisper":
            if audio is None:
                return None
            segments, _ = holder._model.transcribe(
                audio,
                language=holder.language,
                vad_filter=True,
            )
            return " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()
        if holder._backend == "whisper":
            audio_input = audio if audio is not None else str(path)
            result = holder._model.transcribe(audio_input, language=holder.language)
            text = result.get("text", "") if isinstance(result, dict) else ""
            return text.strip()
    except Exception as e:
        logger.warning("ASR transcription failed for %s: %s", path, e)
    return None


def _asr_normalizer(language: Optional[str]):
    """Whisper eval normalization — EnglishTextNormalizer for English,
    BasicTextNormalizer otherwise (openai/whisper standard pipeline)."""
    from whisper.normalizers import BasicTextNormalizer, EnglishTextNormalizer

    if language and str(language).strip().lower().startswith("en"):
        return EnglishTextNormalizer()
    return BasicTextNormalizer()


def normalized_tokens(text: str, normalizer=None) -> list[str]:
    if normalizer is None:
        normalizer = _asr_normalizer("en")
    return normalizer(text).split()


def char_error_rate(reference: str, hypothesis: str, normalizer=None) -> float:
    if normalizer is None:
        normalizer = _asr_normalizer("en")
    ref = normalizer(reference)
    hyp = normalizer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    # CER is unbounded — no clipping (canonical definition).
    return _edit_distance(ref, hyp) / len(ref)


def word_error_rate(reference: str, hypothesis: str, normalizer=None) -> float:
    if normalizer is None:
        normalizer = _asr_normalizer("en")
    ref = normalized_tokens(reference, normalizer)
    hyp = normalized_tokens(hypothesis, normalizer)
    if not ref:
        return 0.0 if not hyp else 1.0
    # WER is unbounded — no clipping (canonical definition).
    return _edit_distance(ref, hyp) / len(ref)


def _edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (0 if ca == cb else 1),
            ))
        prev = cur
    return prev[-1]
