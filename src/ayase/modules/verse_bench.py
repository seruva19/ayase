"""Run the upstream Verse-Bench multi-component evaluation at dataset level.

The module matches candidate files in one ``input_dir`` against the materialized
Verse-Bench ``set1``/``set2``/``set3`` asset layout and invokes the vendored
inferencers. It writes the raw AS, ID, FD, KL, CS, CE, CU, PC, PQ, WER, LSE-C,
LSE-D, and AV-A dictionary, normalized category breakdown, and weighted overall
score to ``DatasetStats``; it does not populate per-sample ``QualityMetrics``.
The overall score is 0–1 and higher is better. Raw components have different
units and directions: AS/ID/CS/CE/CU/PQ/LSE-C are normalized as higher-better,
whereas FD/KL/PC/WER/LSE-D/AV-A are normalized as lower-better by the benchmark.

Ayase fetches the pinned benchmark metadata, prepares matched reference clips,
and downloads all required checkpoints (including SHA-256 verified DINOv3) on
demand. A local dataset or models directory can override provisioning.
"""

import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ayase.models import Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_DATASET = "dorni/Verse-Bench"
_DATA_REV = "56201b95f1522285bdb7bcadfa3078786dfd5781"
_DINOV3_REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
_DINOV3_REV = "3c276edd87d6f6e569ff0c4400e086807d0f3881"
_DINOV3_WEIGHTS_SHA256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
_WEIGHT_FILES = {
    "aesthetic_predictor_v2_5.pth": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
        "aesthetic_scoring/aesthetic_predictor_v2_5.pth"
    ),
    "ckpt_koniq10k.pt": (
        "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/"
        "d5d22ac561ea65ddf6e38d965d300f003b2be7f6/ckpt_koniq10k.pt"
    ),
    "audiobox-aesthetics/checkpoint.pt": "https://huggingface.co/facebook/audiobox-aesthetics/resolve/main/checkpoint.pt",
    "630k-audioset-fusion-best.pt": "https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-fusion-best.pt",
    "syncnet_v2.model": "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/lip_sync/syncnet_v2.model",
    "24-01-04T16-39-21.pt": (
        "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
        "synchformer/24-01-04T16-39-21.pt"
    ),
}



_METRIC_BOUNDS = {
    "AS": {"best": 1.0, "worst": 0.0},
    "ID": {"best": 1.0, "worst": 0.0},
    "FD": {"best": 0.0, "worst": 3.0},
    "KL": {"best": 0.0, "worst": 4.0},
    "CS": {"best": 1.0, "worst": 0.0},
    "CE": {"best": 10.0, "worst": 1.0},
    "CU": {"best": 10.0, "worst": 1.0},
    "PC": {"best": 1.0, "worst": 10.0},
    "PQ": {"best": 10.0, "worst": 1.0},
    "WER": {"best": 0.0, "worst": 1.0},
    "LSE-C": {"best": 10.0, "worst": 0.0},
    "LSE-D": {"best": 0.0, "worst": 15.0},
    "AV-A": {"best": 0.0, "worst": 1.0},
}

_HIGHER_IS_BETTER_METRICS = {"AS", "ID", "CS", "CE", "CU", "PQ", "LSE-C"}

_WEIGHTS = {
    "joint": 0.5,
    "video": 0.2,
    "audio": 0.2,
    "other": 0.1,
}


class VerseBenchModule(PipelineModule):
    name = "verse_bench"
    cohort_policy = "rows"
    supports_expert_backend = True
    implementation_status = "implemented"
    implementation_notes = (
        "Pinned benchmark metadata, reference preparation, and model provisioning (including "
        "SHA-256 verified DINOv3, RoBERTa, SigLIP, SenseVoice, and HF-mirrored checkpoints) "
        "are wired and verified end-to-end across all vendored inferencers on GPU."
    )
    provenance = {
        "verse_bench_breakdown_est": "own",
        "verse_bench_metrics": "published",
        "verse_bench_overall_est": "own",
    }
    sources = {
        "verse_bench_breakdown_est": "unconfirmed — https://huggingface.co/datasets/dorni/Verse-Bench",
        "verse_bench_metrics": "Verse-Bench (UniVerse-1, arXiv:2509.06155) — https://arxiv.org/abs/2509.06155",
        "verse_bench_overall_est": "unconfirmed — https://huggingface.co/datasets/dorni/Verse-Bench",
    }
    description = "Ayase-native Verse-Bench dataset-level benchmark wrapper"
    implementation_review = 'Official vendored Verse-Bench 10-inferencer suite validated end-to-end with SHA-256 verified DINOv3 on RTX 5090.'
    default_config = {
        "dataset_root": None,
        "input_dir": None,
        "models_path": None,
    }
    models = [
        {"id": "google/siglip-so400m-patch14-384", "type": "huggingface", "task": "SigLIP vision encoder for Aesthetic Predictor V2.5"},
        {"id": "aesthetic_predictor_v2_5.pth", "type": "local", "task": "Aesthetic Predictor V2.5 head weights"},
        {"id": "ckpt_koniq10k.pt", "type": "local", "task": "MANIQA Swin-T quality assessment (KonIQ-10k)"},
        {"id": "audiobox-aesthetics", "type": "pip_package", "install": "pip install audiobox_aesthetics", "task": "Meta AudioBox audio quality (CE, CU, PC, PQ)"},
        {"id": "camenduru/dinov3-vitl16-pretrain-lvd1689m", "type": "huggingface", "task": "DINOv3 ViT-L/16 image identity features (SHA-256 verified mirror)"},
        {"id": "630k-audioset-fusion-best.pt", "type": "local", "task": "LAION CLAP fusion model for audio-text similarity and FAD"},
        {"id": "roberta-base", "type": "huggingface", "task": "RoBERTa text encoder (CLAP submodule)"},
        {"id": "hear21passt", "type": "pip_package", "install": "pip install hear21passt", "task": "PaSST audio model for KL divergence"},
        {"id": "24-01-04T16-39-21.pt", "type": "local", "task": "Syncformer AV sync model (AST + MotionFormer)"},
        {"id": "syncnet_v2.model", "type": "local", "task": "SyncNet v2 lip-sync model"},
        {"id": "FunAudioLLM/SenseVoiceSmall", "type": "huggingface", "task": "SenseVoice ASR for WER computation"},
        {"id": "fsmn-vad", "type": "huggingface", "task": "FSMN voice activity detection (FunASR)"},
    ]
    metric_info = {
        "verse_bench_overall_est": "Weighted aggregate score (0-1, higher=better) from S_joint(50%), S_video(20%), S_audio(20%), S_other(10%)",
        "verse_bench_metrics": "Raw metric dict: AS, ID, FD, KL, CS, CE, CU, PC, PQ, WER, LSE-C, LSE-D, AV-A",
        "verse_bench_breakdown_est": "Subscore dict: S_joint, S_video, S_audio, S_other, Overall Score",
    }
    # NOTE: Verse-Bench only reports aggregate statistics at dataset level
    # via `pipeline.add_dataset_metric(...)`; it does not populate
    # sample-level `QualityMetrics` fields.
    metric_groups = {}

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._backend = None
        self._dataset_root: Optional[Path] = None
        self._vendor_root: Optional[Path] = None

    def setup(self) -> None:
        vendor_root = Path(__file__).resolve().parents[1] / "vendor" / "verse_bench"
        if not vendor_root.exists():
            logger.warning("Verse-Bench vendor root not found: %s", vendor_root)
            return

        self._vendor_root = vendor_root
        self._backend = "native"

    def process(self, sample: Sample) -> Sample:
        return sample

    def post_process(self, all_samples: List[Sample]) -> None:
        if self._backend != "native":
            return

        try:
            input_dir = self._resolve_input_dir(all_samples)
            if input_dir is None:
                return

            dataset_root = self._dataset_root or self._resolve_dataset_root(input_dir)
            if dataset_root is None:
                return
            if not self._validate_benchmark_assets(dataset_root):
                return

            raw_metrics, breakdown = self._run_native_benchmark(input_dir, dataset_root)
            if not raw_metrics:
                return

            if hasattr(self, "pipeline") and self.pipeline and hasattr(self.pipeline, "add_dataset_metric"):
                self.pipeline.add_dataset_metric("verse_bench_metrics", raw_metrics)
                if breakdown:
                    self.pipeline.add_dataset_metric("verse_bench_breakdown_est", breakdown)
                    overall = breakdown.get("Overall Score")
                    if overall is not None:
                        self.pipeline.add_dataset_metric("verse_bench_overall_est", float(overall))
        except Exception as e:
            logger.warning("Verse-Bench post_process failed: %s", e)

    def _resolve_input_dir(self, all_samples: List[Sample]) -> Optional[Path]:
        explicit = self.config.get("input_dir")
        if explicit:
            path = Path(explicit)
            if path.exists():
                return path
            logger.warning("Verse-Bench input_dir does not exist: %s", path)
            return None

        video_samples = [sample for sample in all_samples if sample.is_video]
        if not video_samples:
            logger.warning("Verse-Bench requires video samples to infer input_dir.")
            return None

        parent_dirs = {sample.path.parent.resolve() for sample in video_samples}
        if len(parent_dirs) != 1:
            logger.warning(
                "Verse-Bench could not infer a single input_dir from %d video directories. "
                "Set module config 'input_dir' explicitly.",
                len(parent_dirs),
            )
            return None

        return next(iter(parent_dirs))

    def _resolve_dataset_root(self, input_dir: Optional[Path] = None) -> Optional[Path]:
        explicit = self.config.get("dataset_root") or os.environ.get("VERSE_BENCH_DATASET_ROOT")
        if explicit:
            path = Path(explicit)
            return path if path.is_dir() else None
        if self.test_mode or input_dir is None:
            return None

        from huggingface_hub import snapshot_download

        root = Path(self.config.get("models_dir", "models")).expanduser().resolve() / "verse_bench"
        dataset = Path(snapshot_download(
            _DATASET, repo_type="dataset", revision=_DATA_REV, local_dir=str(root / _DATA_REV),
            allow_patterns=["set1/*.json", "set1/*.jpg", "set2/*.json", "set3/*.json"],
        ))
        self._prepare_references(dataset, input_dir)
        return dataset

    def _prepare_references(self, dataset, input_dir):
        from tempfile import TemporaryDirectory
        from urllib.parse import urlparse

        from ayase.managed_ffmpeg import resolve_media_tool
        from ayase.managed_runtime import _SetupLock

        ffmpeg = resolve_media_tool("ffmpeg", models_dir=self.config.get("models_dir", "models"))
        for subset in ("set2", "set3"):
            directory = dataset / subset
            records = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            for key, record in records.items():
                stem = Path(key).stem
                if not any((input_dir / (stem + ext)).is_file() for ext in (".mp4", ".wav")):
                    continue
                audio, image = directory / (stem + ".wav"), directory / (stem + ".jpg")
                with _SetupLock(directory / (stem + ".lock")):
                    if audio.is_file() and image.is_file():
                        continue
                    url = record["url"]
                    if urlparse(url).scheme != "https":
                        continue
                    try:
                        with TemporaryDirectory(prefix="reference-", dir=directory) as work:
                            temp = Path(work)
                            raw = temp / "input.mp4"
                            clip = temp / "clip.mp4"
                            subprocess.run(
                                [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                                 "--merge-output-format", "mp4", "--ffmpeg-location", str(ffmpeg),
                                 "-f", "bv[ext=mp4]+ba[ext=m4a]/b[ext=mp4]", "-o", str(raw), url],
                                capture_output=True, check=True, timeout=600,
                            )
                            common = [str(ffmpeg), "-nostdin", "-v", "error", "-y"]
                            commands = [
                                [*common, "-i", str(raw), "-ss", str(record["start_time"]),
                                 "-t", str(record["duration"]), "-r", "25", "-c:a", "aac", str(clip)],
                                [*common, "-i", str(clip), "-vn", "-c:a", "pcm_s16le", str(temp / audio.name)],
                                [*common, "-i", str(clip), "-vf",
                                 rf"select=eq(n\,{int(record['reference_frame_idx'])})",
                                 "-frames:v", "1", str(temp / image.name)],
                            ]
                            for command in commands:
                                subprocess.run(command, capture_output=True, check=True, timeout=180)
                            (temp / audio.name).replace(audio)
                            (temp / image.name).replace(image)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        logger.warning("Verse-Bench reference %s could not be prepared: %s", key, exc)

    def _provision_models(self):
        import hashlib
        from huggingface_hub import snapshot_download
        from ayase.config import download_model_file

        explicit = self.config.get("models_path")
        if explicit:
            return str(Path(explicit).expanduser().resolve())
        root = Path(self.config.get("models_dir", "models")).expanduser().resolve() / "verse_bench" / "models"
        for repo, name, revision in (
            (_DINOV3_REPO, "dinov3-vitl16-pretrain-lvd1689m", _DINOV3_REV),
            ("google/siglip-so400m-patch14-384", "siglip-so400m-patch14-384", None),
            ("FunAudioLLM/SenseVoiceSmall", "SenseVoiceSmall", None),
            ("FacebookAI/roberta-base", "roberta-base", None),
        ):
            snapshot_download(repo, revision=revision, local_dir=str(root / name))
        dinov3_weights = root / "dinov3-vitl16-pretrain-lvd1689m" / "model.safetensors"
        if dinov3_weights.is_file():
            digest = hashlib.sha256()
            with dinov3_weights.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != _DINOV3_WEIGHTS_SHA256:
                raise ValueError(f"DINOv3 checkpoint SHA-256 mismatch: {digest.hexdigest()}")
        from ayase.config import resolve_assets_url
        for filename, url in _WEIGHT_FILES.items():
            download_model_file(filename, resolve_assets_url(url, self.config), str(root))
        return str(root)

    def _validate_benchmark_assets(self, dataset_root: Path) -> bool:
        set1_dir = dataset_root / "set1"
        set2_dir = dataset_root / "set2"
        set3_dir = dataset_root / "set3"

        if not set1_dir.exists():
            logger.warning("Verse-Bench dataset missing set1: %s", set1_dir)
            return False

        if len(list(set1_dir.glob("*.json"))) == 0 or len(list(set1_dir.glob("*.jpg"))) == 0:
            logger.warning("Verse-Bench set1 is incomplete: expected vendored .json and .jpg files.")
            return False

        set2_materialized = any(set2_dir.glob("*.wav")) and any(set2_dir.glob("*.jpg"))
        set3_materialized = any(set3_dir.glob("*.wav")) and any(set3_dir.glob("*.jpg"))
        if not set2_materialized or not set3_materialized:
            logger.warning(
                "Verse-Bench dataset is not fully materialized. "
                "The upstream scorer requires set2/set3 clip assets (.wav/.jpg) in addition to metadata."
            )
            return False

        return True

    def _run_native_benchmark(
        self, input_dir: Path, dataset_root: Path
    ) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]]]:
        inferencers = self._load_inferencers()
        if inferencers is None:
            return None, None

        totals = {
            "aesthetic": [],
            "musiq": [],
            "maniqa": [],
            "fd": [],
            "kl": [],
            "ce": [],
            "cu": [],
            "pc": [],
            "pq": [],
            "cs": [],
            "wer": [],
            "ava": [],
            "lse_c": [],
            "lse_d": [],
            "id": [],
        }

        self._evaluate_set("set1", input_dir, dataset_root, inferencers, totals)
        self._evaluate_set("set2", input_dir, dataset_root, inferencers, totals)
        self._evaluate_set("set3", input_dir, dataset_root, inferencers, totals)

        avg_aesthetic = self._mean_or_missing(totals["aesthetic"])
        avg_musiq = self._mean_or_missing(totals["musiq"])
        avg_maniqa = self._mean_or_missing(totals["maniqa"])
        avg_as = (
            (avg_aesthetic + avg_musiq + avg_maniqa) / 3.0
            if avg_aesthetic != -999 and avg_musiq != -999 and avg_maniqa != -999
            else -999
        )

        scores_dict = {
            "AS": avg_as,
            "ID": self._mean_or_missing(totals["id"]),
            "FD": self._mean_or_missing(totals["fd"]),
            "KL": self._mean_or_missing(totals["kl"]),
            "CS": self._mean_or_missing(totals["cs"]),
            "CE": self._mean_or_missing(totals["ce"]),
            "CU": self._mean_or_missing(totals["cu"]),
            "PC": self._mean_or_missing(totals["pc"]),
            "PQ": self._mean_or_missing(totals["pq"]),
            "WER": self._mean_or_missing(totals["wer"]),
            "LSE-C": self._mean_or_missing(totals["lse_c"]),
            "LSE-D": self._mean_or_missing(totals["lse_d"]),
            "AV-A": self._mean_or_missing(totals["ava"]),
        }
        measured = {name: value for name, value in scores_dict.items()
                    if math.isfinite(value) and value != -999}
        return measured, self._calculate_overall_score(measured)

    def _load_inferencers(self) -> Optional[Dict[str, object]]:
        if self.test_mode or self._vendor_root is None:
            return None

        vendor_root_str = str(self._vendor_root)
        if vendor_root_str not in sys.path:
            sys.path.insert(0, vendor_root_str)

        try:
            from aesthetic.aesthetic_inferencer import AestheticInferencer
            from aesthetic.maniqa_inferencer import ManiqaInferencer
            from aesthetic.musiq_inferencer import MusiqInferencer
            from audio_box.audio_box_inferencer import AudioBoxInferencer
            from dino.dinov3_inferencer import DinoV3Inferencer
            from fd.clap_inferencer import ClapInferencer
            from kl.kld_inferencer import KLDInferencer
            from syncformer.syncformer_inferencer import SyncformerInferencer
            from syncnet.syncnet_inferencer import SyncnetInferencer
            from wer.wer_inferencer import WERInferencer
        except Exception as e:
            logger.warning("Verse-Bench inferencer imports failed: %s", e)
            return None

        try:
            models_path = self._provision_models()
            os.environ["MODELS_PATH"] = models_path
            return {
                "aesthetic": AestheticInferencer(models_path),
                "musiq": MusiqInferencer(),
                "maniqa": ManiqaInferencer(models_path),
                "audio_box": AudioBoxInferencer(models_path),
                "syncformer": SyncformerInferencer(models_path),
                "syncnet": SyncnetInferencer(models_path),
                "wer": WERInferencer(models_path),
                "clap": ClapInferencer(models_path),
                "kld": KLDInferencer(),
                "dino": DinoV3Inferencer(models_path),
            }
        except Exception as e:
            logger.warning("Verse-Bench inferencer setup failed: %s", e)
            return None

    def _evaluate_set(
        self,
        set_name: str,
        input_dir: Path,
        dataset_root: Path,
        inferencers: Dict[str, object],
        totals: Dict[str, List[float]],
    ) -> None:
        set_dir = dataset_root / set_name
        for json_path in sorted(set_dir.glob("*.json")):
            if json_path.name == "meta.json":
                continue
            base_name = json_path.stem
            try:
                item = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning("Verse-Bench failed to read %s: %s", json_path, e)
                continue

            video_path = input_dir / f"{base_name}.mp4"
            wav_path = input_dir / f"{base_name}.wav"
            image_path = set_dir / f"{base_name}.jpg"
            ref_wav_path = set_dir / f"{base_name}.wav"

            audio_prompt = self._get_audio_prompt(item)
            speech_text = self._get_speech_text(item)

            if video_path.exists():
                avg_aesthetic, avg_musiq, avg_maniqa = self._evaluate_aesthetic_video(
                    video_path,
                    inferencers["aesthetic"],
                    inferencers["musiq"],
                    inferencers["maniqa"],
                )
                totals["aesthetic"].append(avg_aesthetic)
                totals["musiq"].append(avg_musiq)
                totals["maniqa"].append(avg_maniqa)

                if audio_prompt and set_name in {"set1", "set2"}:
                    totals["ava"].append(inferencers["syncformer"].infer(str(video_path)))
                if speech_text:
                    # SyncnetInferencer.infer -> (offset, conf, dists). conf is
                    # LSE-C (confidence, higher=better). dists is the per-offset
                    # mean audio-visual feature distance; SyncNet defines LSE-D
                    # as its minimum over offsets (min distance, lower=better).
                    offset, sync_conf, sync_dists = inferencers["syncnet"].infer(str(video_path))
                    if sync_conf is not None:
                        totals["lse_c"].append(sync_conf)
                    if sync_dists is not None and len(sync_dists) > 0:
                        totals["lse_d"].append(float(min(sync_dists)))
                if image_path.exists():
                    totals["id"].append(
                        self._evaluate_dinov3_video(video_path, inferencers["dino"], image_path)
                    )

            if wav_path.exists():
                if set_name in {"set1", "set2"}:
                    ce, cu, pc, pq = self._evaluate_audiobox_wav(wav_path, inferencers["audio_box"])
                    totals["ce"].append(ce)
                    totals["cu"].append(cu)
                    totals["pc"].append(pc)
                    totals["pq"].append(pq)

                if audio_prompt and set_name in {"set1", "set2"}:
                    totals["cs"].append(inferencers["clap"].infer(str(wav_path), audio_prompt))
                    if set_name == "set2" and ref_wav_path.exists():
                        totals["fd"].append(
                            inferencers["clap"].infer_fd(str(wav_path), str(ref_wav_path))
                        )
                        totals["kl"].append(
                            inferencers["kld"].infer(str(wav_path), str(ref_wav_path))
                        )

                if speech_text:
                    totals["wer"].append(inferencers["wer"].infer_audio_text(str(wav_path), speech_text))

    def _evaluate_aesthetic_video(
        self,
        video_path: Path,
        aesthetic_inferencer,
        musiq_inferencer,
        maniqa_inferencer,
    ) -> Tuple[float, float, float]:
        from moviepy.editor import VideoFileClip
        from PIL import Image

        clip = VideoFileClip(str(video_path))
        try:
            aesthetic_scores = []
            musiq_scores = []
            maniqa_scores = []
            for frame in clip.iter_frames():
                image = Image.fromarray(frame)
                aesthetic_scores.append(aesthetic_inferencer.infer(image))
                musiq_scores.append(musiq_inferencer.infer(image))
                maniqa_scores.append(maniqa_inferencer.infer(image))
        finally:
            clip.close()

        avg_aesthetic = sum(aesthetic_scores) / len(aesthetic_scores)
        avg_musiq = sum(musiq_scores) / len(musiq_scores)
        avg_maniqa = sum(maniqa_scores) / len(maniqa_scores)
        return avg_aesthetic / 10.0, avg_musiq / 100.0, avg_maniqa

    def _evaluate_audiobox_wav(self, wav_path: Path, audio_box_inferencer) -> Tuple[float, float, float, float]:
        score = audio_box_inferencer.infer(str(wav_path))
        return score["CE"], score["CU"], score["PC"], score["PQ"]

    def _evaluate_dinov3_video(self, video_path: Path, dinov3_inferencer, image_path: Path) -> float:
        from moviepy.editor import VideoFileClip
        from PIL import Image

        anchor_feature = dinov3_inferencer.get_feature(Image.open(image_path))
        clip = VideoFileClip(str(video_path))
        try:
            frame_cos = []
            for frame in clip.iter_frames():
                feature = dinov3_inferencer.get_feature(Image.fromarray(frame))
                frame_cos.append(dinov3_inferencer.infer_feature(feature, anchor_feature))
        finally:
            clip.close()
        return sum(frame_cos) / len(frame_cos)

    def _get_audio_prompt(self, item: dict) -> Optional[str]:
        prompt = item.get("audio_prompt")
        if isinstance(prompt, list):
            return prompt[0] if prompt else None
        if isinstance(prompt, str) and prompt:
            return prompt
        return None

    def _get_speech_text(self, item: dict) -> Optional[str]:
        speech_prompt = item.get("speech_prompt")
        if isinstance(speech_prompt, dict):
            text = speech_prompt.get("text")
            if isinstance(text, str) and text:
                return text
        return None

    def _mean_or_missing(self, values: List[float]) -> float:
        return (sum(values) / len(values)) if values else -999

    def _normalize_metric(self, metric_name: str, value: float) -> float:
        bounds = _METRIC_BOUNDS[metric_name]
        best, worst = bounds["best"], bounds["worst"]

        if best == worst:
            return 0.5

        if metric_name in _HIGHER_IS_BETTER_METRICS:
            norm_score = (value - worst) / (best - worst)
        else:
            norm_score = (worst - value) / (worst - best)

        return max(0.0, min(1.0, norm_score))

    def _calculate_overall_score(self, metrics: Dict[str, float]) -> Dict[str, float]:
        required = _METRIC_BOUNDS.keys() - {"LSE-D"}
        if any(name not in metrics or not math.isfinite(metrics[name]) or metrics[name] == -999
               for name in required):
            return {}
        normalized_scores = {
            name: self._normalize_metric(name, value) for name, value in metrics.items()
        }

        s_video = (normalized_scores["AS"] + normalized_scores["ID"]) / 2

        audio_metrics = ["FD", "KL", "CS", "CE", "CU", "PC", "PQ"]
        s_audio = sum(normalized_scores[m] for m in audio_metrics) / len(audio_metrics)

        s_other = (normalized_scores["WER"] + normalized_scores["LSE-C"]) / 2

        cs_norm = normalized_scores["CS"]
        av_a_norm = normalized_scores["AV-A"]
        if (cs_norm + av_a_norm) == 0:
            s_joint = 0.0
        else:
            s_joint = 2 * (cs_norm * av_a_norm) / (cs_norm + av_a_norm)

        overall_score = (
            _WEIGHTS["joint"] * s_joint
            + _WEIGHTS["video"] * s_video
            + _WEIGHTS["audio"] * s_audio
            + _WEIGHTS["other"] * s_other
        )

        return {
            "S_joint": s_joint,
            "S_video": s_video,
            "S_audio": s_audio,
            "S_other": s_other,
            "Overall Score": overall_score,
        }
