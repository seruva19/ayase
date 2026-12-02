"""Common AV-HuBERT score calibration and visual-speech transcript comparison."""

import re
import unicodedata

import numpy as np


def word_error_rate(expected, actual):
    """Word-level Levenshtein distance divided by reference length."""
    def tokenize(text):
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return re.findall(r"[^\W_]+(?:'[^\W_]+)?", normalized)
    reference = tokenize(expected)
    if not reference:
        return None
    hypothesis = tokenize(actual)
    row = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, start=1):
        next_row = [index]
        for offset, predicted in enumerate(hypothesis, start=1):
            next_row.append(min(row[offset] + 1, next_row[-1] + 1,
                                row[offset - 1] + (word != predicted)))
        row = next_row
    return row[-1] / len(reference)


def _mean_cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if (left.ndim != 2 or left.shape != right.shape or not len(left)
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        return None
    magnitudes = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    valid = magnitudes > 1e-12
    if not valid.any():
        return None
    values = (left[valid] * right[valid]).sum(axis=1) / magnitudes[valid]
    return float((np.clip(values.mean(), -1, 1) + 1) / 2)


def alignment_scores(visual, audio, silence, shift_frames=8):
    """Return aligned cosine and the strongest silence or shifted control."""
    aligned = _mean_cosine(visual, audio)
    if aligned is None:
        return None, None
    controls = [_mean_cosine(visual, silence)]
    if 0 < shift_frames < len(visual):
        controls.extend((
            _mean_cosine(visual[:-shift_frames], audio[shift_frames:]),
            _mean_cosine(visual[shift_frames:], audio[:-shift_frames]),
        ))
    valid = [control for control in controls if control is not None]
    return aligned, max(valid) if valid else None

_SOURCE_REVISION = "258fb50e155134eec2c4b49c2ae8de267075fd18"
_RAW = f"https://raw.githubusercontent.com/facebookresearch/av_hubert/{_SOURCE_REVISION}"
_LICENSE = "https://facebookresearch.github.io/av_hubert/"
_VISUAL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/av_hubert/base_vox_433h.pt"
_JOINT = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/av_hubert/base_vox_iter5.pt"
_FACE = (
    "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/"
    "expression_following/face_landmarker.task"
)
_BLOBS = {
    "__init__.py": "9495f2bbc3c205747b1bd284405a657017f91ed3",
    "decoder.py": "78de423aacbe718e36f91af848b8ebb32e017847",
    "hubert.py": "93b6f440d0694ad3863a27214c64fdaca32d1a1d",
    "hubert_asr.py": "f493897620fa10e8bc8345b095b4997b99d4d27f",
    "hubert_criterion.py": "51b1881be151fc5688d629fa3a82ba75ca332cf3",
    "hubert_dataset.py": "e80895f1aa217d358a54ff30e0c085c9b20198ac",
    "hubert_pretraining.py": "9815dfb18a4017f2816227f3568ccd49fc1d9089",
    "resnet.py": "e584f2b28c2eaf02e8b79bd3aed0cd53266e9551",
    "sequence_generator.py": "eb7ac35670e7a3771e51db9931251c082c241684",
    "utils.py": "60d57fa006adbb9839e1c3501b3442917bb0df3e",
}
_REQUIREMENTS = (
    "torch==2.5.1", "numpy<2", "scipy", "opencv-python", "python-speech-features",
    "omegaconf==2.3.0", "hydra-core==1.3.2", "PyYAML", "cython<3",
    "sacrebleu<3", "bitarray", "regex", "tqdm", "cffi", "soundfile", "sentencepiece",
)
_FAIRSEQ = (
    "fairseq @ https://github.com/facebookresearch/fairseq/archive/"
    "afc77bdf4bb51453ce76f1572ef2ee6ddcda8eeb.zip"
)
_WORKER = """
import io
import json
import sys

import numpy as np
import torch

checkpoint, user_dir, mode = sys.argv[1:]
from fairseq import checkpoint_utils, utils
from fairseq.dataclass.configs import GenerationConfig
from python_speech_features import logfbank
from types import SimpleNamespace

request = np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False)
video = torch.from_numpy((request["video"].astype(np.float32) / 255.0 - 0.421) / 0.165)
video = video.unsqueeze(0).unsqueeze(0)
utils.import_user_module(SimpleNamespace(user_dir=user_dir))
models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([checkpoint])
model = models[0].eval()
padding = torch.zeros((1, video.shape[2]), dtype=torch.bool)
source = {"audio": None, "video": video}

def audio_features(wave):
    bank = logfbank(np.clip(wave * 32768, -32768, 32767), samplerate=16000).astype(np.float32)
    bank = np.pad(bank, ((0, (-len(bank)) % 4), (0, 0))).reshape(-1, bank.shape[1] * 4)
    count = video.shape[2]
    bank = np.pad(bank[:count], ((0, max(0, count - len(bank))), (0, 0)))
    features = torch.from_numpy(bank)
    if getattr(cfg.task, "normalize", False):
        features = torch.nn.functional.layer_norm(features, (features.shape[-1],))
    return features.T.unsqueeze(0)

with torch.inference_mode():
    if mode == "transcript":
        generator = task.build_generator(models, GenerationConfig(beam=5))
        sample = {"net_input": {"source": source, "padding_mask": padding}}
        hypothesis = task.inference_step(generator, models, sample)[0][0]["tokens"].cpu()
        tokens = task.target_dictionary.string(hypothesis)
        transcript = "".join(tokens.split()).replace("▁", " ").strip()
        print("AYASE_AVHUBERT:" + json.dumps(transcript))
    else:
        def embed(audio, visual):
            features, _ = model.extract_features(
                source={"audio": audio, "video": visual}, padding_mask=padding, mask=False,
            )
            return features[0].float().cpu().numpy()
        wave = request["audio"]
        result = dict(visual=embed(None, video),
                      audio=embed(audio_features(wave), None),
                      silence=embed(audio_features(np.zeros_like(wave)), None))
        sys.stdout.flush()
        sys.stdout.buffer.write(b"AYASE_AVHUBERT_NPZ:")
        np.savez(sys.stdout.buffer, **result)
"""


def _mouth_frames(path, face_model, max_frames):
    """Sample a contiguous 25 Hz track and crop around detected lip landmarks."""
    import cv2
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            return None
        frames = []
        last_index = -1
        frame = None
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            for index in range(max_frames):
                target = round(index * fps / 25)
                if target != last_index:
                    while last_index + 1 < target:
                        if not capture.grab():
                            return np.stack(frames) if len(frames) >= 3 else None
                        last_index += 1
                    ok, frame = capture.read()
                    if not ok:
                        break
                    last_index = target
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), index * 40,
                )
                if not result.face_landmarks:
                    return None
                points = result.face_landmarks[0]
                height, width = frame.shape[:2]
                left, right = points[61], points[291]
                x, y = (left.x + right.x) * width / 2, (left.y + right.y) * height / 2
                eye_left, eye_right = points[33], points[263]
                edge = max(8, abs(eye_left.x - eye_right.x) * width)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                region = cv2.getRectSubPix(gray, (round(edge), round(edge)), (x, y))
                frames.append(cv2.resize(region, (88, 88), interpolation=cv2.INTER_AREA))
        return np.stack(frames) if len(frames) >= 3 else None
    finally:
        capture.release()


class AVHubertBackend:
    """Shared provisioned runtime and cached model files for selected AV modules."""

    def __init__(self, config, mode):
        self.mode = mode
        self.config = config
        self.assets = None

    def setup(self):
        import hashlib
        from pathlib import Path

        from ayase.config import download_model_file, resolve_assets_url
        from ayase.managed_runtime import ensure_managed_environment
        from ayase.modules._iqa_checkpoint import cached_checkpoint

        root = Path(self.config.get("models_dir", "models")).resolve()
        source = root / "avhubert" / _SOURCE_REVISION / "avhubert"
        for name, expected in _BLOBS.items():
            path = download_model_file(name, f"{_RAW}/avhubert/{name}", source)
            content = path.read_bytes()
            if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != expected:
                raise ValueError(f"AV-HuBERT source integrity mismatch for {name}")
        python = ensure_managed_environment(
            "avhubert-base", _REQUIREMENTS, models_dir=root, python_version="3.10",
            no_deps_requirements=(_FAIRSEQ,),
        )
        face = cached_checkpoint(
            root, "avhubert/face_landmarker.task", resolve_assets_url(_FACE, self.config), 3758596
        )
        model_url = resolve_assets_url(_VISUAL if self.mode == "transcript" else _JOINT, self.config)
        model = cached_checkpoint(
            root, ("avhubert/base_vsr433.pt" if self.mode == "transcript" else "avhubert/base_joint.pt"),
            model_url,
            1928063847 if self.mode == "transcript" else 1240185081,
        )
        self.assets = python, source, model, face

    def predict(self, path):
        if self.assets is None:
            return None
        import io
        import json
        import subprocess
        from pathlib import Path

        max_frames = max(3, int(self.config.get("max_frames", 300)))
        python, source, checkpoint, face = self.assets
        frames = _mouth_frames(path, face, max_frames)
        if frames is None:
            return None
        audio = np.empty(0)
        if self.mode != "transcript":
            from ayase.audio import load_audio

            wanted = len(frames) * 640
            audio = load_audio(path, target_sr=16000, mono=True, duration=len(frames) / 25)
            if audio is None or len(audio) < wanted * 0.8 or np.std(audio) < 1e-5:
                return None
            audio = np.pad(audio[:wanted], (0, max(0, wanted - len(audio))))
        buffer = io.BytesIO()
        np.savez(buffer, video=frames, audio=audio)
        result = subprocess.run(
            [str(python), "-c", _WORKER, str(checkpoint), str(source), self.mode],
            input=buffer.getvalue(), capture_output=True, check=True,
            timeout=float(self.config.get("backend_timeout", 300)),
        )
        if self.mode == "transcript":
            for line in reversed(result.stdout.decode("utf-8").splitlines()):
                if line.startswith("AYASE_AVHUBERT:"):
                    return json.loads(line.removeprefix("AYASE_AVHUBERT:"))
            return None
        _, marker, payload = result.stdout.partition(b"AYASE_AVHUBERT_NPZ:")
        if not marker:
            return None
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            return data["visual"], data["audio"], data["silence"], frames
