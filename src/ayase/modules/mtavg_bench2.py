"""Judge cinematic multi-talker clips with audiovisual and speaker evidence."""

import json
import logging
import re
from threading import Lock

import numpy as np

from ayase.audio import load_audio
from ayase.config import download_hf_snapshot
from ayase.image import sample_frames
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "Qwen/Qwen2.5-Omni-7B"
_MODEL_REV = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
_SPEAKERS = "speechbrain/spkrec-ecapa-voxceleb"
_SPEAKERS_REV = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
_SR = 16000
_FIELDS = ("acting", "atmosphere", "cinematography", "turn_taking")


def _ratings(text):
    blocks = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for block in reversed(blocks):
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if set(value) == set(_FIELDS) and all(
            type(value[key]) in (int, float) and 1 <= value[key] <= 5 for key in _FIELDS
        ):
            return tuple(float(value[key]) / 5 for key in _FIELDS)
    return None


class MTAVGBench2Module(PipelineModule):
    name = "mtavg_bench2"
    description = "Multi-talker cinematic acting, atmosphere, cinematography, and dialogue timing"
    input_type = "video"
    implementation_status = "approximate"
    default_config = {"device_map": "auto", "num_frames": 48, "max_seconds": None,
                      "speaker_cosine_threshold": 0.62, "max_new_tokens": 384}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2605.28035"}
    implementation_notes = 'Multi-talker cinematic acting, atmosphere, cinematography, and dialogue timing.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Clip-level local Omni rubric with approximate speaker clusters and face activity."}
    models = [
        {"id": _MODEL, "type": "huggingface", "revision": _MODEL_REV, "task": "Omni cinematic rubric"},
        {"id": _SPEAKERS, "type": "huggingface", "revision": _SPEAKERS_REV, "task": "Speaker embeddings"},
        {"id": "silero-vad", "type": "pip_package", "task": "Speech segmentation"},
        {"id": "MediaPipe Face Landmarker", "type": "other", "task": "Face, mouth and gaze evidence"},
    ]
    metric_info = {
        "mtavg_acting_score": "Cinematic acting, expressions, and character reactions (0.2–1)",
        "mtavg_atmosphere_score": "Coherence of lighting, mood and audio ambience (0.2–1)",
        "mtavg_cinematography_score": "Camera, composition and editing (0.2–1)",
        "mtavg_turn_taking_score": "Speech alternation, timing and speaker-face consistency (0.2–1)",
    }
    metric_groups = dict.fromkeys(metric_info, "production")
    metric_groups["mtavg_turn_taking_score"] = "audio"

    def __init__(self, config=None):
        super().__init__(config)
        self._judge = self._processor = self._speaker = self._face = self._vad = self._timestamps = None
        self._vad_lock = Lock()

    def setup(self):
        if self.test_mode:
            return
        from ayase.modules._blendshape_utils import BlendshapeExtractor

        directory = str(self.config.get("models_dir", "models"))
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
            from speechbrain.inference.classifiers import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            self._vad = load_silero_vad()
            self._timestamps = get_speech_timestamps
            self._speaker = EncoderClassifier.from_hparams(
                source=_SPEAKERS, revision=_SPEAKERS_REV,
                savedir=f"{directory}/mtavg-ecapa-{_SPEAKERS_REV}",
                run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY,
            )
        except Exception as exc:
            logger.warning("MTAVG speaker evidence unavailable: %s", exc)
        face = BlendshapeExtractor(directory, config=self.config, num_faces=5)
        if face.setup("MTAVG"):
            self._face = face
        try:
            import torch
            from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration

            root = download_hf_snapshot(
                _MODEL, directory, revision=_MODEL_REV,
                allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt"],
            )
            config = Qwen2_5OmniConfig.from_pretrained(str(root), local_files_only=True)
            processor = Qwen2_5OmniProcessor.from_pretrained(str(root), local_files_only=True)
            judge, report = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                str(root), config=config.thinker_config, device_map=self.config["device_map"],
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa", output_loading_info=True,
                local_files_only=True, use_safetensors=True,
            )
            if report["missing_keys"] or report["mismatched_keys"]:
                raise ValueError("MTAVG checkpoint did not load the complete Omni thinker")
            self._processor, self._judge = processor, judge.eval()
        except Exception as exc:
            logger.warning("MTAVG cinematic judge setup failed: %s", exc)

    def _diarize(self, waveform):
        import torch

        if self._speaker is None:
            return []
        with self._vad_lock:
            segments = self._timestamps(waveform, self._vad, sampling_rate=_SR, speech_pad_ms=0)
        clusters = []
        turns = []
        for segment in segments:
            start, end = segment["start"], segment["end"]
            # Split continuous speech so adjacent speakers can form different clusters.
            for left in range(start, end, _SR):
                right = min(end, left + _SR)
                if right - left < _SR * 0.25:
                    continue
                audio = torch.tensor(waveform[left:right], dtype=torch.float32)[None]
                with torch.inference_mode():
                    embedding = self._speaker.encode_batch(audio).flatten().cpu().numpy()
                norm = np.linalg.norm(embedding)
                if not np.isfinite(norm) or norm <= 0:
                    continue
                embedding = embedding / norm
                sims = [float(embedding @ center / np.linalg.norm(center)) for center in clusters]
                speaker = int(np.argmax(sims)) if sims else 0
                if not sims or sims[speaker] < self.config["speaker_cosine_threshold"]:
                    speaker = len(clusters)
                    clusters.append(embedding)
                else:
                    clusters[speaker] += embedding
                if turns and turns[-1][2] == speaker and left / _SR - turns[-1][1] <= 0.2:
                    turns[-1] = (turns[-1][0], right / _SR, speaker)
                else:
                    turns.append((left / _SR, right / _SR, speaker))
        return turns

    def _track_faces(self, frames, timestamps):
        if self._face is None:
            return []
        mp = self._face.mediapipe
        output = []
        with self._face.create_landmarker() as landmarker:
            previous_ms = -1
            for frame, at in zip(frames, timestamps):
                timestamp = max(previous_ms + 1, round(at * 1000))
                previous_ms = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                result = landmarker.detect_for_video(image, timestamp)
                faces = []
                for points, shapes in zip(result.face_landmarks, result.face_blendshapes):
                    facial = {shape.category_name: shape.score for shape in shapes}
                    mouth = facial.get("jawOpen", 0.0)
                    gaze = (
                        facial.get("eyeLookOutRight", 0.0) + facial.get("eyeLookInLeft", 0.0)
                        - facial.get("eyeLookOutLeft", 0.0) - facial.get("eyeLookInRight", 0.0)
                    ) / 2
                    faces.append((float(points[1].x), float(mouth), float(gaze)))
                output.append(sorted(faces))
        return output

    @staticmethod
    def _speaker_evidence(turns, faces, timestamps):
        evidence = []
        for start, end, speaker in turns:
            visible = [frame for frame, at in zip(faces, timestamps) if start <= at < end and frame]
            row = {"start": round(start, 2), "end": round(end, 2), "speaker": speaker}
            if len(visible) >= 2 and len({len(frame) for frame in visible}) == 1:
                tracks = np.asarray(visible)
                activity = np.mean(np.abs(np.diff(tracks[:, :, 1], axis=0)), axis=0)
                winner = int(np.argmax(activity))
                if activity[winner] >= 0.015:
                    row["speaker_face_x"] = round(float(tracks[:, winner, 0].mean()), 2)
                    row["speaker_gaze_horizontal"] = round(float(tracks[:, winner, 2].mean()), 2)
            evidence.append(row)
        return evidence

    def _score(self, frames, waveform, duration, evidence):
        import torch

        prompt = (
            "Assess this cinematic multi-speaker scene from 1 to 5 on each axis. "
            "acting: believable reactions, emotional delivery and expressions. "
            "atmosphere: coherence of mood, lighting, ambience and sound design. "
            "cinematography: composition, camera movement, editing and continuity. "
            "turn_taking: coherent speaker handoffs, pauses, and the correct speaking face. "
            "Use the supplied approximate speaker and face timing only where supported by the clip. "
            f"Speaker evidence: {json.dumps(evidence[:100])}. "
            "Return a JSON object with exactly acting, atmosphere, cinematography, turn_taking."
        )
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "audio"}, {"type": "text", "text": prompt}
        ]}]
        processor, judge = self._processor, self._judge
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=text, audio=[waveform], videos=[np.stack(frames)], padding=True,
            fps=(len(frames) - 1) / duration, return_tensors="pt",
        ).to(judge.get_input_embeddings().weight.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(next(judge.audio_tower.parameters()).dtype)
        if "pixel_values_videos" in inputs:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(next(judge.visual.parameters()).dtype)
        with torch.inference_mode():
            result = judge.generate(**inputs, max_new_tokens=self.config["max_new_tokens"], do_sample=False)
        return _ratings(processor.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video or self._judge is None:
            return sample
        try:
            waveform = load_audio(sample.path, target_sr=_SR, mono=True)
            if waveform is None or not len(waveform):
                return sample
            frames = sample_frames(sample.path, max_frames=self.config["num_frames"])
            if len(frames) < 2:
                return sample
            duration = sample.video_metadata.duration if sample.video_metadata else len(waveform) / _SR
            all_times = np.linspace(0, duration, len(frames))
            limit = self.config["max_seconds"]
            if limit is not None:
                waveform = waveform[:round(float(limit) * _SR)]
                end = int(np.searchsorted(all_times, limit, side="right"))
                frames, all_times = frames[:end], all_times[:end]
            count = len(frames) - len(frames) % 2
            if count < 2 or not len(waveform) or all_times[count - 1] <= 0:
                return sample
            frames, times = frames[:count], all_times[:count]
            evidence = self._speaker_evidence(
                self._diarize(waveform), self._track_faces(frames, times), times,
            )
            scores = self._score(frames, waveform, float(times[-1]), evidence)
            if scores is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            (sample.quality_metrics.mtavg_acting_score, sample.quality_metrics.mtavg_atmosphere_score,
             sample.quality_metrics.mtavg_cinematography_score,
             sample.quality_metrics.mtavg_turn_taking_score) = scores
        except Exception as exc:
            logger.warning("MTAVG could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._judge = self._processor = self._speaker = self._face = self._vad = None
        super().on_dispose()
