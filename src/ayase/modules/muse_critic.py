"""Score complete songs with MuseCritic's critique-conditioned reward head."""

import builtins
import hashlib
import importlib.util
import logging
import math
import sys
from pathlib import Path
from threading import Lock

from ayase.audio import load_audio
from ayase.config import download_hf_snapshot, download_model_file
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

MODEL_ID = "WuqnEl/MuseCritic"
MODEL_REVISION = "a1fec4385bd509f8d882e4516fd55db575cc94ef"
SOURCE_REVISION = "ef38bab74ceef6ed79537abc1b34e5ed34e66065"
SOURCE_URL = f"https://raw.githubusercontent.com/WuqnEl/MuseCritic/{SOURCE_REVISION}/infer/model.py"
SOURCE_SHA256 = "23c18d61c8a468cb8fbf8731865ae720177856f468937e2409473a6b3bf55b87"
SOURCE_LOCK = Lock()

PROMPT = (
    "你是一位音乐评论家。请聆听整首歌曲，用简体中文给出五个维度的专业评论："
    "1. Overall Coherence，段落之间的音乐与情感连续性；"
    "2. Memorability，旋律、节奏动机或歌词 hook 的辨识度；"
    "3. Naturalness of Vocal Breathing and Phrasing，换气与演唱乐句；"
    "4. Clarity of Song Structure，主歌、副歌、桥段及过渡的设计；"
    "5. Overall Musicality，旋律、和声、编曲及人声与伴奏融合。"
    "逐项分析，用听到的具体音乐现象解释判断。"
)

_FIELDS = (
    "musecritic_coherence",
    "musecritic_musicality",
    "musecritic_memorability",
    "musecritic_structure",
    "musecritic_vocal_naturalness",
)


def _load_components(checkpoint, source):
    """Load pinned model code under private names with its local imports resolved."""
    local = {}

    def import_local(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in local:
            return local[name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    with SOURCE_LOCK:
        for name, path in (
            ("configuration_moss_audio", checkpoint / "configuration_moss_audio.py"),
            ("modeling_moss_audio", checkpoint / "modeling_moss_audio.py"),
            ("processing_moss_audio", checkpoint / "processing_moss_audio.py"),
            ("reward_model", source),
        ):
            qualified = f"_ayase_musecritic_{MODEL_REVISION}_{name}"
            module = sys.modules.get(qualified)
            if module is None:
                spec = importlib.util.spec_from_file_location(qualified, path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot import MuseCritic component {path}")
                module = importlib.util.module_from_spec(spec)
                module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_local}
                sys.modules[qualified] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    del sys.modules[qualified]
                    raise
            local[name] = module
    return local["reward_model"].MuseCritic, local["processing_moss_audio"].MossAudioProcessor


class MuseCriticModule(PipelineModule):
    name = "muse_critic"
    description = "Five music aesthetics rewards conditioned on a generated critique"
    input_type = "audio"
    implementation_status = "implemented"
    default_config = {"device": "auto", "max_new_tokens": 4096}
    provenance = {"*": "published", "musecritic_overall": "adapted"}
    sources = {"*": "https://github.com/WuqnEl/MuseCritic"}
    implementation_notes = 'Five music aesthetics rewards conditioned on a generated critique.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Scores full songs with MuseCritic's critique-conditioned reward head via managed inference."}
    models = [{"id": MODEL_ID, "type": "huggingface", "revision": MODEL_REVISION,
               "task": "Long-form song critique and reward", "auto_download": True}]
    metric_info = {
        "musecritic_coherence": "Musical and emotional continuity (1–5)",
        "musecritic_musicality": "Overall musical listening quality (1–5)",
        "musecritic_memorability": "Distinctiveness of the musical identity (1–5)",
        "musecritic_structure": "Clarity of song structure (1–5)",
        "musecritic_vocal_naturalness": "Naturalness of vocal phrasing and breathing (1–5)",
        "musecritic_overall": "Mean of the five reward scores (1–5)",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._model = None
        self._processor = None
        self._device = "cpu"

    def setup(self):
        if self.test_mode:
            return
        try:
            import torch

            from ayase.runtime import resolve_torch_device

            directory = str(self.config.get("models_dir", "models"))
            checkpoint = download_hf_snapshot(
                MODEL_ID, directory, revision=MODEL_REVISION,
                allow_patterns=["*.py", "*.json", "*.safetensors", "merges.txt", "*.jinja"],
            )
            source = download_model_file(
                f"muse_critic/{SOURCE_REVISION}/model.py", SOURCE_URL, directory
            )
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != SOURCE_SHA256:
                raise ValueError("MuseCritic reward implementation checksum mismatch")
            model_class, processor_class = _load_components(checkpoint, source)
            self._device = resolve_torch_device(self.config["device"])
            self._dtype = torch.bfloat16 if str(self._device).startswith("cuda") else torch.float32
            processor = processor_class.from_pretrained(
                str(checkpoint), local_files_only=True, enable_time_marker=False,
            )
            model, diagnostics = model_class.from_pretrained(
                str(checkpoint), dtype=self._dtype, low_cpu_mem_usage=True,
                local_files_only=True, use_safetensors=True, output_loading_info=True,
            )
            if any(diagnostics.values()):
                raise ValueError(f"MuseCritic checkpoint mismatch: {diagnostics}")
            self._model = model.to(device=self._device, dtype=self._dtype).eval()
            self._processor = processor
        except Exception as exc:
            logger.warning("MuseCritic setup failed: %s", exc)

    def _infer(self, waveform):
        import torch

        inputs = self._processor(text=PROMPT, audios=[waveform], return_tensors="pt")
        inputs = inputs.to(self._device)
        audio_data = inputs.get("audio_data")
        with torch.inference_mode():
            result = self._model.predict_critic_reward(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                audio_data=audio_data.to(self._dtype) if audio_data is not None else None,
                audio_data_seqlens=inputs.get("audio_data_seqlens"),
                audio_input_mask=inputs["input_ids"] == self._processor.audio_token_id,
                generation_kwargs={
                    "max_new_tokens": self.config["max_new_tokens"],
                    "do_sample": False,
                    "num_beams": 1,
                    "use_cache": True,
                },
            )
        length = inputs["input_ids"].shape[1]
        critique = self._processor.decode(result["generated_ids"][0, length:], skip_special_tokens=True)
        return result["rewards"][0].float().cpu().tolist(), critique.strip()

    def process(self, sample: Sample) -> Sample:
        if self._model is None or self._processor is None:
            return sample
        try:
            waveform = load_audio(
                sample.path, target_sr=int(self._processor.config.mel_sr), mono=True, duration=None,
            )
            if waveform is None or not len(waveform):
                return sample
            scores, critique = self._infer(waveform)
            if len(scores) != len(_FIELDS) or any(
                not math.isfinite(value) or not 1 <= value <= 5 for value in scores
            ):
                raise ValueError("MuseCritic must return five finite rewards in [1, 5]")
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            (metrics.musecritic_coherence, metrics.musecritic_musicality,
             metrics.musecritic_memorability, metrics.musecritic_structure,
             metrics.musecritic_vocal_naturalness) = map(float, scores)
            metrics.musecritic_overall = sum(scores) / len(scores)
            if critique:
                sample.metadata["musecritic_critique"] = critique
        except Exception as exc:
            logger.warning("MuseCritic could not score %s: %s", sample.path, exc)
        return sample

    def on_dispose(self) -> None:
        self._model = self._processor = None
        super().on_dispose()
