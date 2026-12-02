"""RankDVQA full-reference sequence quality with the authors' trained PQANet."""

import logging
from contextlib import ExitStack, closing
from itertools import zip_longest

import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.config import download_model_file, resolve_assets_url
from ayase.runtime import resolve_torch_device

logger = logging.getLogger(__name__)
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/rankdvqa/rankdvqa_pqa.pt"
_SHA256 = "85d33f8dbaef58f9f42a406a3a5cae90e626cdd639a2b8245d53b8e047cf4cc2"


class RankDVQAModule(ReferenceBasedModule):
    name = "rankdvqa"
    implementation_status = "implemented"
    implementation_notes = "Runs released PQANet on the published 1080p grid. STANet applies softmax over its single output channel, giving every patch unit weight."
    implementation_review = "Verified PQANet patch parity, equivalence to the released STANet forward pass and 120-frame 1080p inference on a Colab T4."
    description = "RankDVQA full-reference sequence quality on complete 120-frame 1080p clips"
    provenance = "published"
    sources = {"rankdvqa_score": "Feng et al., WACV 2024. https://github.com/ChenFeng-Bristol/RankDVQA_release"}
    metric_field = "rankdvqa_score"
    requires_reference = True
    metric_groups = {"rankdvqa_score": "fr_quality"}
    models = [{"id": "rankdvqa_pqa.pt", "type": "local", "url": _MODEL}]
    default_config = {"device": "auto"}

    def setup(self):
        if self.test_mode:
            return
        import torch

        self._device = resolve_torch_device(self.config["device"])
        path = download_model_file("rankdvqa/rankdvqa_pqa.pt", resolve_assets_url(_MODEL, self.config),
                                   self.config.get("models_dir", "models"), sha256=_SHA256)
        self._model = torch.jit.load(str(path), map_location=self._device).eval()

    def compute_reference_score(self, sample_path, reference_path):
        if getattr(self, "_model", None) is None:
            return None
        import imageio_ffmpeg
        import torch

        try:
            with ExitStack() as stack, torch.inference_mode():
                streams = [stack.enter_context(closing(imageio_ffmpeg.read_frames(
                    str(path), pix_fmt="yuv420p", bits_per_pixel=12, output_params=["-fps_mode", "passthrough"],
                ))) for path in (reference_path, sample_path)]
                a, b = (next(s) for s in streams)
                width, height = a["size"]
                if a["size"] != b["size"] or not np.isclose(a["fps"], b["fps"]) or (width, height) != (1920, 1080):
                    return None
                block, clip_total, blocks = [], 0.0, 0
                total, clips = 0.0, 0
                for pair in zip_longest(*streams):
                    if None in pair:
                        return None
                    block.append([np.frombuffer(buf, np.uint8, width*height).reshape(height, width) for buf in pair])
                    if len(block) != 12:
                        continue
                    arrays = np.stack(block)
                    block.clear()
                    for x in range(0, width - 255, 110):
                        for y in range(0, height - 255, 103):
                            patches = [torch.from_numpy(arrays[:, i, y:y+256, x:x+256]).to(self._device)
                                       .float()[None, :, None] / 127.5 - 1 for i in range(2)]
                            clip_total += self._model(*patches).item() / 10
                    blocks += 1
                    if blocks == 10:
                        total += clip_total / 1440
                        clips += 1
                        clip_total, blocks = 0.0, 0
            return total / clips if clips and np.isfinite(total) else None
        except Exception as exc:
            logger.warning("RankDVQA failed for %s: %s", sample_path, exc)
            return None
