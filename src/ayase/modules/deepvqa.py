"""Full-reference perceptual video quality using pretrained VGG feature differences."""

import logging

import numpy as np

from ayase.base_modules import ReferenceBasedModule
from ayase.classical_vqa import checked_asset
from ayase.image import sample_frames

logger = logging.getLogger(__name__)
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/deepvqa/vgg16_conv3.safetensors"


class DeepVQAModule(ReferenceBasedModule):
    name = "deepvqa"
    implementation_status = "approximate"
    implementation_notes = "Pools spatial VGG differences and changes in the error maps between sampled frames."
    implementation_review = "Uses pretrained VGG16 features, with spatial and temporal error pooling."
    description = "Spatiotemporal perceptual similarity using ImageNet VGG16"
    metric_field = "deepvqa_score"
    metric_groups = {"deepvqa_score": "fr_quality"}
    requires_reference = True
    provenance = "adapted"
    sources = {"deepvqa_score": "Kim et al., ECCV 2018. https://github.com/haitian2du/DeepVQA_Release"}
    deviations = {"deepvqa_score": "Uses ImageNet VGG16, fixed perceptual feature distances and uniform pooling in place of the trained DeepVQA sensitivity maps and temporal regressor."}
    default_config = {"subsample": 16, "device": "auto"}
    models = [{"id": "vgg16_conv3.safetensors", "type": "local", "url": _MODEL}]

    def setup(self):
        if self.test_mode:
            return
        from torchvision.models.vgg import make_layers
        from safetensors.torch import load_file
        from ayase.runtime import resolve_torch_device

        self._device = resolve_torch_device(self.config["device"])
        path = checked_asset(self, _MODEL, "1b7731be77aa68ddbf7135fac2033dd191f1c3794a105412cc15fe49475358cc")
        model = make_layers([64, 64, "M", 128, 128, "M", 256, 256, 256])
        model.load_state_dict(load_file(str(path)))
        self._model = model.eval().to(self._device)

    def compute_reference_score(self, sample_path, reference_path):
        if getattr(self, "_model", None) is None:
            return None
        import cv2
        import torch
        import torch.nn.functional as F

        try:
            pairs = [sample_frames(p, max_frames=self.config["subsample"], color="rgb")
                     for p in (reference_path, sample_path)]
            if not len(pairs[0]) or len(pairs[0]) != len(pairs[1]):
                return None
            previous, distances = None, []
            with torch.inference_mode():
                for ref, test in zip(*pairs):
                    if ref.shape != test.shape:
                        return None
                    frames = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)
                                       for f in (ref, test)])
                    x = torch.from_numpy(frames).permute(0, 3, 1, 2).to(self._device).float() / 255
                    x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]
                    errors = []
                    for i, layer in enumerate(self._model):
                        x = layer(x)
                        if i in (3, 8, 15):
                            a, b = F.normalize(x, dim=1)
                            errors.append((a-b).square().sum(dim=0))
                    distance = sum(e.mean() for e in errors) / len(errors)
                    if previous is not None:
                        distance += sum((a-b).abs().mean() for a, b in zip(errors, previous)) / len(errors)
                    distances.append(float(distance))
                    previous = errors
            return float(1 / (1 + np.mean(distances)))
        except Exception as exc:
            logger.warning("Perceptual video comparison failed for %s: %s", sample_path, exc)
            return None
