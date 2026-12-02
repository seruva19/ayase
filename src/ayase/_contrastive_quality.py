"""Two-scale CONTRIQUE features shared by the image and video quality heads."""

import pickle

import numpy as np
from PIL import Image

from ayase.config import download_model_file, resolve_assets_url

ENCODER_URL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/brightvq/CONTRIQUE_checkpoint25.tar"


def spatial_encoder(config, device):
    import torch
    from torchvision.models import resnet50
    from ayase.third_party.brightvq.CONTRIQUE.modules.CONTRIQUE_model import CONTRIQUE_model

    path = download_model_file(
        "brightvq/CONTRIQUE_checkpoint25.tar",
        resolve_assets_url(ENCODER_URL, config),
        config.get("models_dir", "models"),
        sha256="2c53659ac022753fd8cf1b33e2838840184a6a24a9f760daf68d05f5d2402be8",
    )
    model = CONTRIQUE_model(resnet50(weights=None), 2048)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)


def frame_features(model, frame, device, *, video=False):
    import torch
    from torchvision.transforms.functional import to_tensor

    image = Image.fromarray(frame)
    size = (image.width // 2, image.height // 2)
    # The image demo uses Pillow's default bicubic resize. The video loader
    # uses torchvision's bilinear PIL resize and buffers frames in float16.
    half = image.resize(size, Image.Resampling.BILINEAR if video else Image.Resampling.BICUBIC)
    inputs = [to_tensor(im).unsqueeze(0).to(device) for im in (image, half)]
    if video:
        inputs = [x.half().float() for x in inputs]
    with torch.inference_mode():
        return model(*inputs)[4:6]


def ridge_parameters(verified_path, dimension):
    """Read coefficients from a hash-verified upstream scikit-learn Ridge pickle."""
    with verified_path.open("rb") as f:
        ridge = pickle.load(f)
    weights = np.asarray(ridge.coef_)
    intercept = float(ridge.intercept_)
    if (
        weights.shape != (dimension,)
        or not np.isfinite(weights).all()
        or not np.isfinite(intercept)
    ):
        raise ValueError("Invalid Ridge parameters")
    return weights, intercept
