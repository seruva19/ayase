"""V1 features and dataset normalization for the BVQI Python variant.

Adapted from VQAssessment/BVQI at 346f750cde6227ed075e9a7d075730762b8f0ea0.
The upstream MIT license is reproduced in ``third_party/bvqi/LICENSE``.
"""

import math

import numpy as np


def gabor_bank(device):
    import torch

    coords = torch.arange(-19, 20, dtype=torch.float64)
    x, y = torch.meshgrid(coords, coords, indexing="ij")
    kernels = []
    for scale in range(6):
        frequency = 0.25 / math.sqrt(2) ** scale
        alpha = frequency / math.sqrt(2)
        for orientation in range(8):
            angle = orientation * math.pi / 8
            xp = x * math.cos(angle) + y * math.sin(angle)
            yp = -x * math.sin(angle) + y * math.cos(angle)
            envelope = frequency ** 2 / (2 * math.pi) * torch.exp(-alpha ** 2 * (xp ** 2 + yp ** 2))
            kernels.append(torch.polar(envelope, 2 * math.pi * frequency * xp))
    return torch.stack(kernels).unsqueeze(1).to(device=device, dtype=torch.complex64)


def v1_curvature(features):
    """Use the released curvature function without its unsupported fsize argument."""
    previous = features[1:-1] - features[:-2]
    following = features[2:] - features[1:-1]
    numerator = np.sum(following * previous, axis=1)
    denominator = np.linalg.norm(following, axis=1) * np.linalg.norm(previous, axis=1)
    angle = np.full_like(numerator, 3.141592 / 2, dtype=np.float64)
    mask = (denominator >= 0.0001) & (np.abs(numerator) >= 0.0001)
    angle[mask] = np.arccos(np.clip(numerator[mask] / (0.000001 + denominator[mask]), -1, 1))
    return angle * np.linalg.norm(features[2:] - features[:-2], axis=1)


def temporal_index(frames, kernels, device):
    import torch
    from torch.nn import functional as F

    frames = frames.to(device).transpose(0, 1)
    if frames.shape[-1] > 600:
        frames = F.interpolate(frames, (270, 480))
    gray = frames.mean(1, keepdim=True)
    features = []
    for chunk in gray.split(32):
        complex_frames = torch.complex(chunk, torch.zeros_like(chunk))
        response = F.conv2d(complex_frames, kernels, padding="same").abs()[:, :, ::4, ::4]
        response = response.reshape(response.shape[0], response.shape[1], -1)
        response = (response - response.mean(2, keepdim=True)) / response.std(2, keepdim=True)
        features.append(response.reshape(response.shape[0], -1))
    matrix = torch.nan_to_num(torch.cat(features))
    matrix = matrix - matrix.mean(dim=0)
    _, _, vectors = torch.linalg.svd(matrix, full_matrices=False)
    projected = matrix @ vectors[:5].T
    curvature = v1_curvature(projected.cpu().numpy())
    mean = float(np.mean(curvature))
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError("BVQI temporal curvature is undefined")
    return math.log(mean)


def aggregate_indices(components):
    """Z-score each dataset index, apply its signed sigmoid, and sum."""
    values = np.asarray(components, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
        return None
    std = values.std(axis=0)
    if not np.isfinite(values).all() or np.any(std <= 1e-12):
        return None
    z = (values - values.mean(axis=0)) / std
    z[:, 1:] *= -1
    return (1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))).sum(axis=1)
