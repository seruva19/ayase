"""Shared Gaussian Fréchet distance and mergeable feature moments."""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)
DEFAULT_SVD_MEMORY_BUDGET = 256 * 1024**2


def _features(batch, minimum: int) -> np.ndarray:
    values = np.asarray(batch, dtype=np.float64)
    if values.ndim != 2 or len(values) < minimum or not values.shape[1]:
        raise ValueError(f"Expected a nonempty feature matrix with at least {minimum} rows")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite features")
    return values


class RunningFeatureStats:
    """Chan's parallel sample covariance with an unnormalized scatter matrix M2."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = np.empty(0)
        self.M2 = np.empty((0, 0))

    def update(self, batch) -> None:
        values = _features(batch, 1)
        mean = values.mean(axis=0)
        centered = values - mean
        corr = centered.sum(axis=0)
        scatter = centered.T @ centered - np.outer(corr, corr) / len(values)
        scatter = 0.5 * scatter + 0.5 * scatter.T
        idx = np.diag_indices_from(scatter)
        scatter[idx] = np.maximum(scatter[idx], 0.0)
        self._combine(len(values), mean, scatter)

    def merge(self, other: "RunningFeatureStats") -> None:
        if other.count:
            self._combine(other.count, other.mean.copy(), other.M2.copy())

    def _combine(self, count: int, mean: np.ndarray, scatter: np.ndarray) -> None:
        if not self.count:
            self.count, self.mean, self.M2 = count, mean, scatter
            return
        if self.mean.shape != mean.shape:
            raise ValueError("Mismatched feature dimensions")
        total = self.count + count
        delta = mean - self.mean
        self.M2 += scatter + np.outer(delta, delta) * (self.count * count / total)
        self.mean += delta * (count / total)
        self.count = total

    def covariance(self) -> np.ndarray:
        if self.count < 2:
            raise ValueError("Sample covariance requires at least two rows")
        return self.M2 / (self.count - 1)


def frechet_distance(
    x, y, svd_memory_budget_bytes: int = DEFAULT_SVD_MEMORY_BUDGET
) -> Optional[float]:
    """Compute the exact cross-factor trace for wide inputs, else use covariance roots."""
    try:
        from scipy import linalg

        x, y = _features(x, 2), _features(y, 2)
        n, d = x.shape
        m = len(y)
        if y.shape[1] != d:
            raise ValueError("Mismatched feature dimensions")
        scale = 1.0
        if max(n, m) < d and n * m * 8 <= svd_memory_budget_bytes:
            mx, my = x.mean(axis=0), y.mean(axis=0)
            a = (x - mx) / np.sqrt(n - 1)
            b = (y - my) / np.sqrt(m - 1)
            magnitude = (a * a).sum() + (b * b).sum()
            cross = linalg.svdvals(a @ b.T).sum()
        else:
            left, right = RunningFeatureStats(), RunningFeatureStats()
            left.update(x)
            right.update(y)
            mx, my = left.mean, right.mean
            cx, cy = left.covariance(), right.covariance()
            # Keep both the product and trace subtraction in range.
            largest = max(float(np.max(np.abs(cx))), float(np.max(np.abs(cy))))
            if largest > 1e100:
                scale = largest
                cx, cy = cx / scale, cy / scale
            magnitude = np.trace(cx) + np.trace(cy)
            root = linalg.sqrtm(cx @ cy)
            if not np.isfinite(root).all():
                offset = np.eye(d) * 1e-6
                root = linalg.sqrtm((cx + offset) @ (cy + offset))
            if not np.isfinite(root).all() or np.max(np.abs(root.imag)) > 1e-3:
                raise ValueError("Invalid covariance square root")
            cross = np.trace(root.real)

        diff = mx - my
        cov_term = magnitude - 2.0 * cross
        if not np.isfinite(cov_term) or cov_term < -1e-10 * max(1.0, magnitude):
            raise ValueError(f"Invalid covariance residual {cov_term}")
        mean_term = float(diff @ diff)
        raw = mean_term + max(0.0, float(cov_term)) * scale
        if not np.isfinite(mean_term) or not np.isfinite(raw):
            raise ValueError("Non-finite Fréchet distance")
        return raw
    except Exception as exc:
        logger.warning("Fréchet distance unavailable: %s", exc)
        return None
