"""Full-reference FUNQUE using Haar-domain features and the published NuSVR."""

import json
import logging
from contextlib import ExitStack, closing
from itertools import zip_longest

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_MODEL = "https://huggingface.co/AkaneTendo25/ayase-assets/resolve/main/funque/funque_release.json"
_DIGEST = "991e9d51ce5d33ed0b0057763cbcc01e834475fd505bb00de27a1af37a4dba91"


def _pyramid(y):
    import cv2
    import pywt
    from ayase.third_party.funque.filter_utils import filter_img

    height, width = y.shape
    y = cv2.resize(y, (width // 2, height // 2), interpolation=cv2.INTER_CUBIC)
    filtered = filter_img(y.astype(np.float64) / 255, "spat_filter", wavelet=None, k=21)
    return pywt.wavedec2(filtered, "haar", "periodization", level=1)


def _features(ref, dis, previous):
    import pywt
    from ayase.third_party.funque import pyr_features

    motion = np.mean(np.abs(ref[0] - previous)) if previous is not None else 0.0
    vif = []
    for a, b in [(ref[0], dis[0]), (pywt.dwt2(ref[0], "haar", "periodization")[0],
                                     pywt.dwt2(dis[0], "haar", "periodization")[0])]:
        vif.append(pyr_features.vif_spatial(a, b, k=9, sigma_nsq=5.0, full=False))
    return [pyr_features.dlm_pyr(ref[1:], dis[1:], csf=None), motion,
            pyr_features.ssim_pyr(ref, dis, pool="cov"), *vif]


class FUNQUEModule(PipelineModule):
    name = "funque"
    implementation_status = "implemented"
    implementation_notes = "Runs the five released FUNQUE features and the authors' RBF NuSVR on aligned 8-bit luma."
    implementation_review = "Verified the normalized score against the official FUNQUE runner on 36 aligned Colab frames."
    provenance = "published"
    sources = {"funque_score": "Venkataramanan et al., FUNQUE. https://github.com/abhinaukumar/funque"}
    description = "Full-reference FUNQUE quality normalized to 0–1"
    models = [{"id": "funque_release.json", "type": "local", "url": _MODEL}]
    metric_groups = {"funque_score": "fr_quality"}
    requires_reference = True

    def __init__(self, config=None):
        super().__init__(config)
        self._backend = "unavailable"

    def setup(self):
        if self.test_mode:
            return
        model_path = download_model_file("funque/funque_release.json", resolve_assets_url(_MODEL, self.config),
                                         self.config.get("models_dir", "models"), sha256=_DIGEST)
        model = json.loads(model_path.read_text())["model_dict"]
        header, vectors = model["model"].strip().split("\nSV\n")
        params = dict(line.split(maxsplit=1) for line in header.splitlines())
        self._gamma, self._rho = float(params["gamma"]), float(params["rho"])
        self._slopes, self._intercepts = np.array(model["slopes"]), np.array(model["intercepts"])
        rows = [line.split() for line in vectors.splitlines()]
        self._sv = np.zeros((len(rows), 5))
        self._alpha = np.array([float(row[0]) for row in rows])
        for i, row in enumerate(rows):
            for entry in row[1:]:
                idx, value = entry.split(":")
                self._sv[i, int(idx) - 1] = float(value)
        self._backend = "funque"

    def _predict(self, features):
        x = self._slopes[1:] * features + self._intercepts[1:]
        kernels = np.exp(-self._gamma * np.sum((x - self._sv)**2, axis=1))
        mos = (kernels @ self._alpha - self._rho - self._intercepts[0]) / self._slopes[0]
        return np.clip(mos, 0, 100) / 100

    def process(self, sample):
        if self._backend != "funque" or not sample.reference_path:
            return sample
        import imageio_ffmpeg

        try:
            with ExitStack() as stack:
                readers = [stack.enter_context(closing(imageio_ffmpeg.read_frames(
                    str(path), pix_fmt="yuv420p", bits_per_pixel=12,
                    output_params=["-fps_mode", "passthrough"],
                ))) for path in (sample.reference_path, sample.path)]
                a, b = [next(r) for r in readers]
                w, h = a["size"]
                if a["size"] != b["size"] or not np.isclose(a["fps"], b["fps"]) or min(h, w) < 32 or w % 2 or h % 2:
                    return sample
                total, count, previous = 0.0, 0, None
                for pair in zip_longest(*readers):
                    if None in pair:
                        return sample
                    ref, dis = [_pyramid(np.frombuffer(buf, np.uint8, w*h).reshape(h, w)) for buf in pair]
                    total += self._predict(_features(ref, dis, previous))
                    previous = ref[0]
                    count += 1
            if count and np.isfinite(total):
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.funque_score = float(total / count)
        except Exception as exc:
            logger.warning("FUNQUE failed for %s: %s", sample.path, exc)
        return sample
