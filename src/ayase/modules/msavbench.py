"""Estimate visual and acoustic continuity across detected shot boundaries."""

import logging

import numpy as np

from ayase.audio import load_audio
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SR = 16000


class MSAVBenchModule(PipelineModule):
    name = "msavbench"
    description = "Multi-shot video and audio continuity across cuts"
    input_type = "video"
    implementation_status = "approximate"
    default_config = {"scene_threshold": 27.0, "window_seconds": 0.25}
    provenance = "adapted"
    sources = {"*": "https://arxiv.org/abs/2605.20183"}
    implementation_notes = 'Multi-shot video and audio continuity across cuts.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Estimates visual and acoustic continuity across automatically detected shot boundaries on a single video.'}
    metric_info = {
        "msav_video_score": "Mean visual color continuity across cuts (0–1)",
        "msav_audio_score": "Mean log-spectral continuity across cuts (0–1)",
        "msav_shot_continuity": "Mean geometric audiovisual continuity across jointly scored cuts (0–1)",
        "msav_overall": "Mean of the available visual, audio, and joint continuity scores (0–1)",
    }
    metric_groups = {
        "msav_video_score": "production",
        "msav_audio_score": "audio",
        "msav_shot_continuity": "production",
        "msav_overall": "production",
    }

    def _boundaries(self, path):
        from scenedetect import ContentDetector, detect

        cuts = detect(str(path), ContentDetector(threshold=self.config["scene_threshold"]))
        return [start.get_seconds() for start, _ in cuts[1:]]

    @staticmethod
    def _audio_at_cut(waveform, point, window):
        from scipy.signal import welch

        center = round(point * _SR)
        count = round(window * _SR)
        if count < 256 or center < count or center + count > len(waveform):
            return None
        estimates = []
        for region in (waveform[center - count:center], waveform[center:center + count]):
            _, power = welch(region, fs=_SR, nperseg=256)
            estimates.append(np.log1p(10000 * power))
        return float(np.exp(-8 * np.mean(np.abs(estimates[0] - estimates[1]))))

    def _visual_scores(self, path, cuts):
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                return [None] * len(cuts)
            scores = []
            for point in cuts:
                boundary = round(point * fps)
                histograms = []
                for frame_index in (max(0, boundary - 1), boundary):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    if not ok:
                        break
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
                    histograms.append(hist / hist.sum())
                scores.append(float(np.minimum(*histograms).sum()) if len(histograms) == 2 else None)
            return scores
        finally:
            capture.release()

    def process(self, sample: Sample) -> Sample:
        if not sample.is_video:
            return sample
        try:
            cuts = self._boundaries(sample.path)
            if not cuts:
                return sample
            visual = self._visual_scores(sample.path, cuts)
            waveform = load_audio(sample.path, target_sr=_SR, mono=True)
            window = float(self.config["window_seconds"])
            acoustic = [
                self._audio_at_cut(waveform, point, window) if waveform is not None else None
                for point in cuts
            ]
            joint = [np.sqrt(v * a) for v, a in zip(visual, acoustic) if v is not None and a is not None]
            scores = []
            for series in (visual, acoustic, joint):
                valid = [value for value in series if value is not None and np.isfinite(value)]
                scores.append(float(np.clip(np.mean(valid), 0, 1)) if valid else None)
            delivered = [value for value in scores if value is not None]
            if not delivered:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            sample.quality_metrics.msav_video_score = scores[0]
            sample.quality_metrics.msav_audio_score = scores[1]
            sample.quality_metrics.msav_shot_continuity = scores[2]
            sample.quality_metrics.msav_overall = sum(delivered) / len(delivered)
        except Exception as exc:
            logger.warning("MSAVBench could not score %s: %s", sample.path, exc)
        return sample
