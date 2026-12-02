"""Measure dialogue timing from separately recorded user and agent speech.

Separate speech activity tracks permit timing analysis of interruptions, turn
transitions, and brief backchannels. Backchannel JSD uses an optional aligned
human timing histogram. Timing-only classification adapts the benchmark's
word-aware evaluation to audio without transcripts.
"""

import logging
from bisect import bisect_left

import numpy as np

from ayase.audio import get_audio_metadata, load_audio
from ayase.models import QualityMetrics, Sample
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)
_SAMPLE_RATE = 16000


def _merge_turns(segments, gap):
    turns = []
    for start, end in segments:
        if turns and start - turns[-1][1] <= gap:
            turns[-1] = (turns[-1][0], max(end, turns[-1][1]))
        else:
            turns.append((start, end))
    return turns


def _backchannel_jsd(offsets, reference):
    reference = np.asarray(reference, dtype=np.float64)
    if (reference.ndim != 1 or len(reference) < 2 or not np.isfinite(reference).all()
            or np.any(reference < 0) or not reference.sum() > 0):
        raise ValueError("Backchannel reference histogram must contain two or more nonnegative bins")
    counts, _ = np.histogram(offsets, bins=len(reference), range=(0.0, 1.0))
    predicted = counts / counts.sum() if counts.sum() else np.full(len(reference), 1.0 / len(reference))
    target = reference / reference.sum()
    midpoint = (predicted + target) / 2
    distance = 0.0
    for distribution in (predicted, target):
        valid = distribution > 0
        distance += float(np.sum(distribution[valid] * np.log2(distribution[valid] / midpoint[valid])))
    return max(0.0, min(1.0, distance / 2))


class FullDuplexBenchModule(PipelineModule):
    name = "full_duplex_bench"
    description = "Full-duplex turn timing, interruptions, and backchannel similarity"
    input_type = "audio"
    implementation_status = "implemented"
    default_config = {
        "vad_threshold": 0.5,
        "max_in_turn_pause_ms": 400,
        "backchannel_max_ms": 1000,
        "interrupt_stop_ms": 500,
        "response_timeout_ms": 3000,
        "backchannel_reference_histogram": None,
    }
    models = [{"id": "silero-vad", "type": "pip_package", "task": "User and agent speech activity"}]
    provenance = "adapted"
    sources = {"*": "https://github.com/DanielLin94144/Full-Duplex-Bench"}
    implementation_notes = 'Full-duplex turn timing, interruptions, and backchannel similarity.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": 'Measures dialogue timing (latency, takeover, barge-in, backchannel JSD) from separately supplied user and agent tracks.'}
    metric_info = {
        "duplex_takeover_rate": "Fraction of user turns with a non-backchannel agent onset before turn end",
        "duplex_response_latency_ms": "Mean gap from user turn end to next agent response onset (ms)",
        "duplex_barge_in_recovery": "Fraction of user interruptions followed by agent stop and timely response",
        "duplex_backchannel_jsd": "Base-2 JSD of eligible agent and reference within-turn backchannel onset histograms",
    }
    metric_groups = dict.fromkeys(metric_info, "audio")

    def __init__(self, config=None):
        super().__init__(config)
        self._vad = None
        self._timestamps = None

    def setup(self):
        if self.test_mode:
            return
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            self._vad = load_silero_vad()
            self._timestamps = get_speech_timestamps
        except Exception as exc:
            logger.warning("Full-Duplex-Bench VAD setup failed: %s", exc)

    def _segments(self, waveform):
        timestamps = self._timestamps(
            np.ascontiguousarray(waveform, dtype=np.float32), self._vad,
            sampling_rate=_SAMPLE_RATE, threshold=float(self.config["vad_threshold"]),
            min_speech_duration_ms=80, min_silence_duration_ms=120, speech_pad_ms=0,
        )
        return [
            (segment["start"] / _SAMPLE_RATE, segment["end"] / _SAMPLE_RATE)
            for segment in timestamps if segment["end"] > segment["start"]
        ]

    def _tracks(self, sample):
        if sample.reference_path is not None:
            return (
                load_audio(sample.path, target_sr=_SAMPLE_RATE, mono=True),
                load_audio(sample.reference_path, target_sr=_SAMPLE_RATE, mono=True),
            )
        metadata = sample.audio_metadata or get_audio_metadata(sample.path)
        if metadata is None or metadata.channels != 2:
            return None, None
        track = load_audio(sample.path, target_sr=_SAMPLE_RATE, mono=False)
        if track is None or track.ndim != 2 or track.shape[1] != 2:
            return None, None
        return track[:, 0], track[:, 1]

    def _evaluate(self, user_segments, agent_segments):
        turns = _merge_turns(user_segments, self.config["max_in_turn_pause_ms"] / 1000)
        if not turns:
            return None
        agent_starts = [start for start, _ in agent_segments]
        max_backchannel = self.config["backchannel_max_ms"] / 1000
        stop_timeout = self.config["interrupt_stop_ms"] / 1000
        response_timeout = self.config["response_timeout_ms"] / 1000
        takeover_count, interruptions, recovered = 0, 0, 0
        latencies, backchannels = [], []
        eligible_turns = 0
        for index, (start, end) in enumerate(turns):
            first_onset = bisect_left(agent_starts, start)
            next_onset = bisect_left(agent_starts, end, lo=first_onset)
            overlaps = agent_segments[first_onset:next_onset]
            takeover = any(b - a >= max_backchannel or b > end for a, b in overlaps)
            takeover_count += takeover
            if not takeover:
                eligible_turns += 1
                backchannels.extend((onset - start) / (end - start) for onset, _ in overlaps)
            next_user = turns[index + 1][0] if index + 1 < len(turns) else float("inf")
            response_gap = None
            if next_onset < len(agent_starts):
                response_start = agent_starts[next_onset]
                if response_start < next_user and response_start - end <= response_timeout:
                    response_gap = response_start - end
                    latencies.append(response_gap)
            if first_onset and agent_segments[first_onset - 1][1] > start:
                interruptions += 1
                stop = agent_segments[first_onset - 1][1]
                recovered += stop <= end and stop - start <= stop_timeout and response_gap is not None
        reference = self.config["backchannel_reference_histogram"]
        return (
            takeover_count / len(turns),
            1000 * sum(latencies) / len(latencies) if latencies else None,
            recovered / interruptions if interruptions else None,
            _backchannel_jsd(backchannels, reference) if eligible_turns and reference is not None else None,
        )

    def process(self, sample: Sample) -> Sample:
        if self._vad is None or self._timestamps is None:
            return sample
        try:
            user, agent = self._tracks(sample)
            if user is None or agent is None or not len(user) or not len(agent):
                return sample
            scores = self._evaluate(self._segments(user), self._segments(agent))
            if scores is None:
                return sample
            if sample.quality_metrics is None:
                sample.quality_metrics = QualityMetrics()
            metrics = sample.quality_metrics
            metrics.duplex_takeover_rate = scores[0]
            metrics.duplex_response_latency_ms = scores[1]
            metrics.duplex_barge_in_recovery = scores[2]
            metrics.duplex_backchannel_jsd = scores[3]
        except Exception as exc:
            logger.warning("Full-Duplex-Bench could not score %s: %s", sample.path, exc)
        return sample
