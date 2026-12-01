"""Native-depth FFmpeg input shared by the two HDR reference metrics."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ayase.managed_ffmpeg import resolve_media_tool


@dataclass(frozen=True)
class Stream:
    width: int
    height: int
    duration: float
    transfer: str
    primaries: str
    frame_period: float = 0.0


class HDRFrameReader:
    def __init__(self, models_dir):
        self.ffmpeg = resolve_media_tool("ffmpeg", models_dir=models_dir)
        self.ffprobe = resolve_media_tool("ffprobe", models_dir=models_dir)

    def probe(self, path):
        result = subprocess.run(
            [str(self.ffprobe), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,duration,avg_frame_rate,color_transfer,color_primaries:format=duration",
             "-of", "json", str(path.resolve())],
            capture_output=True, check=True, timeout=30,
        )
        payload = json.loads(result.stdout)
        stream = payload["streams"][0]
        durations = [stream.get("duration"), payload.get("format", {}).get("duration")]
        duration = next((float(value) for value in durations if value not in (None, "N/A")), 0.0)
        rate = stream.get("avg_frame_rate", "0/0")
        frame_period = 1 / float(Fraction(rate)) if rate not in {"0/0", "0/1", "0", "N/A"} else 0.0
        return Stream(
            int(stream["width"]), int(stream["height"]), duration,
            stream.get("color_transfer", "unknown"), stream.get("color_primaries", "unknown"),
            frame_period,
        )

    def frame(self, path, seconds, width, height):
        result = subprocess.run(
            [str(self.ffmpeg), "-nostdin", "-v", "error",
             "-ss", f"{seconds:.6f}", "-i", str(path.resolve()),
             "-map", "0:v:0", "-frames:v", "1",
             "-vf", f"scale={width}:{height}:flags=bicubic+accurate_rnd",
             "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
            capture_output=True, check=True, timeout=60,
        )
        if len(result.stdout) != width * height * 6:
            raise ValueError(f"No complete RGB48 frame at {seconds:g}s in {path.name}")
        return np.frombuffer(result.stdout, dtype="<u2").reshape(height, width, 3)


def paired_times(distorted, reference, count, *, cadence=False):
    if count < 1:
        raise ValueError("Frame count must be positive")
    duration = min(distorted.duration, reference.duration)
    if duration <= 0:
        return [0.0]
    latest = max(0.0, min(
        distorted.duration - distorted.frame_period, reference.duration - reference.frame_period,
    ))
    if cadence:
        times = [i + 0.5 for i in range(count) if i + 0.5 < duration] or [duration / 2]
    else:
        times = [(i + 0.5) * duration / count for i in range(count)]
    return list(dict.fromkeys(min(time, latest) for time in times))
