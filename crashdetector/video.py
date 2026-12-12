from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np


@dataclass
class Clip:
    frames: np.ndarray
    times: np.ndarray
    duration: float

    def excerpt(self, start, stop):
        if not 0 <= start < stop <= self.duration + 1e-6:
            raise ValueError("Excerpt bounds outside the video")
        indices = np.flatnonzero((self.times >= start) & (self.times < stop))
        if not len(indices):
            raise ValueError("No video frames in the specified excerpt")
        return Clip(self.frames[indices], self.times[indices]-start, stop-start)

    def windows(self, seconds, count=16, stride=1.0):
        last = max(0.0, self.duration - seconds)
        starts = list(np.arange(0, last, stride))
        if not starts or last - starts[-1] > 1e-6:
            starts.append(last)
        for start in starts:
            # Include both boundaries. Short clips repeat the final observed frame.
            wanted = np.linspace(start, start + seconds, count)
            right = np.searchsorted(self.times, wanted).clip(0, len(self.times) - 1)
            left = (right - 1).clip(0)
            idx = np.where(abs(self.times[left] - wanted) <= abs(self.times[right] - wanted), left, right)
            yield float(start), self.frames[idx]


def decode(path, size=224, padding=114):
    frames, times = [], []
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("no video stream")
            stream = container.streams.video[0]
            step = 1 / float(stream.average_rate or Fraction(30))
            origin = None
            for frame in container.decode(stream):
                timestamp = float(frame.time) if frame.time is not None else None
                if timestamp is None:
                    timestamp = times[-1] + step if times else 0.0
                else:
                    if origin is None:
                        origin = timestamp - (times[-1] + step if times else 0)
                    timestamp -= origin
                if times and timestamp <= times[-1]:
                    timestamp = times[-1] + step
                scale = size / max(frame.width, frame.height)
                width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
                rgb = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
                padded = np.full((size, size, 3), padding, np.uint8)
                x, y = (size - width) // 2, (size - height) // 2
                padded[y:y+height, x:x+width] = rgb
                frames.append(padded)
                times.append(timestamp)
                end_step = float(frame.duration * frame.time_base) if frame.duration and frame.time_base else step
        if not times:
            raise ValueError("no readable video frames")
        return Clip(np.stack(frames), np.asarray(times), times[-1] + max(end_step, 1e-6))
    except (av.FFmpegError, OSError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Unreadable video {path}: {exc}") from exc


def fingerprints(clip):
    from PIL import Image
    # Sample across time, then compare perceptual hashes independent of clip alignment.
    ids = np.searchsorted(clip.times, np.arange(0, clip.duration, 0.4)).clip(0, len(clip.times)-1)
    result = set()
    for idx in ids:
        frame = Image.fromarray(clip.frames[idx]).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(frame)
        bits = a[:, 1:] > a[:, :-1]
        if 6 <= bits.sum() <= 58:
            result.add(int.from_bytes(np.packbits(bits).tobytes(), "big"))
    return sorted(result)
