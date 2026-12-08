from __future__ import annotations

from collections import deque


class FrameProfiler:
    def __init__(self, window: int = 300) -> None:
        w = int(window)
        self.sim_samples: deque[float] = deque(maxlen=w)
        self.render_samples: deque[float] = deque(maxlen=w)
        self.frame_samples: deque[float] = deque(maxlen=w)
        self.total_frames = 0

    def reset(self) -> None:
        self.sim_samples.clear()
        self.render_samples.clear()
        self.frame_samples.clear()
        self.total_frames = 0

    def record(self, sim_ms: float, render_ms: float, frame_ms: float) -> None:
        self.sim_samples.append(float(sim_ms))
        self.render_samples.append(float(render_ms))
        self.frame_samples.append(float(frame_ms))
        self.total_frames += 1

    def averages(self) -> tuple[float, float, float, float]:
        n = len(self.frame_samples)
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        af = sum(self.frame_samples) / n
        return sum(self.sim_samples) / n, sum(self.render_samples) / n, af, (1000.0 / af if af > 1e-6 else 0.0)
