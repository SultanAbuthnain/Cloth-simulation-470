"""profiler.py - Rolling timing instrumentation for cloth simulation and rendering."""
from __future__ import annotations

from collections import deque


class FrameProfiler:
    """Tracks rolling averages of simulation, render, and total frame timings."""

    def __init__(self, window: int = 300) -> None:
        self.window = int(window)
        self.sim_samples: deque[float] = deque(maxlen=self.window)
        self.render_samples: deque[float] = deque(maxlen=self.window)
        self.frame_samples: deque[float] = deque(maxlen=self.window)
        self.total_frames: int = 0
        self._last_report_frame: int = 0

    def reset(self) -> None:
        """Clear accumulated timing samples."""
        self.sim_samples.clear()
        self.render_samples.clear()
        self.frame_samples.clear()
        self.total_frames = 0
        self._last_report_frame = 0

    def record(self, sim_ms: float, render_ms: float, frame_ms: float) -> None:
        """Record one frame's timings in milliseconds."""
        self.sim_samples.append(float(sim_ms))
        self.render_samples.append(float(render_ms))
        self.frame_samples.append(float(frame_ms))
        self.total_frames += 1

    def averages(self) -> tuple[float, float, float, float]:
        """Return (avg_sim_ms, avg_render_ms, avg_frame_ms, fps) over the rolling window."""
        n = len(self.frame_samples)
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        avg_sim = sum(self.sim_samples) / n
        avg_render = sum(self.render_samples) / n
        avg_frame = sum(self.frame_samples) / n
        fps = 1000.0 / avg_frame if avg_frame > 1e-6 else 0.0
        return avg_sim, avg_render, avg_frame, fps

    def should_report(self, interval: int = 300) -> bool:
        """Return True once every `interval` frames."""
        if self.total_frames > 0 and self.total_frames - self._last_report_frame >= interval:
            self._last_report_frame = self.total_frames
            return True
        return False

    def format_report(self, grid_w: int, grid_h: int, counts: dict[str, int], iters: int) -> str:
        """Format a single-line summary report of averaged timings and counts."""
        avg_sim, avg_render, avg_frame, fps = self.averages()
        return (
            f"[Frames={self.total_frames:5d} | win={len(self.frame_samples):3d}] "
            f"Grid={grid_w}x{grid_h} ({counts['particles']} pts, "
            f"{counts['total']} cstr [S:{counts['structural']} Sh:{counts['shear']} B:{counts['bend']}], "
            f"iters={iters}) | "
            f"Sim={avg_sim:6.3f} ms | Render={avg_render:6.3f} ms | "
            f"Frame={avg_frame:6.3f} ms | FPS={fps:6.1f}"
        )
