from __future__ import annotations

import time
import glfw
import numpy as np

from benchmarking.profiler import FrameProfiler
from common import App, Orbit, normalize, perspective, unproject_ray
from config import GARMENT_PATTERN_MAP, SimConfig, TSHIRT_STYLES
from interaction.picker import ClothPicker
from interaction.wardrobe import WardrobeController
from physics.cloth import ClothSimulation
from rendering.renderer import SceneRenderer, WardrobeRenderer


class ClothApp(App):
    def __init__(self, mode: str = "rack", grid_size: int = 32, iters: int = 8, wind: bool = False) -> None:
        if mode not in ("rack", "mannequin", "classic"):
            raise ValueError(f"Invalid mode: {mode!r}")
        super().__init__(title="P10 Real-Time Cloth Simulation", width=1240, height=820, samples=4)
        self.app_mode = mode
        self.profiler = FrameProfiler(window=300)

        if mode == "classic":
            self.sim = ClothSimulation(SimConfig(grid_w=grid_size, grid_h=grid_size, jacobi_iters=iters, wind_enabled=wind))
            self.renderer = SceneRenderer(self.ctx, self.sim)
            self.picker, self.wardrobe = ClothPicker(), None
            self.orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
        else:
            self.sim = self.picker = None
            self.wardrobe = WardrobeController(mode=mode, jacobi_iters=iters, wind_enabled=wind)
            self.renderer = WardrobeRenderer(self.ctx, self.wardrobe.shirts, self.wardrobe.mannequin_shirt)
            self.orbit = self._orbit_for_wardrobe(self.wardrobe.mode)

        self.fixed_dt, self.paused, self.accum, self.orbiting = 1.0 / 60.0, False, 0.0, False
        self._last_sim_ms, self._last_frame_start = 0.0, time.perf_counter()
        self._print_startup_info()

    @staticmethod
    def _orbit_for_wardrobe(mode: str) -> Orbit:
        if mode == "mannequin":
            return Orbit(dist=5.4, yaw=0.22, pitch=0.11, target=(0.0, 2.05, 0.0))
        return Orbit(dist=6.9, yaw=-0.16, pitch=0.12, target=(0.25, 2.00, -0.10))

    def _print_startup_info(self) -> None:
        if self.app_mode == "classic":
            c = self.sim.counts
            print(f"P10 CLASSIC | {self.sim.grid_w}x{self.sim.grid_h} | {c['particles']} pts | {c['total']} cstr")
        else:
            c = self.wardrobe.active_counts()
            print(f"P10 {self.wardrobe.mode.upper()} | {c['particles']} pts | {c['total']} cstr | iters={self.wardrobe.jacobi_iters}")
            print("Keys: M=Mode | C=Color | P=Design | L=Light | 1-3/U/Arrows=Rack | T/1-4=Style | W=Wind | R=Reset | Space=Pause")

    def _proj(self) -> np.ndarray:
        return perspective(45.0, self.aspect, 0.1, 100.0)

    def _mouse_ray(self):
        return unproject_ray(np.linalg.inv(self._proj() @ self.orbit.view()), *self.mouse_ndc())

    def on_key(self, key: int, mods: int, repeat: bool) -> None:
        if self.app_mode == "classic":
            if repeat:
                return
            if key == glfw.KEY_W:
                self.sim.wind_enabled = not self.sim.wind_enabled
            elif key == glfw.KEY_R:
                if self.picker.active_idx is not None:
                    self.picker.end_drag(self.sim)
                self.sim.reset()
                self.accum = 0.0
            elif key == glfw.KEY_SPACE:
                self.paused = not self.paused
            return

        w = self.wardrobe
        if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT) and w.mode == "rack":
            w.nudge_selected(-0.18 if key == glfw.KEY_LEFT else 0.18)
            return
        if repeat:
            return

        if key == glfw.KEY_M:
            self.orbit = self._orbit_for_wardrobe(w.toggle_mode())
            self.profiler.reset()
        elif key == glfw.KEY_W:
            print(f"Wind: {'ON' if w.toggle_wind() else 'OFF'}")
        elif key == glfw.KEY_R:
            w.reset()
            self.accum = 0.0
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_C:
            print(f"Color palette: {w.cycle_color()}")
        elif key == glfw.KEY_P:
            print(f"Design pattern: {w.cycle_pattern()}")
        elif key == glfw.KEY_L:
            print(f"Studio lighting: {self.renderer.cycle_lighting_preset()}")
        elif w.mode == "mannequin":
            idx = None if key == glfw.KEY_T else (key - glfw.KEY_1 if glfw.KEY_1 <= key <= glfw.KEY_4 else -1)
            if idx != -1 and (idx is None or idx < len(TSHIRT_STYLES)):
                print(f"Mannequin style: {w.cycle_style(idx)}")
                self.renderer.rebuild_mannequin_cloth(w.mannequin_shirt)
        elif w.mode == "rack":
            if glfw.KEY_1 <= key <= glfw.KEY_3:
                w.selected_shirt = key - glfw.KEY_1
                s = w.shirts[w.selected_shirt]
                print(f"Selected: {s.name} ({s.palette_name} / {GARMENT_PATTERN_MAP[s.pattern_key]})")
            elif key == glfw.KEY_U:
                w.toggle_hang_selected()

    def on_button(self, button: int, pressed: bool) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            if pressed:
                ro, rd = self._mouse_ray()
                pn = normalize(self.orbit.eye() - self.orbit.target)
                if self.app_mode == "classic":
                    hit = self.picker.pick(self.sim, ro, rd)
                    if hit is not None:
                        self.picker.begin_drag(self.sim, hit, pn)
                        self.picker.update_drag(self.sim, ro, rd, paused=self.paused)
                        self.orbiting = False
                    else:
                        self.orbiting = True
                else:
                    self.orbiting = not self.wardrobe.on_press(ro, rd, pn, paused=self.paused)
            else:
                if self.app_mode == "classic" and self.picker.active_idx is not None:
                    self.picker.end_drag(self.sim)
                elif self.wardrobe is not None:
                    self.wardrobe.on_release()
                self.orbiting = False
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self.orbiting = pressed

    def on_cursor(self, x: float, y: float, dx: float, dy: float) -> None:
        if glfw.MOUSE_BUTTON_LEFT in self.buttons:
            if self.app_mode == "classic" and self.picker.active_idx is not None:
                self.picker.update_drag(self.sim, *self._mouse_ray(), paused=self.paused)
                return
            if self.wardrobe is not None and self.wardrobe.drag_mode is not None:
                self.wardrobe.on_drag(*self._mouse_ray(), paused=self.paused)
                return
        if self.orbiting:
            self.orbit.drag(dx, dy)

    def on_scroll(self, dy: float) -> None:
        self.orbit.zoom(dy)

    def update(self, dt: float) -> None:
        t0 = time.perf_counter()
        if not self.paused:
            self.accum += min(dt, 4.0 * self.fixed_dt)
            while self.accum >= self.fixed_dt:
                if self.app_mode == "classic":
                    cb = (lambda: self.picker.apply_drag(self.sim)) if self.picker.active_idx is not None else None
                    self.sim.step(on_substep=cb)
                else:
                    self.wardrobe.step()
                self.accum -= self.fixed_dt
        self._last_sim_ms = (time.perf_counter() - t0) * 1000.0

    def draw(self) -> None:
        t0 = time.perf_counter()
        view, proj, eye = self.orbit.view(), self._proj(), self.orbit.eye()
        if self.app_mode == "classic":
            self.renderer.render(view, proj, eye, drag_idx=self.picker.active_idx)
        elif self.wardrobe.mode == "rack":
            w = self.wardrobe
            self.renderer.render_rack(w.shirts, view, proj, eye, w.selected_shirt, w.drag_shirt_idx, w.picker.active_idx, w.snap_x)
        else:
            self.renderer.render_mannequin(self.wardrobe.mannequin_shirt, view, proj, eye, self.wardrobe.picker.active_idx)

        ren_ms = (time.perf_counter() - t0) * 1000.0
        now = time.perf_counter()
        self.profiler.record(self._last_sim_ms, ren_ms, (now - self._last_frame_start) * 1000.0)
        self._last_frame_start = now
        avg_sim, avg_ren, _, fps = self.profiler.averages()

        if self.app_mode == "classic":
            c = self.sim.counts
            self.set_title(f"P10 Classic {self.sim.grid_w}x{self.sim.grid_h} ({c['particles']} pts) | Sim:{avg_sim:.2f}ms Ren:{avg_ren:.2f}ms {fps:.1f}FPS")
        else:
            w = self.wardrobe
            c = w.active_counts()
            if w.mode == "rack":
                sel = w.shirts[w.selected_shirt]
                info = f"RACK ({sum(s.is_hung for s in w.shirts)}/3 hung | {sel.name}: {sel.palette_name}, {GARMENT_PATTERN_MAP[sel.pattern_key]}) [M,C,P,L]"
            else:
                ms = w.mannequin_shirt
                info = f"MANNEQUIN ({ms.style.label} | {ms.palette_name}, {GARMENT_PATTERN_MAP[ms.pattern_key]}) [M,T,C,P,L]"
            self.set_title(f"P10 {info} | {c['particles']} pts, {c['total']} cstr | Sim:{avg_sim:.2f}ms Ren:{avg_ren:.2f}ms {fps:.1f}FPS")
