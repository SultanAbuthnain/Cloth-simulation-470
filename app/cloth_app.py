"""cloth_app.py - Interactive OpenGL 3.3 cloth, clothes rack, and mannequin app."""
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
    """Interactive GLFW/ModernGL application supporting Rack, Mannequin, and Classic modes."""

    def __init__(
        self,
        mode: str = "rack",
        grid_size: int = 32,
        iters: int = 8,
        wind: bool = False,
    ) -> None:
        if mode not in ("rack", "mannequin", "classic"):
            raise ValueError(f"Invalid mode: {mode!r}")

        super().__init__(
            title="P10 Real-Time Cloth Simulation",
            width=1240,
            height=820,
            samples=4,
        )
        self.app_mode = mode
        self.profiler = FrameProfiler(window=300)

        if self.app_mode == "classic":
            cfg = SimConfig(
                grid_w=grid_size,
                grid_h=grid_size,
                jacobi_iters=iters,
                wind_enabled=wind,
            )
            self.sim = ClothSimulation(cfg)
            self.renderer = SceneRenderer(self.ctx, self.sim)
            self.picker = ClothPicker()
            self.wardrobe = None
            self.orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
        else:
            self.sim = None
            self.picker = None
            self.wardrobe = WardrobeController(
                mode=self.app_mode,
                jacobi_iters=iters,
                wind_enabled=wind,
            )
            self.renderer = WardrobeRenderer(
                self.ctx,
                self.wardrobe.shirts,
                self.wardrobe.mannequin_shirt,
            )
            self.orbit = self._orbit_for_wardrobe(self.wardrobe.mode)

        self.fixed_dt = 1.0 / 60.0
        self.paused = False
        self.accum = 0.0
        self.orbiting = False
        self._last_sim_ms = 0.0
        self._last_frame_start = time.perf_counter()

        self._print_startup_info()

    @staticmethod
    def _orbit_for_wardrobe(mode: str) -> Orbit:
        if mode == "mannequin":
            return Orbit(dist=5.4, yaw=0.22, pitch=0.11, target=(0.0, 2.05, 0.0))
        return Orbit(dist=6.9, yaw=-0.16, pitch=0.12, target=(0.25, 2.00, -0.10))

    def _print_startup_info(self) -> None:
        print("=" * 76)
        print("COMP470 Project P10 - Real-Time Cloth Simulation")
        if self.app_mode == "classic":
            c = self.sim.counts
            print(
                f"Mode: CLASSIC | Grid: {self.sim.grid_w}x{self.sim.grid_h} | "
                f"Particles: {c['particles']} | Total Constraints: {c['total']}"
            )
            print("Controls: Left-drag cloth=Pick/Drag | Drag bg/Right-drag=Orbit | W=Wind | R=Reset | Space=Pause | Esc=Quit")
        else:
            c = self.wardrobe.active_counts()
            print(
                f"Mode: {self.wardrobe.mode.upper()} | Particles: {c['particles']} | "
                f"Total Constraints: {c['total']} | Jacobi Iters: {self.wardrobe.jacobi_iters}"
            )
            print("Controls:")
            print("  M                       : Switch between Clothes Rack <-> Mannequin")
            print("  Left-click & drag shirt : Move/unhang/rehang on rack, or tug cloth")
            print("  Left-drag bg / Right-drag: Orbit camera | Scroll: Zoom")
            print("  C / P                   : Change color palette / Change design pattern")
            print("  L                       : Cycle studio lighting & cyclorama mood")
            print("  [Rack] 1-3              : Select shirt | U: Remove/Rehang | Left/Right: Slide")
            print("  [Mannequin] T or 1-4    : Change T-shirt style")
            print("  W / R / Space / Esc     : Toggle wind / Reset / Pause / Quit")
        print("=" * 76)

    def _proj(self) -> np.ndarray:
        return perspective(45.0, self.aspect, 0.1, 100.0)

    def _mouse_ray(self) -> tuple[np.ndarray, np.ndarray]:
        vp = self._proj() @ self.orbit.view()
        inv_vp = np.linalg.inv(vp)
        nx, ny = self.mouse_ndc()
        return unproject_ray(inv_vp, nx, ny)

    # ------------------------------------------------------------------ input hooks
    def on_key(self, key: int, mods: int, repeat: bool) -> None:
        if self.app_mode == "classic":
            if repeat:
                return
            if key == glfw.KEY_W:
                self.sim.wind_enabled = not self.sim.wind_enabled
                print(f"Wind: {'ON' if self.sim.wind_enabled else 'OFF'}")
            elif key == glfw.KEY_R:
                if self.picker.active_idx is not None:
                    self.picker.end_drag(self.sim)
                self.sim.reset()
                self.accum = 0.0
                print("Cloth reset.")
            elif key == glfw.KEY_SPACE:
                self.paused = not self.paused
                print("Simulation PAUSED." if self.paused else "Simulation RESUMED.")
            return

        # Wardrobe (Rack / Mannequin) controls
        if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT) and self.wardrobe.mode == "rack":
            self.wardrobe.nudge_selected(-0.18 if key == glfw.KEY_LEFT else 0.18)
            return

        if repeat:
            return

        if key == glfw.KEY_M:
            new_mode = self.wardrobe.toggle_mode()
            self.orbit = self._orbit_for_wardrobe(new_mode)
            self.profiler.reset()
            print(f"Switched display to {new_mode.upper()} mode.")
        elif key == glfw.KEY_W:
            on = self.wardrobe.toggle_wind()
            print(f"Wind: {'ON' if on else 'OFF'}")
        elif key == glfw.KEY_R:
            self.wardrobe.reset()
            self.accum = 0.0
            print("Reset current view.")
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
            print("Simulation PAUSED." if self.paused else "Simulation RESUMED.")
        elif key == glfw.KEY_C:
            cname = self.wardrobe.cycle_color()
            print(f"Color palette: {cname}")
        elif key == glfw.KEY_P:
            pname = self.wardrobe.cycle_pattern()
            print(f"Design pattern: {pname}")
        elif key == glfw.KEY_L:
            lname = self.renderer.cycle_lighting_preset()
            print(f"Studio lighting: {lname}")
        elif self.wardrobe.mode == "mannequin":
            if key == glfw.KEY_T:
                label = self.wardrobe.cycle_style(None)
                self.renderer.rebuild_mannequin_cloth(self.wardrobe.mannequin_shirt)
                print(f"Mannequin style: {label}")
            elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4):
                idx = key - glfw.KEY_1
                if idx < len(TSHIRT_STYLES):
                    label = self.wardrobe.cycle_style(idx)
                    self.renderer.rebuild_mannequin_cloth(self.wardrobe.mannequin_shirt)
                    print(f"Mannequin style: {label}")
        elif self.wardrobe.mode == "rack":
            if key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
                self.wardrobe.selected_shirt = key - glfw.KEY_1
                s = self.wardrobe.shirts[self.wardrobe.selected_shirt]
                print(f"Selected: {s.name} ({s.palette_name} / {GARMENT_PATTERN_MAP[s.pattern_key]})")
            elif key == glfw.KEY_U:
                hung = self.wardrobe.toggle_hang_selected()
                name = self.wardrobe.shirts[self.wardrobe.selected_shirt].name
                print(f"{name}: {'Rehung on rack' if hung else 'Removed from rack'}")

    def on_button(self, button: int, pressed: bool) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            if pressed:
                ray_o, ray_d = self._mouse_ray()
                plane_n = normalize(self.orbit.eye() - self.orbit.target)
                if self.app_mode == "classic":
                    hit = self.picker.pick(self.sim, ray_o, ray_d)
                    if hit is not None:
                        self.picker.begin_drag(self.sim, hit, plane_n)
                        self.picker.update_drag(self.sim, ray_o, ray_d, paused=self.paused)
                        self.orbiting = False
                    else:
                        self.orbiting = True
                else:
                    grabbed = self.wardrobe.on_press(ray_o, ray_d, plane_n, paused=self.paused)
                    self.orbiting = not grabbed
            else:
                if self.app_mode == "classic":
                    if self.picker.active_idx is not None:
                        self.picker.end_drag(self.sim)
                else:
                    self.wardrobe.on_release()
                self.orbiting = False
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self.orbiting = pressed

    def on_cursor(self, x: float, y: float, dx: float, dy: float) -> None:
        if glfw.MOUSE_BUTTON_LEFT in self.buttons:
            if self.app_mode == "classic" and self.picker.active_idx is not None:
                ray_o, ray_d = self._mouse_ray()
                self.picker.update_drag(self.sim, ray_o, ray_d, paused=self.paused)
                return
            if self.app_mode != "classic" and self.wardrobe.drag_mode is not None:
                ray_o, ray_d = self._mouse_ray()
                self.wardrobe.on_drag(ray_o, ray_d, paused=self.paused)
                return
        if self.orbiting:
            self.orbit.drag(dx, dy)

    def on_scroll(self, dy: float) -> None:
        self.orbit.zoom(dy)

    # ------------------------------------------------------------------ update & draw
    def update(self, dt: float) -> None:
        t0 = time.perf_counter()
        if not self.paused:
            self.accum += min(dt, 4.0 * self.fixed_dt)
            while self.accum >= self.fixed_dt:
                if self.app_mode == "classic":
                    cb = (
                        (lambda: self.picker.apply_drag(self.sim))
                        if self.picker.active_idx is not None
                        else None
                    )
                    self.sim.step(on_substep=cb)
                else:
                    self.wardrobe.step()
                self.accum -= self.fixed_dt
        self._last_sim_ms = (time.perf_counter() - t0) * 1000.0

    def draw(self) -> None:
        t_ren0 = time.perf_counter()
        view = self.orbit.view()
        proj = self._proj()
        eye = self.orbit.eye()

        if self.app_mode == "classic":
            self.renderer.render(view, proj, eye, drag_idx=self.picker.active_idx, show_helpers=True)
        elif self.wardrobe.mode == "rack":
            self.renderer.render_rack(
                self.wardrobe.shirts,
                view,
                proj,
                eye,
                selected_idx=self.wardrobe.selected_shirt,
                drag_shirt_idx=self.wardrobe.drag_shirt_idx,
                drag_particle_idx=self.wardrobe.picker.active_idx,
                snap_x=self.wardrobe.snap_x,
            )
        else:
            self.renderer.render_mannequin(
                self.wardrobe.mannequin_shirt,
                view,
                proj,
                eye,
                drag_particle_idx=self.wardrobe.picker.active_idx,
            )

        render_ms = (time.perf_counter() - t_ren0) * 1000.0
        now = time.perf_counter()
        frame_ms = (now - self._last_frame_start) * 1000.0
        self._last_frame_start = now

        self.profiler.record(self._last_sim_ms, render_ms, frame_ms)
        avg_sim, avg_ren, _, fps = self.profiler.averages()

        if self.app_mode == "classic":
            c = self.sim.counts
            wind_str = "Wind:ON" if self.sim.wind_enabled else "Wind:OFF"
            pause_str = " | PAUSED" if self.paused else ""
            self.set_title(
                f"P10 Classic {self.sim.grid_w}x{self.sim.grid_h} "
                f"({c['particles']} pts, {c['total']} cstr, iters={self.sim.jacobi_iters}) | "
                f"Sim: {avg_sim:.2f}ms | Render: {avg_ren:.2f}ms | {fps:.1f} FPS | {wind_str}{pause_str}"
            )
        else:
            c = self.wardrobe.active_counts()
            wind_str = "Wind:ON" if self.wardrobe.wind_enabled else "Wind:OFF"
            pause_str = " | PAUSED" if self.paused else ""
            if self.wardrobe.mode == "rack":
                hung_count = sum(1 for s in self.wardrobe.shirts if s.is_hung)
                sel = self.wardrobe.shirts[self.wardrobe.selected_shirt]
                pat_lbl = GARMENT_PATTERN_MAP[sel.pattern_key]
                mode_info = (
                    f"RACK ({hung_count}/3 hung | {sel.name}: {sel.palette_name}, {pat_lbl}) "
                    f"[M=Mannequin, C=Color, P=Design, L=Light]"
                )
            else:
                ms = self.wardrobe.mannequin_shirt
                pat_lbl = GARMENT_PATTERN_MAP[ms.pattern_key]
                mode_info = (
                    f"MANNEQUIN ({ms.style.label} | {ms.palette_name}, {pat_lbl}) "
                    f"[M=Rack, T=Style, C=Color, P=Design, L=Light]"
                )
            self.set_title(
                f"P10 {mode_info} | {c['particles']} pts, {c['total']} cstr | "
                f"Sim:{avg_sim:.2f}ms Ren:{avg_ren:.2f}ms {fps:.1f}FPS | {wind_str}{pause_str}"
            )
