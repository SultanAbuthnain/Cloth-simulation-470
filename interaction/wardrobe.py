from __future__ import annotations

import numpy as np

from common import normalize
from config import (
    GARMENT_PALETTES,
    GARMENT_PATTERNS,
    RACK_HANG_LIMIT_X,
    RACK_ROD_Y,
    RACK_ROD_Z,
    RACK_SHIRT_PRESETS,
    TSHIRT_STYLES,
)
from interaction.picker import ClothPicker
from physics.collisions import make_mannequin_collider, make_rack_collider
from physics.garment import TShirtCloth
from physics.self_collision import resolve_inter_cloth_collisions


class WardrobeController:
    def __init__(self, mode: str = "rack", jacobi_iters: int = 8, wind_enabled: bool = False) -> None:
        if mode not in ("rack", "mannequin"):
            raise ValueError(f"Wardrobe mode must be 'rack' or 'mannequin', got {mode!r}")
        self.mode = mode
        self.jacobi_iters = int(jacobi_iters)
        self.wind_enabled = bool(wind_enabled)
        self.rack_collider = make_rack_collider()
        self.mannequin_collider = make_mannequin_collider()
        self.picker = ClothPicker()

        self.shirts = [
            TShirtCloth("crew", palette_idx=pi, pattern_key=pk, name=name, mode="rack", hanger_x=hx,
                        jacobi_iters=self.jacobi_iters, wind_enabled=self.wind_enabled, collider=self.rack_collider)
            for name, pi, pk, hx in RACK_SHIRT_PRESETS
        ]
        self.selected_shirt = 0
        self.style_idx = self.color_idx = self.pattern_idx = 0
        self.mannequin_shirt = self._build_mannequin_shirt()

        self.drag_mode: str | None = None
        self.drag_shirt_idx: int | None = None
        self.snap_x: float | None = None
        self._plane_pt = np.zeros(3, dtype=np.float64)
        self._plane_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _build_mannequin_shirt(self) -> TShirtCloth:
        st = TSHIRT_STYLES[self.style_idx]
        pk, _ = GARMENT_PATTERNS[self.pattern_idx]
        return TShirtCloth(st.key, palette_idx=self.color_idx, pattern_key=pk, name=st.label, mode="mannequin",
                           hanger_x=0.0, jacobi_iters=self.jacobi_iters, wind_enabled=self.wind_enabled, collider=self.mannequin_collider)

    def toggle_mode(self) -> str:
        self.cancel_drag()
        self.mode = "mannequin" if self.mode == "rack" else "rack"
        return self.mode

    def cycle_style(self, index: int | None = None) -> str:
        self.cancel_drag()
        self.style_idx = (self.style_idx + 1 if index is None else int(index)) % len(TSHIRT_STYLES)
        self.mannequin_shirt = self._build_mannequin_shirt()
        return self.mannequin_shirt.style.label

    def cycle_color(self) -> str:
        if self.mode == "rack":
            s = self.shirts[self.selected_shirt]
            return s.set_palette((s.palette_idx + 1) % len(GARMENT_PALETTES))
        self.color_idx = (self.color_idx + 1) % len(GARMENT_PALETTES)
        return self.mannequin_shirt.set_palette(self.color_idx)

    def cycle_pattern(self) -> str:
        keys = [k for k, _ in GARMENT_PATTERNS]
        if self.mode == "rack":
            s = self.shirts[self.selected_shirt]
            return s.set_pattern(keys[(keys.index(s.pattern_key) + 1) % len(keys)])
        self.pattern_idx = (self.pattern_idx + 1) % len(keys)
        return self.mannequin_shirt.set_pattern(keys[self.pattern_idx])

    def set_wind(self, enabled: bool) -> None:
        self.wind_enabled = bool(enabled)
        for s in (*self.shirts, self.mannequin_shirt):
            s.wind_enabled = self.wind_enabled

    def toggle_wind(self) -> bool:
        self.set_wind(not self.wind_enabled)
        return self.wind_enabled

    def reset(self) -> None:
        self.cancel_drag()
        if self.mode == "rack":
            for s, (_, _, _, hx) in zip(self.shirts, RACK_SHIRT_PRESETS):
                s.reset(hanger_x=hx)
        else:
            self.mannequin_shirt.reset()

    def toggle_hang_selected(self) -> bool:
        if self.mode != "rack":
            return False
        self.cancel_drag()
        s = self.shirts[self.selected_shirt]
        if s.is_hung:
            s.unhang()
        else:
            s.rehang(float(np.clip(s.pos[:, 0].mean(), -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X)))
        return s.is_hung

    def nudge_selected(self, dx: float) -> None:
        if self.mode == "rack" and self.shirts[self.selected_shirt].is_hung:
            s = self.shirts[self.selected_shirt]
            nx = float(np.clip(s.hanger_pos[0] + dx, -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
            s.set_hanger_pos(np.array([nx, RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64))

    def active_counts(self) -> dict[str, int]:
        if self.mode == "rack":
            keys = ("particles", "structural", "shear", "bend", "total")
            return {k: sum(s.counts[k] for s in self.shirts) for k in keys}
        return dict(self.mannequin_shirt.counts)

    def step(self) -> None:
        if self.mode == "rack":
            for i, s in enumerate(self.shirts):
                cb = (lambda sh=s: self.picker.apply_drag(sh)) if (self.drag_shirt_idx == i and self.picker.active_idx is not None) else None
                s.step(on_substep=cb)
            for idx in resolve_inter_cloth_collisions(self.shirts, thickness=0.060):
                s = self.shirts[idx]
                self.rack_collider.resolve(s.pos, s.prev_pos, s.inv_mass, apply_friction=False)
                s.compute_normals()
        else:
            cb = (lambda: self.picker.apply_drag(self.mannequin_shirt)) if self.picker.active_idx is not None else None
            self.mannequin_shirt.step(on_substep=cb)

    def _intersect_plane(self, ray_o: np.ndarray, ray_d: np.ndarray):
        ray_o, ray_d = np.asarray(ray_o, float), normalize(ray_d).astype(float)
        denom = float(np.dot(ray_d, self._plane_n))
        if abs(denom) < 1e-6:
            return None
        t = float(np.dot(self._plane_pt - ray_o, self._plane_n) / denom)
        return ray_o + t * ray_d if t > 0.0 else None

    def _pick_hanger(self, ray_o: np.ndarray, ray_d: np.ndarray) -> int | None:
        ray_o, ray_d = np.asarray(ray_o, float), normalize(ray_d).astype(float)
        best_i, best_t = None, float("inf")
        for i, s in enumerate(self.shirts):
            if not s.is_hung:
                continue
            anc = s.hanger_anchor()
            t = float(np.dot(anc - ray_o, ray_d))
            if t > 0.0 and np.linalg.norm(anc - (ray_o + t * ray_d)) <= 0.42 and t < best_t:
                best_t, best_i = t, i
        return best_i

    def on_press(self, ray_o: np.ndarray, ray_d: np.ndarray, plane_normal: np.ndarray, paused: bool) -> bool:
        self.cancel_drag()
        plane_n = normalize(plane_normal).astype(float)
        if self.mode == "mannequin":
            hit = self.picker.pick(self.mannequin_shirt, ray_o, ray_d)
            if hit is None:
                return False
            self.drag_mode, self.drag_shirt_idx = "cloth", 0
            self.picker.begin_drag(self.mannequin_shirt, hit, plane_n)
            self.picker.update_drag(self.mannequin_shirt, ray_o, ray_d, paused=paused)
            return True

        hh = self._pick_hanger(ray_o, ray_d)
        if hh is not None:
            self.selected_shirt = self.drag_shirt_idx = hh
            self.drag_mode = "hanger"
            self._plane_pt, self._plane_n = self.shirts[hh].hanger_pos.copy(), plane_n
            return True

        ro, rd = np.asarray(ray_o, float), normalize(ray_d).astype(float)
        best_s, best_p, best_t = None, None, float("inf")
        for i, s in enumerate(self.shirts):
            p = self.picker.pick(s, ro, rd)
            if p is not None:
                t = float(np.dot(s.pos[p] - ro, rd))
                if t < best_t:
                    best_t, best_s, best_p = t, i, p
        if best_s is None or best_p is None:
            return False

        shirt = self.shirts[best_s]
        self.selected_shirt = self.drag_shirt_idx = best_s
        if shirt.is_hung and shirt.pos[best_p, 1] > RACK_ROD_Y - 0.62:
            self.drag_mode = "hanger"
            self._plane_pt, self._plane_n = shirt.hanger_pos.copy(), plane_n
        else:
            self.drag_mode = "carry" if not shirt.is_hung else "cloth"
            self.picker.begin_drag(shirt, best_p, plane_n)
            self.picker.update_drag(shirt, ro, rd, paused=paused)
            self._update_snap(shirt)
        return True

    def _update_snap(self, shirt: TShirtCloth) -> None:
        if self.drag_mode != "carry" or self.picker.active_idx is None:
            self.snap_x = None
            return
        pt = self.picker.drag_target
        ok = np.hypot(pt[1] - (RACK_ROD_Y - 0.25), pt[2] - RACK_ROD_Z) <= 0.85 and abs(pt[0]) <= RACK_HANG_LIMIT_X + 0.15
        self.snap_x = float(np.clip(pt[0], -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X)) if ok else None

    def on_drag(self, ray_o: np.ndarray, ray_d: np.ndarray, paused: bool) -> None:
        if self.drag_mode is None or self.drag_shirt_idx is None:
            return
        if self.mode == "mannequin":
            self.picker.update_drag(self.mannequin_shirt, ray_o, ray_d, paused=paused)
            return
        shirt = self.shirts[self.drag_shirt_idx]
        if self.drag_mode == "hanger":
            target = self._intersect_plane(ray_o, ray_d)
            if target is None:
                return
            target[1] = max(target[1], 0.40)
            if np.hypot(target[1] - RACK_ROD_Y, target[2] - RACK_ROD_Z) <= 0.85 and abs(target[0]) <= RACK_HANG_LIMIT_X + 0.10:
                cx = float(np.clip(target[0], -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
                shirt.set_hanger_pos(np.array([cx, RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64))
                self.snap_x = cx
            else:
                shirt.unhang()
                gi = int(shirt._rack_pin_indices[len(shirt._rack_pin_indices) // 2])
                self.drag_mode = "carry"
                self.picker.begin_drag(shirt, gi, self._plane_n)
                self.picker.drag_target = shirt.collisions.clamp_point(target)
                self._update_snap(shirt)
        else:
            self.picker.update_drag(shirt, ray_o, ray_d, paused=paused)
            self._update_snap(shirt)

    def on_release(self) -> None:
        if self.drag_mode is None or self.drag_shirt_idx is None:
            return
        if self.mode == "mannequin":
            self.picker.end_drag(self.mannequin_shirt)
        else:
            s = self.shirts[self.drag_shirt_idx]
            if self.drag_mode in ("carry", "cloth"):
                self.picker.end_drag(s)
            if self.drag_mode == "carry" and self.snap_x is not None:
                s.rehang(self.snap_x)
        self.drag_mode = self.drag_shirt_idx = self.snap_x = None

    def cancel_drag(self) -> None:
        if self.picker.active_idx is not None:
            self.picker.end_drag(self.mannequin_shirt if self.mode == "mannequin" else self.shirts[self.drag_shirt_idx])
        self.drag_mode = self.drag_shirt_idx = self.snap_x = None
