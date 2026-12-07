"""wardrobe.py - State & mouse/keyboard controller for Clothes Rack and Mannequin modes."""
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
    """Coordinates the 3-shirt Clothes Rack mode and the switchable-style Mannequin mode."""

    def __init__(
        self,
        mode: str = "rack",
        jacobi_iters: int = 8,
        wind_enabled: bool = False,
    ) -> None:
        if mode not in ("rack", "mannequin"):
            raise ValueError(f"Wardrobe mode must be 'rack' or 'mannequin', got {mode!r}")

        self.mode = mode
        self.jacobi_iters = int(jacobi_iters)
        self.wind_enabled = bool(wind_enabled)

        self.rack_collider = make_rack_collider()
        self.mannequin_collider = make_mannequin_collider()
        self.picker = ClothPicker()

        # 3 distinct colored & patterned T-shirts on the rack
        self.shirts: list[TShirtCloth] = [
            TShirtCloth(
                style_key="crew",
                palette_idx=pal_idx,
                pattern_key=pat_key,
                name=name,
                mode="rack",
                hanger_x=hx,
                jacobi_iters=self.jacobi_iters,
                wind_enabled=self.wind_enabled,
                collider=self.rack_collider,
            )
            for name, pal_idx, pat_key, hx in RACK_SHIRT_PRESETS
        ]
        self.selected_shirt: int = 0

        # Mannequin T-shirt (switchable style, color palette, and pattern)
        self.style_idx: int = 0
        self.color_idx: int = 0
        self.pattern_idx: int = 0
        self.mannequin_shirt: TShirtCloth = self._build_mannequin_shirt()

        # Active drag tracking
        self.drag_mode: str | None = None  # None | "hanger" | "carry" | "cloth"
        self.drag_shirt_idx: int | None = None
        self.snap_x: float | None = None
        self._plane_pt = np.zeros(3, dtype=np.float64)
        self._plane_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _build_mannequin_shirt(self) -> TShirtCloth:
        style = TSHIRT_STYLES[self.style_idx]
        pat_key, _ = GARMENT_PATTERNS[self.pattern_idx]
        return TShirtCloth(
            style_key=style.key,
            palette_idx=self.color_idx,
            pattern_key=pat_key,
            name=style.label,
            mode="mannequin",
            hanger_x=0.0,
            jacobi_iters=self.jacobi_iters,
            wind_enabled=self.wind_enabled,
            collider=self.mannequin_collider,
        )

    # ------------------------------------------------------------------ mode & style controls
    def toggle_mode(self) -> str:
        """Switch between 'rack' and 'mannequin' displays."""
        self.cancel_drag()
        self.mode = "mannequin" if self.mode == "rack" else "rack"
        return self.mode

    def cycle_style(self, index: int | None = None) -> str:
        """Change the mannequin T-shirt style (0..3 or next style if index is None)."""
        self.cancel_drag()
        if index is None:
            self.style_idx = (self.style_idx + 1) % len(TSHIRT_STYLES)
        else:
            self.style_idx = int(index) % len(TSHIRT_STYLES)
        self.mannequin_shirt = self._build_mannequin_shirt()
        return self.mannequin_shirt.style.label

    def cycle_color(self) -> str:
        """Cycle the color palette of the selected rack shirt or mannequin shirt."""
        if self.mode == "rack":
            shirt = self.shirts[self.selected_shirt]
            return shirt.set_palette((shirt.palette_idx + 1) % len(GARMENT_PALETTES))
        self.color_idx = (self.color_idx + 1) % len(GARMENT_PALETTES)
        return self.mannequin_shirt.set_palette(self.color_idx)

    def cycle_pattern(self) -> str:
        """Cycle the design pattern of the selected rack shirt or mannequin shirt."""
        keys = [k for k, _ in GARMENT_PATTERNS]
        if self.mode == "rack":
            shirt = self.shirts[self.selected_shirt]
            next_idx = (keys.index(shirt.pattern_key) + 1) % len(keys)
            return shirt.set_pattern(keys[next_idx])
        self.pattern_idx = (self.pattern_idx + 1) % len(keys)
        return self.mannequin_shirt.set_pattern(keys[self.pattern_idx])

    def set_wind(self, enabled: bool) -> None:
        self.wind_enabled = bool(enabled)
        for s in self.shirts:
            s.wind_enabled = self.wind_enabled
        self.mannequin_shirt.wind_enabled = self.wind_enabled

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
        """Remove the selected shirt from the rack or rehang it at its slot."""
        if self.mode != "rack":
            return False
        self.cancel_drag()
        s = self.shirts[self.selected_shirt]
        if s.is_hung:
            s.unhang()
        else:
            target_x = float(np.clip(s.pos[:, 0].mean(), -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
            s.rehang(target_x)
        return s.is_hung

    def nudge_selected(self, dx: float) -> None:
        """Slide the selected hung shirt horizontally along the rack rod."""
        if self.mode != "rack":
            return
        s = self.shirts[self.selected_shirt]
        if s.is_hung:
            new_x = float(np.clip(s.hanger_pos[0] + dx, -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
            s.set_hanger_pos(np.array([new_x, RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64))

    # ------------------------------------------------------------------ simulation & metrics
    def active_counts(self) -> dict[str, int]:
        if self.mode == "rack":
            return {
                "particles": sum(s.counts["particles"] for s in self.shirts),
                "structural": sum(s.counts["structural"] for s in self.shirts),
                "shear": sum(s.counts["shear"] for s in self.shirts),
                "bend": sum(s.counts["bend"] for s in self.shirts),
                "total": sum(s.counts["total"] for s in self.shirts),
            }
        return dict(self.mannequin_shirt.counts)

    def step(self) -> None:
        if self.mode == "rack":
            for i, shirt in enumerate(self.shirts):
                cb = (
                    (lambda s=shirt: self.picker.apply_drag(s))
                    if (self.drag_shirt_idx == i and self.picker.active_idx is not None)
                    else None
                )
                shirt.step(on_substep=cb)
            modified = resolve_inter_cloth_collisions(self.shirts, thickness=0.060)
            for idx in modified:
                s = self.shirts[idx]
                self.rack_collider.resolve(s.pos, s.prev_pos, s.inv_mass, apply_friction=False)
                s.compute_normals()
        else:
            cb = (
                (lambda: self.picker.apply_drag(self.mannequin_shirt))
                if self.picker.active_idx is not None
                else None
            )
            self.mannequin_shirt.step(on_substep=cb)

    # ------------------------------------------------------------------ mouse picking & dragging
    def _intersect_plane(self, ray_o: np.ndarray, ray_d: np.ndarray) -> np.ndarray | None:
        ray_o = np.asarray(ray_o, dtype=np.float64)
        ray_d = normalize(ray_d).astype(np.float64)
        denom = float(np.dot(ray_d, self._plane_n))
        if abs(denom) < 1e-6:
            return None
        t = float(np.dot(self._plane_pt - ray_o, self._plane_n) / denom)
        if t <= 0.0:
            return None
        return ray_o + t * ray_d

    def _pick_hanger(self, ray_o: np.ndarray, ray_d: np.ndarray) -> int | None:
        ray_o = np.asarray(ray_o, dtype=np.float64)
        ray_d = normalize(ray_d).astype(np.float64)
        best_i: int | None = None
        best_t = float("inf")
        for i, s in enumerate(self.shirts):
            if not s.is_hung:
                continue
            anchor = s.hanger_anchor()
            to_a = anchor - ray_o
            t = float(np.dot(to_a, ray_d))
            if t <= 0.0:
                continue
            closest = ray_o + t * ray_d
            dist = float(np.linalg.norm(anchor - closest))
            if dist <= 0.42 and t < best_t:
                best_t = t
                best_i = i
        return best_i

    def on_press(self, ray_o: np.ndarray, ray_d: np.ndarray, plane_normal: np.ndarray, paused: bool) -> bool:
        """Start hanger/carry/cloth drag if ray hits a hanger or shirt. Returns True if grabbed."""
        self.cancel_drag()
        plane_n = normalize(plane_normal).astype(np.float64)

        if self.mode == "mannequin":
            hit = self.picker.pick(self.mannequin_shirt, ray_o, ray_d)
            if hit is None:
                return False
            self.drag_mode = "cloth"
            self.drag_shirt_idx = 0
            self.picker.begin_drag(self.mannequin_shirt, hit, plane_n)
            self.picker.update_drag(self.mannequin_shirt, ray_o, ray_d, paused=paused)
            return True

        # Rack mode: first check hanger handles directly
        hanger_hit = self._pick_hanger(ray_o, ray_d)
        if hanger_hit is not None:
            shirt = self.shirts[hanger_hit]
            self.selected_shirt = hanger_hit
            self.drag_mode = "hanger"
            self.drag_shirt_idx = hanger_hit
            self._plane_pt = shirt.hanger_pos.copy()
            self._plane_n = plane_n
            return True

        # Otherwise check closest cloth particle across all 3 shirts
        best_shirt: int | None = None
        best_part: int | None = None
        best_t = float("inf")
        ray_o_arr = np.asarray(ray_o, dtype=np.float64)
        ray_d_arr = normalize(ray_d).astype(np.float64)
        for i, s in enumerate(self.shirts):
            p_idx = self.picker.pick(s, ray_o_arr, ray_d_arr)
            if p_idx is not None:
                t = float(np.dot(s.pos[p_idx] - ray_o_arr, ray_d_arr))
                if t < best_t:
                    best_t = t
                    best_shirt = i
                    best_part = p_idx

        if best_shirt is None or best_part is None:
            return False

        shirt = self.shirts[best_shirt]
        self.selected_shirt = best_shirt
        self.drag_shirt_idx = best_shirt

        if shirt.is_hung and shirt.pos[best_part, 1] > RACK_ROD_Y - 0.62:
            # Grabbing the upper shoulder area moves/removes the shirt with its hanger
            self.drag_mode = "hanger"
            self._plane_pt = shirt.hanger_pos.copy()
            self._plane_n = plane_n
        else:
            self.drag_mode = "carry" if not shirt.is_hung else "cloth"
            self.picker.begin_drag(shirt, best_part, plane_n)
            self.picker.update_drag(shirt, ray_o_arr, ray_d_arr, paused=paused)
            self._update_snap_indicator(shirt)
        return True

    def _update_snap_indicator(self, shirt: TShirtCloth) -> None:
        if self.drag_mode != "carry" or self.picker.active_idx is None:
            self.snap_x = None
            return
        pt = self.picker.drag_target
        yz_dist = float(np.hypot(pt[1] - (RACK_ROD_Y - 0.25), pt[2] - RACK_ROD_Z))
        if yz_dist <= 0.85 and abs(pt[0]) <= RACK_HANG_LIMIT_X + 0.15:
            self.snap_x = float(np.clip(pt[0], -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
        else:
            self.snap_x = None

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
            yz_dist = float(np.hypot(target[1] - RACK_ROD_Y, target[2] - RACK_ROD_Z))
            if yz_dist <= 0.85 and abs(target[0]) <= RACK_HANG_LIMIT_X + 0.10:
                clamped_x = float(np.clip(target[0], -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
                shirt.set_hanger_pos(np.array([clamped_x, RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64))
                self.snap_x = clamped_x
            else:
                # Pulled off the rod -> detach shirt seamlessly into free carry mode
                shirt.unhang()
                grab_idx = int(shirt._rack_pin_indices[len(shirt._rack_pin_indices) // 2])
                self.drag_mode = "carry"
                self.picker.begin_drag(shirt, grab_idx, self._plane_n)
                self.picker.drag_target = shirt.collisions.clamp_point(target)
                self._update_snap_indicator(shirt)
        else:
            self.picker.update_drag(shirt, ray_o, ray_d, paused=paused)
            self._update_snap_indicator(shirt)

    def on_release(self) -> None:
        if self.drag_mode is None or self.drag_shirt_idx is None:
            return

        if self.mode == "mannequin":
            self.picker.end_drag(self.mannequin_shirt)
        else:
            shirt = self.shirts[self.drag_shirt_idx]
            if self.drag_mode == "carry":
                snap = self.snap_x
                self.picker.end_drag(shirt)
                if snap is not None:
                    shirt.rehang(snap)
            elif self.drag_mode == "cloth":
                self.picker.end_drag(shirt)

        self.drag_mode = None
        self.drag_shirt_idx = None
        self.snap_x = None

    def cancel_drag(self) -> None:
        if self.picker.active_idx is not None:
            if self.mode == "mannequin":
                self.picker.end_drag(self.mannequin_shirt)
            elif self.drag_shirt_idx is not None:
                self.picker.end_drag(self.shirts[self.drag_shirt_idx])
        self.drag_mode = None
        self.drag_shirt_idx = None
        self.snap_x = None
