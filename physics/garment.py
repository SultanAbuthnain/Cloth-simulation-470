"""garment.py - Stitched 3D two-layer T-shirt cloth simulation for rack and mannequin modes."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from common import normalize
from config import RACK_HANG_LIMIT_X, RACK_ROD_Y, RACK_ROD_Z, TSHIRT_STYLE_MAP, TShirtStyle
from physics.collisions import BodyCollider
from physics.constraints import ConstraintSystem
from rendering.mesh import ClothMeshGeometry


class TShirtCloth:
    """Two-layer stitched 3D T-shirt with Jacobi constraints, wind, and rack/mannequin support."""

    def __init__(
        self,
        style_key: str = "crew",
        front_color: tuple[float, float, float] = (0.95, 0.45, 0.12),
        back_color: tuple[float, float, float] = (0.15, 0.45, 0.92),
        name: str = "Orange Tee",
        mode: str = "rack",
        hanger_x: float = 0.0,
        jacobi_iters: int = 8,
        wind_enabled: bool = False,
        collider: BodyCollider | None = None,
    ) -> None:
        if style_key not in TSHIRT_STYLE_MAP:
            raise ValueError(f"Unknown T-shirt style: {style_key}")
        if mode not in ("rack", "mannequin"):
            raise ValueError(f"Unknown garment mode: {mode}")

        self.style: TShirtStyle = TSHIRT_STYLE_MAP[style_key]
        self.front_color = tuple(front_color)
        self.back_color = tuple(back_color)
        self.name = str(name)
        self.mode = mode

        self.fixed_dt = 1.0 / 60.0
        self.damping = 0.990
        self.gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)
        self.jacobi_iters = int(jacobi_iters)

        self.wind_enabled = bool(wind_enabled)
        self.wind_dir = normalize((0.15, 0.08, 1.0)).astype(np.float64)
        self.wind_strength = 13.0

        self.collisions = collider if collider is not None else BodyCollider()

        # Resolution & proportions tailored per mode
        if mode == "rack":
            self.torso_w = 11
            self.torso_h = 14
            self.sleeve_rows = 5
            self.y_top = RACK_ROD_Y - 0.24
            self.z_front = 0.14
            self.z_back = -0.14
            self.z_sleeve = 0.10
        else:
            self.torso_w = 13
            self.torso_h = 17
            self.sleeve_rows = 6
            self.y_top = 3.24
            self.z_front = 0.34
            self.z_back = -0.30
            self.z_sleeve = 0.17

        self.torso_hw = 0.44
        self.torso_len = 1.42
        self.spacing_x = (2.0 * self.torso_hw) / (self.torso_w - 1)
        self.spacing_y = self.torso_len / (self.torso_h - 1)

        self.hanger_pos = np.array([float(hanger_x), RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64)
        self.is_hung = mode == "rack"
        self.sim_time = 0.0

        # Build topology, rest positions, constraints, and pins
        self._build_garment()

    # ------------------------------------------------------------------ construction
    def _build_garment(self) -> None:
        tw = self.torso_w
        th = self.torso_h
        sc = self.style.sleeve_cols
        sr = self.sleeve_rows
        wt = tw + 2 * sc
        ht = th

        # Active mask for front and back panels
        front_mask = np.zeros((ht, wt), dtype=bool)
        front_mask[:, sc : sc + tw] = True
        if sc > 0:
            front_mask[:sr, :sc] = True
            front_mask[:sr, sc + tw :] = True
        back_mask = front_mask.copy()

        # 3D rest coordinates for each (r, c) cell on front & back
        coords_f = np.zeros((ht, wt, 3), dtype=np.float64)
        coords_b = np.zeros((ht, wt, 3), dtype=np.float64)

        cols_t = np.arange(tw, dtype=np.float64)
        x_t = -self.torso_hw + cols_t * self.spacing_x
        rows_t = np.arange(th, dtype=np.float64)
        y_t = self.y_top - rows_t * self.spacing_y

        # Subtle shoulder slope along top row
        slope = 0.07 * np.clip((np.abs(x_t) - 0.16) / max(self.torso_hw - 0.16, 1e-6), 0.0, 1.0)
        row_fade = np.clip(1.0 - rows_t / 4.0, 0.0, 1.0)

        for r in range(ht):
            for c_loc in range(tw):
                c = sc + c_loc
                x = x_t[c_loc]
                y = y_t[r] - slope[c_loc] * row_fade[r]
                coords_f[r, c] = (x, y, self.z_front)
                coords_b[r, c] = (x, y, self.z_back)

        # Tank top upper shoulder taper & cutout
        if self.style.key == "tank":
            front_mask[0, sc] = False
            front_mask[0, sc + tw - 1] = False
            back_mask[0, sc] = False
            back_mask[0, sc + tw - 1] = False

        # Sleeves angled along A-pose arms (40 degrees below horizontal)
        if sc > 0:
            ang = np.radians(40.0)
            ca, sa = np.cos(ang), np.sin(ang)
            sleeve_h = (sr - 1) * self.spacing_y
            y_root_top = self.y_top - slope[0]
            y_root_mid = y_root_top - 0.5 * sleeve_h

            for side in (-1, 1):
                u = np.array([side * ca, -sa, 0.0], dtype=np.float64)
                v_down = np.array([-side * sa, -ca, 0.0], dtype=np.float64)
                x_edge = side * self.torso_hw
                root_mid = np.array([x_edge, y_root_mid, 0.0], dtype=np.float64)
                cuff_mid = root_mid + self.style.sleeve_len * u

                for k in range(1, sc + 1):
                    frac = k / sc
                    c = (sc - k) if side == -1 else (sc + tw - 1 + k)
                    zf = self.z_front * (1.0 - 0.65 * frac) + self.z_sleeve * (0.65 * frac)
                    zb = self.z_back * (1.0 - 0.65 * frac) - self.z_sleeve * (0.65 * frac)
                    for r in range(sr):
                        root_pt = np.array([x_edge, y_t[r] - slope[0] * row_fade[r], 0.0])
                        r_off = (r / max(sr - 1, 1) - 0.5) * sleeve_h
                        cuff_pt = cuff_mid + r_off * v_down
                        pt = (1.0 - frac) * root_pt + frac * cuff_pt
                        coords_f[r, c] = (pt[0], pt[1], zf)
                        coords_b[r, c] = (pt[0], pt[1], zb)

        # Neckline cutouts (front styled, back shallow crew)
        for r in range(ht):
            for c_loc in range(tw):
                c = sc + c_loc
                x = abs(x_t[c_loc])
                y_drop = self.y_top - y_t[r]

                # Front neckline
                if self.style.neck_kind == "vneck":
                    in_front_neck = (
                        y_drop / self.style.neck_d + x / self.style.neck_w
                    ) < 0.98
                else:
                    in_front_neck = (
                        (x / self.style.neck_w) ** 2 + (y_drop / self.style.neck_d) ** 2
                    ) < 0.98
                if in_front_neck:
                    front_mask[r, c] = False

                # Back neckline (shallow crew)
                in_back_neck = (
                    (x / (self.style.neck_w * 0.90)) ** 2 + (y_drop / 0.075) ** 2
                ) < 0.98
                if in_back_neck:
                    back_mask[r, c] = False

        # Assign compact particle IDs
        f_id = np.full((ht, wt), -1, dtype=np.int32)
        b_id = np.full((ht, wt), -1, dtype=np.int32)
        pos_list: list[np.ndarray] = []

        for r in range(ht):
            for c in range(wt):
                if front_mask[r, c]:
                    f_id[r, c] = len(pos_list)
                    pos_list.append(coords_f[r, c].copy())
        for r in range(ht):
            for c in range(wt):
                if back_mask[r, c]:
                    b_id[r, c] = len(pos_list)
                    pos_list.append(coords_b[r, c].copy())

        self._f_id = f_id
        self._b_id = b_id
        self._base_rest_pos = np.asarray(pos_list, dtype=np.float64)
        if self.mode == "rack":
            self._base_rest_pos[:, 0] += self.hanger_pos[0]

        self.num_particles = len(pos_list)
        self.pos = self._base_rest_pos.copy()
        self.prev_pos = self.pos.copy()
        self.pinned = np.zeros(self.num_particles, dtype=bool)
        self.inv_mass = np.ones(self.num_particles, dtype=np.float64)

        # Build triangles: front panel (+Z), back panel (-Z), and closed seam strips
        tris: list[tuple[int, int, int]] = []
        self._add_panel_tris(tris, f_id, flip=False)
        self._add_panel_tris(tris, b_id, flip=True)

        # Seam pairs between front and back along closed edges
        seam_edges: list[tuple[int, int]] = []
        self._collect_seams_and_strip_tris(seam_edges, tris, f_id, b_id)

        self.indices = np.asarray(tris, dtype=np.int32)
        self.mesh_geom = ClothMeshGeometry.from_triangles(self.num_particles, self.indices)

        # Build structural, shear, bend, and seam constraints
        sa, sb = self._collect_panel_structural(f_id, b_id)
        sha, shb = self._collect_panel_shear(f_id, b_id)
        ba, bb = self._collect_panel_bend(f_id, b_id)

        if seam_edges:
            se_a = np.asarray([p[0] for p in seam_edges], dtype=np.int32)
            se_b = np.asarray([p[1] for p in seam_edges], dtype=np.int32)
        else:
            se_a = np.zeros(0, dtype=np.int32)
            se_b = np.zeros(0, dtype=np.int32)

        self.constraints = ConstraintSystem.from_edge_groups(
            self.num_particles,
            self._base_rest_pos,
            {
                "structural": (sa, sb, 1.0),
                "shear": (sha, shb, 0.85),
                "bend": (ba, bb, 0.35),
                "seam": (se_a, se_b, 1.25),
            },
        )

        # Record pin vertices for rack mode (entire top shoulder seam) vs mannequin mode (2 shoulder anchors)
        self._rack_pin_indices, self._rack_pin_offsets = self._compute_rack_pins()
        self._mannequin_pin_indices = self._compute_mannequin_pins()

        self._apply_mode_pins()
        self.compute_normals()

    def _add_panel_tris(self, tris: list[tuple[int, int, int]], pid: np.ndarray, flip: bool) -> None:
        ht, wt = pid.shape
        for r in range(ht - 1):
            for c in range(wt - 1):
                i00 = int(pid[r, c])
                i10 = int(pid[r + 1, c])
                i11 = int(pid[r + 1, c + 1])
                i01 = int(pid[r, c + 1])
                active = [v for v in (i00, i10, i11, i01) if v >= 0]
                if len(active) == 4:
                    if not flip:
                        tris.append((i00, i10, i11))
                        tris.append((i00, i11, i01))
                    else:
                        tris.append((i00, i11, i10))
                        tris.append((i00, i01, i11))
                elif len(active) == 3:
                    # Emit single diagonal triangle along curved neckline
                    a, b, d = active
                    if not flip:
                        tris.append((a, b, d))
                    else:
                        tris.append((a, d, b))

    def _collect_seams_and_strip_tris(
        self,
        seam_edges: list[tuple[int, int]],
        tris: list[tuple[int, int, int]],
        f_id: np.ndarray,
        b_id: np.ndarray,
    ) -> None:
        tw = self.torso_w
        th = self.torso_h
        sc = self.style.sleeve_cols
        sr = self.sleeve_rows
        wt = tw + 2 * sc

        def stitch_chain(cells: list[tuple[int, int]], flip_strip: bool = False) -> None:
            valid = [(int(f_id[r, c]), int(b_id[r, c])) for r, c in cells if f_id[r, c] >= 0 and b_id[r, c] >= 0]
            for f_idx, b_idx in valid:
                seam_edges.append((f_idx, b_idx))
            for k in range(len(valid) - 1):
                f0, b0 = valid[k]
                f1, b1 = valid[k + 1]
                if not flip_strip:
                    tris.append((f0, f1, b1))
                    tris.append((f0, b1, b0))
                else:
                    tris.append((f0, b1, f1))
                    tris.append((f0, b0, b1))

        # Top shoulder seams (left and right of neckline)
        mid = sc + tw // 2
        left_top = [(0, c) for c in range(0, mid)]
        right_top = [(0, c) for c in range(mid + 1, wt)]
        stitch_chain(left_top, flip_strip=False)
        stitch_chain(right_top, flip_strip=False)

        # Side torso seams (below sleeves or below tank armholes)
        side_start_row = (sr - 1) if sc > 0 else self.style.armhole_rows
        left_side = [(r, sc) for r in range(side_start_row, th)]
        right_side = [(r, sc + tw - 1) for r in range(side_start_row, th)]
        stitch_chain(left_side, flip_strip=True)
        stitch_chain(right_side, flip_strip=False)

        # Under-sleeve seams (leaving cuff at outer edge open)
        if sc > 0:
            left_under = [(sr - 1, c) for c in range(0, sc + 1)]
            right_under = [(sr - 1, c) for c in range(sc + tw - 1, wt)]
            stitch_chain(left_under, flip_strip=True)
            stitch_chain(right_under, flip_strip=True)

        # Deduplicate seam constraint edges
        unique_seams = list(dict.fromkeys(seam_edges))
        seam_edges.clear()
        seam_edges.extend(unique_seams)

    def _collect_panel_structural(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a_list: list[int] = []
        b_list: list[int] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht):
                for c in range(wt):
                    u = int(pid[r, c])
                    if u < 0:
                        continue
                    if c + 1 < wt and pid[r, c + 1] >= 0:
                        a_list.append(u)
                        b_list.append(int(pid[r, c + 1]))
                    if r + 1 < ht and pid[r + 1, c] >= 0:
                        a_list.append(u)
                        b_list.append(int(pid[r + 1, c]))
        return np.asarray(a_list, dtype=np.int32), np.asarray(b_list, dtype=np.int32)

    def _collect_panel_shear(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a_list: list[int] = []
        b_list: list[int] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht - 1):
                for c in range(wt - 1):
                    u00 = int(pid[r, c])
                    u11 = int(pid[r + 1, c + 1])
                    if u00 >= 0 and u11 >= 0:
                        a_list.append(u00)
                        b_list.append(u11)
                    u01 = int(pid[r, c + 1])
                    u10 = int(pid[r + 1, c])
                    if u01 >= 0 and u10 >= 0:
                        a_list.append(u01)
                        b_list.append(u10)
        return np.asarray(a_list, dtype=np.int32), np.asarray(b_list, dtype=np.int32)

    def _collect_panel_bend(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a_list: list[int] = []
        b_list: list[int] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht):
                for c in range(wt):
                    u = int(pid[r, c])
                    if u < 0:
                        continue
                    if c + 2 < wt and pid[r, c + 2] >= 0 and pid[r, c + 1] >= 0:
                        a_list.append(u)
                        b_list.append(int(pid[r, c + 2]))
                    if r + 2 < ht and pid[r + 2, c] >= 0 and pid[r + 1, c] >= 0:
                        a_list.append(u)
                        b_list.append(int(pid[r + 2, c]))
        return np.asarray(a_list, dtype=np.int32), np.asarray(b_list, dtype=np.int32)

    def _compute_rack_pins(self) -> tuple[np.ndarray, np.ndarray]:
        """Top torso shoulder vertices pinned to the clothes hanger."""
        sc = self.style.sleeve_cols
        tw = self.torso_w
        indices: list[int] = []
        for c in range(sc, sc + tw):
            for pid in (self._f_id, self._b_id):
                if pid[0, c] >= 0:
                    indices.append(int(pid[0, c]))
        # Also pin top shoulder points of tank top where row 0 outer corner was trimmed
        if self.style.key == "tank":
            for c in (sc + 1, sc + tw - 2):
                for pid in (self._f_id, self._b_id):
                    if pid[0, c] >= 0 and int(pid[0, c]) not in indices:
                        indices.append(int(pid[0, c]))
        idx_arr = np.asarray(indices, dtype=np.int32)
        offsets = self._base_rest_pos[idx_arr] - self.hanger_pos
        return idx_arr, offsets

    def _compute_mannequin_pins(self) -> np.ndarray:
        """Pin 2 innermost collarbone-top points (left & right, front & back) on shoulders."""
        sc = self.style.sleeve_cols
        tw = self.torso_w
        mid = sc + tw // 2
        indices: list[int] = []
        for pid in (self._f_id, self._b_id):
            # Left collarbone edge (scan outward from center)
            for c in range(mid - 1, sc - 1, -1):
                if pid[0, c] >= 0:
                    indices.append(int(pid[0, c]))
                    break
            # Right collarbone edge
            for c in range(mid + 1, sc + tw):
                if pid[0, c] >= 0:
                    indices.append(int(pid[0, c]))
                    break
        return np.asarray(indices, dtype=np.int32)

    def _apply_mode_pins(self) -> None:
        self.pinned.fill(False)
        if self.mode == "rack" and self.is_hung:
            self.pinned[self._rack_pin_indices] = True
        elif self.mode == "mannequin":
            self.pinned[self._mannequin_pin_indices] = True
        self.inv_mass[:] = np.where(self.pinned, 0.0, 1.0)

    # ------------------------------------------------------------------ properties & helpers
    @property
    def normals(self) -> np.ndarray:
        return self.mesh_geom.normals

    @property
    def counts(self) -> dict[str, int]:
        return self.constraints.counts

    def compute_normals(self) -> np.ndarray:
        return self.mesh_geom.compute_normals(self.pos)

    def mesh_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.pos, self.normals, self.indices

    def hanger_anchor(self) -> np.ndarray:
        """World-space handle position on the hanger below the hook."""
        return self.hanger_pos + np.array([0.0, -0.20, 0.0], dtype=np.float64)

    # ------------------------------------------------------------------ rack actions
    def set_hanger_pos(self, new_pos: np.ndarray) -> None:
        """Move a hung shirt's hanger and translate its pinned shoulder vertices smoothly."""
        if not self.is_hung:
            return
        new_pos = np.asarray(new_pos, dtype=np.float64)
        self.hanger_pos[:] = new_pos
        targets = new_pos + self._rack_pin_offsets
        self.pos[self._rack_pin_indices] = targets
        # Keep slight damped velocity on pins so moving creates natural swing without popping
        self.prev_pos[self._rack_pin_indices] = targets

    def unhang(self) -> None:
        """Release the shirt from its hanger so it can be carried or dropped on the floor."""
        self.is_hung = False
        self.pinned.fill(False)
        self.inv_mass[:] = 1.0

    def rehang(self, target_x: float) -> None:
        """Re-hang the shirt cleanly onto the clothes rack at `target_x`."""
        x = float(np.clip(target_x, -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
        self.hanger_pos[:] = (x, RACK_ROD_Y, RACK_ROD_Z)
        self.is_hung = True

        # Place the shirt cleanly beneath the hanger with a subtle gentle swing
        dx = x - float(self._base_rest_pos[:, 0].mean())
        self.pos[:] = self._base_rest_pos
        self.pos[:, 0] += dx
        self.prev_pos[:] = self.pos
        self.prev_pos[:, 2] -= 0.004  # gentle settle motion

        self._apply_mode_pins()
        self.compute_normals()

    def reset(self, hanger_x: float | None = None) -> None:
        """Reset garment to its initial pose for its mode."""
        if hanger_x is not None:
            self.hanger_pos[:] = (float(hanger_x), RACK_ROD_Y, RACK_ROD_Z)
        self.is_hung = self.mode == "rack"

        if self.mode == "rack":
            dx = float(self.hanger_pos[0]) - float(self._base_rest_pos[:, 0].mean())
            self.pos[:] = self._base_rest_pos
            self.pos[:, 0] += dx
        else:
            self.pos[:] = self._base_rest_pos

        self.prev_pos[:] = self.pos
        self.sim_time = 0.0
        self._apply_mode_pins()
        self.compute_normals()

    # ------------------------------------------------------------------ simulation step
    def step(self, on_substep: Callable[[], None] | None = None) -> None:
        """Advance garment simulation by one fixed timestep."""
        dt = self.fixed_dt
        dt2 = dt * dt
        self.sim_time += dt

        # 1. External accelerations (gravity + optional aerodynamic wind)
        accel = np.empty_like(self.pos)
        accel[:] = self.gravity

        if self.wind_enabled:
            wind_vec = self.wind_dir * self.wind_strength
            gust = 1.0 + 0.35 * np.sin(
                2.5 * self.sim_time + 1.2 * self.pos[:, 0] + 0.8 * self.pos[:, 1]
            )
            proj = np.sum(self.normals * wind_vec, axis=1, keepdims=True)
            a_wind = (0.30 * wind_vec + 0.70 * proj * self.normals) * gust[:, None]
            accel += a_wind

        # 2. Verlet integration for unpinned particles
        free = self.inv_mass > 0.0
        vel = (self.pos - self.prev_pos) * self.damping
        self.prev_pos[:] = self.pos
        self.pos[free] += vel[free] + accel[free] * dt2

        if on_substep is not None:
            on_substep()

        # 3. Jacobi relaxation with position-only collider projection
        def after_iter() -> None:
            if on_substep is not None:
                on_substep()
            self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=False)

        self.constraints.solve_jacobi(
            self.pos,
            self.inv_mass,
            self.jacobi_iters,
            after_iter_cb=after_iter,
        )

        # 4. Final collision resolution with tangential friction (once per step)
        self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=True)

        # 5. Recompute area-weighted vertex normals
        self.compute_normals()
