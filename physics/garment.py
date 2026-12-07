"""garment.py - Welded two-layer 3D T-shirt cloth simulation for rack and mannequin modes."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from common import normalize
from config import RACK_HANG_LIMIT_X, RACK_ROD_Y, RACK_ROD_Z, TSHIRT_STYLE_MAP, TShirtStyle
from physics.collisions import BodyCollider, MannequinProfile
from physics.constraints import ConstraintSystem
from physics.self_collision import SelfCollisionSystem
from rendering.mesh import ClothMeshGeometry


class TShirtCloth:
    """Tailored two-layer welded 3D T-shirt with Jacobi over-relaxation and substeps."""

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
        self.substeps = 2 if mode == "rack" else 3
        self.damping = 0.992
        self.jacobi_omega = 1.65
        self.gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)
        self.jacobi_iters = int(jacobi_iters)

        self.wind_enabled = bool(wind_enabled)
        self.wind_dir = normalize((0.15, 0.08, 1.0)).astype(np.float64)
        self.wind_strength = 9.0

        self.collisions = collider if collider is not None else BodyCollider()

        if mode == "rack":
            self.torso_w = 11
            self.torso_h = 15
            self.sleeve_rows = 5
            self.y_top = RACK_ROD_Y - 0.24
            self.torso_len = 1.34
        else:
            self.torso_w = 15
            self.torso_h = 20
            self.sleeve_rows = 7
            self.y_top = 3.26
            self.torso_len = 1.40

        self.torso_hw = 0.39 if mode == "rack" else 0.40
        self.spacing_x = (2.0 * self.torso_hw) / (self.torso_w - 1)
        self.spacing_y = self.torso_len / (self.torso_h - 1)

        self.hanger_pos = np.array([float(hanger_x), RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64)
        self.is_hung = mode == "rack"
        self.sim_time = 0.0

        self._build_garment()

    # ------------------------------------------------------------------ construction
    def _build_garment(self) -> None:
        tw = self.torso_w
        th = self.torso_h
        sc = self.style.sleeve_cols
        sr = self.sleeve_rows
        wt = tw + 2 * sc
        ht = th

        front_mask = np.zeros((ht, wt), dtype=bool)
        front_mask[:, sc : sc + tw] = True
        if sc > 0:
            front_mask[:sr, :sc] = True
            front_mask[:sr, sc + tw :] = True
        back_mask = front_mask.copy()

        coords_f = np.zeros((ht, wt, 3), dtype=np.float64)
        coords_b = np.zeros((ht, wt, 3), dtype=np.float64)

        # Smooth oval torso cross-section tailored to MannequinProfile or rack drape
        phi = np.linspace(np.pi, 0.0, tw)
        c_phi = np.cos(phi)
        s_phi = np.sin(phi)
        rows_t = np.arange(th, dtype=np.float64)
        y_base = self.y_top - rows_t * self.spacing_y

        prof = MannequinProfile() if self.mode == "mannequin" else None
        shoulder_drop = (0.13 if self.mode == "mannequin" else 0.14) * (np.abs(c_phi) ** 1.65)

        for r in range(ht):
            fade = max(0.0, 1.0 - r / 5.0)
            z_pinch = 0.0 if r == 0 else 1.0
            if prof is not None:
                rx_m, rz_m, z0_m, _, _, _ = prof.eval_torso(y_base[r])
                rx_row = max(float(rx_m), 0.315) + 0.075
                rz_row = max(float(rz_m), 0.185) + 0.075
            else:
                rx_row = self.torso_hw
                rz_row = 0.085
                z0_m = 0.0

            for c_loc in range(tw):
                c = sc + c_loc
                x = rx_row * c_phi[c_loc]
                y = y_base[r] - shoulder_drop[c_loc] * fade
                dz = rz_row * s_phi[c_loc] * z_pinch
                coords_f[r, c] = (x, y, z0_m + dz)
                coords_b[r, c] = (x, y, z0_m - dz)

        # Tank top cutaway armholes: trim outer column in upper armhole rows so straps clear arms cleanly
        if self.style.key == "tank":
            ah = min(self.style.armhole_rows, ht - 1)
            front_mask[:ah, sc] = False
            front_mask[:ah, sc + tw - 1] = False
            back_mask[:ah, sc] = False
            back_mask[:ah, sc + tw - 1] = False
            phi_tank = np.linspace(np.pi, 0.0, tw - 2)
            c_pt = np.cos(phi_tank)
            s_pt = np.sin(phi_tank)
            for r in range(ah):
                blend = r / max(ah, 1)
                if prof is not None:
                    rx_m, rz_m, z0_m, _, _, _ = prof.eval_torso(y_base[r])
                    rx_full = max(float(rx_m), 0.315) + 0.075
                    rx_t = (1.0 - blend) * 0.30 + blend * rx_full
                    rz_t = max(float(rz_m), 0.185) + 0.075
                else:
                    z0_m = 0.0
                    rx_t = (1.0 - blend) * 0.30 + blend * self.torso_hw
                    rz_t = 0.085
                z_pinch = 0.0 if r == 0 else 1.0
                for j, c_loc in enumerate(range(1, tw - 1)):
                    col = sc + c_loc
                    s_smooth = 0.35 + 0.65 * float(s_pt[j])
                    dz = rz_t * s_smooth * z_pinch
                    coords_f[r, col, 0] = rx_t * c_pt[j]
                    coords_b[r, col, 0] = rx_t * c_pt[j]
                    coords_f[r, col, 2] = z0_m + dz
                    coords_b[r, col, 2] = z0_m - dz

        # Welded tubular A-pose sleeves aligned with mannequin arm capsules
        if sc > 0:
            arm_prof = MannequinProfile()
            psi = np.linspace(0.0, np.pi, sr)
            c_psi = np.cos(psi)
            s_psi = np.sin(psi)
            v_vert = np.array([0.0, -1.0, 0.0], dtype=np.float64)

            for side in (-1, 1):
                edge_col = sc if side == -1 else (sc + tw - 1)
                top_pt = coords_f[0, edge_col]
                bot_pt = coords_f[sr - 1, edge_col]
                arm_root = np.array(
                    [float(top_pt[0]), 0.5 * (float(top_pt[1]) + float(bot_pt[1])), 0.0],
                    dtype=np.float64,
                )

                if self.mode == "mannequin":
                    a_arm, b_arm, _, _ = arm_prof.arm_left if side == -1 else arm_prof.arm_right
                    u_arm = normalize(np.asarray(b_arm, float) - np.asarray(a_arm, float))
                    r_tube_base = 0.175
                else:
                    ang = np.radians(42.0)
                    u_arm = np.array([side * np.cos(ang), -np.sin(ang), 0.0], dtype=np.float64)
                    r_tube_base = 0.125

                # Downward unit perpendicular to u_arm in XY plane
                v_arm = np.array([-side * (-u_arm[1]), -abs(u_arm[0]), 0.0], dtype=np.float64)
                v_arm = normalize(v_arm)
                if v_arm[1] > 0.0:
                    v_arm = -v_arm

                # Open the armhole Z along torso edge (k = 0) and blend adjacent torso column smoothly
                adj_col = (sc + 1) if side == -1 else (sc + tw - 2)
                inner_col = (sc + 2) if side == -1 else (sc + tw - 3)
                for r in range(1, sr - 1):
                    z0_edge = 0.5 * (coords_f[r, edge_col, 2] + coords_b[r, edge_col, 2])
                    z_off = r_tube_base * s_psi[r]
                    coords_f[r, edge_col, 2] = z0_edge + z_off
                    coords_b[r, edge_col, 2] = z0_edge - z_off
                    # Prevent Z-dip on adjacent torso column between chest and open armhole
                    coords_f[r, adj_col, 2] = max(
                        coords_f[r, adj_col, 2],
                        0.5 * (coords_f[r, edge_col, 2] + coords_f[r, inner_col, 2]),
                    )
                    coords_b[r, adj_col, 2] = min(
                        coords_b[r, adj_col, 2],
                        0.5 * (coords_b[r, edge_col, 2] + coords_b[r, inner_col, 2]),
                    )

                for k in range(1, sc + 1):
                    frac = k / sc
                    c = (sc - k) if side == -1 else (sc + tw - 1 + k)
                    center = arm_root + (frac * self.style.sleeve_len) * u_arm
                    v_k = normalize((1.0 - 0.55 * frac) * v_vert + (0.55 * frac) * v_arm)
                    r_tube = r_tube_base * (1.0 - 0.14 * frac)
                    for r in range(sr):
                        in_plane = center - r_tube * c_psi[r] * v_k
                        # Keep outer sleeve vertices strictly outside torso armhole X
                        if side == -1:
                            in_plane[0] = min(in_plane[0], coords_f[r, edge_col, 0] - 0.02 * frac)
                        else:
                            in_plane[0] = max(in_plane[0], coords_f[r, edge_col, 0] + 0.02 * frac)
                        z_off = r_tube * s_psi[r]
                        coords_f[r, c] = (in_plane[0], in_plane[1], in_plane[2] + z_off)
                        coords_b[r, c] = (in_plane[0], in_plane[1], in_plane[2] - z_off)

        # Neckline cutouts (front styled, back shallow crew)
        for r in range(ht):
            for c_loc in range(tw):
                c = sc + c_loc
                x_abs = abs(coords_f[r, c, 0])
                y_drop = self.y_top - y_base[r]

                if self.style.neck_kind == "vneck":
                    in_front_neck = (
                        y_drop / self.style.neck_d + x_abs / self.style.neck_w
                    ) < 0.98
                else:
                    in_front_neck = (
                        (x_abs / self.style.neck_w) ** 2 + (y_drop / self.style.neck_d) ** 2
                    ) < 0.98
                if in_front_neck:
                    front_mask[r, c] = False

                in_back_neck = (
                    (x_abs / (self.style.neck_w * 0.90)) ** 2 + (y_drop / 0.075) ** 2
                ) < 0.98
                if in_back_neck:
                    back_mask[r, c] = False

        # Determine closed seam cells where front and back share the exact same vertex
        seam_mask = np.zeros((ht, wt), dtype=bool)
        # 1. Top shoulder & top sleeve seam (neckline excluded because one/both masks are False)
        seam_mask[0, :] = front_mask[0, :] & back_mask[0, :]
        # 2. Under-sleeve seam
        if sc > 0:
            seam_mask[sr - 1, :sc] = True
            seam_mask[sr - 1, sc + tw :] = True
        # 3. Lower torso side seams (leave tank armholes open)
        side_start_row = (sr - 1) if sc > 0 else self.style.armhole_rows
        seam_mask[side_start_row:, sc] = front_mask[side_start_row:, sc] & back_mask[side_start_row:, sc]
        seam_mask[side_start_row:, sc + tw - 1] = (
            front_mask[side_start_row:, sc + tw - 1] & back_mask[side_start_row:, sc + tw - 1]
        )

        # Assign compact welded particle IDs
        f_id = np.full((ht, wt), -1, dtype=np.int32)
        b_id = np.full((ht, wt), -1, dtype=np.int32)
        pos_list: list[np.ndarray] = []

        for r in range(ht):
            for c in range(wt):
                if front_mask[r, c]:
                    vid = len(pos_list)
                    f_id[r, c] = vid
                    if seam_mask[r, c]:
                        b_id[r, c] = vid
                        pos_list.append(0.5 * (coords_f[r, c] + coords_b[r, c]))
                    else:
                        pos_list.append(coords_f[r, c].copy())

        for r in range(ht):
            for c in range(wt):
                if back_mask[r, c] and b_id[r, c] < 0:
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

        # Build watertight triangle mesh (front +Z, back -Z)
        tris: list[tuple[int, int, int]] = []
        self._add_panel_tris(tris, f_id, flip=False)
        self._add_panel_tris(tris, b_id, flip=True)
        self.indices = np.asarray(tris, dtype=np.int32)
        self.mesh_geom = ClothMeshGeometry.from_triangles(self.num_particles, self.indices)

        # Deduplicated structural, shear, and bend constraints across the welded garment
        sa, sb = self._collect_panel_structural(f_id, b_id)
        sha, shb = self._collect_panel_shear(f_id, b_id)
        ba, bb = self._collect_panel_bend(f_id, b_id)

        self.constraints = ConstraintSystem.from_edge_groups(
            self.num_particles,
            self._base_rest_pos,
            {
                "structural": (sa, sb, 1.0),
                "shear": (sha, shb, 0.90),
                "bend": (ba, bb, 0.65),
            },
        )

        opp_mask = (f_id >= 0) & (b_id >= 0) & (f_id != b_id)
        opp_f = f_id[opp_mask]
        opp_b = b_id[opp_mask]

        extra_pairs = None
        if sc > 0:
            sleeve_mask = np.zeros((ht, wt), dtype=bool)
            sleeve_mask[:sr, :sc] = True
            sleeve_mask[:sr, sc + tw :] = True
            inner_mask = np.zeros((ht, wt), dtype=bool)
            inner_mask[:, sc + 1 : sc + tw - 1] = True

            s_ids = np.unique(
                np.concatenate([f_id[sleeve_mask], b_id[sleeve_mask]])
            )
            s_ids = s_ids[s_ids >= 0]
            t_ids = np.unique(
                np.concatenate([f_id[inner_mask], b_id[inner_mask]])
            )
            t_ids = t_ids[t_ids >= 0]
            if s_ids.size > 0 and t_ids.size > 0:
                eu = np.repeat(s_ids, t_ids.size)
                ev = np.tile(t_ids, s_ids.size)
                extra_pairs = (eu, ev)

        self.self_collision = SelfCollisionSystem(
            self.num_particles,
            self._base_rest_pos,
            self.indices,
            opposite_pairs=(opp_f, opp_b),
            extra_pairs=extra_pairs,
            thickness=0.105 if self.mode == "rack" else 0.085,
            layer_thickness=0.065 if self.mode == "rack" else 0.050,
            friction=0.35 if self.mode == "rack" else 0.30,
        )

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
                    a, b, d = active
                    if not flip:
                        tris.append((a, b, d))
                    else:
                        tris.append((a, d, b))

    @staticmethod
    def _dedup_edges(edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        seen: set[tuple[int, int]] = set()
        a_out: list[int] = []
        b_out: list[int] = []
        for u, v in edges:
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key not in seen:
                seen.add(key)
                a_out.append(key[0])
                b_out.append(key[1])
        return np.asarray(a_out, dtype=np.int32), np.asarray(b_out, dtype=np.int32)

    def _collect_panel_structural(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edges: list[tuple[int, int]] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht):
                for c in range(wt):
                    u = int(pid[r, c])
                    if u < 0:
                        continue
                    if c + 1 < wt and pid[r, c + 1] >= 0:
                        edges.append((u, int(pid[r, c + 1])))
                    if r + 1 < ht and pid[r + 1, c] >= 0:
                        edges.append((u, int(pid[r + 1, c])))
        return self._dedup_edges(edges)

    def _collect_panel_shear(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edges: list[tuple[int, int]] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht - 1):
                for c in range(wt - 1):
                    u00 = int(pid[r, c])
                    u11 = int(pid[r + 1, c + 1])
                    if u00 >= 0 and u11 >= 0:
                        edges.append((u00, u11))
                    u01 = int(pid[r, c + 1])
                    u10 = int(pid[r + 1, c])
                    if u01 >= 0 and u10 >= 0:
                        edges.append((u01, u10))
        return self._dedup_edges(edges)

    def _collect_panel_bend(
        self, f_id: np.ndarray, b_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edges: list[tuple[int, int]] = []
        for pid in (f_id, b_id):
            ht, wt = pid.shape
            for r in range(ht):
                for c in range(wt):
                    u = int(pid[r, c])
                    if u < 0:
                        continue
                    if c + 2 < wt and pid[r, c + 2] >= 0 and pid[r, c + 1] >= 0:
                        edges.append((u, int(pid[r, c + 2])))
                    if r + 2 < ht and pid[r + 2, c] >= 0 and pid[r + 1, c] >= 0:
                        edges.append((u, int(pid[r + 2, c])))
        return self._dedup_edges(edges)

    def _compute_rack_pins(self) -> tuple[np.ndarray, np.ndarray]:
        """Top torso shoulder seam vertices pinned to the clothes hanger."""
        sc = self.style.sleeve_cols
        tw = self.torso_w
        indices: list[int] = []
        for c in range(sc, sc + tw):
            for pid in (self._f_id, self._b_id):
                vid = int(pid[0, c])
                if vid >= 0 and vid not in indices:
                    indices.append(vid)
        idx_arr = np.asarray(indices, dtype=np.int32)
        offsets = self._base_rest_pos[idx_arr] - self.hanger_pos
        return idx_arr, offsets

    def _compute_mannequin_pins(self) -> np.ndarray:
        """Pin collar & outer shoulder seam anchors so the shirt sits naturally on shoulders."""
        sc = self.style.sleeve_cols
        tw = self.torso_w
        mid = sc + tw // 2
        indices: list[int] = []
        for pid in (self._f_id, self._b_id):
            # Inner collar anchors
            for c in range(mid - 1, sc - 1, -1):
                if pid[0, c] >= 0 and int(pid[0, c]) not in indices:
                    indices.append(int(pid[0, c]))
                    break
            for c in range(mid + 1, sc + tw):
                if pid[0, c] >= 0 and int(pid[0, c]) not in indices:
                    indices.append(int(pid[0, c]))
                    break
            # Outer shoulder crest anchors
            for c in range(sc, mid):
                if pid[0, c] >= 0 and int(pid[0, c]) not in indices:
                    indices.append(int(pid[0, c]))
                    break
            for c in range(sc + tw - 1, mid, -1):
                if pid[0, c] >= 0 and int(pid[0, c]) not in indices:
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
        return self.hanger_pos + np.array([0.0, -0.20, 0.0], dtype=np.float64)

    # ------------------------------------------------------------------ rack actions
    def set_hanger_pos(self, new_pos: np.ndarray) -> None:
        if not self.is_hung:
            return
        new_pos = np.asarray(new_pos, dtype=np.float64)
        self.hanger_pos[:] = new_pos
        targets = new_pos + self._rack_pin_offsets
        self.pos[self._rack_pin_indices] = targets
        self.prev_pos[self._rack_pin_indices] = targets

    def unhang(self) -> None:
        self.is_hung = False
        self.pinned.fill(False)
        self.inv_mass[:] = 1.0

    def rehang(self, target_x: float) -> None:
        x = float(np.clip(target_x, -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
        self.hanger_pos[:] = (x, RACK_ROD_Y, RACK_ROD_Z)
        self.is_hung = True

        dx = x - float(self._base_rest_pos[:, 0].mean())
        self.pos[:] = self._base_rest_pos
        self.pos[:, 0] += dx
        self.prev_pos[:] = self.pos
        self.prev_pos[:, 2] -= 0.002

        self._apply_mode_pins()
        self.compute_normals()

    def reset(self, hanger_x: float | None = None) -> None:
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
        """Advance garment simulation by one fixed timestep using crisp substeps."""
        dt_sub = self.fixed_dt / self.substeps
        dt2 = dt_sub * dt_sub
        sub_iters = max(3, (self.jacobi_iters + 2) // 2)
        sub_damping = self.damping ** (1.0 / self.substeps)
        sc_passes = 2 if not self.is_hung else 1

        for _ in range(self.substeps):
            self.sim_time += dt_sub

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

            free = self.inv_mass > 0.0
            vel = (self.pos - self.prev_pos) * sub_damping
            self.prev_pos[:] = self.pos
            self.pos[free] += vel[free] + accel[free] * dt2

            if on_substep is not None:
                on_substep()

            self.constraints.solve_jacobi(
                self.pos,
                self.inv_mass,
                sub_iters,
                after_iter_cb=on_substep,
                omega=self.jacobi_omega,
            )

            self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=True)

        self.self_collision.resolve(
            self.pos, self.prev_pos, self.inv_mass, self.normals, passes=sc_passes
        )
        self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=False)
        self.compute_normals()
