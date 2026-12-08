from __future__ import annotations

from collections.abc import Callable
import numpy as np

from common import normalize
from config import (
    GARMENT_PALETTES,
    GARMENT_PATTERN_MAP,
    RACK_HANG_LIMIT_X,
    RACK_ROD_Y,
    RACK_ROD_Z,
    TSHIRT_STYLE_MAP,
)
from physics.collisions import BodyCollider, MannequinProfile
from physics.constraints import ConstraintSystem
from physics.self_collision import SelfCollisionSystem
from rendering.mesh import ClothMeshGeometry


class TShirtCloth:
    def __init__(
        self,
        style_key: str = "crew",
        front_color=None,
        back_color=None,
        palette_idx: int = 0,
        pattern_key: str = "atelier",
        name: str = "Shirt 1",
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
        if pattern_key not in GARMENT_PATTERN_MAP:
            raise ValueError(f"Unknown pattern key: {pattern_key}")

        self.style = TSHIRT_STYLE_MAP[style_key]
        self.set_palette(palette_idx)
        if front_color is not None:
            self.front_color = tuple(front_color)
        if back_color is not None:
            self.back_color = tuple(back_color)
        self.pattern_key = pattern_key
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
            self.torso_w, self.torso_h, self.sleeve_rows = 11, 15, 5
            self.y_top, self.torso_hw = RACK_ROD_Y - 0.19, 0.37
        else:
            self.torso_w, self.torso_h, self.sleeve_rows = 15, 20, 7
            self.y_top, self.torso_hw = 3.24, 0.39
        self.torso_len = 1.32
        self.spacing_x = (2.0 * self.torso_hw) / (self.torso_w - 1)
        self.spacing_y = self.torso_len / (self.torso_h - 1)

        self.hanger_pos = np.array([float(hanger_x), RACK_ROD_Y, RACK_ROD_Z], dtype=np.float64)
        self.is_hung = mode == "rack"
        self.sim_time = 0.0
        self._build_garment()

    def _build_garment(self) -> None:
        tw, th, sc, sr = self.torso_w, self.torso_h, self.style.sleeve_cols, self.sleeve_rows
        ht, wt = th, tw + 2 * sc
        front_mask = np.zeros((ht, wt), dtype=bool)
        front_mask[:, sc : sc + tw] = True
        if sc > 0:
            front_mask[:sr, :sc] = front_mask[:sr, sc + tw :] = True
        back_mask = front_mask.copy()

        coords_f = np.zeros((ht, wt, 3), dtype=np.float64)
        coords_b = np.zeros((ht, wt, 3), dtype=np.float64)
        phi = np.linspace(np.pi, 0.0, tw)
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        y_base = self.y_top - np.arange(th, dtype=np.float64) * self.spacing_y
        prof = MannequinProfile() if self.mode == "mannequin" else None
        s_drop = (0.11 if self.mode == "mannequin" else 0.135) * (np.abs(c_phi) ** (1.65 if self.mode == "mannequin" else 1.45))

        for r in range(ht):
            fade = max(0.0, 1.0 - r / 5.0)
            zp = 0.0 if r == 0 else 1.0
            if prof is not None:
                rx_m, rz_m, z0_m, *_ = prof.eval_torso(y_base[r])
                rx_row, rz_row = max(float(rx_m), 0.340 if r < sr else 0.305) + 0.072, max(float(rz_m), 0.180) + 0.072
            else:
                rx_row, rz_row, z0_m = self.torso_hw, 0.080, 0.0
            for c_loc in range(tw):
                c = sc + c_loc
                x = rx_row * c_phi[c_loc]
                y = y_base[r] - s_drop[c_loc] * fade
                dz = rz_row * s_phi[c_loc] * zp
                coords_f[r, c] = (x, y, z0_m + dz)
                coords_b[r, c] = (x, y, z0_m - dz)

        if self.style.key == "tank":
            ah = min(self.style.armhole_rows, ht - 1)
            front_mask[:ah, sc] = front_mask[:ah, sc + tw - 1] = back_mask[:ah, sc] = back_mask[:ah, sc + tw - 1] = False
            pt = np.linspace(np.pi, 0.0, tw - 2)
            c_pt, s_pt = np.cos(pt), np.sin(pt)
            for r in range(ah):
                bl = r / max(ah, 1)
                if prof is not None:
                    rx_m, rz_m, z0_m, *_ = prof.eval_torso(y_base[r])
                    rx_t = (1.0 - bl) * 0.285 + bl * (max(float(rx_m), 0.305) + 0.072)
                    rz_t = max(float(rz_m), 0.180) + 0.072
                else:
                    z0_m, rx_t, rz_t = 0.0, (1.0 - bl) * 0.285 + bl * self.torso_hw, 0.080
                zp = 0.0 if r == 0 else 1.0
                for j, c_loc in enumerate(range(1, tw - 1)):
                    col = sc + c_loc
                    dz = rz_t * (0.35 + 0.65 * float(s_pt[j])) * zp
                    coords_f[r, col, 0] = coords_b[r, col, 0] = rx_t * c_pt[j]
                    coords_f[r, col, 2], coords_b[r, col, 2] = z0_m + dz, z0_m - dz

        if sc > 0:
            arm_prof = MannequinProfile()
            psi = np.linspace(0.0, np.pi, sr)
            c_psi, s_psi = np.cos(psi), np.sin(psi)
            v_vert = np.array([0.0, -1.0, 0.0], dtype=np.float64)

            for side in (-1, 1):
                ec = sc if side == -1 else (sc + tw - 1)
                ex_out = float(np.min(coords_f[:sr, ec, 0]) if side == -1 else np.max(coords_f[:sr, ec, 0]))
                root = np.array([ex_out, 0.5 * (float(coords_f[0, ec, 1]) + float(coords_f[sr - 1, ec, 1])), 0.0])

                if self.mode == "mannequin":
                    ua, eb, *_ = arm_prof.upper_arm_left if side == -1 else arm_prof.upper_arm_right
                    _, wr, *_ = arm_prof.forearm_left if side == -1 else arm_prof.forearm_right
                    u_up, u_fo = normalize(np.asarray(eb) - np.asarray(ua)), normalize(np.asarray(wr) - np.asarray(eb))
                    up_len, r_base, taper = float(np.linalg.norm(np.asarray(eb) - np.asarray(ua))), 0.175, (0.34 if sc >= 6 else 0.22)
                else:
                    ang = np.radians(52.0)
                    u_up = u_fo = np.array([side * np.cos(ang), -np.sin(ang), 0.0], dtype=np.float64)
                    up_len, r_base, taper = 10.0, 0.115, 0.18

                adj = (sc + 1) if side == -1 else (sc + tw - 2)
                inn = (sc + 2) if side == -1 else (sc + tw - 3)
                for r in range(1, sr - 1):
                    z0e = 0.5 * (coords_f[r, ec, 2] + coords_b[r, ec, 2])
                    zo = r_base * s_psi[r]
                    coords_f[r, ec, 2], coords_b[r, ec, 2] = z0e + zo, z0e - zo
                    coords_f[r, adj, 2] = max(coords_f[r, adj, 2], 0.5 * (coords_f[r, ec, 2] + coords_f[r, inn, 2]))
                    coords_b[r, adj, 2] = min(coords_b[r, adj, 2], 0.5 * (coords_b[r, ec, 2] + coords_b[r, inn, 2]))

                for k in range(1, sc + 1):
                    frac = k / sc
                    dist = frac * self.style.sleeve_len
                    c = (sc - k) if side == -1 else (sc + tw - 1 + k)
                    if dist <= up_len:
                        ctr, uc = root + dist * u_up, u_up
                    else:
                        ctr, uc = root + up_len * u_up + (dist - up_len) * u_fo, u_fo
                    v_arm = normalize((side * uc[1], -abs(uc[0]), 0.0))
                    if v_arm[1] > 0.0:
                        v_arm = -v_arm
                    vk = normalize((1.0 - 0.55 * frac) * v_vert + (0.55 * frac) * v_arm)
                    rt = r_base * (1.0 - taper * frac)
                    for r in range(sr):
                        ip = ctr - rt * c_psi[r] * vk
                        ip[0] = min(ip[0], coords_f[r, ec, 0] - 0.02 * frac) if side == -1 else max(ip[0], coords_f[r, ec, 0] + 0.02 * frac)
                        zo = rt * s_psi[r]
                        coords_f[r, c] = (ip[0], ip[1], ip[2] + zo)
                        coords_b[r, c] = (ip[0], ip[1], ip[2] - zo)

        for r in range(ht):
            yd = self.y_top - y_base[r]
            for c_loc in range(tw):
                c = sc + c_loc
                xa = abs(coords_f[r, c, 0])
                fn = (yd / self.style.neck_d + xa / self.style.neck_w) < 0.98 if self.style.neck_kind == "vneck" else ((xa / self.style.neck_w) ** 2 + (yd / self.style.neck_d) ** 2) < 0.98
                if fn:
                    front_mask[r, c] = False
                if ((xa / (self.style.neck_w * 0.90)) ** 2 + (yd / 0.070) ** 2) < 0.98:
                    back_mask[r, c] = False

        self._smooth_neckline_rim(front_mask, coords_f, sc, tw, self.style.neck_kind, self.style.neck_d)
        self._smooth_neckline_rim(back_mask, coords_b, sc, tw, "crew", 0.070)

        seam_mask = np.zeros((ht, wt), dtype=bool)
        seam_mask[0, :] = front_mask[0, :] & back_mask[0, :]
        if sc > 0:
            seam_mask[sr - 1, :sc] = seam_mask[sr - 1, sc + tw :] = True
        s0 = (sr - 1) if sc > 0 else self.style.armhole_rows
        for col in (sc, sc + tw - 1):
            seam_mask[s0:, col] = front_mask[s0:, col] & back_mask[s0:, col]

        f_id = np.full((ht, wt), -1, dtype=np.int32)
        b_id = np.full((ht, wt), -1, dtype=np.int32)
        pos_l, uv_l, fw_l = [], [], []

        def cell_uv(ri: int, ci: int):
            if sc > 0 and ci < sc:
                return float(0.25 * (ci / sc)), float(0.32 * (ri / max(sr - 1, 1)))
            if sc > 0 and ci >= sc + tw:
                return float(0.75 + 0.25 * ((ci - (sc + tw - 1)) / sc)), float(0.32 * (ri / max(sr - 1, 1)))
            return float(0.25 + 0.50 * (0.5 * (1.0 + float(c_phi[ci - sc])))), float(ri / max(th - 1, 1))

        for r in range(ht):
            for c in range(wt):
                if front_mask[r, c]:
                    vid = len(pos_l)
                    f_id[r, c] = vid
                    uv_l.append(cell_uv(r, c))
                    if seam_mask[r, c]:
                        b_id[r, c] = vid
                        pos_l.append(0.5 * (coords_f[r, c] + coords_b[r, c]))
                        fw_l.append(0.5)
                    else:
                        pos_l.append(coords_f[r, c].copy())
                        fw_l.append(1.0)
        for r in range(ht):
            for c in range(wt):
                if back_mask[r, c] and b_id[r, c] < 0:
                    b_id[r, c] = len(pos_l)
                    pos_l.append(coords_b[r, c].copy())
                    uv_l.append(cell_uv(r, c))
                    fw_l.append(0.0)

        self._f_id, self._b_id = f_id, b_id
        self._base_rest_pos = np.asarray(pos_l, dtype=np.float64)
        self.uvs = np.asarray(uv_l, dtype=np.float32)
        self.front_weights = np.asarray(fw_l, dtype=np.float32)
        if self.mode == "rack":
            self._base_rest_pos[:, 0] += self.hanger_pos[0]

        n = len(pos_l)
        self.num_particles = n
        self.pos = self._base_rest_pos.copy()
        self.prev_pos = self.pos.copy()
        self._accel = np.empty_like(self.pos)
        self.pinned = np.zeros(n, dtype=bool)
        self.inv_mass = np.ones(n, dtype=np.float64)

        tris: list[tuple[int, int, int]] = []
        self._add_panel_tris(tris, f_id, flip=False)
        self._add_panel_tris(tris, b_id, flip=True)
        self.indices = np.asarray(tris, dtype=np.int32)
        self.mesh_geom = ClothMeshGeometry.from_triangles(n, self.indices)

        sa, sb = self._collect_edges((f_id, b_id), ((0, 1), (1, 0)))
        sha, shb = self._collect_edges((f_id, b_id), ((1, 1), (1, -1)))
        ba, bb = self._collect_edges((f_id, b_id), ((0, 2), (2, 0)), require_mid=True)
        self.constraints = ConstraintSystem.from_edge_groups(n, self._base_rest_pos, {
            "structural": (sa, sb, 1.0), "shear": (sha, shb, 0.90), "bend": (ba, bb, 0.65),
        })

        om = (f_id >= 0) & (b_id >= 0) & (f_id != b_id)
        extra = None
        if sc > 0:
            sm = np.zeros((ht, wt), dtype=bool)
            sm[:sr, :sc] = sm[:sr, sc + tw :] = True
            im = np.zeros((ht, wt), dtype=bool)
            im[:, sc + 1 : sc + tw - 1] = True
            s_ids = np.unique(np.concatenate([f_id[sm], b_id[sm]]))
            t_ids = np.unique(np.concatenate([f_id[im], b_id[im]]))
            s_ids, t_ids = s_ids[s_ids >= 0], t_ids[t_ids >= 0]
            if s_ids.size > 0 and t_ids.size > 0:
                extra = (np.repeat(s_ids, t_ids.size), np.tile(t_ids, s_ids.size))

        self.self_collision = SelfCollisionSystem(
            n, self._base_rest_pos, self.indices, (f_id[om], b_id[om]), extra,
            thickness=0.105 if self.mode == "rack" else 0.085,
            layer_thickness=0.065 if self.mode == "rack" else 0.050,
            friction=0.35 if self.mode == "rack" else 0.30,
        )
        self._rack_pin_indices, self._rack_pin_offsets = self._compute_rack_pins()
        self._mannequin_pin_indices = self._compute_mannequin_pins()
        self._apply_mode_pins()
        self.compute_normals()

    def _smooth_neckline_rim(self, mask: np.ndarray, coords: np.ndarray, sc: int, tw: int, neck_kind: str, neck_d: float) -> None:
        nw = self.style.neck_w * (1.0 if neck_kind != "crew" else 0.96)
        for r in range(1, min(mask.shape[0] - 1, 7)):
            for c_loc in range(1, tw - 1):
                c = sc + c_loc
                if not mask[r, c] or (mask[r - 1, c] and mask[r, c - 1] and mask[r, c + 1]):
                    continue
                xa = abs(coords[r, c, 0])
                if xa > nw * 1.15:
                    continue
                tc = max(0.0, 1.0 - xa / nw) if neck_kind == "vneck" else float(np.sqrt(max(0.0, 1.0 - (xa / nw) ** 2)))
                y_lo = float(coords[r + 1, c, 1]) + 0.015
                y_hi = float(coords[r - 1, c, 1]) - 0.015 if mask[r - 1, c] else self.y_top - 0.010
                if y_lo < y_hi:
                    coords[r, c, 1] = float(np.clip(self.y_top - neck_d * tc, y_lo, y_hi))

    def _add_panel_tris(self, tris: list, pid: np.ndarray, flip: bool) -> None:
        ht, wt = pid.shape
        for r in range(ht - 1):
            for c in range(wt - 1):
                q = (int(pid[r, c]), int(pid[r + 1, c]), int(pid[r + 1, c + 1]), int(pid[r, c + 1]))
                act = [v for v in q if v >= 0]
                if len(act) == 4:
                    tris.append((q[0], q[3], q[2]) if flip else (q[0], q[1], q[2]))
                    tris.append((q[0], q[2], q[1]) if flip else (q[0], q[2], q[3]))
                elif len(act) == 3:
                    tris.append((act[0], act[2], act[1]) if flip else tuple(act))

    def _collect_edges(self, pids: tuple, offsets: tuple, require_mid: bool = False):
        ua, ub = [], []
        for pid in pids:
            ht, wt = pid.shape
            for dr, dc in offsets:
                r0, r1 = (0, ht - dr)
                c0, c1 = (1, wt) if dc < 0 else (0, wt - dc)
                a, b = pid[r0:r1, c0:c1], pid[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                ok = (a >= 0) & (b >= 0) & (a != b)
                if require_mid:
                    ok &= pid[r0 + dr // 2 : r1 + dr // 2, c0 + dc // 2 : c1 + dc // 2] >= 0
                if np.any(ok):
                    ua.append(a[ok])
                    ub.append(b[ok])
        if not ua:
            z = np.zeros(0, dtype=np.int32)
            return z, z
        u, v = np.concatenate(ua), np.concatenate(ub)
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        keys = lo.astype(np.int64) * self.num_particles + hi
        _, first = np.unique(keys, return_index=True)
        return lo[first].astype(np.int32), hi[first].astype(np.int32)

    def _compute_rack_pins(self):
        sc, tw, seen = self.style.sleeve_cols, self.torso_w, []
        for c in range(sc, sc + tw):
            for pid in (self._f_id, self._b_id):
                vid = int(pid[0, c])
                if vid >= 0 and vid not in seen:
                    seen.append(vid)
        idx = np.asarray(seen, dtype=np.int32)
        return idx, self._base_rest_pos[idx] - self.hanger_pos

    def _compute_mannequin_pins(self) -> np.ndarray:
        sc, tw, mid, seen = self.style.sleeve_cols, self.torso_w, self.style.sleeve_cols + self.torso_w // 2, []
        rngs = (range(mid - 1, sc - 1, -1), range(mid + 1, sc + tw), range(sc, mid), range(sc + tw - 1, mid, -1))
        for pid in (self._f_id, self._b_id):
            for rng in rngs:
                for c in rng:
                    vid = int(pid[0, c])
                    if vid >= 0:
                        if vid not in seen:
                            seen.append(vid)
                        break
        return np.asarray(seen, dtype=np.int32)

    def _apply_mode_pins(self) -> None:
        self.pinned.fill(False)
        if self.mode == "rack" and self.is_hung:
            self.pinned[self._rack_pin_indices] = True
        elif self.mode == "mannequin":
            self.pinned[self._mannequin_pin_indices] = True
        self.inv_mass[:] = np.where(self.pinned, 0.0, 1.0)

    @property
    def normals(self) -> np.ndarray: return self.mesh_geom.normals
    @property
    def counts(self) -> dict[str, int]: return self.constraints.counts
    def compute_normals(self) -> np.ndarray: return self.mesh_geom.compute_normals(self.pos)
    def mesh_tuple(self): return self.pos, self.normals, self.indices

    def set_palette(self, palette_idx: int) -> str:
        self.palette_idx = int(palette_idx) % len(GARMENT_PALETTES)
        self.palette_name, self.front_color, self.accent_color, self.detail_color, self.back_color = GARMENT_PALETTES[self.palette_idx]
        return self.palette_name

    def set_pattern(self, pattern_key: str) -> str:
        if pattern_key not in GARMENT_PATTERN_MAP:
            raise ValueError(f"Unknown pattern key: {pattern_key}")
        self.pattern_key = pattern_key
        return GARMENT_PATTERN_MAP[pattern_key]

    def hanger_anchor(self) -> np.ndarray:
        return self.hanger_pos + np.array([0.0, -0.15, 0.0], dtype=np.float64)

    def set_hanger_pos(self, new_pos: np.ndarray) -> None:
        if not self.is_hung:
            return
        self.hanger_pos[:] = new_pos
        targets = self.hanger_pos + self._rack_pin_offsets
        self.pos[self._rack_pin_indices] = self.prev_pos[self._rack_pin_indices] = targets

    def unhang(self) -> None:
        self.is_hung = False
        self.pinned.fill(False)
        self.inv_mass[:] = 1.0

    def _place_on_rest(self, target_x: float | None = None, nudge_z: float = 0.0) -> None:
        self.pos[:] = self._base_rest_pos
        if self.mode == "rack":
            x = self.hanger_pos[0] if target_x is None else float(np.clip(target_x, -RACK_HANG_LIMIT_X, RACK_HANG_LIMIT_X))
            self.hanger_pos[:] = (x, RACK_ROD_Y, RACK_ROD_Z)
            self.pos[:, 0] += x - float(self._base_rest_pos[:, 0].mean())
        self.prev_pos[:] = self.pos
        if nudge_z:
            self.prev_pos[:, 2] += nudge_z
        self._apply_mode_pins()
        self.compute_normals()

    def rehang(self, target_x: float) -> None:
        self.is_hung = True
        self._place_on_rest(target_x, nudge_z=-0.002)

    def reset(self, hanger_x: float | None = None) -> None:
        self.is_hung = self.mode == "rack"
        self.sim_time = 0.0
        self._place_on_rest(hanger_x)

    def step(self, on_substep: Callable[[], None] | None = None) -> None:
        dt_sub = self.fixed_dt / self.substeps
        dt2 = dt_sub * dt_sub
        sub_iters = max(3, (self.jacobi_iters + 2) // 2)
        sub_damping = self.damping ** (1.0 / self.substeps)
        sc_passes = 2 if not self.is_hung else 1

        for _ in range(self.substeps):
            self.sim_time += dt_sub
            self._accel[:] = self.gravity
            if self.wind_enabled:
                wv = self.wind_dir * self.wind_strength
                gust = 1.0 + 0.35 * np.sin(2.5 * self.sim_time + 1.2 * self.pos[:, 0] + 0.8 * self.pos[:, 1])
                proj = np.sum(self.normals * wv, axis=1, keepdims=True)
                self._accel += (0.30 * wv + 0.70 * proj * self.normals) * gust[:, None]

            free = self.inv_mass > 0.0
            vel = (self.pos - self.prev_pos) * sub_damping
            self.prev_pos[:] = self.pos
            self.pos[free] += vel[free] + self._accel[free] * dt2
            if on_substep is not None:
                on_substep()

            self.constraints.solve_jacobi(self.pos, self.inv_mass, sub_iters, after_iter_cb=on_substep, omega=self.jacobi_omega)
            self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=True)

        self.self_collision.resolve(self.pos, self.prev_pos, self.inv_mass, self.normals, passes=sc_passes)
        self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=False)
        self.compute_normals()
