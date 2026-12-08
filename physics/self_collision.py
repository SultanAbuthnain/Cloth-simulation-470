from __future__ import annotations

import numpy as np


def _safe_nrm(diff: np.ndarray, dist: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    d = dist[:, None]
    return np.where(d > 1e-8, diff / np.maximum(d, 1e-8), np.array([fallback], dtype=np.float64))


def _scatter_avg(n: int, ii: np.ndarray, jj: np.ndarray, corr_i: np.ndarray, corr_j: np.ndarray, buf: np.ndarray, inv_cnt: np.ndarray) -> None:
    for ax in range(3):
        buf[:, ax] = np.bincount(ii, weights=corr_i[:, ax], minlength=n) + np.bincount(jj, weights=corr_j[:, ax], minlength=n)


class SelfCollisionSystem:
    def __init__(
        self,
        num_particles: int,
        rest_positions: np.ndarray,
        indices: np.ndarray,
        opposite_pairs=None,
        extra_pairs=None,
        thickness: float = 0.055,
        layer_thickness: float = 0.042,
        friction: float = 0.30,
    ) -> None:
        n = int(num_particles)
        self.num_particles = n
        self.thickness = float(thickness)
        self.layer_thickness = float(layer_thickness)
        self.friction = float(friction)
        self.delta = np.zeros((n, 3), dtype=np.float64)

        adj1 = np.eye(n, dtype=bool)
        tri = np.asarray(indices, dtype=np.int32)
        for c0, c1 in ((0, 1), (1, 2), (2, 0)):
            u, v = tri[:, c0], tri[:, c1]
            adj1[u, v] = adj1[v, u] = True
        adj2 = adj1 | (adj1.astype(np.uint8) @ adj1.astype(np.uint8) > 0)

        rest = np.asarray(rest_positions, dtype=np.float64)
        rest_dist = np.linalg.norm(rest[:, None, :] - rest[None, :, :], axis=2)
        self._d_min = np.where(~adj2, np.minimum(self.thickness, 0.85 * rest_dist), 0.0)

        if extra_pairs is not None and len(extra_pairs[0]) > 0:
            eu, ev = np.asarray(extra_pairs[0], dtype=np.int32), np.asarray(extra_pairs[1], dtype=np.int32)
            ok = ~adj1[eu, ev]
            eu, ev = eu[ok], ev[ok]
            if eu.size > 0:
                ed = np.minimum(self.thickness, 0.88 * rest_dist[eu, ev])
                self._d_min[eu, ev] = self._d_min[ev, eu] = ed

        if opposite_pairs is not None and len(opposite_pairs[0]) > 0:
            of, ob = np.asarray(opposite_pairs[0], dtype=np.int32), np.asarray(opposite_pairs[1], dtype=np.int32)
            keep = ~adj1[of, ob]
            self.opp_f, self.opp_b = of[keep], ob[keep]
            self.opp_min = np.minimum(self.layer_thickness, 0.78 * np.linalg.norm(rest[self.opp_f] - rest[self.opp_b], axis=1))
        else:
            self.opp_f = self.opp_b = np.zeros(0, dtype=np.int32)
            self.opp_min = np.zeros(0, dtype=np.float64)

    def _resolve_opposite_layers(self, pos: np.ndarray, prev_pos: np.ndarray, inv_mass: np.ndarray, normals: np.ndarray) -> None:
        if self.opp_f.size == 0:
            return
        of, ob = self.opp_f, self.opp_b
        wf, wb = inv_mass[of], inv_mass[ob]
        wsum = wf + wb
        active = wsum > 0.0
        if not np.any(active):
            return

        n_raw = normals[of] - normals[ob]
        n_len = np.linalg.norm(n_raw, axis=1)
        delta_fb = pos[of] - pos[ob]
        d_len = np.linalg.norm(delta_fb, axis=1)
        use_pos = n_len < 0.25
        n_fb = _safe_nrm(np.where(use_pos[:, None], delta_fb, n_raw), np.where(use_pos, d_len, n_len), (0.0, 0.0, 1.0))

        opposing = np.sum(normals[of] * (-normals[ob]), axis=1) > 0.35
        sep = np.sum(delta_fb * n_fb, axis=1)
        hit = active & opposing & (sep > -0.02) & (sep < self.opp_min)
        if not np.any(hit):
            return

        corr = ((self.opp_min[hit] - sep[hit]) / wsum[hit])[:, None] * n_fb[hit]
        hf, hb = of[hit], ob[hit]
        pos[hf] += wf[hit, None] * corr
        pos[hb] -= wb[hit, None] * corr

        vn = np.sum(((pos[hf] - prev_pos[hf]) - (pos[hb] - prev_pos[hb])) * n_fb[hit], axis=1)
        cl = vn < 0.0
        if np.any(cl):
            dv = (0.5 * vn[cl])[:, None] * n_fb[hit][cl] / wsum[hit][cl, None]
            prev_pos[hf[cl]] += wf[hit][cl, None] * dv
            prev_pos[hb[cl]] -= wb[hit][cl, None] * dv

    def resolve(self, pos: np.ndarray, prev_pos: np.ndarray, inv_mass: np.ndarray, normals: np.ndarray, passes: int = 1) -> None:
        self._resolve_opposite_layers(pos, prev_pos, inv_mass, normals)
        n = self.num_particles
        if n < 2:
            return
        t_sq = self.thickness * self.thickness

        for _ in range(max(1, int(passes))):
            axis = int(np.argmax(pos.max(axis=0) - pos.min(axis=0)))
            order = np.argsort(pos[:, axis])
            ps = pos[order]
            cs = ps[:, axis]
            max_w = int(np.max(np.searchsorted(cs, cs + self.thickness, side="right") - np.arange(n)))
            if max_w <= 1:
                return

            ca, cb, ct = [], [], []
            for k in range(1, min(max_w, n)):
                ak = np.flatnonzero((cs[k:] - cs[:-k]) < self.thickness)
                if ak.size == 0:
                    continue
                dk = ps[ak + k] - ps[ak]
                sub = np.sum(dk * dk, axis=1) < t_sq
                if not np.any(sub):
                    continue
                idx = ak[sub]
                a, b = order[idx], order[idx + k]
                th = self._d_min[a, b]
                ok = th > 0.0
                if np.any(ok):
                    ca.append(a[ok])
                    cb.append(b[ok])
                    ct.append(th[ok])
            if not ca:
                return

            ii, jj, th = np.concatenate(ca), np.concatenate(cb), np.concatenate(ct)
            diff = pos[jj] - pos[ii]
            dist = np.linalg.norm(diff, axis=1)
            wi, wj = inv_mass[ii], inv_mass[jj]
            wsum = wi + wj
            hit = (dist < th) & (wsum > 0.0)
            if not np.any(hit):
                return

            ii, jj, diff, dist, th = ii[hit], jj[hit], diff[hit], dist[hit], th[hit]
            wi, wj, wsum = wi[hit], wj[hit], wsum[hit]
            nrm = _safe_nrm(diff, dist, (0.0, 0.0, 1.0))
            pen = (th - dist) / wsum
            cnt = (np.bincount(ii, minlength=n) + np.bincount(jj, minlength=n)).astype(np.float64)
            inv_cnt = np.where(cnt > 0.0, 1.0 / np.maximum(cnt, 1.0), 0.0)

            _scatter_avg(n, ii, jj, -(wi * pen)[:, None] * nrm, (wj * pen)[:, None] * nrm, self.delta, inv_cnt)
            pos += self.delta * inv_cnt[:, None]

            if self.friction > 0.0:
                vn = np.sum(((pos[jj] - prev_pos[jj]) - (pos[ii] - prev_pos[ii])) * nrm, axis=1)
                cl = vn < 0.0
                if np.any(cl):
                    imp = (self.friction * vn[cl] / wsum[cl])[:, None] * nrm[cl]
                    ci, cj = ii[cl], jj[cl]
                    _scatter_avg(n, ci, cj, wi[cl, None] * imp * inv_cnt[ci, None], -wj[cl, None] * imp * inv_cnt[cj, None], self.delta, inv_cnt)
                    prev_pos -= self.delta


def resolve_inter_cloth_collisions(shirts: list, thickness: float = 0.060) -> list[int]:
    n_shirts = len(shirts)
    if n_shirts < 2:
        return []
    t_sq = thickness * thickness
    modified: set[int] = set()
    aabbs = [(s.pos.min(axis=0), s.pos.max(axis=0)) for s in shirts]

    for i in range(n_shirts):
        min_a, max_a = aabbs[i]
        for j in range(i + 1, n_shirts):
            min_b, max_b = aabbs[j]
            if np.any(max_a + thickness < min_b) or np.any(max_b + thickness < min_a):
                continue
            sa, sb = shirts[i], shirts[j]
            pa, pb = sa.pos, sb.pos
            axis = int(np.argmax(np.maximum(max_a, max_b) - np.minimum(min_a, min_b)))
            ord_b = np.argsort(pb[:, axis])
            cb_s = pb[ord_b, axis]
            ca_v = pa[:, axis]
            lo = np.searchsorted(cb_s, ca_v - thickness, side="left")
            hi = np.searchsorted(cb_s, ca_v + thickness, side="right")

            ia_l, ib_l = [], []
            for a_i in np.flatnonzero(hi > lo):
                bs = ord_b[lo[a_i] : hi[a_i]]
                d = pb[bs] - pa[a_i]
                m = np.sum(d * d, axis=1) < t_sq
                if np.any(m):
                    hb = bs[m]
                    ia_l.append(np.full(hb.size, a_i, dtype=np.int32))
                    ib_l.append(hb.astype(np.int32))
            if not ia_l:
                continue

            ia, ib = np.concatenate(ia_l), np.concatenate(ib_l)
            diff = pb[ib] - pa[ia]
            dist = np.linalg.norm(diff, axis=1)
            wa, wb = sa.inv_mass[ia], sb.inv_mass[ib]
            wsum = wa + wb
            hit = (dist < thickness) & (wsum > 0.0)
            if not np.any(hit):
                continue

            ia, ib, diff, dist = ia[hit], ib[hit], diff[hit], dist[hit]
            wa, wb, wsum = wa[hit], wb[hit], wsum[hit]
            nrm = _safe_nrm(diff, dist, (1.0, 0.0, 0.0))
            pen = (thickness - dist) / wsum
            corr_a, corr_b = -(wa * pen)[:, None] * nrm, (wb * pen)[:, None] * nrm
            na, nb = sa.num_particles, sb.num_particles
            cnt_a = np.bincount(ia, minlength=na).astype(np.float64)
            cnt_b = np.bincount(ib, minlength=nb).astype(np.float64)
            inv_a = np.where(cnt_a > 0.0, 1.0 / np.maximum(cnt_a, 1.0), 0.0)
            inv_b = np.where(cnt_b > 0.0, 1.0 / np.maximum(cnt_b, 1.0), 0.0)
            for ax in range(3):
                sa.pos[:, ax] += np.bincount(ia, weights=corr_a[:, ax], minlength=na) * inv_a
                sb.pos[:, ax] += np.bincount(ib, weights=corr_b[:, ax], minlength=nb) * inv_b

            vn = np.sum(((sb.pos[ib] - sb.prev_pos[ib]) - (sa.pos[ia] - sa.prev_pos[ia])) * nrm, axis=1)
            cl = vn < 0.0
            if np.any(cl):
                imp = (0.35 * vn[cl] / wsum[cl])[:, None] * nrm[cl]
                cia, cib = ia[cl], ib[cl]
                da, db = wa[cl, None] * imp * inv_a[cia, None], -wb[cl, None] * imp * inv_b[cib, None]
                for ax in range(3):
                    sa.prev_pos[:, ax] -= np.bincount(cia, weights=da[:, ax], minlength=na)
                    sb.prev_pos[:, ax] -= np.bincount(cib, weights=db[:, ax], minlength=nb)
            modified.update((i, j))
    return sorted(modified)
