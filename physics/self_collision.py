"""self_collision.py - Fast sorted-axis sweep-and-prune self & inter-garment collision."""
from __future__ import annotations

import numpy as np


class SelfCollisionSystem:
    """Prevents a cloth mesh from piercing itself via oriented layer + sweep-and-prune repulsion."""

    def __init__(
        self,
        num_particles: int,
        rest_positions: np.ndarray,
        indices: np.ndarray,
        opposite_pairs: tuple[np.ndarray, np.ndarray] | None = None,
        extra_pairs: tuple[np.ndarray, np.ndarray] | None = None,
        thickness: float = 0.055,
        layer_thickness: float = 0.042,
        friction: float = 0.30,
    ) -> None:
        self.num_particles = int(num_particles)
        self.thickness = float(thickness)
        self.layer_thickness = float(layer_thickness)
        self.friction = float(friction)

        n = self.num_particles
        self.delta = np.zeros((n, 3), dtype=np.float64)

        # Build 2-hop mesh adjacency exclusion mask so solver never fights structural/shear/bend neighbors
        adj1 = np.eye(n, dtype=bool)
        tri = np.asarray(indices, dtype=np.int32)
        for a_col, b_col in ((0, 1), (1, 2), (2, 0)):
            u, v = tri[:, a_col], tri[:, b_col]
            adj1[u, v] = True
            adj1[v, u] = True
        adj2 = adj1 | (adj1.astype(np.uint8) @ adj1.astype(np.uint8) > 0)

        # Symmetric minimum separation matrix (0.0 on diagonal & 2-hop neighbors)
        rest = np.asarray(rest_positions, dtype=np.float64)
        diff_rest = rest[:, None, :] - rest[None, :, :]
        rest_dist = np.linalg.norm(diff_rest, axis=2)
        self._d_min = np.where(~adj2, np.minimum(self.thickness, 0.85 * rest_dist), 0.0)

        # Selectively include cross-crease pairs (e.g. sleeve vs inner torso) if >= 2 hops
        if extra_pairs is not None and len(extra_pairs[0]) > 0:
            eu = np.asarray(extra_pairs[0], dtype=np.int32)
            ev = np.asarray(extra_pairs[1], dtype=np.int32)
            ok = ~adj1[eu, ev]
            eu, ev = eu[ok], ev[ok]
            if eu.size > 0:
                ed = np.minimum(self.thickness, 0.88 * rest_dist[eu, ev])
                self._d_min[eu, ev] = ed
                self._d_min[ev, eu] = ed

        # Oriented opposite front/back layer pairs (exclude directly welded/adjacent pairs)
        if opposite_pairs is not None and len(opposite_pairs[0]) > 0:
            of = np.asarray(opposite_pairs[0], dtype=np.int32)
            ob = np.asarray(opposite_pairs[1], dtype=np.int32)
            keep = ~adj1[of, ob]
            self.opp_f = of[keep]
            self.opp_b = ob[keep]
            opp_rest = np.linalg.norm(rest[self.opp_f] - rest[self.opp_b], axis=1)
            self.opp_min = np.minimum(self.layer_thickness, 0.78 * opp_rest)
        else:
            self.opp_f = np.zeros(0, dtype=np.int32)
            self.opp_b = np.zeros(0, dtype=np.int32)
            self.opp_min = np.zeros(0, dtype=np.float64)

    def _resolve_opposite_layers(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        inv_mass: np.ndarray,
        normals: np.ndarray,
    ) -> None:
        if self.opp_f.size == 0:
            return

        of = self.opp_f
        ob = self.opp_b
        wf = inv_mass[of]
        wb = inv_mass[ob]
        wsum = wf + wb
        active = wsum > 0.0
        if not np.any(active):
            return

        n_raw = normals[of] - normals[ob]
        n_len = np.linalg.norm(n_raw, axis=1)
        delta_fb = pos[of] - pos[ob]
        d_len = np.linalg.norm(delta_fb, axis=1)

        use_pos = n_len < 0.25
        n_dir = np.where(use_pos[:, None], delta_fb, n_raw)
        dir_len = np.where(use_pos, d_len, n_len)
        n_fb = np.where(
            dir_len[:, None] > 1e-8,
            n_dir / np.maximum(dir_len[:, None], 1e-8),
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        )

        # Only activate on interior flat-opposing pairs (avoid curved straps/side seams)
        opposing = np.sum(normals[of] * (-normals[ob]), axis=1) > 0.35

        sep = np.sum(delta_fb * n_fb, axis=1)
        hit = active & opposing & (sep > -0.02) & (sep < self.opp_min)
        if not np.any(hit):
            return

        pen = (self.opp_min[hit] - sep[hit]) / wsum[hit]
        corr = pen[:, None] * n_fb[hit]
        hi_f = of[hit]
        hi_b = ob[hit]
        pos[hi_f] += wf[hit, None] * corr
        pos[hi_b] -= wb[hit, None] * corr

        v_rel = (pos[hi_f] - prev_pos[hi_f]) - (pos[hi_b] - prev_pos[hi_b])
        vn = np.sum(v_rel * n_fb[hit], axis=1)
        closing = vn < 0.0
        if np.any(closing):
            dv = (0.5 * vn[closing])[:, None] * n_fb[hit][closing] / wsum[hit][closing, None]
            cf = hi_f[closing]
            cb = hi_b[closing]
            prev_pos[cf] += wf[hit][closing, None] * dv
            prev_pos[cb] -= wb[hit][closing, None] * dv

    def resolve(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        inv_mass: np.ndarray,
        normals: np.ndarray,
        passes: int = 1,
    ) -> None:
        """Resolve front-back layer separation and sorted-axis pairwise self-collisions."""
        self._resolve_opposite_layers(pos, prev_pos, inv_mass, normals)

        n = self.num_particles
        if n < 2:
            return

        t_sq = self.thickness * self.thickness
        for _ in range(max(1, int(passes))):
            # Sorted-axis sweep-and-prune along largest bounding-box axis
            span = pos.max(axis=0) - pos.min(axis=0)
            axis = int(np.argmax(span))
            order = np.argsort(pos[:, axis])
            ps = pos[order]
            cs = ps[:, axis]

            hi = np.searchsorted(cs, cs + self.thickness, side="right")
            max_w = int(np.max(hi - np.arange(n)))
            if max_w <= 1:
                return

            cand_a: list[np.ndarray] = []
            cand_b: list[np.ndarray] = []
            cand_t: list[np.ndarray] = []

            for k in range(1, min(max_w, n)):
                active_k = np.flatnonzero((cs[k:] - cs[:-k]) < self.thickness)
                if active_k.size == 0:
                    continue
                diff_k = ps[active_k + k] - ps[active_k]
                d2 = (
                    diff_k[:, 0] * diff_k[:, 0]
                    + diff_k[:, 1] * diff_k[:, 1]
                    + diff_k[:, 2] * diff_k[:, 2]
                )
                sub = d2 < t_sq
                if not np.any(sub):
                    continue
                idx = active_k[sub]
                a = order[idx]
                b = order[idx + k]
                thresh = self._d_min[a, b]
                valid = thresh > 0.0
                if np.any(valid):
                    cand_a.append(a[valid])
                    cand_b.append(b[valid])
                    cand_t.append(thresh[valid])

            if not cand_a:
                return

            ii = np.concatenate(cand_a)
            jj = np.concatenate(cand_b)
            thresh = np.concatenate(cand_t)

            diff = pos[jj] - pos[ii]
            dist = np.linalg.norm(diff, axis=1)
            wi = inv_mass[ii]
            wj = inv_mass[jj]
            wsum = wi + wj
            hit = (dist < thresh) & (wsum > 0.0)
            if not np.any(hit):
                return

            ii, jj = ii[hit], jj[hit]
            diff, dist, thresh = diff[hit], dist[hit], thresh[hit]
            wi, wj, wsum = wi[hit], wj[hit], wsum[hit]

            nrm = np.where(
                dist[:, None] > 1e-8,
                diff / np.maximum(dist[:, None], 1e-8),
                np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
            )
            pen = (thresh - dist) / wsum
            corr_i = -(wi * pen)[:, None] * nrm
            corr_j = (wj * pen)[:, None] * nrm

            hit_counts = (
                np.bincount(ii, minlength=n) + np.bincount(jj, minlength=n)
            ).astype(np.float64)
            inv_cnt = np.where(hit_counts > 0.0, 1.0 / np.maximum(hit_counts, 1.0), 0.0)

            for ax in range(3):
                self.delta[:, ax] = (
                    np.bincount(ii, weights=corr_i[:, ax], minlength=n)
                    + np.bincount(jj, weights=corr_j[:, ax], minlength=n)
                )
            pos += self.delta * inv_cnt[:, None]

            if self.friction > 0.0:
                v_rel = (pos[jj] - prev_pos[jj]) - (pos[ii] - prev_pos[ii])
                vn = np.sum(v_rel * nrm, axis=1)
                closing = vn < 0.0
                if np.any(closing):
                    impulse = (self.friction * vn[closing] / wsum[closing])[:, None] * nrm[closing]
                    ci, cj = ii[closing], jj[closing]
                    di = (wi[closing, None] * impulse) * inv_cnt[ci, None]
                    dj = -(wj[closing, None] * impulse) * inv_cnt[cj, None]
                    for ax in range(3):
                        prev_pos[:, ax] -= (
                            np.bincount(ci, weights=di[:, ax], minlength=n)
                            + np.bincount(cj, weights=dj[:, ax], minlength=n)
                        )


def resolve_inter_cloth_collisions(shirts: list, thickness: float = 0.060) -> list[int]:
    """Repel overlapping particles between distinct T-shirts using sorted-axis sweep."""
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
            c_min = np.minimum(min_a, min_b)
            c_max = np.maximum(max_a, max_b)
            axis = int(np.argmax(c_max - c_min))

            ord_b = np.argsort(pb[:, axis])
            pb_s = pb[ord_b]
            cb_s = pb_s[:, axis]

            ca = pa[:, axis]
            lo = np.searchsorted(cb_s, ca - thickness, side="left")
            hi = np.searchsorted(cb_s, ca + thickness, side="right")
            counts = hi - lo
            active = np.flatnonzero(counts > 0)
            if active.size == 0:
                continue

            ia_list: list[np.ndarray] = []
            ib_list: list[np.ndarray] = []
            for a_idx in active:
                b_slice = ord_b[lo[a_idx] : hi[a_idx]]
                diff_ab = pb[b_slice] - pa[a_idx]
                d2 = np.sum(diff_ab * diff_ab, axis=1)
                m = d2 < t_sq
                if np.any(m):
                    hits_b = b_slice[m]
                    ia_list.append(np.full(hits_b.size, a_idx, dtype=np.int32))
                    ib_list.append(hits_b.astype(np.int32))

            if not ia_list:
                continue

            ia = np.concatenate(ia_list)
            ib = np.concatenate(ib_list)

            diff = pb[ib] - pa[ia]
            dist = np.linalg.norm(diff, axis=1)
            wa = sa.inv_mass[ia]
            wb = sb.inv_mass[ib]
            wsum = wa + wb
            hit = (dist < thickness) & (wsum > 0.0)
            if not np.any(hit):
                continue

            ia, ib = ia[hit], ib[hit]
            diff, dist = diff[hit], dist[hit]
            wa, wb, wsum = wa[hit], wb[hit], wsum[hit]

            nrm = np.where(
                dist[:, None] > 1e-8,
                diff / np.maximum(dist[:, None], 1e-8),
                np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
            )
            pen = (thickness - dist) / wsum
            corr_a = -(wa * pen)[:, None] * nrm
            corr_b = (wb * pen)[:, None] * nrm

            na, nb = sa.num_particles, sb.num_particles
            cnt_a = np.bincount(ia, minlength=na).astype(np.float64)
            cnt_b = np.bincount(ib, minlength=nb).astype(np.float64)
            inv_ca = np.where(cnt_a > 0.0, 1.0 / np.maximum(cnt_a, 1.0), 0.0)
            inv_cb = np.where(cnt_b > 0.0, 1.0 / np.maximum(cnt_b, 1.0), 0.0)

            for ax in range(3):
                sa.pos[:, ax] += np.bincount(ia, weights=corr_a[:, ax], minlength=na) * inv_ca
                sb.pos[:, ax] += np.bincount(ib, weights=corr_b[:, ax], minlength=nb) * inv_cb

            v_rel = (sb.pos[ib] - sb.prev_pos[ib]) - (sa.pos[ia] - sa.prev_pos[ia])
            vn = np.sum(v_rel * nrm, axis=1)
            closing = vn < 0.0
            if np.any(closing):
                imp = (0.35 * vn[closing] / wsum[closing])[:, None] * nrm[closing]
                cia, cib = ia[closing], ib[closing]
                da = (wa[closing, None] * imp) * inv_ca[cia, None]
                db = -(wb[closing, None] * imp) * inv_cb[cib, None]
                for ax in range(3):
                    sa.prev_pos[:, ax] -= np.bincount(cia, weights=da[:, ax], minlength=na)
                    sb.prev_pos[:, ax] -= np.bincount(cib, weights=db[:, ax], minlength=nb)

            modified.add(i)
            modified.add(j)

    return sorted(modified)
