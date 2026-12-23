"""Unified continuous manifold operator, data-driven identifiability-preserving partitioning,
continuous donor-overlap direct standardization, and cell-level isocline synthesis (v0.3.0)."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def _is_identifiable_donor_counts(d_counts: np.ndarray, X: np.ndarray, p0: int | None = None, block_id: np.ndarray | None = None) -> bool:
    """Return True iff active donors (count > 0) have full design rank, >= 1 residual df,
    and no donor is fitted exactly (h_full >= 1 - 1e-6) while contributing to the contrast
    (h_full - h_nuisance > 1e-6).

    A singleton nuisance level (e.g. one male donor in `~ condition + sex`) has h_nuisance = 1
    and contrast share 0, so it is exempt; a lone donor in a tested contrast arm (e.g. 1 treated
    vs 5 controls) has h_full = 1 and contrast share > 0, so it is rejected.
    """
    pres = d_counts > 0
    p = X.shape[1]
    if int(np.sum(pres)) <= p:
        return False
    Xp = np.asarray(X[pres], dtype=np.float64)
    cmax = np.max(np.abs(Xp), axis=0)
    if np.any(cmax <= 0.0):
        return False
    Xp_u = Xp / cmax[None, :]
    Xp_u = Xp_u / np.maximum(np.linalg.norm(Xp_u, axis=0, keepdims=True), 1e-300)
    u, s, _ = np.linalg.svd(Xp_u, full_matrices=False)
    if len(s) < p or float(s[p - 1]) <= 1e-8 * max(float(s[0]), 1e-12):
        return False
    h_full = np.sum(u[:, :p] ** 2, axis=1)
    p0_eff = (p - 1) if (p0 is None and p > 1) else (0 if p0 is None else int(p0))
    if p0_eff > 0:
        u0, s0, _ = np.linalg.svd(Xp_u[:, :p0_eff], full_matrices=False)
        r0 = int(np.sum(s0 > 1e-8 * max(float(s0[0]), 1e-12)))
        h_nuis = np.sum(u0[:, :r0] ** 2, axis=1) if r0 > 0 else np.zeros_like(h_full)
    else:
        h_nuis = np.zeros_like(h_full)
    contrast_singleton = (h_full >= 1.0 - 1e-6) & ((h_full - h_nuis) > 1e-6)
    if bool(np.any(contrast_singleton)):
        return False
    if block_id is not None:
        _, b_act = np.unique(block_id[pres], return_inverse=True)
        B_act = int(b_act.max()) + 1
        if B_act < int(np.sum(pres)):
            m_b = np.bincount(b_act, minlength=B_act).astype(np.float64)
            Xb_mean = np.zeros((B_act, p), dtype=np.float64)
            np.add.at(Xb_mean, b_act, Xp_u)
            Xb_mean /= np.maximum(m_b[:, None], 1.0)
            col_sl = slice(p0_eff, p) if p0_eff < p else slice(0, p)
            Xc_within = Xp_u[:, col_sl] - Xb_mean[b_act, col_sl]
            has_within = bool(Xc_within.size > 0 and np.max(np.abs(Xc_within)) > 1e-10 * max(float(np.max(np.abs(Xp_u[:, col_sl]))), 1e-12))
            if not has_within and B_act <= p:
                return False
    return True


def _trimmed_within_donor_axes(
    Z_sub: np.ndarray, d_sub: np.ndarray, D: int, max_axes: int = 5, trim_frac: float = 0.01,
) -> np.ndarray:
    """Compute top-m outlier-robust within-donor principal axes (rotation- & cell-order-invariant)."""
    n, r = Z_sub.shape
    if r == 0 or n < 2:
        return np.empty((r, 0), dtype=np.float64)
    if r == 1:
        return np.ones((1, 1), dtype=np.float64)
    # Trim at 99th percentile of squared distance from centroid so a single extreme outlier cannot rotate axes
    mean_all = Z_sub.mean(axis=0)
    d2 = np.sum((Z_sub - mean_all[None, :]) ** 2, axis=1)
    tf = float(np.clip(trim_frac, 0.0, 0.05))
    q99 = float(np.quantile(d2, 1.0 - tf)) if (n >= 20 and tf > 0.0) else float(np.max(d2))
    keep = d2 <= q99 + 1e-12
    if int(np.sum(keep)) < max(2, r + 1):
        keep = np.ones(n, dtype=bool)
    Zk = Z_sub[keep]
    dk = d_sub[keep]
    mk = Zk.mean(axis=0)
    Zc = Zk - mk[None, :]
    gram_tot = Zc.T @ Zc
    dc = np.bincount(dk, minlength=D).astype(np.float64)
    pres = dc > 0
    if int(np.sum(pres)) > 1:
        ds = np.zeros((D, r), dtype=np.float64)
        np.add.at(ds, dk, Zc)
        ds_sc = ds[pres] / np.sqrt(dc[pres])[:, None]
        cov = gram_tot - ds_sc.T @ ds_sc
        cov = 0.5 * (cov + cov.T)
        if float(np.trace(cov)) <= 1e-10 * max(float(np.trace(gram_tot)), 1e-12):
            cov = 0.5 * (gram_tot + gram_tot.T)
    else:
        cov = 0.5 * (gram_tot + gram_tot.T)
    evals, evecs = np.linalg.eigh(cov)
    ord_e = np.argsort(evals)[::-1]
    evals = evals[ord_e]
    evecs = evecs[:, ord_e]
    if float(evals[0]) <= 1e-12:
        return np.empty((r, 0), dtype=np.float64)
    n_ax = min(max_axes, r, int(np.sum(evals > 1e-8 * float(evals[0]))))
    return evecs[:, :max(n_ax, 1)]


def _kth_donor_positions(d_sorted: np.ndarray, D: int, k_req: int, from_right: bool = False) -> np.ndarray:
    """Return index of the k_req-th occurrence of each donor in d_sorted (or -1 if < k_req cells)."""
    n = len(d_sorted)
    arr = d_sorted[::-1] if from_right else d_sorted
    if k_req <= 1:
        pos = np.full(D, -1, dtype=np.int64)
        pos[arr[::-1]] = np.arange(n - 1, -1, -1, dtype=np.int64)
    else:
        pos = np.full(D, -1, dtype=np.int64)
        cnts = np.bincount(arr, minlength=D)
        ok_d = np.where(cnts >= k_req)[0]
        if len(ok_d) > 0:
            order = np.argsort(arr, kind="mergesort")
            starts = np.searchsorted(arr[order], ok_d, side="left")
            pos[ok_d] = order[starts + (k_req - 1)]
    if from_right:
        valid = pos >= 0
        pos[valid] = (n - 1) - pos[valid]
    return pos


def _feasible_cut_interval(
    d_sorted: np.ndarray, D: int, X: np.ndarray, min_child_cells: int,
    p0: int | None = None, min_per_donor: int = 1,
) -> tuple[int, int]:
    """Exact monotone [lo, hi] cutpoint interval where both d_sorted[:c] and d_sorted[c:] are identifiable."""
    n = len(d_sorted)
    p = X.shape[1]
    if n < 2 * min_child_cells:
        return 1, 0
    first = _kth_donor_positions(d_sorted, D, min_per_donor, from_right=False)
    pres_d = np.where(first >= 0)[0]
    if len(pres_d) <= p:
        return 1, 0
    ord_f = pres_d[np.argsort(first[pres_d])]
    mask_l = np.zeros(D, dtype=bool)
    lo = n + 1
    for cnt_d, dd in enumerate(ord_f, start=1):
        mask_l[dd] = True
        if cnt_d > p and _is_identifiable_donor_counts(mask_l, X, p0=p0):
            lo = int(first[dd]) + 1
            break
    lo = max(lo, min_child_cells)

    last = _kth_donor_positions(d_sorted, D, min_per_donor, from_right=True)
    pres_r = np.where(last >= 0)[0]
    if len(pres_r) <= p:
        return 1, 0
    ord_l = pres_r[np.argsort(last[pres_r])[::-1]]
    mask_r = np.zeros(D, dtype=bool)
    hi = -1
    for cnt_d, dd in enumerate(ord_l, start=1):
        mask_r[dd] = True
        if cnt_d > p and _is_identifiable_donor_counts(mask_r, X, p0=p0):
            hi = int(last[dd])
            break
    hi = min(hi, n - min_child_cells)
    return lo, hi


def _split_stratum_principal_axis(
    Z_sub: np.ndarray, d_sub: np.ndarray, D: int, X: np.ndarray,
    min_leaf_cells: int, min_split_cells: int, max_axes: int = 5, p0: int | None = None,
) -> np.ndarray | None:
    """Outlier-robust principal-axis feasible-interval exact 1D Ward/Otsu bisection.

    Strictly rotation- and cell-order-invariant (up to exact floating ties). Accepts cuts with
    min(n0, n1) >= min_split_cells, or sub-min_split_cells leaves (>= min_leaf_cells) when
    the two sides form clearly disjoint modes along the axis (Ashman's D >= 6.0).
    Returns int8 labels (0/1) or None if no feasible identifiable split exists.
    """
    n = Z_sub.shape[0]
    if n < 2 * min_leaf_cells:
        return None
    tf = min(0.01, 0.25 * float(min_leaf_cells) / float(n)) if n > 0 else 0.0
    axes = _trimmed_within_donor_axes(Z_sub, d_sub, D, max_axes=max_axes, trim_frac=tf)
    if axes.shape[1] == 0:
        return None

    best_score = -1.0
    best_labels = None
    for ax_i in range(axes.shape[1]):
        v = axes[:, ax_i]
        t = Z_sub @ v
        t_c = t - float(np.mean(t))
        # Rotation- & permutation-invariant sign canonicalization via third central moment
        skew = float(np.sum(t_c ** 3))
        if abs(skew) <= 1e-12 * max(float(np.sum(np.abs(t_c) ** 3)), 1.0):
            skew = float(np.sum(t_c ** 5))
        if skew < -1e-12:
            t_c = -t_c
        ord_t = np.argsort(t_c, kind="mergesort")
        t_s = t_c[ord_t]
        d_s = d_sub[ord_t]
        lo_std, hi_std = _feasible_cut_interval(d_s, D, X, min_split_cells, p0=p0, min_per_donor=1)
        lo_sm, hi_sm = _feasible_cut_interval(d_s, D, X, min_leaf_cells, p0=p0, min_per_donor=2)
        c_parts = []
        if lo_sm <= hi_sm:
            if lo_std <= hi_std:
                if lo_sm < lo_std:
                    c_parts.append(np.arange(lo_sm, lo_std, dtype=np.int64))
                c_parts.append(np.arange(lo_std, hi_std + 1, dtype=np.int64))
                if hi_sm > hi_std:
                    c_parts.append(np.arange(hi_std + 1, hi_sm + 1, dtype=np.int64))
            else:
                c_parts.append(np.arange(lo_sm, hi_sm + 1, dtype=np.int64))
        elif lo_std <= hi_std:
            c_parts.append(np.arange(lo_std, hi_std + 1, dtype=np.int64))
        if not c_parts:
            continue
        cs = np.concatenate(c_parts)
        valid_gap = (t_s[cs] - t_s[cs - 1]) > 1e-12 * max(float(t_s[-1] - t_s[0]), 1.0)
        if not np.any(valid_gap):
            continue
        cs_v = cs[valid_gap]
        n0_v = cs_v.astype(np.float64)
        n1_v = (n - cs_v).astype(np.float64)
        prefix = np.cumsum(t_s)
        s_l = prefix[cs_v - 1]
        s_r = -s_l  # since t_c is centered (prefix[-1] == 0)

        # Require Ashman's D >= 6.0 for sub-min_split_cells leaves (PR #2 disjoint-mode guard)
        small_cut = np.minimum(cs_v, n - cs_v) < min_split_cells
        if np.any(small_cut):
            prefix2 = np.cumsum(t_s * t_s)
            tot2 = float(prefix2[-1])
            s2_l = prefix2[cs_v - 1]
            s2_r = np.maximum(tot2 - s2_l, 0.0)
            m0 = s_l / n0_v
            m1 = s_r / n1_v
            v0 = np.maximum(s2_l / n0_v - m0 * m0, 0.0)
            v1 = np.maximum(s2_r / n1_v - m1 * m1, 0.0)
            ash_d = np.sqrt(2.0) * np.abs(m1 - m0) / np.maximum(np.sqrt(v0 + v1), 1e-12)
            ok_cut = (~small_cut) | (ash_d >= 6.0)
            if not np.any(ok_cut):
                continue
            cs_v = cs_v[ok_cut]
            n0_v = n0_v[ok_cut]
            n1_v = n1_v[ok_cut]
            s_l = s_l[ok_cut]
            s_r = s_r[ok_cut]

        scores = (s_l * s_l) / n0_v + (s_r * s_r) / n1_v
        sc_max = float(np.max(scores))
        tied = np.where(scores >= sc_max * (1.0 - 1e-12))[0]
        if len(tied) > 1:
            j_best = int(tied[np.argmin(np.abs(cs_v[tied].astype(np.float64) - 0.5 * n))])
        else:
            j_best = int(tied[0])
        sc_best = float(scores[j_best])
        if sc_best > best_score:
            best_score = sc_best
            c_cut = int(cs_v[j_best])
            lab = np.zeros(n, dtype=np.int8)
            lab[ord_t[c_cut:]] = 1
            best_labels = lab
    return best_labels


def build_pure_graph_manifold(Z: np.ndarray, donor_idx: np.ndarray, D: int, X: np.ndarray, max_strata: int = 128, p0: int | None = None):
    """Data-driven top-down identifiability-preserving Voronoi manifold partitioning!

    Splits strata recursively along principal local variance ONLY when BOTH children retain full
    donor design identifiability (rank(X[present]) == p and >= p+1 active donors with >= 2 cells
    per active donor on average), stopping automatically from design identifiability rather than
    an arbitrary hard K <= 36 ceiling or fixed 5-step Lloyd budget!
    """
    Z = np.asarray(Z, dtype=np.float64)
    N, r = Z.shape
    p = X.shape[1]

    if N < max(4, 2 * (p + 1)) or r == 0:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Streaming centering in float64 without extra full copies for huge N
    mean_z = np.zeros(r, dtype=np.float64)
    blk = 200_000
    for s in range(0, N, blk):
        mean_z += Z[s:min(N, s + blk)].sum(axis=0)
    mean_z /= float(N)

    # Top-down recursive identifiability-preserving splitting:
    # For N > 500k, run exact streaming chunked inertia/2-means on each active stratum (O(N * r * log K)!)
    # For N <= 500k, operate directly on index arrays (zero-copy views).
    # Minimum cells per child stratum to avoid tiny noisy 1-cell micro-splits while still capturing ~1% rare niches!
    # Separate minimum accepted leaf size from further-splitting eligibility so small identifiable
    # rare populations (e.g. ~1% niches with >= 2 cells/donor) are preserved as intact leaves.
    min_leaf_cells = max(2 * (p + 1), D * 2)
    min_split_cells = max(2 * (p + 1), D * 10, N // 200)

    # Maintain stratum assignments and a priority list of splittable strata sorted by total within-stratum variance
    strata = np.zeros(N, dtype=np.int64)
    K_cur = 1
    splittable = [True]
    # Compute initial inertia of stratum 0
    in0 = 0.0
    for s in range(0, N, blk):
        e = min(N, s + blk)
        dz = Z[s:e] - mean_z[None, :]
        in0 += float(np.sum(dz * dz))
    inertias = [in0]
    centroids = [mean_z.copy()]

    # Build streaming index slices cleanly (for large N <= 50M, argsort or direct mask on chunk)
    while K_cur < max_strata:
        # Pick splittable stratum with highest within-stratum variance
        best_k = -1
        best_in = -1.0
        for k_i in range(K_cur):
            if splittable[k_i] and inertias[k_i] > best_in:
                best_in = inertias[k_i]
                best_k = k_i
        if best_k < 0 or best_in <= 1e-10:
            break

        idx_k = np.where(strata == best_k)[0]
        n_k = len(idx_k)
        if n_k < 2 * min_leaf_cells:
            splittable[best_k] = False
            continue

        d_k = donor_idx[idx_k]
        if n_k > 1_000_000:
            # Streaming principal-axis + 1024-bin histogram feasible-interval cut (zero full Z_k copy!)
            step_t = max(1, n_k // 200_000)
            Z_fit = Z[idx_k[::step_t]] - mean_z[None, :]
            d_fit = d_k[::step_t]
            tf_s = min(0.01, 0.25 * float(min_leaf_cells) / float(n_k))
            axes = _trimmed_within_donor_axes(Z_fit, d_fit, D, max_axes=5, trim_frac=tf_s)
            lab_k = None
            best_sc = -1.0
            for ax_i in range(axes.shape[1]):
                v = axes[:, ax_i]
                t_fit = Z_fit @ v
                t_fit_c = t_fit - float(np.mean(t_fit))
                skew_fit = float(np.sum(t_fit_c ** 3))
                if abs(skew_fit) <= 1e-12 * max(float(np.sum(np.abs(t_fit_c) ** 3)), 1.0):
                    skew_fit = float(np.sum(t_fit_c ** 5))
                if skew_fit < -1e-12:
                    v = -v
                    t_fit = -t_fit
                    t_fit_c = -t_fit_c
                q_lo, q_hi = float(np.quantile(t_fit, 0.001)), float(np.quantile(t_fit, 0.999))
                if q_hi <= q_lo + 1e-12:
                    continue
                if abs(skew_fit) <= 1e-12:
                    q_sym = max(abs(q_lo), abs(q_hi))
                    q_lo, q_hi = -q_sym, q_sym
                n_bins = 1024
                edges = np.linspace(q_lo, q_hi, n_bins + 1)
                h_cnt = np.zeros(n_bins, dtype=np.int64)
                h_sum = np.zeros(n_bins, dtype=np.float64)
                h_sum2 = np.zeros(n_bins, dtype=np.float64)
                h_d = np.zeros((n_bins, D), dtype=np.int64)
                t_tot = 0.0
                for st in range(0, n_k, blk):
                    en = min(n_k, st + blk)
                    tb = (Z[idx_k[st:en]] - mean_z[None, :]) @ v
                    t_tot += float(np.sum(tb))
                    bi = np.clip(np.searchsorted(edges, tb, side="right") - 1, 0, n_bins - 1)
                    h_cnt += np.bincount(bi, minlength=n_bins)
                    h_sum += np.bincount(bi, weights=tb, minlength=n_bins)
                    h_sum2 += np.bincount(bi, weights=tb * tb, minlength=n_bins)
                    h_d += np.bincount(bi * D + d_k[st:en], minlength=n_bins * D).reshape(n_bins, D)
                t_mean = t_tot / float(n_k)
                h_sum_c = h_sum - h_cnt * t_mean
                h_sum2_c = np.maximum(h_sum2 - 2.0 * t_mean * h_sum + h_cnt * (t_mean * t_mean), 0.0)
                c_l = np.cumsum(h_cnt)
                s_l = np.cumsum(h_sum_c)
                s2_l = np.cumsum(h_sum2_c)
                s2_tot = float(s2_l[-1])
                d_l = np.cumsum(h_d, axis=0)
                d_tot = d_l[-1]
                best_b = -1
                for bb in range(n_bins - 1):
                    nl = int(c_l[bb]); nr = n_k - nl
                    if nl < min_leaf_cells or nr < min_leaf_cells:
                        continue
                    if min(nl, nr) < min_split_cells:
                        dc_sm = d_l[bb] if nl <= nr else (d_tot - d_l[bb])
                        if not _is_identifiable_donor_counts(dc_sm >= 2, X, p0=p0):
                            continue
                        m0 = float(s_l[bb]) / nl
                        m1 = -float(s_l[bb]) / nr
                        v0 = max(float(s2_l[bb]) / nl - m0 * m0, 0.0)
                        v1 = max(max(s2_tot - float(s2_l[bb]), 0.0) / nr - m1 * m1, 0.0)
                        if np.sqrt(2.0) * abs(m1 - m0) / max(np.sqrt(v0 + v1), 1e-12) < 6.0:
                            continue
                    if not (_is_identifiable_donor_counts(d_l[bb], X, p0=p0) and _is_identifiable_donor_counts(d_tot - d_l[bb], X, p0=p0)):
                        continue
                    sl = float(s_l[bb])
                    sc = (sl * sl) / nl + (sl * sl) / nr
                    if sc > best_sc * (1.0 + 1e-12) or (abs(sc - best_sc) <= 1e-12 * max(best_sc, 1.0) and best_b >= 0 and abs(nl - 0.5 * n_k) < abs(int(c_l[best_b]) - 0.5 * n_k)):
                        best_sc = max(best_sc, sc)
                        best_b = bb
                if best_b >= 0:
                    cut_val = float(edges[best_b + 1])
                    lab_k = np.empty(n_k, dtype=np.int8)
                    for st in range(0, n_k, blk):
                        en = min(n_k, st + blk)
                        tb = (Z[idx_k[st:en]] - mean_z[None, :]) @ v
                        lab_k[st:en] = (tb >= cut_val).astype(np.int8)
            if lab_k is None:
                splittable[best_k] = False
                continue
            n1 = int(np.sum(lab_k)); n0 = n_k - n1
            s0 = np.zeros(r, dtype=np.float64); s1 = np.zeros(r, dtype=np.float64)
            for st in range(0, n_k, blk):
                en = min(n_k, st + blk)
                zb = Z[idx_k[st:en]] - mean_z[None, :]
                m1 = (lab_k[st:en] == 1)
                if np.any(m1): s1 += zb[m1].sum(axis=0)
                if np.any(~m1): s0 += zb[~m1].sum(axis=0)
            c0 = s0 / max(n0, 1); c1 = s1 / max(n1, 1)
        else:
            Z_k = Z[idx_k] - mean_z[None, :]
            lab_k = _split_stratum_principal_axis(Z_k, d_k, D, X, min_leaf_cells, min_split_cells, max_axes=5, p0=p0)
            if lab_k is None:
                splittable[best_k] = False
                continue
            n1 = int(np.sum(lab_k))
            n0 = n_k - n1
            c0 = Z_k[lab_k == 0].mean(axis=0)
            c1 = Z_k[lab_k == 1].mean(axis=0)

        # Verify BOTH children preserve design identifiability & minimum leaf support!
        if n0 < min_leaf_cells or n1 < min_leaf_cells:
            splittable[best_k] = False
            continue
        if min(n0, n1) < min_split_cells:
            u_vec = c1 - c0
            u_norm = float(np.linalg.norm(u_vec))
            if u_norm <= 1e-12:
                splittable[best_k] = False
                continue
            u_dir = u_vec / u_norm
            m0 = float(np.dot(c0, u_dir))
            m1 = float(np.dot(c1, u_dir))
            if n_k > 1_000_000:
                ss0, ss1 = 0.0, 0.0
                for st in range(0, n_k, blk):
                    en = min(n_k, st + blk)
                    proj_b = (Z[idx_k[st:en]] - mean_z[None, :]) @ u_dir
                    m_b1 = (lab_k[st:en] == 1)
                    if np.any(~m_b1):
                        ss0 += float(np.sum((proj_b[~m_b1] - m0) ** 2))
                    if np.any(m_b1):
                        ss1 += float(np.sum((proj_b[m_b1] - m1) ** 2))
                v0, v1 = ss0 / float(n0), ss1 / float(n1)
            else:
                proj = Z_k @ u_dir
                v0 = float(np.var(proj[lab_k == 0]))
                v1 = float(np.var(proj[lab_k == 1]))
            if float(np.sqrt(2.0) * abs(m1 - m0) / max(np.sqrt(v0 + v1), 1e-12)) < 6.0:
                splittable[best_k] = False
                continue
        dc0 = np.bincount(d_k[lab_k == 0], minlength=D)
        dc1 = np.bincount(d_k[lab_k == 1], minlength=D)
        if not (_is_identifiable_donor_counts(dc0, X, p0=p0) and _is_identifiable_donor_counts(dc1, X, p0=p0)):
            splittable[best_k] = False
            continue
        if min(n0, n1) < min_split_cells:
            dc_sm = dc0 if n0 <= n1 else dc1
            if not _is_identifiable_donor_counts(dc_sm >= 2, X, p0=p0):
                splittable[best_k] = False
                continue

        # Accept split: child 0 keeps best_k, child 1 gets new id K_cur!
        new_id = K_cur
        strata[idx_k[lab_k == 1]] = new_id
        K_cur += 1
        centroids[best_k] = c0
        centroids.append(c1)

        # Exact child inertias
        in_c0, in_c1 = 0.0, 0.0
        for st in range(0, n_k, blk):
            en = min(n_k, st + blk)
            zb = Z[idx_k[st:en]] - mean_z[None, :]
            lb = lab_k[st:en]
            m1 = (lb == 1)
            if np.any(~m1):
                d0 = zb[~m1] - c0[None, :]
                in_c0 += float(np.sum(d0 * d0))
            if np.any(m1):
                d1 = zb[m1] - c1[None, :]
                in_c1 += float(np.sum(d1 * d1))
        inertias[best_k] = in_c0
        inertias.append(in_c1)
        splittable[best_k] = (n0 >= 2 * min_leaf_cells)
        splittable.append(n1 >= 2 * min_leaf_cells)

    K_tot = K_cur
    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Identifiability-preserving global Voronoi polish (reverts & stops if any iteration drops an identifiable stratum)
    L_pts = np.vstack(centroids)  # (K_tot, r) in centered coords
    for _ in range(8):
        L_norm2 = np.sum(L_pts ** 2, axis=1)
        sums = np.zeros((K_tot, r), dtype=np.float64)
        cnts = np.zeros(K_tot, dtype=np.int64)
        kd_cnt = np.zeros((K_tot, D), dtype=np.int64)
        strata_new = np.empty(N, dtype=np.int64)
        n_changed = 0
        for s in range(0, N, blk):
            e = min(N, s + blk)
            zb = Z[s:e] - mean_z[None, :]
            st_b = np.argmin(L_norm2[None, :] - 2.0 * (zb @ L_pts.T), axis=1)
            n_changed += int(np.sum(st_b != strata[s:e]))
            strata_new[s:e] = st_b
            np.add.at(sums, st_b, zb)
            cnts += np.bincount(st_b, minlength=K_tot)
            kd_cnt += np.bincount(st_b * D + donor_idx[s:e], minlength=K_tot * D).reshape(K_tot, D)
        all_ok = True
        for k_i in range(K_tot):
            if cnts[k_i] > 0 and not _is_identifiable_donor_counts(kd_cnt[k_i], X, p0=p0):
                all_ok = False
                break
        if not all_ok:
            break
        strata = strata_new
        non_empty = cnts > 0
        L_pts[non_empty] = sums[non_empty] / cnts[non_empty, None]
        if n_changed <= max(1, int(0.001 * N)):
            break

    # Compact out any empty strata cleanly
    non_empty_ids = np.where(np.bincount(strata, minlength=K_tot) > 0)[0]
    if len(non_empty_ids) < K_tot:
        remap = np.full(K_tot, -1, dtype=np.int64)
        remap[non_empty_ids] = np.arange(len(non_empty_ids), dtype=np.int64)
        strata = remap[strata]
        L_pts = L_pts[non_empty_ids]
        K_tot = len(non_empty_ids)

    # Rejoin small leaves (< min_split_cells) that were peeled off from different parent branches
    # of the same rare island and land as mutual nearest neighbors after Voronoi polish,
    # keeping genuinely disjoint rare populations separated (Ashman's D >= 6.0).
    cnt_final = np.bincount(strata, minlength=K_tot)
    while K_tot > 2:
        small = cnt_final < min_split_cells
        if int(np.sum(small)) < 2:
            break
        L_n2 = np.sum(L_pts ** 2, axis=1)
        d2_m = np.maximum(L_n2[:, None] + L_n2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
        np.fill_diagonal(d2_m, np.inf)
        nn = np.argmin(d2_m, axis=1)
        best_pair = None
        best_d2 = np.inf
        for i_s in np.where(small)[0]:
            j_s = int(nn[i_s])
            if j_s > i_s and small[j_s] and int(nn[j_s]) == i_s:
                _u = L_pts[j_s] - L_pts[i_s]
                _u = _u / max(float(np.linalg.norm(_u)), 1e-300)
                _pi = (Z[strata == i_s] - mean_z[None, :]) @ _u
                _pj = (Z[strata == j_s] - mean_z[None, :]) @ _u
                if float(np.sqrt(2.0) * abs(_pj.mean() - _pi.mean()) / max(np.sqrt(float(np.var(_pi)) + float(np.var(_pj))), 1e-12)) >= 6.0:
                    continue
                if float(d2_m[i_s, j_s]) < best_d2:
                    best_d2 = float(d2_m[i_s, j_s])
                    best_pair = (int(i_s), j_s)
        if best_pair is None:
            break
        i_m, j_m = best_pair
        c_tot = cnt_final[i_m] + cnt_final[j_m]
        L_pts[i_m] = (cnt_final[i_m] * L_pts[i_m] + cnt_final[j_m] * L_pts[j_m]) / float(c_tot)
        strata[strata == j_m] = i_m
        keep_m = np.ones(K_tot, dtype=bool)
        keep_m[j_m] = False
        remap_m = np.full(K_tot, -1, dtype=np.int64)
        remap_m[keep_m] = np.arange(K_tot - 1, dtype=np.int64)
        strata = remap_m[strata]
        L_pts = L_pts[keep_m]
        cnt_final = np.bincount(strata, minlength=K_tot - 1)
        K_tot -= 1

    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "k_eff": 1,
        }

    # Sparse symmetric k_lm-NN alpha=1 Laplace-Beltrami operator on the K_tot Voronoi centroids
    L_norm2 = np.sum(L_pts ** 2, axis=1)
    k_lm = min(max(4, int(np.ceil(np.log2(max(K_tot, 4))))), K_tot - 1)
    d2_lm = np.maximum(L_norm2[:, None] + L_norm2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
    d_lm = np.sqrt(d2_lm)
    idx_sort = np.argsort(d_lm, axis=1)
    sig_lm = np.maximum(d_lm[np.arange(K_tot), idx_sort[:, max(k_lm // 2, 1)]], 1e-8)
    K_raw = np.zeros((K_tot, K_tot), dtype=np.float64)
    for ii in range(K_tot):
        nbrs = idx_sort[ii, 1:k_lm + 1]
        K_raw[ii, nbrs] = np.exp(-0.5 * d2_lm[ii, nbrs] / (sig_lm[ii] * sig_lm[nbrs]))
    Kc = 0.5 * (K_raw + K_raw.T)
    Kc[Kc < 1e-3] = 0.0
    np.fill_diagonal(Kc, 1.0)
    q_lm = np.maximum(Kc.sum(axis=1), 1e-12)
    Kc = Kc / np.outer(q_lm, q_lm)

    n_comp, comp_lm = sp.csgraph.connected_components(sp.csr_matrix(Kc), directed=False)
    return {
        "strata": strata,
        "K_strata": K_tot,
        "K_coarse_full": Kc,
        "n_comp": int(n_comp),
        "comp_labels": comp_lm[strata],
        "k_eff": int(k_lm),
    }


def classify_identifiable_strata(L_kd: np.ndarray, X: np.ndarray):
    """Identify micro-strata with full-rank donor design support vs DA-only strata (rank-only, so user-supplied discrete strata with a single donor in one arm are retained)."""
    K = L_kd.shape[0]
    p = X.shape[1]
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    for k in range(K):
        present = L_kd[k] > 0
        n_pres = int(np.sum(present))
        if n_pres == 0:
            continue
        from .math_core import _colnorm_matrix_rank
        if n_pres <= p or _colnorm_matrix_rank(X[present]) < p:
            da_only_strata[k] = True
        else:
            valid_strata[k] = True
    return valid_strata, da_only_strata


def combine_weighted_simes(p_mg: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Exact PRDS-guaranteed Weighted Simes combination across M tests."""
    M, G = p_mg.shape
    if M == 1:
        return np.clip(p_mg[0].copy(), 0.0, 1.0)
    if weights is None:
        w = np.full(M, 1.0 / M, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
    order = np.argsort(p_mg, axis=0)
    p_srt = np.take_along_axis(p_mg, order, axis=0)
    w_cum = np.cumsum(w[order], axis=0)
    return np.clip(np.min(p_srt / np.maximum(w_cum, 1e-12), axis=0), 0.0, 1.0)


def _diffuse_stratum_fields(
    stratum_vals: np.ndarray,
    valid_strata: np.ndarray | None,
    K_coarse: np.ndarray | None = None,
    n_smooth: int = 2,
) -> np.ndarray:
    """NaN-safe Laplace-Beltrami stratum-graph diffusion over supported strata.

    Zeroes out unsupported or non-finite source entries before matrix multiplication so IEEE-754
    `NaN * 0` never contaminates valid strata, then restores unsupported destination strata to `NaN`.
    """
    vals = np.asarray(stratum_vals, dtype=np.float64)
    K = vals.shape[0]
    valid_b = np.ones(K, dtype=bool) if valid_strata is None else np.asarray(valid_strata, dtype=bool)
    fin_src = valid_b[:, None] & np.isfinite(vals)
    v = np.where(fin_src, vals, 0.0)
    if K_coarse is not None and n_smooth > 0:
        Kc_v = K_coarse * valid_b[None, :].astype(np.float64)
        dc = Kc_v.sum(axis=1)
        inv_dc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)
        Pc = inv_dc[:, None] * Kc_v
        for _ in range(n_smooth):
            v = Pc @ v
    if not np.all(valid_b):
        v[~valid_b] = np.nan
    return v


def interpolate_cell_isoclines(
    stratum_vals: np.ndarray,
    strata: np.ndarray,
    valid_strata: np.ndarray | None,
    K_coarse: np.ndarray | None = None,
    n_smooth: int = 2,
) -> np.ndarray:
    """Laplace-Beltrami stratum-graph diffusion of per-stratum log2FC fields mapped to cells.

    Cells with negative strata codes (e.g. filtered all-zero cells with code -1) map to `NaN`.
    """
    v = _diffuse_stratum_fields(stratum_vals, valid_strata, K_coarse=K_coarse, n_smooth=n_smooth)
    K = v.shape[0]
    st = np.asarray(strata, dtype=np.int64)
    out = np.full((len(st), v.shape[1]), np.nan, dtype=np.float64)
    ok = (st >= 0) & (st < K)
    if np.any(ok):
        out[ok] = v[st[ok]]
    return out
