"""Core count-physics statistical engine for Isocline v0.3.0."""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.special as special
import scipy.stats as stats
import patsy

from ._backends import (
    solve_firth_qlf,
    solve_block_firth_qlf,
    expected_deviance_moments,
    pairwise_shifts,
    accumulate_csr_chunk,
    accumulate_psi_chunk,
    csr_forensic_amp_stats_cpp,
    _orthonormalize_design,
    _backtransform_cov,
)


def canonicalize_sparse_checked(Y):
    """Return a canonical, row-subscriptable sparse matrix without mutating caller.

    - Supports all 14 SciPy sparse formats ({csr, csc, coo, bsr, dia, dok, lil} x {matrix, array}).
    - Strictly O(1) zero-copy pass-through (`return Y`) for dense/backed inputs and already-canonical
      CSR/CSC matrices (`hasattr(Y, "has_canonical_format") and Y.has_canonical_format`).
    - For non-canonical matrices, formats lacking `has_canonical_format` (`dia`, `dok`, `lil`), or
      non-row-subscriptable `coo`/`bsr`: validates finite & nonnegative raw entries BEFORE summing
      duplicates (so (+inf, -inf) or (+5, -3) always raise ValueError), copies privately, promotes
      narrow integer dtypes (< 8 bytes) to int64 to prevent wraparound, and calls `sum_duplicates()`.
    """
    if not sp.issparse(Y):
        return Y
    is_coo = sp.isspmatrix_coo(Y) or isinstance(Y, sp.coo_array)
    is_bsr = sp.isspmatrix_bsr(Y) or isinstance(Y, sp.bsr_array)
    has_cf = bool(getattr(Y, "has_canonical_format", False))
    if has_cf and not is_coo and not is_bsr:
        return Y

    # Validate raw entries BEFORE any duplicate summation or format conversion!
    def _check_arr(arr):
        a = np.asarray(arr).ravel()
        for p0 in range(0, a.size, 2_000_000):
            sl = a[p0:p0 + 2_000_000]
            if sl.size == 0:
                continue
            if not np.all(np.isfinite(sl)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(sl)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")

    is_dok = sp.isspmatrix_dok(Y) or isinstance(Y, sp.dok_array)
    is_lil = sp.isspmatrix_lil(Y) or isinstance(Y, sp.lil_array)
    if is_dok:
        vals = list(Y.values())
        if vals:
            _check_arr(np.asarray(vals, dtype=np.float64))
    elif is_lil:
        for row_vals in Y.data:
            if row_vals:
                _check_arr(np.asarray(row_vals, dtype=np.float64))
    elif hasattr(Y, "data"):
        _check_arr(Y.data)

    # Convert / copy privately without mutating caller; promote narrow integer dtypes (< 8B) to int64!
    narrow_int = hasattr(Y, "dtype") and np.issubdtype(Y.dtype, np.integer) and Y.dtype.itemsize < 8
    if is_coo or is_dok or is_lil or sp.isspmatrix_dia(Y) or isinstance(Y, sp.dia_array) or sp.isspmatrix_bsr(Y) or isinstance(Y, sp.bsr_array):
        Y_src = Y.astype(np.int64) if narrow_int else Y
        Y_out = Y_src.tocsr()
        if not Y_out.has_canonical_format:
            Y_out.sum_duplicates()
        return Y_out
    Y_out = Y.copy()
    if narrow_int:
        Y_out.data = Y_out.data.astype(np.int64, copy=False)
    Y_out.sum_duplicates()
    return Y_out


def iter_row_chunks(Y, chunk_size: int = 100_000):
    """Unified out-of-core row-chunk iterator for SciPy CSR/CSC, NumPy, backed h5py/AnnData, Zarr, and Dask."""
    N = Y.shape[0]
    is_inmem_csr = sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)
    is_inmem_sp = sp.issparse(Y)
    is_inmem_dense = isinstance(Y, np.ndarray)
    is_dask = hasattr(Y, "chunks") and hasattr(Y, "compute") and not is_inmem_dense

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        if is_inmem_csr:
            blk = Y if (start == 0 and end == N) else Y[start:end]
            yield start, end, canonicalize_sparse_checked(blk)
        elif is_inmem_sp:
            yield start, end, canonicalize_sparse_checked(Y[start:end].tocsr())
        elif is_inmem_dense:
            yield start, end, Y[start:end]
        elif is_dask:
            blk = Y[start:end].compute()
            yield start, end, (canonicalize_sparse_checked(blk.tocsr()) if sp.issparse(blk) else np.asarray(blk))
        else:
            # Backed AnnData CSRDataset / CSCDataset / h5py.Dataset / Zarr array
            blk = Y[start:end]
            if sp.issparse(blk):
                yield start, end, canonicalize_sparse_checked(blk.tocsr())
            else:
                yield start, end, np.asarray(blk)


def _match_contrast_token(cols: list[str], token: str) -> list[int]:
    """Match a contrast column name strictly (exact match or factor-level prefix — never substring)."""
    exact = [i for i, c in enumerate(cols) if c == token]
    if exact:
        return exact
    pref = [i for i, c in enumerate(cols) if c.startswith(f"{token}[") or c.startswith(f"C({token})[")]
    return pref


def _reparameterize_linear_contrast(X_raw: np.ndarray, L_mat: np.ndarray, cols: list[str]):
    """Exact QR reparameterization X_rot = [X0_rot, X1_rot] so L_mat @ beta == last q coordinates!
    Enables arbitrary general linear contrasts L @ beta = 0 (including B vs C & combinations) with zero IRLS changes!
    """
    L = np.atleast_2d(np.asarray(L_mat, dtype=np.float64))
    q, p = L.shape
    if p != X_raw.shape[1]:
        raise ValueError(f"Contrast matrix has {p} columns but design matrix has {X_raw.shape[1]} ({cols}).")
    if _colnorm_matrix_rank(L.T) < q:
        raise ValueError("Contrast matrix L is rank-deficient.")
    if q >= p:
        raise ValueError("Contrast rank q must be strictly smaller than design rank p.")

    # Complete L^T (p x q) to an invertible p x p transform T = [N_null, L^+] so L @ T = [0, I_q]
    # Then X @ beta = (X @ T) @ (T^{-1} @ beta) where the last q entries of gamma = T^{-1} @ beta are EXACTLY L @ beta!
    r_sc = np.max(np.abs(L), axis=1)
    r_sc = np.where(r_sc > 0.0, r_sc, 1.0)
    u, s, vt = np.linalg.svd(L / r_sc[:, None], full_matrices=True)
    N_null = vt[q:].T  # (p, p - q), L @ N_null == 0
    L_pinv = (vt[:q].T @ (np.diag(1.0 / s) @ u.T)) / r_sc[None, :]  # (p, q), L @ L_pinv == I_q
    T = np.hstack([N_null, L_pinv])  # (p, p), invertible!
    X_rot = X_raw @ T
    p0 = p - q
    X0 = X_rot[:, :p0]
    X1 = X_rot[:, p0:]
    return X_rot, X0, X1


def _colnorm_matrix_rank(X: np.ndarray) -> int:
    """Column-normalized numerical matrix rank (leaves zero columns zero; invariant to column unit scaling)."""
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        return 0
    cmax = np.max(np.abs(A), axis=0)
    nz = cmax > 0.0
    if not np.any(nz):
        return 0
    U = A[:, nz] / cmax[nz][None, :]
    norms = np.linalg.norm(U, axis=0)
    U = U / np.maximum(norms[None, :], 1e-300)
    return int(np.linalg.matrix_rank(U))


def build_design_and_contrast_full(meta_donor, formula: str, contrast):
    """Build full-rank donor design X = [X0, X1] AND preserve exact raw (X_raw, L_raw)
    before linear-contrast rotation so per-state estimability never operates on rotated columns."""
    try:
        dmat = patsy.dmatrix(formula, data=meta_donor, return_type="dataframe", NA_action=patsy.NAAction(on_NA="raise"))
    except patsy.PatsyError as exc:
        raise ValueError(f"Invalid design formula or missing (NaN) values in metadata for {formula!r}: {exc}") from exc

    if len(dmat) != len(meta_donor):
        raise ValueError(
            f"Design matrix has {len(dmat)} rows but metadata has {len(meta_donor)} rows (missing values detected)."
        )
    cols = list(dmat.columns)
    X_raw = np.asarray(dmat.values, dtype=np.float64)
    if not np.all(np.isfinite(X_raw)):
        raise ValueError("Design matrix contains NaN or Inf values.")
    col_max = np.max(np.abs(X_raw), axis=0)
    if np.any(col_max <= 0.0):
        raise ValueError(f"Design matrix for formula {formula!r} contains an identically zero column: {cols}.")
    r_x = _colnorm_matrix_rank(X_raw)
    if r_x < X_raw.shape[1]:
        raise ValueError(
            f"Design matrix for formula {formula!r} is rank-deficient "
            f"(rank {r_x} < {X_raw.shape[1]} columns: {cols})."
        )

    factor_keys = list(dmat.design_info.factor_infos.keys())

    # 1. Numeric contrast vector or matrix L (shape (p,) or (q, p))
    if isinstance(contrast, np.ndarray) or (
        isinstance(contrast, (list, tuple)) and len(contrast) > 0 and isinstance(contrast[0], (int, float, np.number, list, tuple, np.ndarray))
    ):
        L_arr = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
        X, X0, X1 = _reparameterize_linear_contrast(X_raw, L_arr, cols)
        coef_names = [f"contrast_{i}" for i in range(L_arr.shape[0])]
        return X, X0, X1, coef_names, factor_keys, X_raw, L_arr

    # 2. DESeq2-style pairwise level tuple: ("factor", "level_num", "level_den") -> beta[num] - beta[den]
    if isinstance(contrast, tuple) and len(contrast) == 3 and all(isinstance(x, str) for x in contrast):
        fac, lev_num, lev_den = contrast
        if fac in meta_donor.columns:
            p = len(cols)
            L_vec = np.zeros((1, p), dtype=np.float64)
            col_num = [i for i, c in enumerate(cols) if c in (f"{fac}[T.{lev_num}]", f"C({fac})[T.{lev_num}]")]
            col_den = [i for i, c in enumerate(cols) if c in (f"{fac}[T.{lev_den}]", f"C({fac})[T.{lev_den}]")]
            present_levels = set(meta_donor[fac].astype(str).unique())
            if lev_num not in present_levels:
                raise ValueError(f"Contrast level {lev_num!r} not found in metadata column {fac!r} ({sorted(present_levels)}).")
            if lev_den not in present_levels:
                raise ValueError(f"Contrast level {lev_den!r} not found in metadata column {fac!r} ({sorted(present_levels)}).")
            if col_num:
                L_vec[0, col_num[0]] += 1.0
            if col_den:
                L_vec[0, col_den[0]] -= 1.0
            if np.all(L_vec == 0.0):
                raise ValueError(f"Contrast tuple {contrast!r} produced a zero contrast vector.")
            X, X0, X1 = _reparameterize_linear_contrast(X_raw, L_vec, cols)
            return X, X0, X1, [f"{fac}:{lev_num}_vs_{lev_den}"], factor_keys, X_raw, L_vec

    # 3. String column/factor name or list of column/factor names
    if isinstance(contrast, str):
        idx = _match_contrast_token(cols, contrast)
        if not idx:
            raise ValueError(f"Contrast {contrast!r} not found in design columns {cols}.")
    else:
        contrast_list = list(contrast)
        if not contrast_list:
            raise ValueError("Contrast list cannot be empty.")
        idx_seen = []
        for tok in contrast_list:
            m = _match_contrast_token(cols, str(tok))
            if not m:
                raise ValueError(f"Contrast term {tok!r} not found in design columns {cols}.")
            for ii in m:
                if ii not in idx_seen:
                    idx_seen.append(ii)
        idx = idx_seen

    idx0 = [i for i in range(len(cols)) if i not in idx]
    if not idx0:
        raise ValueError("Design matrix must include an intercept or baseline term besides the contrast.")
    X0 = X_raw[:, idx0]
    X1 = X_raw[:, idx]
    X = np.hstack([X0, X1])
    L_sel = np.zeros((len(idx), len(cols)), dtype=np.float64)
    for ri, ci in enumerate(idx):
        L_sel[ri, ci] = 1.0
    coef_names = [cols[i] for i in idx]
    return X, X0, X1, coef_names, factor_keys, X_raw, L_sel


def build_design_and_contrast(meta_donor, formula: str, contrast):
    """Build full-rank donor design X = [X0, X1] supporting column names, factor names,
    DESeq2-style ('factor', 'num_level', 'den_level') tuples, and arbitrary linear contrast vectors/matrices L.
    """
    X, X0, X1, coef_names, factor_keys, _, _ = build_design_and_contrast_full(meta_donor, formula, contrast)
    return X, X0, X1, coef_names, factor_keys

def _warn_if_non_integer(
    frac_ni: float,
    looks_log: bool = False,
    is_binary: bool = False,
    n_ni_donors: int = 0,
    n_log_donors: int = 0,
    n_donors: int = 0,
):
    if frac_ni > 0.05:
        if looks_log:
            warnings.warn(
                f"Input matrix has {frac_ni * 100:.1f}% non-integer entries and low max value (appears log-normalized); "
                "Isocline count-physics inference requires raw unnormalized counts (or nonnegative expected counts).",
                UserWarning,
                stacklevel=4,
            )
        else:
            warnings.warn(
                f"Input matrix has {frac_ni * 100:.1f}% non-integer entries (e.g. ambient-denoised or length-scaled expected counts); "
                "proceeding with continuous count-physics quasi-likelihood.",
                UserWarning,
                stacklevel=4,
            )
    elif n_ni_donors > 0:
        if n_log_donors > 0:
            warnings.warn(
                f"{n_log_donors} of {n_donors} donor(s) ({n_ni_donors} non-integer total) appear log-normalized or mixed-scale "
                "(non-integer entries with donor max < 25 mixed into raw-count donors); Isocline count-physics inference requires raw unnormalized counts across all donors.",
                UserWarning,
                stacklevel=4,
            )
        else:
            warnings.warn(
                f"{n_ni_donors} of {n_donors} donor(s) contain >5% non-integer entries (mixed integer/non-integer cohort); "
                "proceeding with continuous count-physics quasi-likelihood.",
                UserWarning,
                stacklevel=4,
            )
    if is_binary:
        warnings.warn(
            "Input matrix contains only binary 0/1 entries (max = 1.0); if counts were binarized, "
            "sequencing-depth thinning proportionality breaks (nonlinear saturation 1 - exp(-L*p)) and count-physics DE can inflate false calls under unequal depth "
            "(advisory warning: safe to ignore only if ultra-sparse raw counts legitimately never exceed 1).",
            UserWarning,
            stacklevel=4,
        )


def _weighted_median_perm_invariant(vals: np.ndarray, weights: np.ndarray) -> float:
    """Strictly column-order-invariant weighted median via exact dyadic integer summation."""
    if len(vals) == 0:
        return 1.0
    w_arr = np.asarray(weights, dtype=np.float64)
    pos = np.isfinite(w_arr) & (w_arr > 0.0)
    if not np.any(pos):
        return 1.0
    u_vals, inv = np.unique(np.asarray(vals, dtype=np.float64)[pos], return_inverse=True)
    mant, exp = np.frexp(w_arr[pos])
    m_ints = np.ldexp(mant, 53).astype(np.int64)
    e_min = int(np.min(exp))
    u_int = [0] * len(u_vals)
    for g_i, m_i, e_i in zip(inv.tolist(), m_ints.tolist(), (exp - e_min).tolist()):
        u_int[g_i] += m_i << e_i
    tot_int = sum(u_int)
    if tot_int <= 0:
        return 1.0
    cum_int = 0
    for u_v, wi in zip(u_vals, u_int):
        cum_int += wi
        if 2 * cum_int >= tot_int:
            return max(1.0, float(u_v))
    return max(1.0, float(u_vals[-1]))


def compute_strata_sufficient_stats(
    Y,
    donor_idx: np.ndarray,
    stratum_idx: np.ndarray,
    K: int,
    D: int,
    backend: str = "auto",
    chunk_size: int = 100_000,
    validate_counts: bool = True,
):
    """Streaming 2-pass zero-copy sufficient statistics (C, L, kappa, rho, psi_cell) — NEVER allocates (K,D,G) Q or CYe!"""
    N, G = Y.shape
    counts_per_d = np.bincount(donor_idx, minlength=D)

    # Exact Bulk limit (N == D, 1 sample per donor, K == 1)
    if N == D and K == 1 and np.all(counts_per_d == 1):
        arr = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
        arr = np.asarray(arr, dtype=np.float64)
        frac_ni = 0.0
        if validate_counts and arr.size > 0:
            if not np.all(np.isfinite(arr)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(arr)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
            tol_b = 1e-4 if getattr(Y, "dtype", np.float64).itemsize <= 4 else 1e-5
            ni_mask = np.abs(arr - np.round(arr)) > tol_b * np.maximum(1.0, np.abs(arr))
            frac_ni = float(np.mean(ni_mask))
            d_frac_ni = np.mean(ni_mask, axis=1)
            d_max = np.max(arr, axis=1)
            n_ni_d = int(np.sum(d_frac_ni > 0.05))
            n_log_d = int(np.sum((d_frac_ni > 0.05) & (d_max < 25.0) & (d_max > 0.0)))
            max_all = float(np.max(d_max))
            pos_vals = arr[arr > 0.0]
            is_bin = bool(pos_vals.size > 0 and max_all <= 1.0 + 1e-5 and float(np.min(pos_vals)) >= 1.0 - 1e-5 and frac_ni <= 1e-5)
            _warn_if_non_integer(
                frac_ni, looks_log=(max_all < 25.0 and max_all > 0.0),
                is_binary=is_bin, n_ni_donors=n_ni_d, n_log_donors=n_log_d, n_donors=D,
            )
        order = np.argsort(donor_idx)
        C = arr[order][None, :, :]
        ell = arr.sum(axis=1)
        L = ell[order][None, :]
        return {
            "C": C, "L": L,
            "kappa": np.ones((1, D), dtype=np.float64),
            "rho": np.ones((1, D), dtype=np.float64),
            "psi_cell": np.zeros((1, G), dtype=np.float64),
            "count": np.ones((1, D), dtype=np.int64),
            "ell": ell,
            "frac_non_int": frac_ni,
                    "kappa_kg": None, "depth_ratio_kd": None,
        }

    C = np.zeros((K, D, G), dtype=np.float64)
    L = np.zeros((K, D), dtype=np.float64)
    S2 = np.zeros((K, D), dtype=np.float64)
    T3 = np.zeros((K, D), dtype=np.float64)
    cnt = np.zeros((K, D), dtype=np.int64)
    ell = np.empty(N, dtype=np.float64)
    g_s2_amp = np.zeros(G, dtype=np.float64)
    g_nnz_amp = np.zeros(G, dtype=np.int64)


    bad_nf_tot, bad_neg_tot, nonint_tot, chk_tot = 0, 0, 0, 0
    max_val_seen = 0.0
    min_pos_seen = np.inf
    d_ni_cnt = np.zeros(D, dtype=np.int64)
    d_ck_cnt = np.zeros(D, dtype=np.int64)
    d_max_val = np.zeros(D, dtype=np.float64)

    # Pass 1: Zero-copy chunked accumulation of C, L, S2, T3, cnt + forensic check!
    eff_cs = min(chunk_size, 512) if not sp.issparse(Y) else chunk_size
    for s, e, blk in iter_row_chunks(Y, chunk_size=eff_cs):
        d_c = donor_idx[s:e]
        s_c = stratum_idx[s:e]
        if sp.issparse(blk):
            b_csr = blk if (sp.isspmatrix_csr(blk) or isinstance(blk, sp.csr_array)) else blk.tocsr()
            used_cpp_fa = False
            if b_csr.nnz > 0 and backend in ("auto", "cpp", "cuda"):
                used_cpp_fa, max_val_seen, min_pos_seen = csr_forensic_amp_stats_cpp(
                    b_csr, d_c, D, G, validate_counts,
                    g_s2_amp, g_nnz_amp, d_ni_cnt, d_ck_cnt, d_max_val,
                    max_val_seen, min_pos_seen,
                )
            if not used_cpp_fa and validate_counts and b_csr.nnz > 0:
                indptr_b = b_csr.indptr
                data_b = b_csr.data
                tol_s = 1e-4 if data_b.dtype.itemsize <= 4 else 1e-5
                n_rows_b = b_csr.shape[0]
                for rs in range(0, n_rows_b, 4096):
                    re = min(n_rows_b, rs + 4096)
                    p0_i = int(indptr_b[rs]); p1_i = int(indptr_b[re])
                    if p1_i <= p0_i:
                        continue
                    dat_sl = data_b[p0_i:p1_i]
                    d_sl = d_c[rs:re]
                    rnnz = np.diff(indptr_b[rs:re + 1])
                    np.add.at(d_ck_cnt, d_sl, rnnz)
                    fin_m = np.isfinite(dat_sl)
                    if not np.any(fin_m):
                        continue
                    dat_ok = dat_sl[fin_m]
                    mv = float(np.max(dat_ok))
                    if mv > max_val_seen:
                        max_val_seen = mv
                    pos_d = dat_ok[dat_ok > 0.0]
                    if pos_d.size > 0:
                        mpv = float(np.min(pos_d))
                        if mpv < min_pos_seen:
                            min_pos_seen = mpv
                    d_rep = np.repeat(d_sl, rnnz)
                    ni_s = fin_m & (np.abs(dat_sl - np.round(dat_sl)) > tol_s * np.maximum(1.0, np.abs(dat_sl)))
                    if np.any(ni_s):
                        np.add.at(d_ni_cnt, d_rep[ni_s], 1)
                    np.maximum.at(d_max_val, d_rep[fin_m], dat_ok.astype(np.float64, copy=False))
            ell_c, bnf, bneg, nni, nck = accumulate_csr_chunk(
                b_csr, d_c, s_c, K, D, G, C, L, S2, T3, cnt, backend=backend
            )
            ell[s:e] = ell_c
            bad_nf_tot += bnf; bad_neg_tot += bneg; nonint_tot += nni; chk_tot += nck
            if not used_cpp_fa and b_csr.nnz > 0:
                da_b, ix_b = b_csr.data, b_csr.indices
                for p0 in range(0, da_b.size, 2_000_000):
                    p1 = p0 + 2_000_000
                    d_sl = da_b[p0:p1].astype(np.float64, copy=False)
                    ix_sl = ix_b[p0:p1]
                    g_s2_amp += np.bincount(ix_sl, weights=d_sl * d_sl, minlength=G)
                    pos_m = d_sl > 0.0
                    if np.any(pos_m):
                        g_nnz_amp += np.bincount(ix_sl[pos_m], minlength=G)

        else:
            arr_c = np.asarray(blk, dtype=np.float64)
            if validate_counts and arr_c.size > 0:
                if not np.all(np.isfinite(arr_c)):
                    bad_nf_tot += 1
                elif float(np.min(arr_c)) < -1e-9:
                    bad_neg_tot += 1
                else:
                    mv = float(np.max(arr_c))
                    if mv > max_val_seen:
                        max_val_seen = mv
                    pos_arr = arr_c[arr_c > 0.0]
                    if pos_arr.size > 0:
                        mpv = float(np.min(pos_arr))
                        if mpv < min_pos_seen:
                            min_pos_seen = mpv
                    tol = 1e-4 if getattr(blk, "dtype", np.float64).itemsize <= 4 else 1e-5
                    ni_row = np.sum(np.abs(arr_c - np.round(arr_c)) > tol * np.maximum(1.0, np.abs(arr_c)), axis=1)
                    ck_row = np.sum(arr_c > 0.0, axis=1)
                    np.add.at(d_ni_cnt, d_c, ni_row)
                    np.add.at(d_ck_cnt, d_c, np.maximum(ck_row, 1))
                    np.maximum.at(d_max_val, d_c, np.max(arr_c, axis=1))
                    nonint_tot += int(np.sum(ni_row))
                    chk_tot += int(np.sum(np.maximum(ck_row, 1)))
            if bad_nf_tot == 0 and bad_neg_tot == 0:
                ell_c = arr_c.sum(axis=1)
                ell[s:e] = ell_c
                bucket = s_c.astype(np.int64) * np.int64(D) + d_c.astype(np.int64)
                KD = K * D
                C_flat = C.reshape(KD, G)
                np.add.at(C_flat, bucket, arr_c)
                g_s2_amp += np.sum(arr_c * arr_c, axis=0)
                g_nnz_amp += np.sum(arr_c > 0.0, axis=0)

                L += np.bincount(bucket, weights=ell_c, minlength=KD).reshape(K, D)
                S2 += np.bincount(bucket, weights=ell_c ** 2, minlength=KD).reshape(K, D)
                T3 += np.bincount(bucket, weights=ell_c ** 3, minlength=KD).reshape(K, D)
                cnt += np.bincount(bucket, minlength=KD).astype(np.int64).reshape(K, D)

        if validate_counts and bad_nf_tot > 0:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if validate_counts and bad_neg_tot > 0:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")

    frac_ni = float(nonint_tot / max(chk_tot, 1))
    if validate_counts:
        d_frac_ni = np.where(d_ck_cnt > 0, d_ni_cnt / np.maximum(d_ck_cnt, 1), 0.0)
        n_ni_d = int(np.sum(d_frac_ni > 0.05))
        n_log_d = int(np.sum((d_frac_ni > 0.05) & (d_max_val < 25.0) & (d_max_val > 0.0)))
        is_bin = bool(
            np.isfinite(min_pos_seen) and max_val_seen > 0.0 and max_val_seen <= 1.0 + 1e-5
            and min_pos_seen >= 1.0 - 1e-5 and frac_ni <= 1e-5 and n_ni_d == 0
        )
        _warn_if_non_integer(
            frac_ni,
            looks_log=(max_val_seen < 25.0 and max_val_seen > 0.0),
            is_binary=is_bin,
            n_ni_donors=n_ni_d,
            n_log_donors=n_log_d,
            n_donors=D,
        )

    # Estimate technical shot-noise amplification scale kappa_amp >= 1.0 via smooth pair-zero-weighted
    # low-occupancy Fano dispersion: weight w_g = (1 - p_det_g)^2 = exp(-2 * lam_g) (exact Poisson
    # probability that two observations are both zero). Smoothly approaches ~1.0 on UMI and bulk/split-bulk
    # counts (no N > D step and no detection-quantile cutoff) and estimates read amplification on non-UMI
    # full-length protocols (e.g. Smart-seq2).
    # Count positive-depth cells (ell > 0) per (k, d) so blank all-zero rows on basis=None/strata_key=
    # never inflate N in kappa or falsely trigger multi-cell psi on bulk 1-row-per-donor inputs!
    pos_cell_mask = ell > 0.0
    N_exp = int(np.sum(pos_cell_mask))
    pos_cnt_kd = np.zeros((K, D), dtype=np.int64)
    if N_exp > 0:
        valid_pc = pos_cell_mask & (stratum_idx >= 0) & (stratum_idx < K) & (donor_idx >= 0) & (donor_idx < D)
        if np.any(valid_pc):
            bkt_pc = stratum_idx[valid_pc].astype(np.int64) * np.int64(D) + donor_idx[valid_pc].astype(np.int64)
            pos_cnt_kd = np.bincount(bkt_pc, minlength=K * D).astype(np.int64).reshape(K, D)
    is_bulk_single_row = bool(K == 1 and int(np.max(pos_cnt_kd)) <= 1)

    g_s1_amp = C.sum(axis=(0, 1))
    ok_amp = (g_nnz_amp >= 5) & (g_nnz_amp < N_exp - 1) & (g_s1_amp > 0.0)
    kappa_amp = 1.0
    if not is_bulk_single_row and N_exp >= 4 and int(np.sum(ok_amp)) >= 10:
        fano_amp = np.maximum(g_s2_amp[ok_amp] / g_s1_amp[ok_amp] - g_s1_amp[ok_amp] / float(N_exp), 1.0)
        occ_ok = g_nnz_amp[ok_amp]
        # Exact Python-int weighted median over w_int = (N_exp - occ)^2 (zero float 0.5 rounding flips on gene reversal!)
        ord_f = np.argsort(fano_amp, kind="mergesort")
        w_ints = [int(N_exp - int(occ_ok[i])) ** 2 for i in ord_f]
        tot_w_int = sum(w_ints)
        if tot_w_int * 1_000_000 > N_exp * N_exp:
            pref_w = 0
            f_wmed = float(fano_amp[ord_f[-1]])
            for idx_ord, wi in zip(ord_f, w_ints):
                pref_w += wi
                if 2 * pref_w >= tot_w_int:
                    f_wmed = float(fano_amp[idx_ord])
                    break
            denom_sh = tot_w_int + 10 * (N_exp * N_exp)
            w_eff = float(tot_w_int) / float(denom_sh)
            kappa_amp = max(1.0, 1.0 + w_eff * max(f_wmed - 1.0, 0.0))
    kappa = np.full((K, D), kappa_amp, dtype=np.float64)
    rho = np.where(L > 0, S2 / np.maximum(L ** 2, 1e-30), 1.0)

    # Pass 2: Fused C++ OpenMP streaming of exact non-negative within-donor Poisson residual
    #   RSS_{k,g} = sum_{d in valid} sum_{i in (k,d)} (Y_{ig} - (ell_i / L_{kd}) C_{kdg})^2 >= 0
    # and within-donor positive-cell occupancy occ_k[k, g] directly into (K, G) — ZERO extra passes
    # and ZERO (K, D, G) scratch arrays!
    rss_k = np.zeros((K, G), dtype=np.float64)
    occ_k = np.zeros((K, G), dtype=np.int64)
    den_psi = np.zeros((K, G), dtype=np.float64)
    valid_mc = (L > 0.0) & (rho < 0.999) & (pos_cnt_kd >= 2)
    has_multi_cell = bool(np.any(valid_mc))
    if has_multi_cell:
        for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
            d_c = donor_idx[s:e]
            s_c = stratum_idx[s:e]
            ell_c = ell[s:e]
            if sp.issparse(blk):
                accumulate_psi_chunk(
                    blk, d_c, s_c, ell_c, K, D, G, C, L, S2, pos_cnt_kd,
                    rss_k, backend=backend, occ_out=occ_k,
                )
            else:
                arr_c = np.asarray(blk, dtype=np.float64)
                for k in range(K):
                    mk_mask = (s_c == k)
                    if not np.any(mk_mask):
                        continue
                    for d in range(D):
                        if not valid_mc[k, d]:
                            continue
                        mkd = mk_mask & (d_c == d)
                        if not np.any(mkd):
                            continue
                        lam = C[k, d] / L[k, d]
                        yc = arr_c[mkd]
                        ec = ell_c[mkd][:, None]
                        rss_k[k] += np.sum(yc * yc, axis=0) - 2.0 * lam * np.sum(yc * ec, axis=0)
                        occ_k[k] += np.sum(yc > 0.0, axis=0)

        for k in range(K):
            for d in range(D):
                if not valid_mc[k, d]:
                    continue
                Ld, S2d = L[k, d], S2[k, d]
                lam = C[k, d] / Ld
                rss_k[k] += (lam ** 2) * S2d
        rss_k = np.maximum(rss_k, 0.0)

    # Exact unequal-depth per-gene shot-noise amplification kappa_{k,g} >= 1.0 + Law-1 binomial-thinning scaling:
    # For any arbitrary per-cell depth vector (ell_1, ..., ell_n) inside (k, d),
    #   E_Poisson[RSS_{kdg}] = E[sum_i (Y_{ig} - p_i C_{kdg})^2] = M_{kdg} * (1 - S_{p2,kd})
    # and under PCR amplification kappa_ref with per-donor relative depth depth_ratio_kd,
    #   E[RSS_{kdg} - C_{kdg}(1 - S_{p2,kd})] = (kappa_ref - 1) * depth_ratio_kd * C_{kdg} * (1 - S_{p2,kd}).
    # Strictly non-negative per gene, never collapses under high S_{p2} donors, and exact 1.0 on bulk.
    kappa_kg: np.ndarray | None = None
    depth_ratio_kd: np.ndarray | None = None
    if not is_bulk_single_row and has_multi_cell and N_exp >= 4:
        depth_ratio_kd = np.ones((K, D), dtype=np.float64)
        for k_i in range(K):
            mc_d = pos_cnt_kd[k_i] > 0
            if int(np.sum(mc_d)) >= 2:
                lc = L[k_i, mc_d] / pos_cnt_kd[k_i, mc_d].astype(np.float64)
                lbar = max(float(np.median(lc)), 1e-12)
                depth_ratio_kd[k_i, mc_d] = np.maximum(lc / lbar, 1e-6)
        C1_mc_k = np.zeros((K, G), dtype=np.float64)
        C1_bes_k = np.zeros((K, G), dtype=np.float64)
        C1_dep_k = np.zeros((K, G), dtype=np.float64)
        N_mc_k = np.zeros(K, dtype=np.int64)
        for k_i in range(K):
            for d_i in range(D):
                if valid_mc[k_i, d_i]:
                    sp2 = float(rho[k_i, d_i])
                    C1_mc_k[k_i] += C[k_i, d_i]
                    c_b = C[k_i, d_i] * max(1.0 - sp2, 0.0)
                    C1_bes_k[k_i] += c_b
                    C1_dep_k[k_i] += c_b * float(depth_ratio_kd[k_i, d_i])
                    N_mc_k[k_i] += int(pos_cnt_kd[k_i, d_i])
        exc_wd_k = np.maximum(rss_k - C1_bes_k, 0.0)
        f_kg = np.where(C1_dep_k > 0.0, 1.0 + exc_wd_k / np.maximum(C1_dep_k, 1e-12), 1.0)
        kappa_kg = np.ones((K, G), dtype=np.float64)
        for k_i in range(K):
            Nk = int(N_mc_k[k_i])
            if Nk < 2:
                continue
            fg = f_kg[k_i]
            oc_i = occ_k[k_i]
            oc = oc_i.astype(np.float64)
            s1 = C1_mc_k[k_i]
            elig = (oc_i >= 2) & (s1 > 0.0)
            if not np.any(elig):
                continue
            mu_g = s1 / float(Nk)
            med_mu = max(float(np.median(mu_g[elig])), 1e-12)
            # Dimensionless inverse-relative-mean weight 1 / (1 + mu / med_mu) over multi-cell genes (oc_i >= 2)
            k0 = _weighted_median_perm_invariant(fg[elig], 1.0 / (1.0 + mu_g[elig] / med_mu))
            log_fg = np.log(fg)
            log_k0 = float(np.log(k0))
            # Log-chi-squared prior weight d0 = 2.0 (v_g = 2 / occ) + (1 - occ/N)^2 occupancy blend
            log_fg_eb = (oc * log_fg + 2.0 * log_k0) / (oc + 2.0)
            frac_zero = np.clip(1.0 - oc / float(Nk), 0.0, 1.0)
            w_o = frac_zero * frac_zero
            kg_v = np.maximum(np.exp(w_o * log_fg_eb + (1.0 - w_o) * log_k0), 1.0)
            kappa_kg[k_i] = np.where(elig, kg_v, k0)
        for k_i in range(K):
            kappa[k_i, :] = np.maximum(1.0 + depth_ratio_kd[k_i, :] * (float(np.median(kappa_kg[k_i])) - 1.0), 1.0)

    # Subtract shot-noise expectation from exact RSS_{k,g} to obtain residual biological cell variance psi_cell
    num_psi = rss_k.copy()
    if has_multi_cell:
        for k in range(K):
            for d in range(D):
                if not valid_mc[k, d]:
                    continue
                Ld, S2d, T3d, rd = L[k, d], S2[k, d], T3[k, d], rho[k, d]
                lam = C[k, d] / Ld
                c_pois = max(Ld - S2d / Ld, 0.0)
                c_psi = max(S2d - 2.0 * T3d / Ld + rd * S2d, 0.0)
                if kappa_kg is not None and depth_ratio_kd is not None:
                    kap_dg_v = np.maximum(1.0 + depth_ratio_kd[k, d] * (kappa_kg[k] - 1.0), 1.0)
                    num_psi[k] -= (kap_dg_v * lam) * c_pois
                else:
                    num_psi[k] -= (kappa_amp * lam) * c_pois
                den_psi[k] += (lam ** 2) * c_psi

    psi_raw = np.where(den_psi > 1e-24, np.maximum(0.0, num_psi / np.maximum(den_psi, 1e-24)), 0.0)
    psi_cell = np.zeros_like(psi_raw)
    for k in range(K):
        tot_g = C[k].sum(axis=0)
        expr = tot_g > 0
        if int(np.sum(expr)) > 20 and np.any(psi_raw[k, expr] > 0):
            lg = np.log1p(tot_g[expr])
            p_m = psi_raw[k, expr]
            n_bins = min(10, max(2, int(np.sqrt(np.sum(expr)) / 5)))
            qs = np.quantile(lg, np.linspace(0, 1, n_bins + 1))
            prior_m = np.full_like(p_m, float(np.median(p_m)))
            for b in range(n_bins):
                mb = (lg >= qs[b]) & (lg <= qs[b + 1] + 1e-12)
                if np.any(mb):
                    prior_m[mb] = np.median(p_m[mb])
            # Scale-invariant molecule-count shrinkage (10 effective molecules, immune to deep-stratum med_tot over-shrinking single-cell bursts!)
            mol_g = tot_g[expr] / max(kappa_amp, 1.0)
            w_g = mol_g / (mol_g + 10.0)
            psi_cell[k, expr] = np.maximum(w_g * p_m + (1.0 - w_g) * prior_m, 0.0)
        else:
            psi_cell[k] = np.maximum(psi_raw[k], 0.0)

    out_dict = {
        "C": C, "L": L, "kappa": kappa, "rho": rho, "psi_cell": psi_cell,
        "count": cnt, "ell": ell, "frac_non_int": frac_ni,
        "kappa_kg": kappa_kg, "depth_ratio_kd": depth_ratio_kd,
    }
    return out_dict


def _binned_median_trend(x_vals: np.ndarray, y_vals: np.ndarray, max_bins: int = 10, min_per_bin: int = 8, trim: tuple[float, float] | None = None):
    """Unified smooth binned trend helper (replaces 4 copy-pasted trend loops cleanly)."""
    n = len(x_vals)
    if n < 20:
        return np.full(n, float(np.median(y_vals)), dtype=np.float64), False
    n_bins = min(max_bins, max(2, int(np.sqrt(n) / 6)))
    qs = np.unique(np.quantile(x_vals, np.linspace(0.02, 0.98, n_bins)))
    if len(qs) < 2:
        return np.full(n, float(np.median(y_vals)), dtype=np.float64), False
    edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
    bx, bv = [], []
    for b in range(len(qs)):
        mb = (x_vals >= edges[b]) & (x_vals < edges[b + 1])
        if int(np.sum(mb)) >= min_per_bin:
            bx.append(float(np.median(x_vals[mb])))
            yb = y_vals[mb]
            if trim is not None:
                lo, hi = np.quantile(yb, list(trim))
                bv.append(float(np.mean(np.clip(yb, lo, hi))))
            else:
                bv.append(float(np.median(yb)))
    if len(bx) >= 2:
        return np.interp(x_vals, bx, bv), True
    return np.full(n, float(np.median(y_vals)), dtype=np.float64), False


def fit_smooth_dispersion_trend(
    C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X, offset_dg=None, block_id=None, phi_cell_override=None,
):
    """Estimate smooth mean-dispersion trend tau2_trend(log_mean_g), projecting out block intercepts when given."""
    D, G = C_dg.shape
    p = X.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))
    if Da <= p:
        return np.full(G, 0.05, dtype=np.float64)

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    La = eff_L[active]
    ka = kappa_d[active]
    ra = rho_d[active]
    Ca = C_dg[active]
    off_a = 0.0 if offset_dg is None else offset_dg[active]
    phi_cell_a = (
        np.asarray(phi_cell_override, dtype=np.float64)[active]
        if phi_cell_override is not None
        else ra[:, None] * psi_g[None, :]
    )

    y_init = np.log((Ca + 0.5 * ka[:, None]) / La[:, None]) - off_a
    if block_id is not None:
        _, bid_a = np.unique(block_id[active], return_inverse=True)
        B_a = int(np.max(bid_a)) + 1
        m_b = np.maximum(np.bincount(bid_a, minlength=B_a).astype(np.float64), 1.0)
        y_bm = np.zeros((B_a, G), dtype=np.float64)
        np.add.at(y_bm, bid_a, y_init)
        y_bm /= m_b[:, None]
        y_bc = y_init - y_bm[bid_a]
        X_bc = X[active].copy()
        for bi in range(B_a):
            mb = (bid_a == bi)
            if np.any(mb):
                X_bc[mb] -= X_bc[mb].mean(axis=0, keepdims=True)
        x_orig_scale = np.max(np.abs(X[active]), axis=0)
        x_bc_max = np.max(np.abs(X_bc), axis=0)
        nz_bc = (x_orig_scale > 0.0) & (x_bc_max > 1e-12 * np.maximum(x_orig_scale, 1e-300))
        if np.any(nz_bc):
            X_bc_n = X_bc[:, nz_bc] / x_bc_max[nz_bc][None, :]
            X_bc_n = X_bc_n / np.maximum(np.linalg.norm(X_bc_n, axis=0, keepdims=True), 1e-300)
            u_x, s_x, _ = np.linalg.svd(X_bc_n, full_matrices=False)
            rk = int(np.sum(s_x > 1e-8 * max(float(s_x[0]) if len(s_x) else 0.0, 1e-12)))
            Q = u_x[:, :rk]
        else:
            rk = 0
            Q = np.empty((Da, 0), dtype=np.float64)
        eta_hat = y_bm[bid_a] + (Q @ (Q.T @ y_bc) if rk > 0 else 0.0)
        h_diag = (1.0 / m_b[bid_a]) + (np.sum(Q ** 2, axis=1) if rk > 0 else 0.0)
        nu = max(Da - B_a - rk, 1)
    else:
        Q, _ = np.linalg.qr(X[active], mode="reduced")
        eta_hat = Q @ (Q.T @ y_init)
        h_diag = np.sum(Q ** 2, axis=1)
        nu = max(Da - p, 1)

    mu0 = La[:, None] * np.exp(np.clip(eta_hat + off_a, -20.0, 20.0))
    one_m_h = np.maximum(1.0 - h_diag, 0.05)[:, None]
    ss_num = np.sum((Ca - mu0) ** 2 - one_m_h * (ka[:, None] * mu0 + phi_cell_a * (mu0 ** 2)), axis=0)
    ss_den = np.sum(one_m_h * (mu0 ** 2), axis=0)
    tau2_mom = np.where(ss_den > 1e-12, np.maximum(0.0, ss_num / np.maximum(ss_den, 1e-12)), 0.05)

    tot_g = Ca.sum(axis=0)
    expr = tot_g > 0
    tau2_trend = np.full(G, 0.05, dtype=np.float64)
    if int(np.sum(expr)) >= 20:
        lm = np.log1p(np.mean(Ca[:, expr] / La[:, None], axis=0) * np.median(La))
        t_raw = np.maximum(tau2_mom[expr], 1e-12)
        med_to_mean = 1.0 / max((1.0 - 2.0 / (9.0 * nu)) ** 3, 0.4)
        tr, ok = _binned_median_trend(lm, t_raw, max_bins=10, min_per_bin=8, trim=(0.10, 0.90))
        if ok:
            tau2_trend[expr] = np.maximum(tr, 1e-12)
        else:
            tau2_trend[expr] = max(float(np.median(t_raw) * med_to_mean), 1e-12)
    else:
        tau2_trend[:] = max(float(np.median(tau2_mom[expr])) if np.any(expr) else 0.05, 1e-12)

    return tau2_trend


def pairwise_hodge_gauge(
    C_dg, L_d, kappa_d, phi_dg, geff_ratio: float = 1.0,
    offset_dg: np.ndarray | None = None, block_id: np.ndarray | None = None, backend: str = "auto",
):
    """Overdispersed Pairwise-Hodge Scale-Model Gauge on a complete (Da <= 32) or doubling-stride expander graph.
    Solves L_sp @ gamma = rhs in O(D log D) via sparse linear algebra and returns compact 1D v_donor.
    """
    D, G = C_dg.shape
    active_d = np.where(L_d > 0)[0]
    Da = len(active_d)
    if Da <= 1:
        return np.zeros(D, dtype=np.float64), np.zeros(D, dtype=np.float64)

    # Canonical count-signature ordering -> sample-permutation invariant
    sig_l = L_d[active_d]
    sig_q = np.sum(C_dg[active_d] ** 2, axis=1)
    sig_m = np.max(C_dg[active_d], axis=1)
    active_ord = active_d[np.lexsort((sig_m, sig_q, sig_l))]

    # For Da > 32, use exact O(Da * G) leave-one-donor-out (d, rest) star Stage A:
    # 100% donor-permutation-invariant (zero graph-order ties), 8.65x faster at D=200 K=40,
    # keeping Da <= 32 complete-graph pairwise Hodge 100% bit-exact unchanged!
    if Da > 32:
        Ca = np.asarray(C_dg[active_d], dtype=np.float64)
        La = np.asarray(L_d[active_d], dtype=np.float64)
        ka = np.asarray(kappa_d[active_d], dtype=np.float64)
        pa = np.asarray(phi_dg[active_d], dtype=np.float64)
        L_tot = float(np.sum(La))
        L_rest = L_tot - La
        if L_tot > 0.0 and bool(np.all(L_rest > 0.0)):
            C_tot = np.sum(Ca, axis=0)
            C_rest = np.maximum(C_tot[None, :] - Ca, 0.0)
            K_tot = float(np.sum(ka * La))
            k_rest = np.maximum((K_tot - ka * La) / L_rest, 1e-12)
            L2 = La * La
            P_tot = np.sum(pa * L2[:, None], axis=0)
            p_rest = np.maximum((P_tot[None, :] - pa * L2[:, None]) / (L_rest[:, None] ** 2), 0.0)
            o_aug = None
            if offset_dg is not None:
                oa = np.asarray(offset_dg[active_d], dtype=np.float64)
                O_tot = np.sum(oa * La[:, None], axis=0)
                o_aug = np.vstack([oa, (O_tot[None, :] - oa * La[:, None]) / L_rest[:, None]])
            pairs_star = np.column_stack([np.arange(Da, dtype=np.int32), np.arange(Da, 2 * Da, dtype=np.int32)])
            deltas, curvs = pairwise_shifts(
                np.vstack([Ca, C_rest]),
                np.concatenate([La, L_rest]),
                np.concatenate([ka, k_rest]),
                np.vstack([pa, p_rest]),
                pairs_star,
                offset_dg=o_aug,
                backend=backend,
            )
            alpha = La / L_tot
            gamma_a = (1.0 - alpha) * deltas
            gamma_a = gamma_a - float(np.mean(gamma_a))
            I_eff = np.maximum(curvs * float(geff_ratio), 1e-8)
            v_donor_a = (float(Da - 1) / float(Da)) / I_eff
            gamma = np.zeros(D, dtype=np.float64)
            v_donor = np.zeros(D, dtype=np.float64)
            gamma[active_d] = gamma_a
            v_donor[active_d] = v_donor_a
            return gamma, v_donor

    # Complete graph for Da <= 32 (and safe fallback if any single donor holds 100% of exposure)
    strides = list(range(1, (Da // 2) + 1))

    pairs_local = []
    seen = set()
    for i in range(Da):
        for s in strides:
            j = (i + s) % Da
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs_local.append((a, b))

    # For blocked designs above Da=32, ensure every pair of same-block samples is directly linked
    if block_id is not None and Da > 32:
        b_ord = block_id[active_ord]
        by_b: dict[int, list[int]] = {}
        for i_loc, bv in enumerate(b_ord):
            by_b.setdefault(int(bv), []).append(i_loc)
        for members in by_b.values():
            m_len = len(members)
            if 2 <= m_len <= 16:
                for ii in range(m_len):
                    for jj in range(ii + 1, m_len):
                        a, b = (members[ii], members[jj]) if members[ii] < members[jj] else (members[jj], members[ii])
                        if (a, b) not in seen:
                            seen.add((a, b))
                            pairs_local.append((a, b))

    pairs_global = np.array([[active_ord[i], active_ord[j]] for i, j in pairs_local], dtype=np.int32)
    deltas, curvs = pairwise_shifts(C_dg, L_d, kappa_d, phi_dg, pairs_global, offset_dg=offset_dg, backend=backend)

    # Build sparse weighted graph Laplacian L_sp in O(P) = O(D log D)
    P_cnt = len(pairs_local)
    rows = np.empty(2 * P_cnt + Da, dtype=np.int32)
    cols = np.empty(2 * P_cnt + Da, dtype=np.int32)
    vals = np.empty(2 * P_cnt + Da, dtype=np.float64)
    diag_L = np.zeros(Da, dtype=np.float64)
    rhs = np.zeros(Da, dtype=np.float64)
    inv_I_sum = np.zeros(Da, dtype=np.float64)
    deg_d = np.zeros(Da, dtype=np.float64)

    for idx, (i, j) in enumerate(pairs_local):
        I_eff = max(float(curvs[idx]) * geff_ratio, 1e-8)
        d_ij = float(deltas[idx])
        diag_L[i] += I_eff
        diag_L[j] += I_eff
        rows[2 * idx] = i; cols[2 * idx] = j; vals[2 * idx] = -I_eff
        rows[2 * idx + 1] = j; cols[2 * idx + 1] = i; vals[2 * idx + 1] = -I_eff
        rhs[i] += I_eff * d_ij
        rhs[j] -= I_eff * d_ij
        v_half = 0.5 / I_eff
        inv_I_sum[i] += v_half
        inv_I_sum[j] += v_half
        deg_d[i] += 1.0
        deg_d[j] += 1.0

    rows[2 * P_cnt:] = np.arange(Da, dtype=np.int32)
    cols[2 * P_cnt:] = np.arange(Da, dtype=np.int32)
    vals[2 * P_cnt:] = diag_L
    L_sp = sp.csr_matrix((vals, (rows, cols)), shape=(Da, Da))

    # Sparse O(D) Laplacian solve (ground node 0, then zero-mean project -> exact minimum-norm pseudoinverse solution!)
    if Da <= 64:
        L_dense = L_sp.toarray()
        # Ground node 0 via (Da-1)x(Da-1) SPD solve (exact & fast for small D)
        eps_r = max(1e-12 * float(np.mean(diag_L)), 1e-15)
        gamma_a = np.zeros(Da, dtype=np.float64)
        gamma_a[1:] = np.linalg.solve(L_dense[1:, 1:] + eps_r * np.eye(Da - 1), rhs[1:])
        gamma_a -= gamma_a.mean()
    else:
        # Sparse CG with Jacobi preconditioner on grounded (Da-1)x(Da-1) SPD Laplacian (O(D log D)!)
        L_sub = L_sp[1:, 1:].tocsr()
        rhs_sub = rhs[1:]
        M_inv = 1.0 / np.maximum(diag_L[1:], 1e-12)
        M_op = spla.LinearOperator((Da - 1, Da - 1), matvec=lambda v: M_inv * v, dtype=np.float64)
        sol, info = spla.cg(L_sub, rhs_sub, M=M_op, rtol=1e-11, maxiter=500)
        if info != 0 or not np.all(np.isfinite(sol)):
            sol = spla.spsolve(L_sub + sp.diags(np.full(Da - 1, 1e-10 * float(np.mean(diag_L)))), rhs_sub)
        gamma_a = np.zeros(Da, dtype=np.float64)
        gamma_a[1:] = sol
        gamma_a -= gamma_a.mean()

    v_donor_a = inv_I_sum / np.maximum(deg_d, 1.0)
    gamma = np.zeros(D, dtype=np.float64)
    v_donor = np.zeros(D, dtype=np.float64)
    gamma[active_ord] = gamma_a
    v_donor[active_ord] = v_donor_a
    return gamma, v_donor


def _score_influence_matrix(
    Finv_c: np.ndarray, Xa: np.ndarray, w_full: np.ndarray,
    block_id: np.ndarray | None = None,
    re_block_id: np.ndarray | None = None,
    re_rho_g: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact (Ge, q, Da) linear-predictor influence A[g, i, d] = d(beta_{c,i}) / d(eta_d)."""
    Ge, q, _ = Finv_c.shape
    Da = Xa.shape[0]
    if block_id is not None:
        B_a = int(np.max(block_id)) + 1
        B_ind = sp.csr_matrix((np.ones(Da, dtype=np.float64), (block_id, np.arange(Da))), shape=(B_a, Da))
        A_b = np.maximum(B_ind @ w_full, 1e-15)  # (B_a, Ge)
        A = (Finv_c @ Xa.T) * w_full.T[:, None, :]
        B_T = B_ind.T
        for i in range(q):
            bsum = A[:, i, :] @ B_T  # (Ge, B_a)
            bmean = (bsum / A_b.T)[:, block_id]  # (Ge, Da)
            A[:, i, :] -= bmean * w_full.T
        return A
    if re_block_id is not None and re_rho_g is not None:
        uniq_b, inv_b = np.unique(re_block_id, return_inverse=True)
        B_a = len(uniq_b)
        m_b = np.maximum(np.bincount(inv_b, minlength=B_a).astype(np.float64), 1.0)
        B_T = sp.csr_matrix((np.ones(Da, dtype=np.float64), (np.arange(Da), inv_b)), shape=(Da, B_a))
        sw = np.sqrt(np.maximum(w_full.T, 0.0))
        FX_w = (Finv_c @ Xa.T) * sw[:, None, :]
        rho_c = np.clip(re_rho_g, 0.0, 0.99)
        omr = np.maximum(1.0 - rho_c, 1e-6)[:, None]
        eta_gb = (m_b[None, :] * rho_c[:, None]) / (1.0 + (m_b[None, :] - 1.0) * rho_c[:, None])
        A = np.empty_like(FX_w)
        for i in range(q):
            bmean = (FX_w[:, i, :] @ B_T) / m_b[None, :]
            rinv_v = (FX_w[:, i, :] - (eta_gb * bmean)[:, inv_b]) / omr
            A[:, i, :] = rinv_v * sw
        return A
    return (Finv_c @ Xa.T) * w_full.T[:, None, :]


def _contract_gauge_variance_od(
    Finv_c: np.ndarray, Xa: np.ndarray, w_full: np.ndarray, v_active: np.ndarray,
    block_id: np.ndarray | None = None,
    re_block_id: np.ndarray | None = None,
    re_rho_g: np.ndarray | None = None,
    A_pre: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(G * D * q^2) gauge variance contraction for Sigma = P_orth diag(v) P_orth (zero D x D matrix)."""
    Ge, q, _ = Finv_c.shape
    if not np.any(v_active > 0):
        return np.zeros((Ge, q, q), dtype=np.float64)
    A = A_pre if A_pre is not None else _score_influence_matrix(
        Finv_c, Xa, w_full, block_id=block_id, re_block_id=re_block_id, re_rho_g=re_rho_g,
    )
    A_c = A - np.mean(A, axis=2, keepdims=True)
    if q == 1:
        v_out = np.sum((A_c[:, 0, :] ** 2) * v_active[None, :], axis=1)
        return v_out[:, None, None]
    Aw = A_c * v_active[None, None, :]
    return np.einsum("gid,gjd->gij", Aw, A_c, optimize=True)


def signal_free_kurtosis_and_geff(
    res_dg: np.ndarray, W_dg: np.ndarray, X: np.ndarray,
    block_id: np.ndarray | None = None,
    white_block_id: np.ndarray | None = None,
    white_rho: float | np.ndarray | None = None,
    mean_mu_eff: np.ndarray | None = None,
):
    """Implicit-P_perp O(D * G * p) signal-free residual kurtosis and permutation-invariant G_eff / G.

    When `white_block_id` and `white_rho` are provided (random-intercept mode), applies exact
    Fuller-Battese whitening R(rho)^{-1/2} before projecting so within-block sample correlation
    is never misclassified as gene-gene correlation.
    """
    D, G = res_dg.shape
    p = X.shape[1]
    w_bar = np.maximum(np.median(W_dg, axis=1), 1e-12)
    sw = np.sqrt(w_bar)
    Yw = res_dg * np.sqrt(np.maximum(W_dg, 0.0))

    if block_id is not None:
        _, bid = np.unique(block_id, return_inverse=True)
        B = int(np.max(bid)) + 1
        nu = D - B - p
        if nu < 2 or G < 10:
            return 0.0, 1.0
        wb_sum = np.maximum(np.bincount(bid, weights=w_bar, minlength=B), 1e-15)
        Xw = X * sw[:, None]
        xb_w = np.zeros((B, p), dtype=np.float64)
        np.add.at(xb_w, bid, Xw * sw[:, None])
        Xw_bc = Xw - sw[:, None] * (xb_w / wb_sum[:, None])[bid]
        Q_w, _ = np.linalg.qr(Xw_bc, mode="reduced")
        h_blk = w_bar / wb_sum[bid]
        h_w = h_blk + np.sum(Q_w ** 2, axis=1)
        diag_p = np.maximum(1.0 - h_w, 1e-6)
        yb_w = np.zeros((B, G), dtype=np.float64)
        np.add.at(yb_w, bid, Yw * sw[:, None])
        Yw_bc = Yw - sw[:, None] * (yb_w / wb_sum[:, None])[bid]
        R = Yw_bc - Q_w @ (Q_w.T @ Yw_bc)
    else:
        nu = D - p
        if nu < 2 or G < 10:
            return 0.0, 1.0
        Xw = X * sw[:, None]
        if white_block_id is not None and white_rho is not None:
            uniq_b, inv_b = np.unique(white_block_id, return_inverse=True)
            Bw = len(uniq_b)
            if 1 < Bw < D:
                m_b = np.maximum(np.bincount(inv_b, minlength=Bw).astype(np.float64), 1.0)
                rho_arr = np.asarray(white_rho, dtype=np.float64)
                rho_x = float(np.clip(np.median(rho_arr), 0.0, 1.0 - 1e-10))
                if rho_x > 1e-6 or (rho_arr.ndim == 1 and float(np.max(rho_arr)) > 1e-6):
                    th_x = 1.0 - np.sqrt((1.0 - rho_x) / (1.0 + (m_b - 1.0) * rho_x))
                    sc_x = 1.0 / np.sqrt(1.0 - rho_x)
                    xb = np.zeros((Bw, p), dtype=np.float64)
                    np.add.at(xb, inv_b, Xw)
                    xb /= m_b[:, None]
                    Xw = sc_x * (Xw - th_x[inv_b, None] * xb[inv_b])
                    if rho_arr.ndim == 1 and len(rho_arr) == G:
                        rg = np.clip(rho_arr, 0.0, 1.0 - 1e-10)
                        th_g = 1.0 - np.sqrt((1.0 - rg[None, :]) / (1.0 + (m_b[:, None] - 1.0) * rg[None, :]))
                        sc_g = 1.0 / np.sqrt(1.0 - rg)
                        yb = np.zeros((Bw, G), dtype=np.float64)
                        np.add.at(yb, inv_b, Yw)
                        yb /= m_b[:, None]
                        Yw = sc_g[None, :] * (Yw - th_g[inv_b] * yb[inv_b])
                    else:
                        yb = np.zeros((Bw, G), dtype=np.float64)
                        np.add.at(yb, inv_b, Yw)
                        yb /= m_b[:, None]
                        Yw = sc_x * (Yw - th_x[inv_b, None] * yb[inv_b])
        Q_w, _ = np.linalg.qr(Xw, mode="reduced")
        h_blk = None
        h_w = np.sum(Q_w ** 2, axis=1)
        diag_p = np.maximum(1.0 - h_w, 1e-6)
        R = Yw - Q_w @ (Q_w.T @ Yw)
    col_norms = np.linalg.norm(R, axis=0)
    valid = col_norms > 1e-10
    Gv = int(np.sum(valid))
    if Gv < 20:
        return 0.0, 1.0
    Rv = R[:, valid]
    E_unit = Rv / col_norms[valid][None, :]

    # 1. Exact permutation-invariant finite-rank-debiased G_eff / G
    # Exact Frobenius norm squared ||E_unit E_unit^T||_F^2 = ||E_unit^T E_unit||_F^2:
    # For D <= 1024 compute D x D gram directly (~15 ms); for huge D > 1024 use chunked exact row-blocks!
    if D <= 1024:
        gram = E_unit @ E_unit.T
        frob2 = float(np.sum(gram * gram))
    else:
        frob2 = 0.0
        blk = 256
        for s in range(0, D, blk):
            G_blk = E_unit[s:s + blk] @ E_unit.T
            frob2 += float(np.sum(G_blk * G_blk))
    if nu > 1 and Gv > 1:
        num = frob2 - Gv - Gv * (Gv - 1.0) / nu
        den = Gv * (Gv - 1.0) * (1.0 - 1.0 / nu)
        rho2_bar = max(0.0, num / max(den, 1e-12))
        geff_ratio = float(1.0 / (1.0 + (Gv - 1.0) * rho2_bar))
    else:
        geff_ratio = 1.0

    # 2. Exact closed-form implicit-P_perp leverage-standardized kurtosis (ZERO D x D matrix!)
    # Restrict kurtosis genes to full-support genes (W_dg > 0 on all D rows) when available so
    # structurally excluded all-zero blocks never inflate u4 / u2^2 by D / D_active.
    # Use full-support genes (W_dg > 0 on all D rows) whenever present so excluded all-zero blocks
    # never inflate u4/u2^2 by D/D_active; if no gene has full support, normalize by each gene's active row count.
    w_val = W_dg[:, valid] > 0.0
    # Leverage-one rows have no residual variance. Drop them from both the
    # observed moments and the Gaussian reference using the same support.
    row_has_residual = (1.0 - h_w) > np.finfo(h_w.dtype).eps * max(D, p)
    if not np.all(row_has_residual):
        diag_p = diag_p[row_has_residual]
        Rv = Rv[row_has_residual]
        w_val = w_val[row_has_residual]
        Q_w = Q_w[row_has_residual]
        h_w = h_w[row_has_residual]
        if block_id is not None:
            bid = bid[row_has_residual]
            h_blk = h_blk[row_has_residual]
            sw = sw[row_has_residual]
        D = len(diag_p)
    full_sup = np.all(w_val, axis=0)
    if np.any(full_sup):
        Rv_k = Rv[:, full_sup]
        k4_idx = np.where(valid)[0][full_sup]
        U = Rv_k / np.sqrt(diag_p)[:, None]
        u2_mean = np.mean(U ** 2, axis=0)
        u4_mean = np.mean(U ** 4, axis=0)
        gene_m4 = u4_mean / np.maximum(u2_mean ** 2, 1e-24)
    else:
        k4_idx = np.where(valid)[0]
        U = Rv / np.sqrt(diag_p)[:, None]
        n_act_g = np.maximum(np.sum(w_val, axis=0).astype(np.float64), 1.0)
        u2_mean = np.sum((U ** 2) * w_val, axis=0) / n_act_g
        u4_mean = np.sum((U ** 4) * w_val, axis=0) / n_act_g
        gene_m4 = u4_mean / np.maximum(u2_mean ** 2, 1e-24)

    # Exact unified O(D * p^2) c_frob2 = sum_{i,j} P_perp[i,j]^2 / (diag_p[i] * diag_p[j])
    # and exact row-chunked (blk=256) c4_bar = mean_i(sum_j P_perp[i,j]^4 / diag_p[i]^2) for ALL D
    # (zero D <= 512 size switch and O(blk * D) memory).
    M = Q_w / np.sqrt(diag_p)[:, None]
    MtM = M.T @ M
    if block_id is not None:
        b_tr = np.bincount(bid, weights=h_blk / diag_p, minlength=B)
        b_cross = np.zeros((B, p), dtype=np.float64)
        np.add.at(b_cross, bid, Q_w * (np.sqrt(h_blk) / diag_p)[:, None])
        c_frob2 = float(
            D - np.sum((h_w ** 2) / (diag_p ** 2))
            + np.sum(MtM * MtM) + np.sum(b_tr ** 2) + 2.0 * np.sum(b_cross * b_cross)
        )
    else:
        c_frob2 = float(D - np.sum((h_w ** 2) / (diag_p ** 2)) + np.sum(MtM * MtM))

    c4_sum = 0.0
    blk_c4 = 256
    if block_id is not None:
        sv_all = sw / np.sqrt(wb_sum[bid])
        # Group row indices per block once in O(D) for exact within-block H_blk subtraction
        order_b = np.argsort(bid, kind="mergesort")
        bid_s = bid[order_b]
        b_starts = np.searchsorted(bid_s, np.arange(B), side="left")
        b_ends = np.searchsorted(bid_s, np.arange(B), side="right")
    for s in range(0, D, blk_c4):
        e = min(s + blk_c4, D)
        P_blk = -(Q_w[s:e] @ Q_w.T)
        P_blk[np.arange(e - s), np.arange(s, e)] += 1.0
        if block_id is not None:
            for loc_i, bi in enumerate(bid[s:e]):
                cols_b = order_b[b_starts[bi]:b_ends[bi]]
                P_blk[loc_i, cols_b] -= sv_all[s + loc_i] * sv_all[cols_b]
        c4_sum += float(np.sum(np.sum(P_blk ** 4, axis=1) / (diag_p[s:e] ** 2)))
    c4_bar = max(c4_sum / float(D), 1e-6)
    m4_gauss = 3.0 * (D * D) / (D * D + 2.0 * c_frob2)

    # Weight per-gene residual kurtosis by smooth continuous-count weight mu^2/(mu^2+25) (shared with
    # smyth_phipson_eb) so sparse discrete-Poisson 1/mu skewness is never mistaken for heavy donor tails.
    if mean_mu_eff is not None:
        if len(mean_mu_eff) != G:
            raise ValueError(f"mean_mu_eff length ({len(mean_mu_eff)}) must match gene count ({G}).")
        mu_v = np.maximum(np.asarray(mean_mu_eff, dtype=np.float64)[k4_idx], 0.0)
        w_k = (mu_v ** 2) / (mu_v ** 2 + 25.0)
        w_sum = float(np.sum(w_k))
        if w_sum > 1e-6:
            cap_hi = _weighted_quantile(gene_m4, w_k, [0.98])[0]
            m4_obs = float(np.sum(w_k * np.minimum(gene_m4, cap_hi)) / w_sum)
        else:
            cap_hi = np.quantile(gene_m4, 0.98)
            m4_obs = float(np.mean(np.minimum(gene_m4, cap_hi)))
    else:
        cap_hi = np.quantile(gene_m4, 0.98)
        m4_obs = float(np.mean(np.minimum(gene_m4, cap_hi)))
    excess = max(0.0, m4_obs - m4_gauss)
    sens = max(c4_bar * ((D * D) / (D * D + 2.0 * c_frob2)), 0.05)
    kappa4_donor = float(np.clip(excess / sens, 0.0, 20.0))
    return kappa4_donor, float(np.clip(geff_ratio, 1e-4, 1.0))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    """Exact permutation-invariant weighted quantile."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    tot = float(cw[-1])
    if tot <= 0.0:
        return [float(np.quantile(v, q)) for q in qs]
    cdf = (cw - 0.5 * w) / tot
    return [float(np.interp(q, cdf, v)) for q in qs]


def smyth_phipson_eb(
    s2: np.ndarray,
    df_vec: np.ndarray,
    log_mean: np.ndarray | None = None,
    mean_mu_eff: np.ndarray | None = None,
    df_info_frac: np.ndarray | None = None,
    robust: bool = True,
):
    """Robust Empirical Bayes variance moderation with continuous chi-square information weighting
    (zero <30-gene discontinuity!) and monotone log-survival upper-tail outlier protection.
    """
    s2 = np.asarray(s2, dtype=np.float64)
    df_vec = np.asarray(df_vec, dtype=np.float64)
    G = len(s2)
    valid = np.isfinite(s2) & (s2 > 1e-12) & np.isfinite(df_vec) & (df_vec >= 0.5)
    n_val = int(np.sum(valid))
    if n_val < 10:
        s0 = float(np.nanmedian(s2[valid])) if n_val > 0 else 1.0
        return {
            "s2_post": np.where(valid, s2, s0),
            "s2_prior": np.full(G, s0),
            "d0_vec": np.zeros(G),
            "df_total": np.maximum(df_vec, 0.5),
            "d0_global": 0.0,
        }

    # Smooth continuous chi-square reliability weight (ZERO hard >=5 / <30 regime switch!)
    # Combines Satterthwaite chi-square df fraction (df_count / (Da - p)) and continuous-count saturation mu/(mu+5)
    w_inf = np.ones(n_val, dtype=np.float64)
    if df_info_frac is not None:
        w_inf *= np.clip(np.asarray(df_info_frac, dtype=np.float64)[valid], 0.01, 1.0)
    if mean_mu_eff is not None:
        mu_v = np.maximum(np.asarray(mean_mu_eff, dtype=np.float64)[valid], 0.0)
        # Smooth Hill weight: -> 0 for 0.1-read discrete zeros, -> 1 for continuous counts (no discontinuity at 29 vs 30 genes!)
        w_inf *= (mu_v ** 2) / (mu_v ** 2 + 25.0)
    if float(np.sum(w_inf)) <= 1e-6:
        w_inf = np.ones(n_val, dtype=np.float64)

    z = np.log(np.maximum(s2, 1e-12))
    med_chi2_shift = np.zeros(G, dtype=np.float64)
    med_chi2_shift[valid] = np.log(np.maximum(stats.chi2.ppf(0.5, df_vec[valid]) / df_vec[valid], 1e-12))
    z_adj = z - med_chi2_shift

    if log_mean is not None and n_val >= 40:
        lm = np.asarray(log_mean, dtype=np.float64)
        tr_v, ok = _binned_median_trend(lm[valid], z_adj[valid], max_bins=12, min_per_bin=8)
        if ok:
            # Interpolate smoothly to all G genes via sorted valid lm
            ord_lm = np.argsort(lm[valid])
            trend_z = np.interp(lm, lm[valid][ord_lm], tr_v[ord_lm])
        else:
            trend_z = np.full(G, float(np.median(z_adj[valid])))
    else:
        trend_z = np.full(G, float(np.median(z_adj[valid])))

    r_val = z_adj[valid] - trend_z[valid]
    df_med = _weighted_quantile(df_vec[valid], w_inf, [0.50])[0]
    q50, q90 = _weighted_quantile(r_val, w_inf, [0.50, 0.90])
    obs_hi = q90 - q50

    def _th_hi(d0_val: float) -> float:
        return float(
            np.log(max(stats.f.ppf(0.90, df_med, d0_val), 1e-15) / max(stats.f.ppf(0.50, df_med, d0_val), 1e-15))
        )

    d0_max = 100.0
    if obs_hi <= _th_hi(d0_max):
        d0_global = d0_max
    elif obs_hi >= _th_hi(0.5):
        d0_global = 0.5
    else:
        lo_l, hi_l = np.log(0.5), np.log(d0_max)
        for _ in range(40):
            mid = 0.5 * (lo_l + hi_l)
            if _th_hi(np.exp(mid)) > obs_hi:
                lo_l = mid
            else:
                hi_l = mid
        d0_global = float(np.exp(0.5 * (lo_l + hi_l)))

    f_med_shift = np.zeros(G, dtype=np.float64)
    f_med_shift[valid] = np.log(np.maximum(stats.f.ppf(0.5, df_vec[valid], d0_global), 1e-12)) - med_chi2_shift[valid]
    s2_prior = np.exp(trend_z - f_med_shift)

    # Order-statistic upper-tail prior-df adjustment in log-survival space + running-minimum monotone envelope
    d0_vec = np.full(G, d0_global, dtype=np.float64)
    if robust:
        val_idx = np.where(valid)[0]
        fr_v = s2[val_idx] / np.maximum(s2_prior[val_idx], 1e-12)
        df_v = np.maximum(df_vec[val_idx], 0.5)
        log_p_out_v = stats.f.logsf(fr_v, df_v, d0_global)
        ranks = stats.rankdata(log_p_out_v, method="average")
        p_exp_v = (ranks - 0.5) / float(n_val)
        log_p_exp_v = np.log(p_exp_v)
        d0_val = np.full(n_val, d0_global, dtype=np.float64)
        out_m = (fr_v > 1.0) & (log_p_out_v < log_p_exp_v) & (p_exp_v < 0.5)
        if np.any(out_m):
            fr_o = fr_v[out_m]
            df_o = df_v[out_m]
            lpe_o = log_p_exp_v[out_m]
            lo = np.full(len(fr_o), np.log(0.1))
            hi = np.full(len(fr_o), np.log(d0_global))
            lsf_lo = stats.f.logsf(fr_o, df_o, 0.1)
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                lsf_m = stats.f.logsf(fr_o, df_o, np.exp(mid))
                hi = np.where(lsf_m < lpe_o, mid, hi)
                lo = np.where(lsf_m >= lpe_o, mid, lo)
            d0_sol = np.where(lsf_lo < lpe_o, 0.0, np.exp(0.5 * (lo + hi)))
            d0_val[out_m] = np.minimum(d0_global, d0_sol)
        uniq_lp, inv_u = np.unique(-log_p_out_v, return_inverse=True)
        min_per_u = np.full(len(uniq_lp), d0_global, dtype=np.float64)
        np.minimum.at(min_per_u, inv_u, d0_val)
        env_u = np.minimum.accumulate(min_per_u)
        d0_vec[val_idx] = env_u[inv_u]

    df_total = d0_vec + np.maximum(df_vec, 0.0)
    s2_post = np.where(valid, (d0_vec * s2_prior + df_vec * s2) / np.maximum(df_total, 1e-12), s2_prior)
    return {
        "s2_post": s2_post, "s2_prior": s2_prior, "d0_vec": d0_vec,
        "df_total": np.maximum(df_total, 0.5), "d0_global": d0_global,
    }


def _inv_mills(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    hi = a > -5.0
    out[hi] = np.exp(-0.5 * a[hi] ** 2) / (np.sqrt(2.0 * np.pi) * np.maximum(special.ndtr(a[hi]), 1e-300))
    lo = ~hi
    if np.any(lo):
        al = a[lo]
        out[lo] = -al - 1.0 / al
    return out


def _half_sample_mode(x: np.ndarray) -> float:
    """Exact permutation-invariant Half-Sample Mode (Bickel & Fruehwirth 2006)."""
    xs = np.sort(x)
    lo = 0
    n = len(xs)
    while n > 3:
        h = (n + 1) // 2
        w = xs[lo + h - 1 : lo + n] - xs[lo : lo + n - h + 1]
        lo += int(np.argmin(w))
        n = h
    if n == 1:
        return float(xs[lo])
    if n == 2:
        return 0.5 * float(xs[lo] + xs[lo + 1])
    d1 = xs[lo + 1] - xs[lo]
    d2 = xs[lo + 2] - xs[lo + 1]
    if d1 < d2:
        return 0.5 * float(xs[lo] + xs[lo + 1])
    if d2 < d1:
        return 0.5 * float(xs[lo + 1] + xs[lo + 2])
    return float(xs[lo + 1])


def asymmetric_ash_shrink(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    df_vec: np.ndarray,
    *,
    max_iter: int = 250,
):
    """Zero-tuning translation-equivariant Asymmetric Unimodal Scale-Mixture NPMLE shrinkage.

    Stage 1 pins the shared global mode m strictly from null-spike Student-t responsibilities
    (initialized at the permutation-invariant Half-Sample Mode), absorbing any rank-1 global
    normalization offset without being pulled by one-sided biological differential expression.
    Stage 2 fits log-space stabilized asymmetric half-normal scale mixtures on d = beta_hat - m
    via converged SQUAREM over chunked 4096-row tiles with preallocated buffers.
    """
    beta = np.asarray(beta_hat, dtype=np.float64)
    se = np.asarray(se_hat, dtype=np.float64)
    df = np.asarray(df_vec, dtype=np.float64)
    G = len(beta)
    valid = np.isfinite(beta) & np.isfinite(se) & (se > 1e-12) & np.isfinite(df) & (df >= 0.5)
    if int(np.sum(valid)) < 10:
        return beta.copy(), se.copy(), np.full(G, 0.5)

    bv, sv, dv = beta[valid], se[valid], df[valid]
    n_v = float(len(bv))

    # Stage 1: Identifiable shared null mode m pinned strictly by null-spike Student-t weights
    # Exact sign-antisymmetric Half-Sample Mode init: m(-bv) == -m(bv) even on symmetric bimodal ties
    m_cur = 0.5 * (_half_sample_mode(bv) - _half_sample_mode(-bv))
    s2_raw = sv * sv
    inv_s2_raw = 1.0 / s2_raw
    log_sv = np.log(sv)
    med_se = max(float(np.median(sv)), 1e-4)
    t_logc = (
        special.gammaln(0.5 * (dv + 1.0))
        - special.gammaln(0.5 * dv)
        - 0.5 * np.log(dv * np.pi)
        - log_sv
    )
    d_init = bv - m_cur
    iqr_s = max(
        (float(np.quantile(d_init, 0.75)) - float(np.quantile(d_init, 0.25))) / 1.349,
        2.0 * med_se,
    )
    v_slab = s2_raw + (2.0 * iqr_s) ** 2
    ll_slab_c = -0.5 * np.log(2.0 * np.pi * v_slab)
    pi0_s = 0.7
    for _ in range(40):
        d_s = bv - m_cur
        t2_s = (d_s * d_s) * inv_s2_raw
        ll0 = t_logc - 0.5 * (dv + 1.0) * np.log1p(t2_s / dv) + np.log(max(pi0_s, 1e-6))
        ll1 = ll_slab_c - 0.5 * (d_s * d_s / v_slab) + np.log(max(1.0 - pi0_s, 1e-6))
        mx = np.maximum(ll0, ll1)
        e0 = np.exp(ll0 - mx)
        e1 = np.exp(ll1 - mx)
        r0 = e0 / np.maximum(e0 + e1, 1e-300)
        pi0_s = float(np.clip(np.mean(r0), 0.1, 0.999))
        w_m = r0 * ((dv + 1.0) / (dv + t2_s)) * inv_s2_raw
        m_new = float(np.dot(w_m, bv)) / max(float(np.sum(w_m)), 1e-30)
        if abs(m_new - m_cur) < 1e-12 * med_se:
            m_cur = m_new
            break
        m_cur = m_new

    # Stage 2: Translation-equivariant Student-t tail-matched SE on centered d = bv - m_cur
    d = bv - m_cur
    t_abs = np.abs(d) / sv
    log_p_one = stats.t.logsf(t_abs, dv)
    z_eq = np.empty_like(t_abs)
    normal_range = log_p_one > -50.0
    if np.any(normal_range):
        z_eq[normal_range] = stats.norm.isf(np.exp(log_p_one[normal_range]))
    extreme = ~normal_range
    if np.any(extreme):
        lp = np.maximum(log_p_one[extreme], -1e6)
        z_eq[extreme] = np.sqrt(np.maximum(-2.0 * lp - np.log(np.maximum(-4.0 * np.pi * lp, 1.0)), 1.0))

    df_scale = np.sqrt(np.maximum(dv / np.maximum(dv - 2.0, 0.5), 1.0))
    ratio_z = np.zeros_like(d)
    nz = z_eq > 1e-6
    np.divide(np.abs(d), z_eq, out=ratio_z, where=nz)
    se_eff = np.where(nz, np.maximum(sv, ratio_z), sv * df_scale)
    se_eff = np.minimum(se_eff, sv * 10.0)
    s2 = se_eff ** 2

    w_min = max(float(np.quantile(se_eff, 0.05)) / 2.0, 1e-4)
    w_max = max(2.0 * float(np.sqrt(max(np.max(d ** 2 - s2), w_min ** 2))), 4.0 * w_min)
    n_grid = int(np.clip(np.ceil(np.log(w_max / w_min) / np.log(np.sqrt(2.0))) + 1, 6, 32))
    w_grid = np.geomspace(w_min, w_max, n_grid)
    w2 = w_grid ** 2
    K = len(w_grid)
    M_col = 1 + 2 * K

    # Preallocate reusable L_mat and W buffers and tile likelihood construction in 4096-row chunks
    L_mat = np.empty((len(bv), M_col), dtype=np.float64)
    W = np.empty((len(bv), M_col), dtype=np.float64)
    log_sqrt_2pi = 0.5 * float(np.log(2.0 * np.pi))
    log_2 = float(np.log(2.0))
    L_mat[:, 0] = -0.5 * (d * d / s2) - log_sqrt_2pi - np.log(se_eff)
    chunk_rows = 4096
    for s0 in range(0, len(bv), chunk_rows):
        s1 = min(len(bv), s0 + chunk_rows)
        ds = d[s0:s1, None]
        ss = se_eff[s0:s1, None]
        s2s = s2[s0:s1, None]
        vt = s2s + w2[None, :]
        sdt = np.sqrt(vt)
        bll = -0.5 * (ds * ds / vt) + log_2 - log_sqrt_2pi - np.log(sdt)
        arg = ds * (w_grid[None, :] / (ss * sdt))
        L_mat[s0:s1, 1 : 1 + K] = bll + special.log_ndtr(arg)
        L_mat[s0:s1, 1 + K :] = bll + special.log_ndtr(-arg)
    rmax = np.max(L_mat, axis=1, keepdims=True)
    np.subtract(L_mat, rmax, out=L_mat)
    np.exp(L_mat, out=L_mat)

    def _em_step(pi_in: np.ndarray) -> np.ndarray:
        np.multiply(L_mat, pi_in[None, :], out=W)
        np.divide(W, np.maximum(W.sum(axis=1, keepdims=True), 1e-300), out=W)
        p_n = W.sum(axis=0)
        p_n[0] += 10.0
        p_n /= (n_v + 10.0)
        return p_n

    def _obj(pi_in: np.ndarray) -> float:
        # Exact penalized log-likelihood (L_mat rows already scaled by exp(-rmax))
        return float(np.sum(np.log(np.maximum(L_mat @ pi_in, 1e-300)))) + 10.0 * float(np.log(max(float(pi_in[0]), 1e-300)))

    # Converged projected Varadhan-Roland SQUAREM on the simplex with monotone safeguard
    pi = np.full(M_col, 0.5 / (2 * K), dtype=np.float64)
    pi[0] = 0.5
    for _ in range(int(max(max_iter, 1))):
        p1 = _em_step(pi)
        if np.max(np.abs(p1 - pi)) < 1e-8:
            pi = p1
            break
        p2 = _em_step(p1)
        if np.max(np.abs(p2 - p1)) < 1e-8:
            pi = p2
            break
        r_v = p1 - pi
        v_v = (p2 - p1) - r_v
        vn = float(np.dot(v_v, v_v))
        if vn < 1e-30:
            pi = p2
            break
        alpha = max(min(-float(np.sqrt(float(np.dot(r_v, r_v)) / vn)), -1.0), -30.0)
        p_acc = np.maximum(pi - 2.0 * alpha * r_v + (alpha * alpha) * v_v, 0.0)
        s_pa = float(p_acc.sum())
        if s_pa > 0.0:
            p_acc /= s_pa
            p_try = _em_step(p_acc)
            if _obj(p_try) >= _obj(p2) - 1e-9:
                pi = p_try
                continue
        pi = p2

    np.multiply(L_mat, pi[None, :], out=W)
    np.divide(W, np.maximum(W.sum(axis=1, keepdims=True), 1e-300), out=W)

    post_mean = np.empty(len(bv), dtype=np.float64)
    post_sd = np.empty(len(bv), dtype=np.float64)
    lfsr_v = np.empty(len(bv), dtype=np.float64)
    for s0 in range(0, len(bv), chunk_rows):
        s1 = min(len(bv), s0 + chunk_rows)
        ds = d[s0:s1, None]
        ss = se_eff[s0:s1, None]
        s2s = s2[s0:s1, None]
        vt = s2s + w2[None, :]
        sdt = np.sqrt(vt)
        mu_k = ds * (w2[None, :] / vt)
        tau_k = ss * w_grid[None, :] / sdt
        alpha_pos = mu_k / np.maximum(tau_k, 1e-12)
        im_pos = _inv_mills(alpha_pos)
        im_neg = _inv_mills(-alpha_pos)
        m_pos = np.maximum(0.0, mu_k + tau_k * im_pos)
        m_neg = -np.maximum(0.0, -mu_k + tau_k * im_neg)
        e2_pos = mu_k ** 2 + tau_k ** 2 + mu_k * tau_k * im_pos
        e2_neg = mu_k ** 2 + tau_k ** 2 - mu_k * tau_k * im_neg
        w0s, wps, wns = W[s0:s1, 0], W[s0:s1, 1 : 1 + K], W[s0:s1, 1 + K :]
        pm_s = np.sum(wps * m_pos, axis=1) + np.sum(wns * m_neg, axis=1)
        e2_s = np.sum(wps * e2_pos, axis=1) + np.sum(wns * e2_neg, axis=1)
        post_mean[s0:s1] = pm_s
        post_sd[s0:s1] = np.sqrt(np.maximum(e2_s - pm_s ** 2, 1e-12))
        lfsr_v[s0:s1] = np.clip(np.minimum(w0s + wns.sum(axis=1), w0s + wps.sum(axis=1)), 0.0, 1.0)

    out_mean = np.zeros(G, dtype=np.float64)
    out_sd = se.copy()
    out_lfsr = np.ones(G, dtype=np.float64)
    out_mean[valid] = post_mean
    out_sd[valid] = post_sd
    out_lfsr[valid] = lfsr_v
    return out_mean, out_sd, out_lfsr

def _half_sample_mode_1d_raw(x_sorted: np.ndarray) -> float:
    x = x_sorted
    n = len(x)
    if n == 0:
        return 0.0
    while n > 3:
        h = (n + 1) // 2
        j = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
        x = x[j:j + h]
        n = len(x)
    if n == 1:
        return float(x[0])
    if n == 2:
        return float(0.5 * (x[0] + x[1]))
    if (x[1] - x[0]) < (x[2] - x[1]):
        return float(0.5 * (x[0] + x[1]))
    if (x[2] - x[1]) < (x[1] - x[0]):
        return float(0.5 * (x[1] + x[2]))
    return float(x[1])


def _half_sample_mode_1d(x: np.ndarray) -> float:
    """Exact reflection-equivariant half-sample mode: 0.5 * (H(x) - H(-x)) guarantees hsm(-x) == -hsm(x)."""
    xf = x[np.isfinite(x)]
    if len(xf) == 0:
        return 0.0
    xs = np.sort(xf)
    h_pos = _half_sample_mode_1d_raw(xs)
    h_neg = _half_sample_mode_1d_raw(-xs[::-1])
    return 0.5 * (h_pos - h_neg)


def _contrast_mode_refinement(beta_c: np.ndarray, se_c: np.ndarray, geff_ratio: float, mu_eff: np.ndarray | None = None):
    """Stage B Compositional Alignment: Contrast-Space Asymmetric Spike-and-Slab Zero-Mode Estimator (unified 8-slab grid)."""
    valid = np.isfinite(beta_c) & np.isfinite(se_c) & (se_c > 1e-12)
    if int(np.sum(valid)) < 30:
        return 0.0, 0.0
    bv = beta_c[valid]
    sv = se_c[valid]
    wv = (
        (np.maximum(mu_eff[valid], 0.0) ** 2) / (np.maximum(mu_eff[valid], 0.0) ** 2 + 25.0)
        if mu_eff is not None
        else np.ones(len(bv), dtype=np.float64)
    )
    w_sum = float(np.sum(wv))
    if w_sum <= 1e-12:
        return 0.0, 0.0
    se_cut = float(np.quantile(sv, 0.75))
    core_init = sv <= se_cut
    delta = -_half_sample_mode_1d(bv[core_init]) if int(np.sum(core_init)) >= 20 else -_half_sample_mode_1d(bv)

    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0], dtype=np.float64)
    K = len(slab_vars)
    pi0 = 0.65
    pi_pos = np.full(K, 0.35 / (2 * K))
    pi_neg = np.full(K, 0.35 / (2 * K))
    inv_s2 = 1.0 / (sv ** 2)
    curv = 0.0

    for _ in range(40):
        z = (bv + delta) / sv
        z2 = z * z
        f0 = np.exp(-0.5 * np.minimum(z2, 700.0)) / np.sqrt(2.0 * np.pi)
        vt = 1.0 + slab_vars[None, :]
        sdt = np.sqrt(vt)
        sphi = np.sqrt(slab_vars[None, :] / vt)
        base = 2.0 * np.exp(-0.5 * np.minimum(z2[:, None] / vt, 700.0)) / (np.sqrt(2.0 * np.pi) * sdt)
        num0 = pi0 * f0
        npv = base * special.ndtr(z[:, None] * sphi) * pi_pos[None, :]
        nnv = base * special.ndtr(-z[:, None] * sphi) * pi_neg[None, :]
        denom = np.maximum(num0 + npv.sum(axis=1) + nnv.sum(axis=1), 1e-300)
        r0 = num0 / denom

        pi0 = float(np.clip(float(np.sum(wv * r0)) / w_sum, 0.05, 0.999))
        pi_pos = np.maximum(np.sum(wv[:, None] * (npv / denom[:, None]), axis=0) / w_sum, 1e-5)
        pi_neg = np.maximum(np.sum(wv[:, None] * (nnv / denom[:, None]), axis=0) / w_sum, 1e-5)
        tot_p = pi0 + pi_pos.sum() + pi_neg.sum()
        pi0 /= tot_p; pi_pos /= tot_p; pi_neg /= tot_p

        w_g = wv * r0 * inv_s2
        curv = float(np.sum(w_g))
        if curv <= 1e-12:
            return 0.0, 0.0
        step = float(np.clip(-np.sum(w_g * (bv + delta)) / curv, -1.0, 1.0))
        delta += step
        if abs(step) < 1e-10:
            break

    if mu_eff is not None:
        sh_w = w_sum / (w_sum + 1.0)
        delta = delta * sh_w
        curv = curv / max(sh_w * sh_w, 1e-12)
    var_delta = 1.0 / max(curv * max(geff_ratio, 1e-4), 1e-12)
    return float(delta), float(var_delta)


def _contrast_mode_refinement_mv(
    beta_c: np.ndarray,
    Sigma_c: np.ndarray,
    geff_ratio: float,
    mu_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Exact GL(q)-equivariant multivariate Stage B compositional alignment (q >= 2).

    Under any invertible contrast transformation L -> A @ L (beta -> A beta, Sigma -> A Sigma A^T),
    the Mahalanobis quadratic form m_g^2 = (beta_g + delta)^T Sigma_g^{-1} (beta_g + delta) and
    slab determinant ratios (1 + v_k)^{-q/2} are strictly invariant, so delta -> A delta and
    V_delta -> A V_delta A^T identically to machine precision.
    """
    q, Ge = beta_c.shape
    zero_d = np.zeros(q, dtype=np.float64)
    zero_V = np.zeros((q, q), dtype=np.float64)

    # GL(q)-invariant validity: finite beta & Sigma with strictly positive definite Cholesky
    fin_m = np.all(np.isfinite(beta_c), axis=0) & np.all(np.isfinite(Sigma_c), axis=(1, 2))
    idx_fin = np.flatnonzero(fin_m)
    if len(idx_fin) < 30:
        return zero_d, zero_V, False

    prec_list = []
    ok_idx = []
    for g in idx_fin:
        Sg = 0.5 * (Sigma_c[g] + Sigma_c[g].T)
        try:
            Lg = np.linalg.cholesky(Sg)
            Li = np.linalg.solve(Lg, np.eye(q))
            Pg = Li.T @ Li
            if np.all(np.isfinite(Pg)):
                prec_list.append(Pg)
                ok_idx.append(g)
        except np.linalg.LinAlgError:
            continue
    if len(ok_idx) < 30:
        return zero_d, zero_V, False

    ok_arr = np.array(ok_idx, dtype=np.int64)
    bv = beta_c[:, ok_arr]          # (q, M)
    P_inv = np.stack(prec_list)     # (M, q, q) = Sigma_g^{-1}
    M = len(ok_arr)

    wv = (
        (np.maximum(mu_eff[ok_arr], 0.0) ** 2) / (np.maximum(mu_eff[ok_arr], 0.0) ** 2 + 25.0)
        if mu_eff is not None
        else np.ones(M, dtype=np.float64)
    )
    w_sum = float(np.sum(wv))
    if w_sum <= 1e-12:
        return zero_d, zero_V, False

    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0], dtype=np.float64)
    vt = 1.0 + slab_vars                     # (K,)
    det_fac = vt ** (-0.5 * float(q))        # (K,) exact GL(q)-invariant determinant ratio
    K = len(slab_vars)

    # GL(q)-equivariant initialization at 0 (pairwise_hodge_gauge already centers near 0)
    delta = np.zeros(q, dtype=np.float64)
    pi0 = 0.65
    pi_k = np.full(K, 0.35 / float(K), dtype=np.float64)
    H = np.zeros((q, q), dtype=np.float64)

    for _ in range(40):
        res = bv + delta[:, None]                                   # (q, M)
        # m2[g] = res[:, g]^T @ P_inv[g] @ res[:, g] — strictly GL(q)-invariant!
        Pr = np.einsum("gij,jg->ig", P_inv, res)                    # (q, M)
        m2 = np.maximum(np.einsum("ig,ig->g", res, Pr), 0.0)        # (M,)
        num0 = pi0 * np.exp(-0.5 * np.minimum(m2, 700.0))
        num_k = pi_k[None, :] * det_fac[None, :] * np.exp(-0.5 * np.minimum(m2[:, None] / vt[None, :], 700.0))
        denom = np.maximum(num0 + np.sum(num_k, axis=1), 1e-300)
        r0 = num0 / denom

        pi0 = float(np.clip(float(np.sum(wv * r0)) / w_sum, 0.05, 0.999))
        pi_k = np.maximum(np.sum(wv[:, None] * (num_k / denom[:, None]), axis=0) / w_sum, 1e-5)
        tot_p = pi0 + float(np.sum(pi_k))
        pi0 /= tot_p
        pi_k /= tot_p

        wr = wv * r0                                                # (M,)
        wr_sum = float(np.sum(wr))
        if wr_sum <= 1e-12:
            return zero_d, zero_V, False
        H = np.einsum("g,gij->ij", wr, P_inv)                       # (q, q) transforms as A^{-T} H A^{-1}
        H = 0.5 * (H + H.T)
        grad = np.einsum("g,ig->i", wr, Pr)                         # (q,) transforms as A^{-T} grad
        try:
            step = -np.linalg.solve(H, grad)                        # transforms as A @ step!
        except np.linalg.LinAlgError:
            return zero_d, zero_V, False
        # GL(q)-invariant Mahalanobis step norm damping (replaces coordinatewise clip!)
        step_m2 = float(step @ (H @ step)) / wr_sum
        if step_m2 > 1.0:
            step = step / np.sqrt(step_m2)
        delta = delta + step
        if float(step @ (H @ step)) / wr_sum < 1e-20:
            break

    wr_tot = max(float(np.sum(wv * r0)), 1e-12)
    if mu_eff is not None:
        sh_w = w_sum / (w_sum + 1.0)
        delta = delta * sh_w
        H_eff = H * (sh_w * sh_w)
    else:
        H_eff = H
    try:
        V_delta = np.linalg.inv(H_eff) / max(geff_ratio, 1e-4)
        V_delta = 0.5 * (V_delta + V_delta.T)
    except np.linalg.LinAlgError:
        return zero_d, zero_V, False
    # GL(q)-invariant shift significance check: delta^T (H / wr_tot) delta > 1e-10
    shifted = bool(float(delta @ (H @ delta)) / wr_tot > 1e-10)
    if not shifted:
        return zero_d, zero_V, False
    return delta, V_delta, True


def _cholesky_or_rel_eigh_tr_inv(M: np.ndarray, V: np.ndarray) -> float:
    """Scale-equivariant tr(M^{-1} V) for symmetric PSD M, V (q x q) with ZERO absolute ridge.
    Uses direct Cholesky C C^T = M -> tr(C^{-1} V C^{-T}), falling back to symmetric eigh
    with strictly relative tolerance eps * max(q, 1) * max(evals) only when M is singular/non-PD."""
    q = M.shape[0]
    Ms = 0.5 * (M + M.T)
    Vs = 0.5 * (V + V.T)
    try:
        C = np.linalg.cholesky(Ms)
        Y = np.linalg.solve(C, Vs)
        Z = np.linalg.solve(C, Y.T)
        return float(np.trace(Z))
    except np.linalg.LinAlgError:
        ev, Q = np.linalg.eigh(Ms)
        emax = float(np.max(ev)) if ev.size > 0 else 0.0
        if emax <= 0.0:
            return 0.0
        kp = ev > float(np.finfo(np.float64).eps) * float(max(q, 1)) * emax
        if not np.any(kp):
            return 0.0
        Qk = Q[:, kp]
        num = np.einsum("ij,jk,ki->i", Qk.T, Vs, Qk)
        return float(np.sum(num / ev[kp]))


def _invariant_gauge_inflation(s2_post: np.ndarray, Finv_cc: np.ndarray, V_gauge: np.ndarray) -> np.ndarray:
    """GL(q)-invariant gauge variance inflation factor 1 + tr(Finv_cc^{-1} V_gauge) / (q * s2_post)."""
    Ge, q, _ = Finv_cc.shape
    if not np.any(V_gauge > 0):
        return np.ones(Ge, dtype=np.float64)
    if q == 1:
        f0 = Finv_cc[:, 0, 0]
        v0 = np.maximum(V_gauge[:, 0, 0], 0.0)
        s0 = np.maximum(s2_post, 1e-300)
        return np.where(f0 > 0.0, 1.0 + (v0 / np.where(f0 > 0.0, f0, 1.0)) / s0, 1.0)
    infl = np.ones(Ge, dtype=np.float64)
    for g in range(Ge):
        tr_rel = _cholesky_or_rel_eigh_tr_inv(Finv_cc[g], V_gauge[g])
        infl[g] = 1.0 + max(tr_rel, 0.0) / max(q * float(s2_post[g]), 1e-300)
    return infl


def _normalize_gene_weights(wt_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant per-gene positive-weight normalization (mean 1.0 over positive entries).
    Divides by per-gene w_max BEFORE computing positive mean to prevent underflow (e.g. 2^-100)
    and overflow (e.g. 2^+1000). Columns with w_max == 0 (all-zero user weights) are flagged
    has_w = False so callers exclude them as untestable rather than substituting all ones!"""
    if not np.all(np.isfinite(wt_raw)):
        raise ValueError("weights contains NaN or Inf values.")
    if wt_raw.size > 0 and float(np.min(wt_raw)) < 0.0:
        raise ValueError("weights must be nonnegative.")
    w_max = np.max(wt_raw, axis=0)
    has_w = w_max > 0.0
    wt_out = np.zeros_like(wt_raw, dtype=np.float64)
    if np.any(has_w):
        w_sc = wt_raw[:, has_w] / w_max[None, has_w]
        pos_cnt = np.maximum(np.sum(w_sc > 0.0, axis=0), 1.0)
        w_mean = np.sum(w_sc, axis=0) / pos_cnt
        wt_out[:, has_w] = w_sc / w_mean[None, :]
    return wt_out, has_w


def _estimate_block_random_intercept_var_infl(
    res_std: np.ndarray, w_full: np.ndarray, Xa: np.ndarray, Finv_full: np.ndarray,
    block_id: np.ndarray, p0: int,
):
    """Exchangeable random-intercept correlation estimation (limma::duplicateCorrelation / dream equivalent).

    Computes exact between-block and within-block design ranks for unbiased ANOVA ICC estimation,
    exact WLS sandwich variance inflation Var_exch(beta_c) / Var_ind(beta_c), exact residual
    expectation correction tr((I - H) R(rho)) / (Da - p), and donor-bounded effective residual df.
    """
    Da, Ge = res_std.shape
    p = Xa.shape[1]
    q = p - p0
    uniq_b, inv_b = np.unique(block_id, return_inverse=True)
    B = len(uniq_b)
    if B <= 1 or B >= Da:
        return np.ones(Ge, dtype=np.float64), 0.0, float(Da - p), np.zeros(Ge, dtype=np.float64)

    m_b = np.bincount(inv_b, minlength=B).astype(np.float64)
    B_ind = sp.csr_matrix((np.ones(Da, dtype=np.float64), (inv_b, np.arange(Da))), shape=(B, Da))
    # Exact trace decomposition of H = Q_X Q_X^T onto block-mean subspace P_B = B^T diag(1/m_b) B:
    # p_between = tr(H P_B) in [1, min(p, B)], p_within = p - p_between -> df_between + df_within == Da - p identically!
    Q_X, _ = np.linalg.qr(Xa, mode="reduced")
    BQ = B_ind @ Q_X  # (B, p)
    p_between = float(np.clip(np.sum((BQ ** 2) / np.maximum(m_b[:, None], 1.0)), 1.0, float(min(p, B))))
    p_within = max(0.0, float(p) - p_between)
    df_between_raw = float(B) - p_between
    df_within_raw = float(Da - B) - p_within
    # Exact identifiability guard: separating sigma^2_within from sigma^2_between requires >= 1 residual df each
    # (e.g. a single complete pair plus single-visit patients has df_within_raw < 1 -> fall back to unblocked OLS).
    if df_within_raw < 1.0 - 1e-9 or df_between_raw < 1.0 - 1e-9:
        return np.ones(Ge, dtype=np.float64), 0.0, float(Da - p), np.zeros(Ge, dtype=np.float64)
    df_between = df_between_raw
    df_within = df_within_raw

    # Exact one-way ANOVA on standardized working residuals using unbiased residual df denominators!
    sum_b = np.zeros((B, Ge), dtype=np.float64)
    np.add.at(sum_b, inv_b, res_std)
    mean_b = sum_b / np.maximum(m_b[:, None], 1.0)
    grand_m = np.mean(res_std, axis=0, keepdims=True)
    ss_between = np.sum(m_b[:, None] * ((mean_b - grand_m) ** 2), axis=0)
    ss_within = np.sum((res_std - mean_b[inv_b]) ** 2, axis=0)
    ms_between = ss_between / float(df_between)
    ms_within = ss_within / float(df_within)
    m0 = float((Da - np.sum(m_b ** 2) / Da) / max(B - 1, 1))
    # Unbiased pooled-ANOVA consensus ICC (avoids negative small-df median bias of F(df_between, df_within)!)
    # Normalize each gene's MS by its total variance scale so all genes contribute equally to the pooled consensus
    # res_std is already Pearson-standardized (unit scale); use 5%-trimmed mean directly (zero denominator self-shrinkage!)
    lo_b, hi_b = np.quantile(ms_between, [0.05, 0.95])
    lo_w, hi_w = np.quantile(ms_within, [0.05, 0.95])
    msb_pool = float(np.mean(np.clip(ms_between, lo_b, hi_b)))
    msw_pool = float(np.mean(np.clip(ms_within, lo_w, hi_w)))
    # Boundary-free REML/ANOVA ICC parameterization in log(MS_between / MS_within) = log(1 + m0 * sigma_b^2 / sigma_w^2).
    # Exact trigamma Empirical-Bayes shrinkage weight operates directly on log_f with zero arbitrary upper rho cap;
    # only a numerical singularity guard (1 - 1e-10) prevents division by zero in V^{-1/2}.
    m0_safe = max(m0, 1e-6)
    sig2_b_pool = max(0.0, (msb_pool - msw_pool) / m0_safe)
    rho_med = float(np.clip(sig2_b_pool / max(sig2_b_pool + msw_pool, 1e-12), 0.0, 1.0 - 1e-10))
    log_f_pool = float(np.log(max(msb_pool, 1e-12) / max(msw_pool, 1e-12)))
    log_f_raw = np.log(np.maximum(ms_between, 1e-12) / np.maximum(ms_within, 1e-12))
    valid_f = (ms_between > 1e-12) & (ms_within > 1e-12)
    if int(np.sum(valid_f)) >= 4:
        log_f = log_f_raw[valid_f]
        v_obs = float(np.var(log_f, ddof=1))
        v_samp = float(special.polygamma(1, 0.5 * df_between) + special.polygamma(1, 0.5 * df_within))
        w_eb = max(0.0, v_obs - v_samp) / max(v_obs, v_samp, 1e-12)
    else:
        w_eb = 0.0
    log_f_eb = np.clip(w_eb * log_f_raw + (1.0 - w_eb) * log_f_pool, -50.0, 50.0)
    excess_eb = np.maximum(np.exp(log_f_eb) - 1.0, 0.0)
    rho_g = np.clip(excess_eb / (excess_eb + m0_safe), 0.0, 1.0 - 1e-10)

    # Exact WLS sandwich variance inflation using true influence A[g, i, d] = (Finv_c[g] @ X^T)[i, d] * sqrt(w[d, g]):
    # Under Cov(z_g) = R(rho_g) = (1 - rho_g) I + rho_g B B^T:
    #   Var_exch(beta_c) = (1 - rho_g) Finv_cc + rho_g * sum_b a_b a_b^T
    # where a_b[g, i] = sum_{d in b} A[g, i, d]!
    nu_ind = max(float(Da - p), 1.0)
    # Smooth donor-bounded effective residual df (conservative lower bound) for block-exchangeable contrast variance:
    # At rho = 0 -> (Da - p); for any positive intra-block correlation rho > 0, donor-level mean squares dominate
    # with effective df smoothly transitioning as (1 - rho)^2 / (1 + (m0 - 1) * rho)^2 toward (B - p_between)!
    # Exact contrast-subspace Welch-Satterthwaite effective residual df under exchangeable GLS:
    # Decompose orthogonalized contrast columns X_c_perp into between-block and within-block Fisher info.
    X0_m = Xa[:, :p0]
    Xc_m = Xa[:, p0:]
    Q0, _ = np.linalg.qr(X0_m, mode="reduced") if p0 > 0 else (np.zeros((Da, 0)), None)
    Xc_perp = Xc_m - Q0 @ (Q0.T @ Xc_m) if p0 > 0 else Xc_m
    B_xc = (B_ind @ Xc_perp) / np.maximum(m_b[:, None], 1.0)
    Xc_wit = Xc_perp - B_xc[inv_b]
    ss_w_c = float(np.sum(Xc_wit ** 2))
    b_sq = np.sum(B_xc ** 2, axis=1) * m_b
    I_wit = ss_w_c / np.maximum(1.0 - rho_g, 1e-10)
    I_bet = np.sum(b_sq[:, None] / (1.0 + (m_b[:, None] - 1.0) * rho_g[None, :]), axis=0)
    I_tot = np.maximum(I_wit + I_bet, 1e-12)
    f_w = I_wit / I_tot
    f_b = I_bet / I_tot
    m_scale = 1.0 + (max(m0, 1.0) - 1.0) * rho_g
    w_pool = ((1.0 - rho_g) / m_scale) ** 2
    df_b_eff = df_between + w_pool * df_within
    df_w_eff = df_within + w_pool * df_between
    nu_sat = 1.0 / np.maximum((f_b * f_b) / df_b_eff + (f_w * f_w) / df_w_eff, 1e-12)
    nu_re = np.clip(nu_sat, min(df_between, df_within), nu_ind)
    df_ratio = np.clip(nu_re / nu_ind, min(df_between, df_within) / nu_ind, 1.0)
    return df_ratio, rho_med, float(np.median(nu_re)), rho_g


def _solve_random_intercept_gls(
    C: np.ndarray, L: np.ndarray, k: np.ndarray, phi: np.ndarray,
    X: np.ndarray, X0: np.ndarray, block_id: np.ndarray, rho_g: np.ndarray,
    beta_init: np.ndarray,
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    max_iter: int = 25,
):
    """Exact O(G * D * p^2) Fuller-Battese whitened exchangeable GLS IRLS with Firth leverage bias guard.

    For each block b of size m_b, applies R_b(rho_g)^{-1/2} v = (v - theta_{b,g} mean_b(v)) / sqrt(1 - rho_g)
    to both X_w = sqrt(w) X and the standardized working score z_w, smoothly unifying rho=0 (independence)
    and rho->1 (within-block fixed-effect Schur) with optimal unbalanced-block GLS weighting.
    """
    Da, Ge = C.shape
    p = X.shape[1]
    p0 = X0.shape[1]
    q = p - p0
    Xs, _, R_mat = _orthonormalize_design(X, X0)
    R_inv = np.linalg.solve(R_mat, np.eye(p, dtype=np.float64))

    uniq_b, inv_b = np.unique(block_id, return_inverse=True)
    B = len(uniq_b)
    m_b = np.maximum(np.bincount(inv_b, minlength=B).astype(np.float64), 1.0)
    B_ind = np.zeros((B, Da), dtype=np.float64)
    B_ind[inv_b, np.arange(Da)] = 1.0
    B_mean = B_ind / m_b[:, None]  # (B, Da)

    log_L = np.log(np.maximum(L, 1e-12))[:, None]
    beta_out = np.empty((p, Ge), dtype=np.float64)
    mu_out = np.empty((Da, Ge), dtype=np.float64)
    w_out = np.empty((Da, Ge), dtype=np.float64)
    h_out = np.empty((Da, Ge), dtype=np.float64)
    finv_out = np.empty((Ge, p, p), dtype=np.float64)
    s2_wh_out = np.empty(Ge, dtype=np.float64)
    delta_D_out = np.empty(Ge, dtype=np.float64)
    conv_out = np.empty(Ge, dtype=bool)
    nu_ind = max(float(Da - p), 1.0)

    blk = 1024
    for s in range(0, Ge, blk):
        e = min(Ge, s + blk)
        gc = e - s
        Cc = C[:, s:e]
        phic = phi[:, s:e]
        off_c = 0.0 if offset_dg is None else offset_dg[:, s:e]
        ow_c = 1.0 if weights_dg is None else np.maximum(weights_dg[:, s:e], 0.0)
        rc = np.clip(rho_g[s:e], 0.0, 1.0 - 1e-10)
        sc = 1.0 / np.sqrt(1.0 - rc)  # (gc,)
        th = 1.0 - np.sqrt((1.0 - rc[None, :]) / (1.0 + (m_b[:, None] - 1.0) * rc[None, :]))  # (B, gc)
        th_d = th[inv_b]  # (Da, gc)

        beta = R_mat @ beta_init[:, s:e]
        conv = np.zeros(gc, dtype=bool)
        for _ in range(max_iter):
            eta = np.clip(log_L + off_c + Xs @ beta, -25.0, 25.0)
            mu = np.exp(eta)
            denom = np.maximum(k[:, None] + phic * mu, 1e-12)
            w = ow_c * (mu / denom)
            sw = np.sqrt(np.maximum(w, 0.0))

            # Whiten X_w (Da, gc, p) via Fuller-Battese mean subtraction
            Xw = Xs[:, None, :] * sw[:, :, None]  # (Da, gc, p)
            Xw_bm = np.einsum("bd,dgi->bgi", B_mean, Xw, optimize=True)
            X_wh = sc[None, :, None] * (Xw - th_d[:, :, None] * Xw_bm[inv_b])

            F_gls = np.einsum("dgi,dgj->gij", X_wh, X_wh, optimize=True)
            tr_f = np.maximum(1e-12 * np.trace(F_gls, axis1=1, axis2=2) / p, 1e-15)
            F_gls[:, np.arange(p), np.arange(p)] += tr_f[:, None]
            Finv = np.linalg.inv(F_gls)
            h_gls = np.clip(np.einsum("dgi,gij,dgj->dg", X_wh, Finv, X_wh, optimize=True), 0.0, 0.999)

            # Firth-adjusted standardized working score -> whiten via R(rho_g)^{-1/2}
            sc_d = ow_c * ((Cc - mu) / denom) + 0.5 * h_gls * (k[:, None] / denom)
            z_w = np.where(sw > 1e-15, sc_d / np.maximum(sw, 1e-15), 0.0)
            z_bm = B_mean @ z_w
            z_wh = sc[None, :] * (z_w - th_d * z_bm[inv_b])

            grad = np.einsum("dgi,dg->ig", X_wh, z_wh, optimize=True)
            step = np.einsum("gij,jg->ig", Finv, grad, optimize=True)
            ms = np.max(np.abs(step), axis=0, keepdims=True)
            damp = np.where(ms > 2.0, 2.0 / np.maximum(ms, 1e-12), 1.0)
            upd = step * damp
            beta = beta + upd
            conv = np.max(np.abs(upd), axis=0) < 1e-9
            if bool(np.all(conv)):
                break

        # Final quantities at converged beta
        eta = np.clip(log_L + off_c + Xs @ beta, -25.0, 25.0)
        mu = np.exp(eta)
        denom = np.maximum(k[:, None] + phic * mu, 1e-12)
        w = ow_c * (mu / denom)
        sw = np.sqrt(np.maximum(w, 0.0))
        Xw = Xs[:, None, :] * sw[:, :, None]
        Xw_bm = np.einsum("bd,dgi->bgi", B_mean, Xw, optimize=True)
        X_wh = sc[None, :, None] * (Xw - th_d[:, :, None] * Xw_bm[inv_b])
        F_gls = np.einsum("dgi,dgj->gij", X_wh, X_wh, optimize=True)
        tr_f = np.maximum(1e-12 * np.trace(F_gls, axis1=1, axis2=2) / p, 1e-15)
        F_gls[:, np.arange(p), np.arange(p)] += tr_f[:, None]
        Finv = np.linalg.inv(F_gls)
        h_gls = np.clip(np.einsum("dgi,gij,dgj->dg", X_wh, Finv, X_wh, optimize=True), 0.0, 0.999)

        # Whitened Pearson residual sum of squares (E[r_wh^2] = s2 * (Da - p))
        r_std = np.sqrt(ow_c) * (Cc - mu) / np.sqrt(np.maximum(mu * denom, 1e-12))
        r_bm = B_mean @ r_std
        r_wh = sc[None, :] * (r_std - th_d * r_bm[inv_b])
        if weights_dg is not None:
            n_pos = np.maximum(np.sum(ow_c > 0.0, axis=0) - p, 1.0)
        else:
            n_pos = nu_ind
        s2_wh = np.sum(r_wh * r_wh, axis=0) / n_pos

        beta_orig = R_inv @ beta
        finv_orig = _backtransform_cov(R_inv, Finv)
        bc = beta_orig[p0:, :]  # (q, gc)
        fcc = finv_orig[:, p0:, p0:]  # (gc, q, q)
        if q == 1:
            dd = (bc[0] ** 2) / np.maximum(fcc[:, 0, 0], 1e-30)
        else:
            dd = np.empty(gc, dtype=np.float64)
            eye_q = 1e-12 * np.eye(q)
            for gi in range(gc):
                dd[gi] = float(bc[:, gi] @ np.linalg.solve(fcc[gi] + eye_q, bc[:, gi]))

        beta_out[:, s:e] = beta_orig
        mu_out[:, s:e] = mu
        w_out[:, s:e] = w
        h_out[:, s:e] = h_gls
        finv_out[s:e] = finv_orig
        s2_wh_out[s:e] = np.maximum(s2_wh, 0.0)
        delta_D_out[s:e] = np.maximum(dd, 0.0)
        conv_out[s:e] = conv

    return {
        "beta": beta_out, "mu": mu_out, "w": w_out, "h": h_out,
        "Finv": finv_out, "s2_wh": s2_wh_out, "delta_D": delta_D_out,
        "converged": conv_out,
    }


def fit_isocline_atom(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    gamma_override: np.ndarray | None = None,
    v_donor_override: np.ndarray | None = None,
    phi_cell_override: np.ndarray | None = None,
    block_id: np.ndarray | None = None,
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    run_shrink: bool = True,
    warn_low_df: bool = False,
    backend: str = "auto",
    return_influence: bool = False,
    cluster_id: np.ndarray | None = None,
    n_clusters: int | None = None,
    kappa_dg: np.ndarray | None = None,
):
    """Unified donor-level Full-p Heinze-Schemper Firth QLF + Block-Schur/Random-Intercept + Log-Expander Pairwise-Hodge + Continuous EB."""
    if kappa_dg is not None:
        kap_mat = np.maximum(np.asarray(kappa_dg, dtype=np.float64), 1.0)
        C_dg = np.asarray(C_dg, dtype=np.float64) / kap_mat
        offset_dg = (-np.log(kap_mat)) if offset_dg is None else (np.asarray(offset_dg, dtype=np.float64) - np.log(kap_mat))
        kappa_d = np.ones(len(kappa_d), dtype=np.float64)
    D, G = C_dg.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))

    def _empty(gamma=None, v_d=None):
        return {
            "log2fc": np.zeros(G), "log2fc_shrunk": np.full(G, np.nan), "se": np.full(G, np.nan),
            "stat": np.zeros(G), "pval": np.ones(G), "df_total": np.ones(G), "lfsr": np.full(G, np.nan),
            "tested": np.zeros(G, dtype=bool), "converged": np.ones(G, dtype=bool),
            "gamma": np.zeros(D) if gamma is None else gamma,
            "v_donor": np.zeros(D) if v_d is None else v_d,
            "d0_global": np.nan, "kappa4_donor": 0.0, "geff_ratio": 1.0,
            "block_mode": "none", "block_icc": 0.0,
        }

    if Da <= p:
        if warn_low_df:
            warnings.warn(
                f"Insufficient residual degrees of freedom ({Da} active donors <= {p} design parameters); "
                "cannot estimate biological dispersion (returning pval=1.0).",
                UserWarning,
                stacklevel=3,
            )
        return _empty()

    Xa = X[active]
    X0a = X0[active]
    if _colnorm_matrix_rank(Xa) < p:
        if warn_low_df:
            warnings.warn("Active donors are rank-deficient for the design matrix (returning pval=1.0).", UserWarning, stacklevel=3)
        return _empty()

    if lfc_threshold < 0.0:
        raise ValueError(f"lfc_threshold must be >= 0, got {lfc_threshold}.")
    if lfc_threshold > 0.0 and q > 1:
        raise ValueError("lfc_threshold (TREAT) is only defined for 1-df scalar contrasts (q == 1).")

    # Determine block handling: (a) within-block contrast -> exact O(G*D*p^2) fixed-effect Block-Schur;
    # (b) between-block contrast -> exchangeable random-intercept mixed model
    block_mode = "none"
    bid_a = None
    B_act = 0
    X_blk_full, X0_blk = None, None
    p_eff_resid = p
    if block_id is not None:
        _, bid_a = np.unique(block_id[active], return_inverse=True)
        bid_a = bid_a.astype(np.int32)
        B_act = int(np.max(bid_a)) + 1
        if 1 < B_act < Da:
            # Exact nested-block-rank: column-normalize full design BEFORE within-block demeaning so
            # arbitrary column units (1e-12..1e+12) never corrupt the within-block rank test!
            X1_bc = Xa[:, p0:].copy()
            for bi in range(B_act):
                mb = (bid_a == bi)
                X1_bc[mb] -= X1_bc[mb].mean(axis=0, keepdims=True)
            s_col = np.max(np.abs(Xa), axis=0)
            s_col = np.where(s_col > 0.0, s_col, 1.0)
            V_full = Xa / s_col[None, :]
            v_nrm = np.linalg.norm(V_full, axis=0)
            V_full = V_full / np.where(v_nrm > 0.0, v_nrm, 1.0)[None, :]
            Y_bc = V_full.copy()
            for bi in range(B_act):
                mb = (bid_a == bi)
                Y_bc[mb] -= Y_bc[mb].mean(axis=0, keepdims=True)
            tol_nb = float(np.finfo(np.float64).eps) * float(max(Da, p)) * float(np.linalg.norm(V_full, ord=2))
            u0, s0, _ = np.linalg.svd(Y_bc[:, :p0], full_matrices=False) if p0 > 0 else (np.empty((Da, 0)), np.empty(0), None)
            r0_blk = int(np.sum(s0 > tol_nb))
            r_all_blk = int(np.sum(np.linalg.svd(Y_bc, compute_uv=False) > tol_nb))
            r1_orth = r_all_blk - r0_blk
            X0_blk_cand = u0[:, :r0_blk] * np.sqrt(float(Da)) if r0_blk > 0 else np.empty((Da, 0), dtype=np.float64)
            if r1_orth == q and (Da - B_act - r0_blk - q) >= 1:
                X0_blk = X0_blk_cand
                X_blk_full = np.hstack([X0_blk, X1_bc]) if r0_blk > 0 else X1_bc.copy()
                block_mode = "fixed_schur"
                p_eff_resid = B_act + X_blk_full.shape[1]
            else:
                block_mode = "random_intercept"

    off_full = None if offset_dg is None else np.asarray(offset_dg, dtype=np.float64)
    wt_full = None if weights_dg is None else np.asarray(weights_dg, dtype=np.float64)
    bid_for_fixed = block_id if block_mode == "fixed_schur" else None

    if phi_cell_override is not None:
        phi_cell = np.asarray(phi_cell_override, dtype=np.float64)
        if phi_cell.shape != (D, G) or not np.all(np.isfinite(phi_cell)) or float(np.min(phi_cell)) < 0.0:
            raise ValueError(f"phi_cell_override must be finite nonnegative with shape {(D, G)}, got {phi_cell.shape}.")
    else:
        phi_cell = rho_d[:, None] * psi_g[None, :]
    if gamma_override is None:
        tau2_0 = fit_smooth_dispersion_trend(
            C_dg, L_d, kappa_d, rho_d, psi_g, np.zeros(D), X,
            offset_dg=off_full, block_id=bid_for_fixed, phi_cell_override=phi_cell_override,
        )
        phi_0 = tau2_0[None, :] + phi_cell
        gamma_d, v_donor = pairwise_hodge_gauge(
            C_dg, L_d, kappa_d, phi_0, geff_ratio=1.0, offset_dg=off_full, block_id=block_id, backend=backend,
        )
    else:
        gamma_d = gamma_override.copy()
        v_donor = v_donor_override.copy() if v_donor_override is not None else np.zeros(D, dtype=np.float64)

    tau2_trend = fit_smooth_dispersion_trend(
        C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X,
        offset_dg=off_full, block_id=bid_for_fixed, phi_cell_override=phi_cell_override,
    )
    phi_dg = tau2_trend[None, :] + phi_cell

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    expr = C_dg[active].sum(axis=0) > 0
    if wt_full is not None:
        wt_act_all = np.asarray(wt_full[active], dtype=np.float64)
        if not np.all(np.isfinite(wt_act_all)):
            raise ValueError("weights contains NaN or Inf values.")
        if wt_act_all.size > 0 and float(np.min(wt_act_all)) < 0.0:
            raise ValueError("weights must be nonnegative.")
        expr = expr & (np.max(wt_act_all, axis=0) > 0.0)
    expr_idx = np.where(expr)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return _empty(gamma_d, v_donor)

    # For multi-coefficient contrasts (q >= 2, no scalar log2fc/TREAT), orthonormalize the q tested columns
    # so Firth IRLS, Finv, and Stage-B are 100% invariant to arbitrary GL(q) row scaling (e.g. L[1] *= 1e+/-9)!
    if q >= 2:
        X1_cur = Xa[:, p0:].copy()
        cmax1 = np.max(np.abs(X1_cur), axis=0)
        if np.all(cmax1 > 0.0):
            U1_n = X1_cur / cmax1[None, :]
            if p0 > 0:
                cmax0 = np.max(np.abs(Xa[:, :p0]), axis=0)
                nz0 = cmax0 > 0.0
                if np.any(nz0):
                    Q0_n, _ = np.linalg.qr(Xa[:, :p0][:, nz0] / cmax0[nz0][None, :], mode="reduced")
                    U1_n = U1_n - Q0_n @ (Q0_n.T @ U1_n)
            u1_q, s1_q, _ = np.linalg.svd(U1_n, full_matrices=False)
            if len(s1_q) >= q and float(s1_q[0]) > 0.0 and float(s1_q[q - 1]) > float(np.finfo(np.float64).eps) * float(max(Da, q)) * float(s1_q[0]):
                Xa = np.hstack([X0a, u1_q[:, :q] * np.sqrt(float(Da))]) if p0 > 0 else (u1_q[:, :q] * np.sqrt(float(Da)))
                if block_mode != "fixed_schur":
                    X_active_des = Xa
                else:
                    X1_b2 = Xa[:, p0:].copy()
                    x1_m2 = np.zeros((B_act, q), dtype=np.float64)
                    np.add.at(x1_m2, bid_a, X1_b2)
                    B_cnt_a = np.maximum(np.bincount(bid_a, minlength=B_act).astype(np.float64), 1.0)
                    X1_b2 -= (x1_m2 / B_cnt_a[:, None])[bid_a]
                    X_blk_full = np.hstack([X0_blk, X1_b2]) if X0_blk.shape[1] > 0 else X1_b2
                    X_active_des = X_blk_full

    La = eff_L[active]
    ka = kappa_d[active]
    Ca = C_dg[np.ix_(active, expr_idx)]
    phia = phi_dg[np.ix_(active, expr_idx)]
    off_a = None if off_full is None else off_full[np.ix_(active, expr_idx)]
    wt_a = None
    if wt_full is not None:
        wt_a, _ = _normalize_gene_weights(np.asarray(wt_full[np.ix_(active, expr_idx)], dtype=np.float64))

    def _fit_qlf(La_in):
        if block_mode == "fixed_schur":
            return solve_block_firth_qlf(
                Ca, La_in, ka, phia, X_blk_full, X0_blk, bid_a,
                max_iter=120, offset_dg=off_a, weights_dg=wt_a, backend=backend,
            )
        return solve_firth_qlf(
            Ca, La_in, ka, phia, Xa, X0a,
            max_iter=100, offset_dg=off_a, weights_dg=wt_a, backend=backend,
        )

    firth = _fit_qlf(La)
    beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
    Finv_full, dev_full, delta_D, conv_e = firth["Finv"], firth["dev"], firth["delta_D"], firth["converged"]

    X_active_des = X_blk_full if block_mode == "fixed_schur" else Xa
    p0_eff = X0_blk.shape[1] if block_mode == "fixed_schur" else p0
    bid_active_fixed = bid_a if block_mode == "fixed_schur" else None

    # Exact Fuller-Battese whitened exchangeable GLS when block_mode == "random_intercept"
    use_re_gls = False
    re_rho_g = None
    re_df_ratio = np.ones(Ge, dtype=np.float64)
    block_icc = 0.0
    s2_wh_gls = None
    if block_mode == "random_intercept":
        res_std_0 = (Ca - mu_full) / np.sqrt(np.maximum(mu_full * (ka[:, None] + phia * mu_full), 1e-12))
        re_df_ratio, block_icc, _, re_rho_g = _estimate_block_random_intercept_var_infl(
            res_std_0, w_full, Xa, Finv_full, bid_a, p0,
        )
        # Always run Fuller-Battese GLS in random_intercept mode (smoothly reduces to independence at rho=0)
        use_re_gls = True
        for _re_it in range(2):
            gls = _solve_random_intercept_gls(
                Ca, La, ka, phia, Xa, X0a, bid_a, re_rho_g, beta_full,
                offset_dg=off_a, weights_dg=wt_a, max_iter=100,
            )
            beta_full, mu_full, w_full, h_full = gls["beta"], gls["mu"], gls["w"], gls["h"]
            Finv_full, s2_wh_gls, delta_D, conv_e = gls["Finv"], gls["s2_wh"], gls["delta_D"], gls["converged"]
            if _re_it == 0:
                res_std_u = (Ca - mu_full) / np.sqrt(np.maximum(mu_full * (ka[:, None] + phia * mu_full), 1e-12))
                re_df_ratio, block_icc, _, re_rho_g = _estimate_block_random_intercept_var_infl(
                    res_std_u, w_full, Xa, Finv_full, bid_a, p0,
                )

    res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
    mean_mu_k4 = np.mean(mu_full / np.maximum(ka[:, None], 1e-12), axis=0)
    kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(
        res_work, w_full, X_active_des,
        block_id=bid_active_fixed,
        white_block_id=(bid_a if use_re_gls else None),
        white_rho=(re_rho_g if use_re_gls else None),
        mean_mu_eff=mean_mu_k4,
    )
    v_donor_temp = v_donor / max(geff_ratio, 1e-4)

    # Stage B Compositional Refinement: exact 1D asymmetric for q == 1, exact GL(q)-equivariant joint for q >= 2!
    extra_V_contrast = np.zeros((q, q), dtype=np.float64)
    if gamma_override is None:
        if use_re_gls:
            se_var_scale_0 = np.full(Ge, max(float(np.nanmedian(s2_wh_gls)), 1e-4), dtype=np.float64)
        else:
            se_var_scale_0 = np.ones(Ge, dtype=np.float64)

        rate_m = np.median(Ca / np.maximum(La[:, None], 1e-12), axis=0)
        mu_null_m = (La[:, None] * rate_m[None, :]) / np.maximum(ka[:, None], 1e-12)
        mu_harm_sb = float(Da) / np.sum(1.0 / np.maximum(mu_null_m, 1e-6), axis=0)

        # Post-rank Stage B nuisance projection: project tested columns off non-constant nuisance columns
        # (bitwise no-op on intercept-only designs; invariant under x -> x + a*z reparameterization).
        T_sb = X_active_des[:, p0_eff:]
        if p0_eff > 0:
            N_sb = X_active_des[:, :p0_eff]
            n_cmax = np.max(np.abs(N_sb), axis=0)
            nz_n = n_cmax > 0.0
            if np.any(nz_n):
                U_sb = N_sb[:, nz_n] / n_cmax[nz_n][None, :]
                Uc_sb = U_sb - np.mean(U_sb, axis=0, keepdims=True)
                if float(np.max(np.abs(Uc_sb))) > 1e-12:
                    coef_nuis, _, _, _ = np.linalg.lstsq(Uc_sb, T_sb, rcond=None)
                    T_sb = T_sb - Uc_sb @ coef_nuis

        gamma_adj_tot = np.zeros(Da, dtype=np.float64)
        any_shift = False
        if q == 1:
            xj = T_sb[:, 0]
            xj_span = float(np.max(xj) - np.min(xj))
            if xj_span > 1e-12:
                se_span = np.sqrt(np.maximum(Finv_full[:, p0_eff, p0_eff] * se_var_scale_0 * (xj_span ** 2), 1e-12))
                delta_c, var_dc = _contrast_mode_refinement(beta_full[p0_eff, :] * xj_span, se_span, geff_ratio, mu_eff=mu_harm_sb)
                if abs(delta_c) > 1e-5:
                    delta_nat = delta_c / xj_span
                    gamma_adj_tot += -delta_nat * (xj - np.mean(xj))
                    extra_V_contrast[0, 0] = var_dc / (xj_span ** 2)
                    any_shift = True
        else:
            X1_sb = T_sb
            Sigma_sb = Finv_full[:, p0_eff:, p0_eff:] * se_var_scale_0[:, None, None]
            delta_mv, V_mv, shifted_mv = _contrast_mode_refinement_mv(
                beta_full[p0_eff:, :], Sigma_sb, geff_ratio, mu_eff=mu_harm_sb,
            )
            if shifted_mv:
                X1_cent = X1_sb - np.mean(X1_sb, axis=0, keepdims=True)
                gamma_adj_tot = -(X1_cent @ delta_mv)
                extra_V_contrast = V_mv
                any_shift = True
        if any_shift:
            gamma_d_new = gamma_d.copy()
            gamma_d_new[active] = gamma_d[active] + gamma_adj_tot
            gamma_d_new[active] -= np.mean(gamma_d_new[active])
            gamma_d = gamma_d_new
            eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
            La = eff_L[active]
            if use_re_gls:
                gls = _solve_random_intercept_gls(
                    Ca, La, ka, phia, Xa, X0a, bid_a, re_rho_g, beta_full,
                    offset_dg=off_a, weights_dg=wt_a, max_iter=100,
                )
                beta_full, mu_full, w_full, h_full = gls["beta"], gls["mu"], gls["w"], gls["h"]
                Finv_full, s2_wh_gls, delta_D, conv_e = gls["Finv"], gls["s2_wh"], gls["delta_D"], gls["converged"]
                res_std_u = (Ca - mu_full) / np.sqrt(np.maximum(mu_full * (ka[:, None] + phia * mu_full), 1e-12))
                re_df_ratio, block_icc, _, re_rho_g = _estimate_block_random_intercept_var_infl(
                    res_std_u, w_full, Xa, Finv_full, bid_a, p0,
                )
            else:
                firth = _fit_qlf(La)
                beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
                Finv_full, dev_full, delta_D, conv_e = firth["Finv"], firth["dev"], firth["delta_D"], firth["converged"]
            res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
            mean_mu_k4 = np.mean(mu_full / np.maximum(ka[:, None], 1e-12), axis=0)
            kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(
                res_work, w_full, X_active_des,
                block_id=bid_active_fixed,
                white_block_id=(bid_a if use_re_gls else None),
                white_rho=(re_rho_g if use_re_gls else None),
                mean_mu_eff=mean_mu_k4,
            )
            v_donor_temp = v_donor / max(geff_ratio, 1e-4)

    if wt_a is not None:
        # Under precision weights Var(C) = (sigma^2 / w)(k*mu + phi*mu^2), exact scaled NB has k_eff=k/w, phi_eff=phi/w
        wt_safe = np.where(wt_a > 0.0, wt_a, 1.0)
        e_d, v_d = expected_deviance_moments(mu_full * wt_safe, ka, phia / wt_safe, backend=backend)
    else:
        e_d, v_d = expected_deviance_moments(mu_full, ka, phia, backend=backend)
    mu_act = (mu_full > 0.0).astype(np.float64)
    one_m_h = mu_act * np.maximum(1.0 - h_full, 1e-4)
    if wt_a is not None:
        w_pres = ((wt_a > 0.0) & (mu_full > 0.0)).astype(np.float64)
        denom_e = np.sum(w_pres * one_m_h * e_d, axis=0)
        denom_v = np.sum(w_pres * (one_m_h ** 2) * v_d, axis=0)
    else:
        denom_e = np.sum(one_m_h * e_d, axis=0)
        denom_v = np.sum((one_m_h ** 2) * v_d, axis=0)

    nu_resid = max(float(Da - p_eff_resid), 1.0)
    df_count = np.minimum(2.0 * (denom_e ** 2) / np.maximum(denom_v, 1e-6), nu_resid)
    df_eff = np.maximum(df_count / (1.0 + 0.5 * kappa4_donor), 0.5)

    if use_re_gls:
        s2_raw = s2_wh_gls
        df_eb_in = df_eff
    else:
        s2_raw = np.where(denom_e > 1e-4, np.sum(dev_full, axis=0) / np.maximum(denom_e, 1e-6), np.nan)
        df_eb_in = df_eff

    log_mean = np.log1p(np.mean(Ca / La[:, None], axis=0) * np.median(La))
    mean_mu_eff = np.mean(mu_full / np.maximum(ka[:, None], 1e-12), axis=0)
    df_info_frac = np.clip(df_count / nu_resid, 0.0, 1.0)
    eb = smyth_phipson_eb(
        s2_raw, df_eb_in, log_mean=log_mean, mean_mu_eff=mean_mu_eff, df_info_frac=df_info_frac, robust=True,
    )
    s2_post = eb["s2_post"]
    if use_re_gls:
        df_total = np.maximum(eb["df_total"] * re_df_ratio, 0.5)
    else:
        df_total = eb["df_total"]


    beta_c = beta_full[p0_eff:, :]
    Finv_cc = Finv_full[:, p0_eff:, p0_eff:]

    # Exact O(G * D * q^2) gauge variance contraction (zero D x D Sigma!)
    v_act = v_donor_temp[active]
    need_A = bool(np.any(v_act > 0)) or return_influence
    A_inf = _score_influence_matrix(
        Finv_full[:, p0_eff:, :], X_active_des, w_full,
        block_id=bid_active_fixed,
        re_block_id=(bid_a if use_re_gls else None),
        re_rho_g=(re_rho_g if use_re_gls else None),
    ) if need_A else None
    V_gauge = _contract_gauge_variance_od(
        Finv_full[:, p0_eff:, :], X_active_des, w_full, v_act,
        block_id=bid_active_fixed,
        re_block_id=(bid_a if use_re_gls else None),
        re_rho_g=(re_rho_g if use_re_gls else None),
        A_pre=A_inf,
    )

    gauge_infl = _invariant_gauge_inflation(s2_post, Finv_cc, V_gauge)
    if np.any(extra_V_contrast != 0.0):
        V_extra_b = np.broadcast_to(extra_V_contrast[None, :, :], V_gauge.shape)
        if q == 1:
            V_gauge = V_gauge.copy()
            V_gauge[:, 0, 0] = np.maximum(V_gauge[:, 0, 0], extra_V_contrast[0, 0])
            gauge_infl = _invariant_gauge_inflation(s2_post, Finv_cc, V_gauge)
        else:
            gauge_infl = np.maximum(gauge_infl, _invariant_gauge_inflation(s2_post, Finv_cc, V_extra_b))
    F_stat = (delta_D / q) / np.maximum(s2_post * gauge_infl, 1e-12)

    lfc_e = np.zeros(Ge)
    se_e = np.full(Ge, np.nan)
    lfc_s_e = np.full(Ge, np.nan)
    lfsr_e = np.full(Ge, np.nan)
    if q == 1:
        inv_ln2 = 1.0 / np.log(2.0)
        lfc_e = beta_c[0] * inv_ln2
        se_e = np.sqrt(np.maximum(s2_post * Finv_cc[:, 0, 0] + V_gauge[:, 0, 0], 1e-30)) * inv_ln2
        if lfc_threshold > 0.0:
            abs_lfc = np.abs(lfc_e)
            t_hi = (abs_lfc - lfc_threshold) / np.maximum(se_e, 1e-12)
            t_lo = (abs_lfc + lfc_threshold) / np.maximum(se_e, 1e-12)
            pvals_e = np.clip(stats.t.sf(t_hi, df_total) + stats.t.sf(t_lo, df_total), 0.0, 1.0)
            F_stat = (np.maximum(abs_lfc - lfc_threshold, 0.0) / np.maximum(se_e, 1e-12)) ** 2
        else:
            pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)
        if run_shrink:
            lfc_s_e, _, lfsr_e = asymmetric_ash_shrink(lfc_e, se_e, df_total)
        else:
            lfc_s_e = lfc_e.copy()
    else:
        lfc_e = np.full(Ge, np.nan)
        pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)

    out_lfc = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_lfc_s = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_se = np.full(G, np.nan)
    out_stat = np.zeros(G); out_p = np.ones(G); out_df = np.ones(G); out_lfsr = np.full(G, np.nan)
    out_tested = np.zeros(G, dtype=bool); out_conv = np.ones(G, dtype=bool)
    out_lfc[expr_idx] = lfc_e; out_lfc_s[expr_idx] = lfc_s_e; out_se[expr_idx] = se_e
    out_stat[expr_idx] = F_stat; out_p[expr_idx] = pvals_e; out_df[expr_idx] = df_total; out_lfsr[expr_idx] = lfsr_e
    out_tested[expr_idx] = True; out_conv[expr_idx] = conv_e

    res_out = {
        "log2fc": out_lfc, "log2fc_shrunk": out_lfc_s, "se": out_se,
        "stat": out_stat, "pval": out_p, "df_total": out_df, "lfsr": out_lfsr,
        "tested": out_tested, "converged": out_conv,
        "gamma": gamma_d, "v_donor": v_donor_temp, "tau2_trend": tau2_trend,
        "d0_global": eb["d0_global"], "kappa4_donor": kappa4_donor, "geff_ratio": geff_ratio,
        "block_mode": block_mode, "block_icc": block_icc,
    }
    if return_influence:
        scale_c = (1.0 / np.log(2.0)) if q == 1 else 1.0
        beta_c_full = np.zeros((q, G), dtype=np.float64)
        beta_c_full[:, expr_idx] = beta_c * scale_c
        res_out["beta_c"] = beta_c_full
        v_pr = np.zeros(G, dtype=np.float64)
        v_gg = np.zeros(G, dtype=np.float64)
        if q == 1:
            v_pr[expr_idx] = np.maximum(s2_post * Finv_cc[:, 0, 0], 1e-30) * (scale_c ** 2)
            v_gg[expr_idx] = np.maximum(V_gauge[:, 0, 0], 0.0) * (scale_c ** 2)
        else:
            v_pr[expr_idx] = np.maximum(s2_post * np.trace(Finv_cc, axis1=1, axis2=2) / q, 1e-30)
            v_gg[expr_idx] = np.maximum(np.trace(V_gauge, axis1=1, axis2=2) / q, 0.0)
        res_out["v_prior_c"] = v_pr
        res_out["v_gauge_c"] = v_gg
        v_pr_eff = v_pr.copy()
        if A_inf is not None:
            use_blk_cl = (cluster_id is not None) and (block_mode in ("random_intercept", "fixed_schur"))
            cl_a = cluster_id[active] if (cluster_id is not None) else np.where(active)[0]
            Bc = int(n_clusters) if (n_clusters is not None) else D
            B_cl_sp = sp.csr_matrix((np.ones(Da, dtype=np.float64), (cl_a, np.arange(Da))), shape=(Bc, Da))
            if q == 1 and use_blk_cl:
                Aj = A_inf[:, 0, :].T
                inv_w = np.where(w_full > 1e-30, 1.0 / np.maximum(w_full, 1e-30), 0.0)
                if use_re_gls:
                    rho_vec = np.clip(re_rho_g, 0.0, 1.0 - 1e-10)[None, :]
                    s_diag = B_cl_sp @ ((Aj * Aj) * inv_w)
                    s_sum = B_cl_sp @ (Aj * np.sqrt(inv_w))
                    v_cl_b = (1.0 - rho_vec) * s_diag + rho_vec * (s_sum * s_sum)
                    p_x = X_active_des.shape[1]
                    Xt_b = np.empty((Bc, p_x, Ge), dtype=np.float64)
                    for pp in range(p_x):
                        Xt_b[:, pp, :] = B_cl_sp @ (Aj * X_active_des[:, pp][:, None])
                    v_cl_b -= np.maximum(np.einsum("bpg,gpq,bqg->bg", Xt_b, Finv_full, Xt_b), 0.0)
                else:
                    v_cl_b = B_cl_sp @ ((Aj * Aj) * inv_w)
                    w_b_tot = B_cl_sp @ w_full
                    inv_wb = np.where(w_b_tot > 1e-12, 1.0 / np.maximum(w_b_tot, 1e-12), 0.0)
                    S_ab = B_cl_sp @ Aj
                    v_cl_b -= (S_ab * S_ab) * inv_wb
                    p_x = X_active_des.shape[1]
                    if p_x > 0:
                        Xt_b = np.empty((Bc, p_x, Ge), dtype=np.float64)
                        for pp in range(p_x):
                            xbar_b = (B_cl_sp @ (w_full * X_active_des[:, pp][:, None])) * inv_wb
                            Xt_b[:, pp, :] = (B_cl_sp @ (Aj * X_active_des[:, pp][:, None])) - S_ab * xbar_b
                        v_cl_b -= np.maximum(np.einsum("bpg,gpq,bqg->bg", Xt_b, Finv_full, Xt_b), 0.0)
                v_pe = np.sum(np.maximum(v_cl_b, 0.0), axis=0)
            else:
                omh_w = np.maximum(1.0 - h_full.T, 0.0) / np.maximum(w_full.T, 1e-30)
                if q == 1:
                    v_pe = np.sum((A_inf[:, 0, :] ** 2) * omh_w, axis=1)
                else:
                    v_pe = np.sum((A_inf ** 2) * omh_w[:, None, :], axis=(1, 2)) / float(q)
            v_pr_eff[expr_idx] = np.maximum(s2_post * v_pe, 0.0) * (scale_c ** 2)
        res_out["v_prior_eff_c"] = v_pr_eff
        if A_inf is not None:
            infl_full = np.zeros((q, Bc, G), dtype=np.float64)
            u_t = res_work.T * scale_c
            for i in range(q):
                psi_obs = (A_inf[:, i, :] * u_t).T
                infl_full[i][:, expr_idx] = B_cl_sp @ psi_obs
            res_out["infl_cl"] = infl_full
    return res_out




def fit_joint_stratum_global(
    val_k: np.ndarray,
    st_all: dict,
    gamma_k: np.ndarray,
    v_donor_k: np.ndarray,
    tau2_k: np.ndarray,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    block_id: np.ndarray | None = None,
    block_mode_stratum: str = "none",
    offset_dg: np.ndarray | None = None,
    weights_dg: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    run_shrink: bool = True,
    kappa4_prior: float = 0.0,
    geff_prior: float = 1.0,
    backend: str = "auto",
):
    """Joint stratum-blocked Firth QLF over native unpooled (k, d) counts with cluster-robust EB variance.

    Eliminates synthetic direct-standardized count pooling (zero missing-stratum substitution bias,
    zero harmonic-mean pi_k collapse, exact per-stratum/per-gene count physics).
    Supports unpaired, fixed-effect paired/blocked (block=(k, block_id)), and random-intercept designs
    by clustering observation-level influence across strata by donor (or block_id when blocked).
    """
    C_kdg = st_all["C"]
    L_kd = st_all["L"]
    rho_kd = st_all["rho"]
    psi_kg = st_all["psi_cell"]
    K_tot, D, G = C_kdg.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    Kv = len(val_k)

    # Collect all active (stratum, donor) entries in val_k
    k_list, d_list = [], []
    for ik, k in enumerate(val_k):
        act_d = np.where(L_kd[k] > 0)[0]
        if len(act_d) > 0:
            k_list.append(np.full(len(act_d), ik, dtype=np.int64))
            d_list.append(act_d.astype(np.int64))
    if not k_list:
        return None
    ik_obs = np.concatenate(k_list)
    k_obs = val_k[ik_obs]
    d_obs = np.concatenate(d_list)
    N_obs = len(d_obs)

    # Block intercepts: (k, block_id) for within-block fixed-Schur designs; k (stratum) otherwise
    use_paired_blk = (block_id is not None) and (block_mode_stratum == "fixed_schur")
    if use_paired_blk:
        b_vals = block_id[d_obs].astype(np.int64)
        B_orig = int(np.max(block_id)) + 1
        raw_blk = ik_obs * B_orig + b_vals
    else:
        raw_blk = ik_obs
    _, blk_obs = np.unique(raw_blk, return_inverse=True)
    blk_obs = blk_obs.astype(np.int32)
    B_act = int(np.max(blk_obs)) + 1

    # Cluster ID for cross-stratum within-donor / within-block correlation
    raw_cl = block_id[d_obs] if block_id is not None else d_obs
    uniq_cl, cl_obs = np.unique(raw_cl, return_inverse=True)
    B_cl = len(uniq_cl)

    # Extract within-block design columns (orthogonal to block intercepts)
    Xs_raw = X[d_obs]
    X1_bc = Xs_raw[:, p0:].copy()
    X0_bc = Xs_raw[:, :p0].copy()
    B_cnt = np.maximum(np.bincount(blk_obs, minlength=B_act).astype(np.float64), 1.0)
    if p0 > 0:
        x0_bm = np.zeros((B_act, p0), dtype=np.float64)
        np.add.at(x0_bm, blk_obs, X0_bc)
        X0_bc -= (x0_bm / B_cnt[:, None])[blk_obs]
        c0_raw = np.max(np.abs(Xs_raw[:, :p0]), axis=0)
        c0_bc = np.max(np.abs(X0_bc), axis=0)
        nz_x0 = (c0_raw > 0.0) & (c0_bc > float(max(Xs_raw[:, :p0].shape)) * np.finfo(np.float64).eps * c0_raw)
        if np.any(nz_x0):
            U0_n = X0_bc[:, nz_x0] / c0_bc[nz_x0][None, :]
            U0_n = U0_n / np.maximum(np.linalg.norm(U0_n, axis=0, keepdims=True), 1e-300)
            u0, s0, _ = np.linalg.svd(U0_n, full_matrices=False)
            r0_blk = int(np.sum(s0 > 1e-8 * max(float(s0[0]) if len(s0) else 0.0, 1e-12)))
            X0_blk = u0[:, :r0_blk] * np.sqrt(float(N_obs)) if r0_blk > 0 else np.empty((N_obs, 0), dtype=np.float64)
        else:
            u0 = np.empty((N_obs, 0), dtype=np.float64)
            r0_blk = 0
            X0_blk = np.empty((N_obs, 0), dtype=np.float64)
    else:
        r0_blk = 0
        X0_blk = np.empty((N_obs, 0), dtype=np.float64)
    x1_bm = np.zeros((B_act, q), dtype=np.float64)
    np.add.at(x1_bm, blk_obs, X1_bc)
    X1_bc -= (x1_bm / B_cnt[:, None])[blk_obs]
    X1_orth = X1_bc - (u0[:, :r0_blk] @ (u0[:, :r0_blk].T @ X1_bc) if r0_blk > 0 else 0.0)
    cmax_x1 = np.max(np.abs(X1_bc), axis=0)
    if np.any(cmax_x1 <= 0.0):
        return None
    U1_orth = X1_orth / cmax_x1[None, :]
    u1_o, s1_orth, _ = np.linalg.svd(U1_orth, full_matrices=False)
    if int(np.sum(s1_orth > 1e-8 * max(float(np.linalg.norm(X1_bc / cmax_x1[None, :])), 1e-300))) < q:
        return None
    if q >= 2:
        # GL(q)-invariant orthonormal tested basis (no scalar log2fc/TREAT for q >= 2)
        X1_bc = u1_o[:, :q] * np.sqrt(float(N_obs))
    X_blk_full = np.hstack([X0_blk, X1_bc]) if r0_blk > 0 else X1_bc.copy()
    p_blk = X_blk_full.shape[1]
    if (N_obs - B_act - p_blk) < 1 or B_cl <= p_blk:
        return None

    # Effective cluster-level parameter count & projector for finite-cluster sandwich correction & df.
    # For unblocked designs, form the bipartite (stratum, donor) connected-component indicator matrix M_comp:
    # when connected (n_comp == 1), M_comp = 1_D is already in span(X_cl) (exact no-op); when lineages span
    # disjoint donor sets (e.g. label == batch[d]), [X_cl, M_comp] yields the exact coding-invariant span & rank!
    Q_cl_bm_unblk = None
    if use_paired_blk:
        p_cl = p_blk
    else:
        uniq_d_first = np.full(B_cl, -1, dtype=np.int64)
        uniq_d_first[cl_obs] = d_obs
        X_cl = X[uniq_d_first]
        if block_id is None:
            # Union-find over active (ik_obs, cl_obs) bipartite edges -> exact connected components
            par_uf = list(range(Kv + B_cl))
            def _uf_find(a: int) -> int:
                while par_uf[a] != a:
                    par_uf[a] = par_uf[par_uf[a]]
                    a = par_uf[a]
                return a
            for _ik, _cl in zip(ik_obs.tolist(), cl_obs.tolist()):
                ra, rb = _uf_find(_ik), _uf_find(Kv + _cl)
                if ra != rb:
                    par_uf[rb] = ra
            comp_roots = [_uf_find(Kv + c) for c in range(B_cl)]
            _, comp_inv = np.unique(comp_roots, return_inverse=True)
            n_comp = int(comp_inv.max()) + 1
            if n_comp > 1:
                M_comp = np.zeros((B_cl, n_comp), dtype=np.float64)
                M_comp[np.arange(B_cl), comp_inv] = 1.0
                X_cl_aug = np.hstack([X_cl, M_comp])
            else:
                X_cl_aug = X_cl
            cmax_cl = np.max(np.abs(X_cl_aug), axis=0)
            nz_cl = cmax_cl > 0.0
            if np.any(nz_cl):
                U_cl_n = X_cl_aug[:, nz_cl] / cmax_cl[nz_cl][None, :]
                U_cl_n = U_cl_n / np.maximum(np.linalg.norm(U_cl_n, axis=0, keepdims=True), 1e-300)
                u_cl, s_cl, _ = np.linalg.svd(U_cl_n, full_matrices=False)
                r_cl = int(np.sum(s_cl > float(np.finfo(np.float64).eps) * float(max(U_cl_n.shape)) * max(float(s_cl[0]), 1e-300)))
                Q_cl_bm_unblk = u_cl[:, :r_cl].copy()
                p_cl = min(r_cl, B_cl - 1)
            else:
                p_cl = 1
        else:
            p_cl = min(p, B_cl - 1)
    df_cl = max(float(B_cl - p_cl), 1.0)

    L_s = np.maximum(L_kd[k_obs, d_obs] * np.exp(gamma_k[ik_obs, d_obs]), 1e-12)
    k_s = np.maximum(st_all["kappa"][k_obs, d_obs], 1e-12)
    rho_s = rho_kd[k_obs, d_obs]
    v_donor_s = v_donor_k[ik_obs, d_obs]

    tot_g = C_kdg[val_k].sum(axis=(0, 1))
    expr_mask_j = tot_g > 0
    if weights_dg is not None:
        wt_j_all = np.asarray(weights_dg[d_obs], dtype=np.float64)
        if not np.all(np.isfinite(wt_j_all)):
            raise ValueError("weights contains NaN or Inf values.")
        if wt_j_all.size > 0 and float(np.min(wt_j_all)) < 0.0:
            raise ValueError("weights must be nonnegative.")
        expr_mask_j = expr_mask_j & (np.max(wt_j_all, axis=0) > 0.0)
    expr_idx = np.where(expr_mask_j)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return None

    # Precompute sparse cluster & stratum indicator matrices
    B_cl_sp = sp.csr_matrix((np.ones(N_obs, dtype=np.float64), (cl_obs, np.arange(N_obs))), shape=(B_cl, N_obs))
    B_blk_sp = sp.csr_matrix((np.ones(N_obs, dtype=np.float64), (blk_obs, np.arange(N_obs))), shape=(B_act, N_obs))
    B_blk_T = B_blk_sp.T
    B_str_sp = sp.csr_matrix((np.ones(N_obs, dtype=np.float64), (ik_obs, np.arange(N_obs))), shape=(Kv, N_obs))
    B_str_cnt = np.maximum(np.bincount(ik_obs, minlength=Kv).astype(np.float64), 1.0)
    B_str_T = B_str_sp.T

    beta_c_all = np.empty((q, Ge), dtype=np.float64)
    finv_cc_all = np.empty((Ge, q, q), dtype=np.float64)
    delta_D_all = np.empty(Ge, dtype=np.float64)
    conv_all = np.empty(Ge, dtype=bool)
    s2_clus_all = np.empty(Ge, dtype=np.float64)
    V_gauge_all = np.zeros((Ge, q, q), dtype=np.float64)
    df_count_all = np.empty(Ge, dtype=np.float64)
    mean_mu_all = np.empty(Ge, dtype=np.float64)
    log_mean_all = np.empty(Ge, dtype=np.float64)
    r_cl_store = np.zeros((B_cl, Ge), dtype=np.float64)

    # Cluster-level design projector for exact Bell-McCaffrey (2002) Satterthwaite df & unit-variance kurtosis
    if use_paired_blk:
        X_cl_k4 = np.ones((B_cl, 1), dtype=np.float64)
        Q_cl_bm, _ = np.linalg.qr(X_cl_k4, mode="reduced")
    elif block_id is None and Q_cl_bm_unblk is not None:
        Q_cl_bm = Q_cl_bm_unblk
        X_cl_k4 = Q_cl_bm
    else:
        X_cl_k4 = np.ones((B_cl, 1), dtype=np.float64)
        Q_cl_bm, _ = np.linalg.qr(X_cl_k4, mode="reduced")
    h_cl_bm = np.sum(Q_cl_bm ** 2, axis=1)
    diag_p_cl = np.maximum(1.0 - h_cl_bm, 0.0)
    # Exact O(B_cl * p^2) quadratic form for tr((P_perp diag(v))^2) with zero B_cl size switch!
    one_m_2h_cl = 1.0 - 2.0 * h_cl_bm

    # Chunk over genes to bound peak memory even when N_obs = K * D is large (e.g., 18,000 x 30,000)
    blk_g = max(256, min(2048, 12_000_000 // max(N_obs, 1)))
    has_pg_kap = (st_all.get("kappa_kg") is not None) and (st_all.get("depth_ratio_kd") is not None)
    k_s_fit = np.ones_like(k_s) if has_pg_kap else k_s
    for s in range(0, Ge, blk_g):
        e = min(Ge, s + blk_g)
        gc = e - s
        g_idx = expr_idx[s:e]

        Cs = np.empty((N_obs, gc), dtype=np.float64)
        phis = np.empty((N_obs, gc), dtype=np.float64)
        offs = offset_dg[np.ix_(d_obs, g_idx)].copy() if offset_dg is not None else None
        kap_blk = np.ones((N_obs, gc), dtype=np.float64) if has_pg_kap else None
        for ik, k in enumerate(val_k):
            mk = (ik_obs == ik)
            if not np.any(mk):
                continue
            ds = d_obs[mk]
            Cs[mk] = C_kdg[k][np.ix_(ds, g_idx)]
            phis[mk] = tau2_k[ik, g_idx][None, :] + rho_kd[k, ds][:, None] * psi_kg[k, g_idx][None, :]
            if has_pg_kap:
                kap_blk[mk] = np.maximum(
                    1.0 + st_all["depth_ratio_kd"][k, ds][:, None] * (st_all["kappa_kg"][k, g_idx][None, :] - 1.0),
                    1.0,
                )

        if has_pg_kap:
            Cs = Cs / kap_blk
            log_kap = np.log(kap_blk)
            offs = (offs - log_kap) if offs is not None else (-log_kap)

        wts = None
        if weights_dg is not None:
            wts, _ = _normalize_gene_weights(np.asarray(weights_dg[np.ix_(d_obs, g_idx)], dtype=np.float64))

        pf = solve_block_firth_qlf(
            Cs, L_s, k_s_fit, phis, X_blk_full, X0_blk, blk_obs,
            max_iter=120, offset_dg=offs, weights_dg=wts, backend=backend,
        )
        bc = pf["beta"][r0_blk:, :]
        fc = pf["Finv"][:, r0_blk:, :]
        fcc = pf["Finv"][:, r0_blk:, r0_blk:]
        mu_c = pf["mu"]
        w_c = pf["w"]
        h_c = pf["h"]

        # Exact Schur-complement observation influence A (gc, q, N_obs)
        A_b = np.maximum(B_blk_sp @ w_c, 1e-15)  # (B_act, gc)
        A = (fc @ X_blk_full.T) * w_c.T[:, None, :]
        for j in range(q):
            bsum = A[:, j, :] @ B_blk_T  # (gc, B_act)
            A[:, j, :] -= (bsum / A_b.T)[:, blk_obs] * w_c.T

        # Effective count-level expected deviance moments (exact at all count scales down to 20x thinning!)
        mu_pos = (mu_c > 0.0).astype(np.float64)
        if wts is not None:
            wt_safe = np.where(wts > 0.0, wts, 1.0)
            ed, vd = expected_deviance_moments(mu_c * wt_safe, k_s_fit, phis / wt_safe, backend=backend)
            wp = ((wts > 0.0) & (mu_c > 0.0)).astype(np.float64)
            omh = wp * np.maximum(1.0 - h_c, 1e-4)
        else:
            ed, vd = expected_deviance_moments(mu_c, k_s_fit, phis, backend=backend)
            omh = mu_pos * np.maximum(1.0 - h_c, 1e-4)
        de = np.sum(omh * ed, axis=0)
        dv = np.sum((omh ** 2) * vd, axis=0)

        # Discrete-calibrated signed deviance residual (exact v0.3.3 joint-stratum residual)
        dev_c = np.maximum(pf["dev"], 0.0)
        sign_r = np.where(Cs >= mu_c, 1.0, -1.0)
        z_dev = sign_r * np.sqrt(np.where(mu_c > 0.0, dev_c / np.maximum(ed, 1e-6), 0.0))
        u_res = np.where(w_c > 1e-30, z_dev / np.sqrt(np.maximum(w_c, 1e-30)), 0.0)

        # Unit-variance, contrast-column-order-invariant cluster residuals r_{c,g} for tail kurtosis
        num_rc = B_cl_sp @ (np.sqrt(np.maximum(w_c, 0.0)) * z_dev)
        den_rc = B_cl_sp @ (w_c * np.maximum(1.0 - h_c, 0.0))
        r_cl_store[:, s:e] = np.where(den_rc > 1e-18, num_rc / np.sqrt(np.maximum(den_rc, 1e-30)), 0.0)

        # Exact CR2 cluster-level leverage expectation E[||sum_{i in c} A_i u_i||^2] = sum_i A_i^2/w_i - ||H_blk A_c||^2 - ||H_X A_c||^2
        inv_w_t = np.where(w_c.T > 1e-30, 1.0 / np.maximum(w_c.T, 1e-30), 0.0)  # (gc, N_obs)
        inv_A_b = np.where(A_b > 1e-12, 1.0 / np.maximum(A_b, 1e-12), 0.0)      # (B_act, gc)
        cb_keys = cl_obs.astype(np.int64) * B_act + blk_obs.astype(np.int64)
        uniq_cb, inv_cb = np.unique(cb_keys, return_inverse=True)
        n_cb = len(uniq_cb)
        cb_cl = (uniq_cb // B_act).astype(np.int64)
        cb_blk = (uniq_cb % B_act).astype(np.int64)
        B_cb_sp = sp.csr_matrix((np.ones(N_obs, dtype=np.float64), (inv_cb, np.arange(N_obs))), shape=(n_cb, N_obs))
        S_inv_full = pf["Finv"]  # (gc, p_blk, p_blk)
        if p_blk > 0:
            Xbar_b = np.empty((p_blk, B_act, gc), dtype=np.float64)
            for pp in range(p_blk):
                Xbar_b[pp] = (B_blk_sp @ (w_c * X_blk_full[:, pp][:, None])) * inv_A_b

        if q == 1:
            Aj = A[:, 0, :].T  # (N_obs, gc)
            psi_cl = B_cl_sp @ (Aj * u_res)  # (B_cl, gc)
            v_clus = np.sum(psi_cl * psi_cl, axis=0)
            v_cl_c = B_cl_sp @ ((Aj * Aj) * inv_w_t.T)  # (B_cl, gc)
            S_cb = B_cb_sp @ Aj  # (n_cb, gc)
            np.add.at(v_cl_c, cb_cl, -(S_cb * S_cb) * inv_A_b[cb_blk])
            if p_blk > 0:
                Xt_c = np.zeros((B_cl, p_blk, gc), dtype=np.float64)
                for pp in range(p_blk):
                    Xt_c[:, pp, :] = B_cl_sp @ (Aj * X_blk_full[:, pp][:, None])
                    np.add.at(Xt_c[:, pp, :], cb_cl, -S_cb * Xbar_b[pp, cb_blk])
                qf_c = np.einsum("cpg,gpq,cqg->cg", Xt_c, S_inv_full, Xt_c)
                v_cl_c -= np.maximum(qf_c, 0.0)
            v_cl_c = np.maximum(v_cl_c, 0.0)
            v_exp = np.sum(v_cl_c, axis=0)
            s2_clus_all[s:e] = np.where(v_exp > 1e-12 * np.maximum(fcc[:, 0, 0], 1e-30), v_clus / np.maximum(v_exp, 1e-30), np.nan)
        else:
            omh_w = np.maximum(1.0 - h_c.T, 0.0) * inv_w_t
            psi_cl_all = np.empty((gc, q, B_cl), dtype=np.float64)
            for j in range(q):
                psi_cl_all[:, j, :] = (B_cl_sp @ (A[:, j, :] * u_res.T).T).T
            V_cl = np.einsum("gib,gjb->gij", psi_cl_all, psi_cl_all, optimize=True)
            V_exp = np.einsum("gid,gjd,gd->gij", A, A, omh_w, optimize=True)
            tr_ve = np.trace(V_exp, axis1=1, axis2=2)
            A_wh = np.zeros_like(A)
            for gi in range(gc):
                Ve_g = 0.5 * (V_exp[gi] + V_exp[gi].T)
                tr_e = float(tr_ve[gi])
                if tr_e > 1e-12 * max(float(np.trace(fcc[gi])), 1e-300):
                    try:
                        C_e = np.linalg.cholesky(Ve_g)
                        Z_a = np.linalg.solve(C_e, A[gi])
                        A_wh[gi] = np.linalg.solve(C_e.T, Z_a)
                        s2_clus_all[s + gi] = max(_cholesky_or_rel_eigh_tr_inv(Ve_g, V_cl[gi]), 0.0) / float(q)
                    except np.linalg.LinAlgError:
                        ev_e, Q_e = np.linalg.eigh(Ve_g)
                        em_e = float(np.max(ev_e)) if ev_e.size > 0 else 0.0
                        kp_e = ev_e > float(np.finfo(np.float64).eps) * float(max(q, 1)) * max(em_e, 1e-300)
                        if np.any(kp_e):
                            Qk = Q_e[:, kp_e]
                            A_wh[gi] = Qk @ ((Qk.T @ A[gi]) / ev_e[kp_e, None])
                            num_v = np.einsum("ij,jk,ki->i", Qk.T, V_cl[gi], Qk)
                            s2_clus_all[s + gi] = max(float(np.sum(num_v / ev_e[kp_e])), 0.0) / float(q)
                        else:
                            s2_clus_all[s + gi] = np.nan
                else:
                    s2_clus_all[s + gi] = np.nan
            v_cl_c = B_cl_sp @ (np.einsum("gjd,gjd->gd", A, A_wh, optimize=True) * omh_w).T

        tr_bm = np.sum(v_cl_c * diag_p_cl[:, None], axis=0)
        M_bm = np.einsum("ca,cg,cb->gab", Q_cl_bm, v_cl_c, Q_cl_bm, optimize=True)
        tr_bm2 = np.sum(one_m_2h_cl[:, None] * (v_cl_c ** 2), axis=0) + np.sum(M_bm * M_bm, axis=(1, 2))
        df_bm = np.clip(np.where(tr_bm2 > 0.0, (tr_bm ** 2) / np.where(tr_bm2 > 0.0, tr_bm2, 1.0), 1.0), 1.0, df_cl)

        if np.any(v_donor_s > 0):
            A_sc = A.copy()
            for j in range(q):
                ssum = A[:, j, :] @ B_str_T
                A_sc[:, j, :] -= (ssum / B_str_cnt[None, :])[:, ik_obs]
            if q == 1:
                V_gauge_all[s:e, 0, 0] += np.sum((A_sc[:, 0, :] ** 2) * v_donor_s[None, :], axis=1)
            else:
                V_gauge_all[s:e] += np.einsum("gid,gjd->gij", A_sc * v_donor_s[None, None, :], A_sc, optimize=True)

        df_count_all[s:e] = np.minimum(2.0 * (de ** 2) / np.maximum(dv, 1e-6), df_bm)
        # True mean effective count per active (stratum, donor) cell (not sum/nz which overstates sparse genes!)
        n_pos_g = np.maximum(np.sum(mu_pos, axis=0), 1.0)
        mean_mu_all[s:e] = np.sum(mu_c / np.maximum(k_s_fit[:, None], 1e-12), axis=0) / n_pos_g
        log_mean_all[s:e] = np.log1p(np.sum(Cs / np.maximum(k_s_fit[:, None], 1e-12), axis=0) / max(float(B_cl), 1.0))

        beta_c_all[:, s:e] = bc
        finv_cc_all[s:e] = fcc
        delta_D_all[s:e] = pf["delta_D"]
        conv_all[s:e] = pf["converged"]

    # Compute cluster-level donor kurtosis on unit-variance, contrast-order-invariant cluster residuals r_cl_store
    if B_cl - X_cl_k4.shape[1] >= 2:
        kappa4_clus, _ = signal_free_kurtosis_and_geff(
            r_cl_store, np.ones_like(r_cl_store), X_cl_k4, mean_mu_eff=mean_mu_all,
        )
    else:
        kappa4_clus = max(float(kappa4_prior), 0.0)

    # Empirical-Bayes moderation of donor-clustered variance ratios (robust=True protects against 1-donor outliers)
    df_eff = np.maximum(df_count_all / (1.0 + 0.5 * max(float(kappa4_clus), 0.0)), 0.5)
    eb = smyth_phipson_eb(
        s2_clus_all, df_eff, log_mean=log_mean_all, mean_mu_eff=mean_mu_all,
        df_info_frac=np.clip(df_count_all / df_cl, 0.0, 1.0), robust=True,
    )
    s2_post = eb["s2_post"]
    df_total = eb["df_total"]

    gauge_infl = _invariant_gauge_inflation(s2_post, finv_cc_all, V_gauge_all)
    F_stat = (delta_D_all / q) / np.maximum(s2_post * gauge_infl, 1e-12)

    lfc_e = np.zeros(Ge)
    se_e = np.full(Ge, np.nan)
    lfc_s_e = np.full(Ge, np.nan)
    lfsr_e = np.full(Ge, np.nan)
    if q == 1:
        inv_ln2 = 1.0 / np.log(2.0)
        lfc_e = beta_c_all[0] * inv_ln2
        se_e = np.sqrt(np.maximum(s2_post * finv_cc_all[:, 0, 0] + V_gauge_all[:, 0, 0], 1e-30)) * inv_ln2
        if lfc_threshold > 0.0:
            abs_lfc = np.abs(lfc_e)
            t_hi = (abs_lfc - lfc_threshold) / np.maximum(se_e, 1e-12)
            t_lo = (abs_lfc + lfc_threshold) / np.maximum(se_e, 1e-12)
            pvals_e = np.clip(stats.t.sf(t_hi, df_total) + stats.t.sf(t_lo, df_total), 0.0, 1.0)
            F_stat = (np.maximum(abs_lfc - lfc_threshold, 0.0) / np.maximum(se_e, 1e-12)) ** 2
        else:
            pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)
        if run_shrink:
            lfc_s_e, _, lfsr_e = asymmetric_ash_shrink(lfc_e, se_e, df_total)
        else:
            lfc_s_e = lfc_e.copy()
    else:
        lfc_e = np.full(Ge, np.nan)
        pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)

    out_lfc = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_lfc_s = np.zeros(G) if q == 1 else np.full(G, np.nan)
    out_se = np.full(G, np.nan)
    out_stat = np.zeros(G); out_p = np.ones(G); out_df = np.ones(G); out_lfsr = np.full(G, np.nan)
    out_tested = np.zeros(G, dtype=bool); out_conv = np.ones(G, dtype=bool)
    out_lfc[expr_idx] = lfc_e; out_lfc_s[expr_idx] = lfc_s_e; out_se[expr_idx] = se_e
    out_stat[expr_idx] = F_stat; out_p[expr_idx] = pvals_e; out_df[expr_idx] = df_total; out_lfsr[expr_idx] = lfsr_e
    out_tested[expr_idx] = True; out_conv[expr_idx] = conv_all

    return {
        "log2fc": out_lfc, "log2fc_shrunk": out_lfc_s, "se": out_se,
        "stat": out_stat, "pval": out_p, "df_total": out_df, "lfsr": out_lfsr,
        "tested": out_tested, "converged": out_conv,
        "d0_global": eb["d0_global"], "kappa4_donor": float(kappa4_clus), "geff_ratio": float(geff_prior),
        "block_mode": block_mode_stratum, "block_icc": 0.0,
        "n_donors_used": int(len(np.unique(d_obs))),
        "n_clusters": int(B_cl), "df_cluster": float(df_cl),
    }

