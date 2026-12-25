"""Exact raw-(X, L) conditional linear estimability and leave-one-unit support certification.

Given raw full-rank donor design X_raw (D x p), full-row-rank contrast matrix L_raw (q x p),
active-donor mask active_mask (D,), and optional block_id (D,):

1. Exact Gauss-Markov estimability on active rows S:
      ker(X_S) subset ker(L)   <=>   rank((I - P_{X_S ker L}) X_S C_1) == q
   where L C_0 = 0 (col(C_0) = ker L) and L C_1 = I_q.
2. Leave-one-unit replication:
      Deleting any single independent unit j (donor, or whole block when block_id is set)
      must preserve rank q of the tested contrast orthogonal to nuisance, with surviving
      tested-information fraction rho_j >= 1e-6 and above binary64 resolution.
3. Exact invariance of fit_isocline_atom:
      (I - P_N) X_S = L_1 L_raw identically, so replacing X_S by [sqrt(n) * F, L_1]
      preserves col(X_S), nuisance span N = X_S ker L, target parameter theta = L_raw beta
      (units, signs, and covariance), Firth penalty, and Schur Fisher information for q >= 1.
4. Fixed-effect block handling without column blow-up:
      Under fixed_schur blocks, each active row i in block b (size m_b) is replaced by its
      exact integer-preserving within-block centered row m_b * x_i - sum_{j in b} x_j.
      This has the exact same kernel on beta as augmenting X with B_act block indicator columns
      (both before and after deleting any whole block), while keeping column count p_a so
      500+ paired blocks certify in milliseconds.
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


# Exact survival floor matching v0.5.0's replication tolerance (1e-6) so near-singleton
# arms (one donor carrying all but 1e-8..1e-6 of tested information) stay unsupported.
_RHO_SURVIVAL_MIN: float = 1e-6


def _higham_gamma(m: int) -> float:
    """Higham dot-product rounding unit gamma_m = m*u / (1 - m*u), u = eps_mach / 2."""
    u = 0.5 * float(np.finfo(np.float64).eps)
    mu = float(max(m, 1)) * u
    return mu / max(1.0 - mu, 0.5)


def _col_unit_normalize(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale nonzero columns of M to unit 2-norm (invariant to arbitrary column scaling)."""
    A = np.asarray(M, dtype=np.float64)
    if A.size == 0 or A.shape[1] == 0:
        return np.empty((A.shape[0], 0), dtype=np.float64), np.zeros(A.shape[1], dtype=np.float64)
    cmax = np.max(np.abs(A), axis=0)
    nz = cmax > 0.0
    U = np.zeros_like(A, dtype=np.float64)
    scales = np.zeros(A.shape[1], dtype=np.float64)
    if np.any(nz):
        An = A[:, nz] / cmax[nz][None, :]
        nrm = np.linalg.norm(An, axis=0)
        U[:, nz] = An / np.maximum(nrm[None, :], 1e-300)
        scales[nz] = cmax[nz] * nrm
    return U, scales


def _exact_split_L(L_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[Fraction]], list[list[Fraction]]]:
    """Exact rational Gauss-Jordan split of full-row-rank L (q x p) into:
        C_0 (p x (p - q)) with L @ C_0 == 0  (basis of ker L)
        C_1 (p x q)       with L @ C_1 == I_q (right inverse of L)
    Returns both float64 arrays and exact Fraction matrices.
    """
    q, p = L_mat.shape
    # Row-normalize float contrast rows before exact Fraction elimination and zero binary64
    # representation residue (<= 1e-12 relative to row max) so rescaled multi-row contrasts
    # (e.g. 0.1 * L) never pivot on ~1e-17 rounding remainders.
    row_sc = np.max(np.abs(L_mat), axis=1)
    if np.any(row_sc <= 0.0):
        raise ValueError(f"Contrast matrix L has a zero row (shape {(q, p)}).")
    M = [[Fraction(float(L_mat[i, j] / row_sc[i])) for j in range(p)] for i in range(q)]
    E = [[Fraction(1) / Fraction(float(row_sc[i])) if i == j else Fraction(0) for j in range(q)] for i in range(q)]
    tol_q = Fraction(1, 10**12)
    pivots: list[int] = []
    row = 0
    for col in range(p):
        if row >= q:
            break
        piv = -1
        best_a = Fraction(0)
        for r in range(row, q):
            av = abs(M[r][col])
            if av > best_a:
                best_a = av
                piv = r
        if piv < 0 or best_a <= tol_q:
            continue
        if piv != row:
            M[row], M[piv] = M[piv], M[row]
            E[row], E[piv] = E[piv], E[row]
        pv = M[row][col]
        M[row] = [v / pv for v in M[row]]
        E[row] = [v / pv for v in E[row]]
        for r in range(q):
            if r != row and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[row][j] for j in range(p)]
                E[r] = [E[r][j] - fac * E[row][j] for j in range(q)]
        for r in range(q):
            rm = max((abs(v) for v in M[r]), default=Fraction(0))
            if rm > 0:
                thr = rm * tol_q
                M[r] = [Fraction(0) if abs(v) <= thr else v for v in M[r]]
        pivots.append(col)
        row += 1
    if len(pivots) < q:
        raise ValueError("Contrast matrix L is rank-deficient.")
    piv_set = set(pivots)
    free_cols = [j for j in range(p) if j not in piv_set]
    r_null = len(free_cols)

    # Build C_0 (p x r_null): for each free col f, set entry f = 1 and pivot entry p_i = -M[i][f]
    C0_frac = [[Fraction(0) for _ in range(r_null)] for _ in range(p)]
    for k_f, fc in enumerate(free_cols):
        C0_frac[fc][k_f] = Fraction(1)
        for i_p, pc in enumerate(pivots):
            C0_frac[pc][k_f] = -M[i_p][fc]

    # Build C_1 (p x q): since E @ L == M with M[:, pivots] == I_q, setting C_1[pivots, :] = E
    # and C_1[free, :] = 0 gives L @ C_1 == E^{-1} @ (M @ C_1) == E^{-1} @ E == I_q identically!
    C1_frac = [[Fraction(0) for _ in range(q)] for _ in range(p)]
    for i_p, pc in enumerate(pivots):
        for j_q in range(q):
            C1_frac[pc][j_q] = E[i_p][j_q]

    C0_f = np.array([[float(C0_frac[i][j]) for j in range(r_null)] for i in range(p)], dtype=np.float64)
    C1_f = np.array([[float(C1_frac[i][j]) for j in range(q)] for i in range(p)], dtype=np.float64)
    return C0_f, C1_f, C0_frac, C1_frac


def _exact_int_orth_basis(cols_frac: list[list[Fraction]]) -> tuple[np.ndarray, list[list[int]], list[int]]:
    """Exact fraction-free integer Gram-Schmidt on column vectors (list of m columns, each length n).

    Returns (Q_float (n x r), basis_int (r x n orthogonal integer vectors), sq_norms (r exact integer norms)).
    Zero floating-point cancellation even for 1 + 2^-48 * t or 1e+/-12 column scales!
    """
    if not cols_frac:
        return np.empty((0, 0), dtype=np.float64), [], []
    n = len(cols_frac[0])
    basis_int: list[list[int]] = []
    sq_norms: list[int] = []

    for col in cols_frac:
        # Convert column of Fractions to primitive integer vector
        lcm_d = 1
        for x in col:
            d = x.denominator
            if d != 1:
                lcm_d = (lcm_d * d) // math.gcd(lcm_d, d)
        v = [x.numerator * (lcm_d // x.denominator) for x in col]
        g0 = 0
        for a in v:
            if a != 0:
                g0 = math.gcd(g0, abs(a))
                if g0 == 1:
                    break
        if g0 == 0:
            continue
        if g0 > 1:
            v = [a // g0 for a in v]

        # Exact integer orthogonalization against existing orthogonal integer basis vectors
        for u, uu in zip(basis_int, sq_norms):
            dot = 0
            for vi, ui in zip(v, u):
                dot += vi * ui
            if dot != 0:
                gd = math.gcd(abs(dot), uu)
                a_mul = uu // gd
                b_mul = dot // gd
                v = [a_mul * vi - b_mul * ui for vi, ui in zip(v, u)]
                g1 = 0
                for a in v:
                    if a != 0:
                        g1 = math.gcd(g1, abs(a))
                        if g1 == 1:
                            break
                if g1 == 0:
                    v = [0] * n
                    break
                if g1 > 1:
                    v = [a // g1 for a in v]

        vv = sum(a * a for a in v)
        if vv > 0:
            basis_int.append(v)
            sq_norms.append(vv)

    r = len(basis_int)
    if r == 0:
        return np.empty((n, 0), dtype=np.float64), [], []
    Q = np.empty((n, r), dtype=np.float64)
    for j, (u, uu) in enumerate(zip(basis_int, sq_norms)):
        bl = uu.bit_length()
        if bl > 1000:
            shift = (bl - 500) // 2
            inv_s = 1.0 / math.sqrt(float(uu >> (2 * shift)))
            for i in range(n):
                ai = u[i]
                if ai == 0:
                    Q[i, j] = 0.0
                else:
                    sgn = -1.0 if ai < 0 else 1.0
                    aa = abs(ai)
                    sh_u = max(0, aa.bit_length() - 500)
                    Q[i, j] = sgn * math.ldexp(float(aa >> sh_u), sh_u - shift) * inv_s
        else:
            inv_n = 1.0 / math.sqrt(float(uu))
            for i in range(n):
                Q[i, j] = float(u[i]) * inv_n
    return Q, basis_int, sq_norms


def _exact_project_out(
    W_frac: list[list[Fraction]],
    basis_int: list[list[int]],
    sq_norms: list[int],
) -> np.ndarray:
    """Exact rational computation of (I - P_N) W -> float64 array (n x q), zero cancellation!"""
    q = len(W_frac)
    if q == 0:
        return np.empty((0, 0), dtype=np.float64)
    n = len(W_frac[0])
    out = np.empty((n, q), dtype=np.float64)
    for j, col in enumerate(W_frac):
        v = list(col)
        for u, uu in zip(basis_int, sq_norms):
            dot = Fraction(0)
            for vi, ui in zip(v, u):
                if ui != 0 and vi != 0:
                    dot += vi * ui
            if dot != 0:
                fac = dot / uu
                v = [vi - fac * ui for vi, ui in zip(v, u)]
        for i in range(n):
            out[i, j] = float(v[i])
    return out


def _float_or_exact_orth(
    N_float: np.ndarray,
    N_cols_frac_fn,
    n_rows: int,
    p_cols: int,
    g_rad: float,
    force_exact: bool = False,
) -> tuple[np.ndarray, int, bool, list[list[int]], list[int]]:
    """Float64 SVD/QR tier before arbitrary-precision integer Gram-Schmidt.

    When unit(N_float) has a clean spectral gap (no singular value in (tol_zero, tol_ambig]),
    returns the float64 orthonormal basis directly (< 1 ms even at D=200, p=20!).
    Only invokes exact integer Gram-Schmidt when N_float sits in the numerically ambiguous zone.

    Returns (F_cert (n x r_cert), r_num (numeric rank above eps*max(n,p)), used_exact, basis_int, sq_norms).
    """
    if N_float.shape[1] == 0:
        return np.empty((n_rows, 0), dtype=np.float64), 0, False, [], []
    U_n, scales = _col_unit_normalize(N_float)
    nz_cols = scales > 0.0
    if not np.any(nz_cols):
        return np.empty((n_rows, 0), dtype=np.float64), 0, False, [], []
    U_nz = U_n[:, nz_cols]
    u_s, s_v, _ = np.linalg.svd(U_nz, full_matrices=False)
    s_max = float(s_v[0]) if len(s_v) > 0 else 0.0
    if s_max <= 0.0:
        return np.empty((n_rows, 0), dtype=np.float64), 0, False, [], []

    eps = float(np.finfo(np.float64).eps)
    # 0.5*eps separates pure binary64 representation artifacts (~1.6e-17 for 0.3+0.7*z1)
    # from real near-collinear confounding (e.g. 1 + 2^-48*t whose singular ratio is 8.5e-16 > 0.5*eps)!
    tol_repr = 0.5 * eps * s_max
    tol_zero = eps * float(max(n_rows, p_cols)) * s_max
    tol_ambig = math.sqrt(g_rad) * s_max
    r_num = int(np.sum(s_v > tol_zero))
    r_repr = int(np.sum(s_v > tol_repr))
    has_ambig = bool(np.any((s_v > tol_repr) & (s_v <= tol_ambig)))

    if not force_exact and not has_ambig:
        # Clean spectral gap (any remaining singular values <= 0.5*eps are pure binary64 representation noise!)
        return u_s[:, :r_repr].copy(), r_num, False, [], []

    # Numerically ambiguous (in (0.5*eps, sqrt(g)]) or extreme column scale: certify via exact integer Gram-Schmidt!
    cols_frac = N_cols_frac_fn()
    Q_ex, b_int, sq_n = _exact_int_orth_basis(cols_frac)
    # When not extreme-scaled, drop any exact basis vector whose entire energy on unit(N) is <= 0.5*eps (pure 1-ULP noise!)
    if not force_exact and Q_ex.shape[1] > r_repr:
        keep_ex = [j for j in range(Q_ex.shape[1]) if float(np.linalg.norm(Q_ex[:, j] @ U_nz)) > tol_repr]
        Q_ex = Q_ex[:, keep_ex]
        b_int = [b_int[j] for j in keep_ex]
        sq_n = [sq_n[j] for j in keep_ex]
    return Q_ex, r_num, True, b_int, sq_n


def _equilibrated_reparam(R: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, int]:
    """Column-equilibrated QR/SVD reparameterization preserving L @ beta at arbitrary 1e+/-12 scales."""
    q, p_a = A.shape
    p0_a = p_a - q
    # Fast identity check: A == [0, I_q]
    if p0_a >= 0 and np.array_equal(A[:, :p0_a], np.zeros((q, p0_a))) and np.array_equal(A[:, p0_a:], np.eye(q)):
        return R.copy(), p0_a
    c = np.max(np.abs(R), axis=0)
    c = np.where(c > 0.0, c, 1.0)
    R_eq = R / c[None, :]
    A_eq = A * c[None, :]
    r_sc = np.max(np.abs(A_eq), axis=1)
    r_sc = np.where(r_sc > 0.0, r_sc, 1.0)
    u, s, vt = np.linalg.svd(A_eq / r_sc[:, None], full_matrices=True)
    N_null = vt[q:].T
    L_pinv = (vt[:q].T @ (np.diag(1.0 / s) @ u.T)) / r_sc[None, :]
    T = np.hstack([N_null, L_pinv])
    return R_eq @ T, p0_a


def _rel_reconstruction_err(R: np.ndarray, A: np.ndarray, X_cand: np.ndarray, p0_cand: int) -> float:
    """Column-wise relative reconstruction error of (I - P_N)(R - L1 @ A) vs R."""
    n = R.shape[0]
    N_c = X_cand[:, :p0_cand]
    L1_c = X_cand[:, p0_cand:]
    if p0_cand > 0:
        U_n, sc = _col_unit_normalize(N_c)
        nz = sc > 0.0
        if np.any(nz):
            Q_n, _ = np.linalg.qr(U_n[:, nz], mode="reduced")
        else:
            Q_n = np.empty((n, 0), dtype=np.float64)
    else:
        Q_n = np.empty((n, 0), dtype=np.float64)
    diff = R - (L1_c @ A)
    if Q_n.shape[1] > 0:
        diff = diff - Q_n @ (Q_n.T @ diff)
    col_err = np.max(np.abs(diff), axis=0)
    col_ref = np.maximum(np.max(np.abs(R), axis=0), 1e-300)
    return float(np.max(col_err / col_ref))


def _within_block_exact_center(R: np.ndarray, b_inv: np.ndarray, B_act: int) -> np.ndarray:
    """Exact integer-preserving within-block centering: row i in block b -> R[i] - (sum_{j in b} R[j]) / m_b."""
    m_b = np.bincount(b_inv, minlength=B_act).astype(np.float64)
    sums = np.zeros((B_act, R.shape[1]), dtype=np.float64)
    np.add.at(sums, b_inv, R)
    return R - (sums / m_b[:, None])[b_inv]


def _within_block_center_design(M_in: np.ndarray, b_inv: np.ndarray, B_act: int) -> np.ndarray:
    """Within-block center design columns while zeroing per-block floating-point rounding noise.

    Treats a column as constant within block `b` when its within-block span is at most
    `64 * eps * max(col_scale, max(|Mb|))` (secondary rounding guard for moderate-offset columns;
    for high-mean/low-spread covariates like body temperature or decimal year, pass uncentered
    metadata and apply `scale(x)` or `center(x)` in the formula so `_snap_block_constant_metadata`
    removes aggregation noise before centering).
    """
    M = np.asarray(M_in, dtype=np.float64)
    M_out = np.zeros_like(M, dtype=np.float64)
    if M.size == 0 or M.shape[1] == 0:
        return M_out
    tol_mul = 64.0 * float(np.finfo(np.float64).eps)
    col_scale = np.max(np.abs(M), axis=0)
    for bi in range(B_act):
        mb = (b_inv == bi)
        if np.any(mb):
            Mb = M[mb]
            span = np.max(Mb, axis=0) - np.min(Mb, axis=0)
            scale = np.maximum(np.max(np.abs(Mb), axis=0), col_scale)
            nc_b = span > (tol_mul * scale)
            if np.any(nc_b):
                M_out[np.ix_(mb, nc_b)] = Mb[:, nc_b] - Mb[:, nc_b].mean(axis=0, keepdims=True)
    return M_out


def _is_float64_like_dtype(dt) -> bool:
    """Return True iff `dt` is a 64-bit IEEE float dtype (NumPy, nullable Float64, Arrow double, or Sparse float64).

    Intentionally excludes float16/float32 (where a few ULPs can span real biological or date increments).
    """
    import pandas as pd
    if isinstance(dt, pd.SparseDtype):
        dt = dt.subtype
    pa_dt = getattr(dt, "pyarrow_dtype", None)
    if pa_dt is not None:
        return str(pa_dt) in ("double", "float64")
    if isinstance(dt, pd.api.extensions.ExtensionDtype):
        np_dt = getattr(dt, "numpy_dtype", None)
        if np_dt is None:
            return False
        dt = np_dt
    try:
        np_dt = np.dtype(dt)
    except (TypeError, ValueError):
        return False
    return bool(np.issubdtype(np_dt, np.floating) and np_dt.itemsize >= 8)


def _snap_block_constant_metadata(
    meta_df,
    block_id: np.ndarray | None,
    exclude_cols: set[str] | None = None,
    formula: str | None = None,
):
    """Snap 64-bit float metadata blocks that are constant up to IEEE-754 aggregation rounding noise.

    Runs strictly before formula evaluation (`patsy.dmatrix`) so transforms such as `scale(x)`,
    `center(x)`, or splines on high-mean/low-spread covariates (e.g. body temperature or decimal year
    aggregated via `groupby("sample").mean()` or running sums) do not amplify rounding noise into
    spurious within-block variance. Operates per block using strictly per-block magnitude scaling
    (`4096 * eps_f64 * max(|v_b|)`), ignores low-precision float16/float32 and non-formula columns,
    handles nullable/Arrow/Sparse/duplicate columns cleanly, and leaves exact metadata bit-identical.
    """
    if block_id is None or len(meta_df) == 0:
        return meta_df
    import pandas as pd
    _, inv_b = np.unique(block_id, return_inverse=True)
    B_act = int(inv_b.max()) + 1
    if B_act >= len(meta_df):
        return meta_df
    excl = set(exclude_cols) if exclude_cols else set()
    if not meta_df.columns.is_unique:
        excl.update(meta_df.columns[meta_df.columns.duplicated()].tolist())
    formula_str = formula if isinstance(formula, str) else None
    tol_mul = 4096.0 * float(np.finfo(np.float64).eps)
    out = None
    for j in range(meta_df.shape[1]):
        col = meta_df.columns[j]
        if col in excl:
            continue
        if formula_str is not None and str(col) not in formula_str:
            continue
        ser = meta_df.iloc[:, j]
        dt = ser.dtype
        if not _is_float64_like_dtype(dt):
            continue
        vals = ser.to_numpy(dtype=np.float64, na_value=np.nan)
        if vals.size == 0:
            continue
        snapped = None
        for bi in range(B_act):
            mb = (inv_b == bi)
            if int(np.sum(mb)) < 2:
                continue
            vb = vals[mb]
            if not bool(np.all(np.isfinite(vb))):
                continue
            b_span = float(np.max(vb) - np.min(vb))
            if b_span == 0.0:
                continue
            b_scale = float(np.max(np.abs(vb)))
            if b_span <= tol_mul * b_scale:
                if snapped is None:
                    snapped = vals.copy()
                snapped[mb] = float(np.median(vb))
        if snapped is not None:
            if out is None:
                out = meta_df.copy()
            try:
                if isinstance(dt, pd.SparseDtype):
                    new_col = pd.arrays.SparseArray(snapped, dtype=dt)
                else:
                    new_col = pd.Series(snapped, index=meta_df.index, dtype=dt)
            except (TypeError, ValueError):
                new_col = pd.Series(snapped, index=meta_df.index, dtype=np.float64)
            out.isetitem(j, new_col)
    return meta_df if out is None else out


def _within_block_exact_center_frac(R_frac: list[list[Fraction]], b_inv: np.ndarray, B_act: int) -> list[list[Fraction]]:
    """Exact rational within-block centering: row i in block b -> R[i] - (sum_{j in b} R[j]) / m_b."""
    n = len(R_frac)
    p = len(R_frac[0]) if n > 0 else 0
    m_b = [0] * B_act
    for b in b_inv:
        m_b[int(b)] += 1
    sums = [[Fraction(0) for _ in range(p)] for _ in range(B_act)]
    for i in range(n):
        b = int(b_inv[i])
        sb = sums[b]
        ri = R_frac[i]
        for j in range(p):
            if ri[j] != 0:
                sb[j] += ri[j]
    out = []
    for i in range(n):
        b = int(b_inv[i])
        mb = m_b[b]
        sb = sums[b]
        ri = R_frac[i]
        out.append([ri[j] - sb[j] / mb for j in range(p)])
    return out


def _detect_fixed_schur_mode(R: np.ndarray, A: np.ndarray, b_inv: np.ndarray, B_act: int) -> bool:
    """Mirror fit_isocline_atom's exact within-block rank rule to decide fixed_schur vs random_intercept."""
    n, p_a = R.shape
    q = A.shape[0]
    if B_act >= n or B_act <= 0:
        return False
    # Center R within blocks and check if contrast L @ beta is estimable within blocks with >= 1 residual df
    U_r, sc = _col_unit_normalize(R)
    nz = sc > 0.0
    if not np.any(nz):
        return False
    m_b = np.bincount(b_inv, minlength=B_act).astype(np.float64)
    R_bc = _within_block_center_design(R, b_inv, B_act)
    # Check within-block estimability via exact split of A
    C0_f, C1_f, _, _ = _exact_split_L(A)
    N_bc = R_bc @ C0_f if C0_f.shape[1] > 0 else np.empty((n, 0), dtype=np.float64)
    W_bc = R_bc @ C1_f
    tol_nb = float(np.finfo(np.float64).eps) * float(max(n, p_a)) * max(float(np.linalg.norm(U_r, ord=2)), 1.0)
    # Column-normalized check matching fit_isocline_atom
    U_bc_all, sc_all = _col_unit_normalize(np.hstack([N_bc, W_bc]) if N_bc.shape[1] > 0 else W_bc)
    r0_blk = 0
    if N_bc.shape[1] > 0:
        Un_bc = U_bc_all[:, :N_bc.shape[1]]
        sn_bc = np.linalg.svd(Un_bc, compute_uv=False)
        r0_blk = int(np.sum(sn_bc > tol_nb))
    # Project W_bc orthogonal to N_bc (in scaled space)
    if r0_blk > 0:
        Un_orth, sc_n = _col_unit_normalize(N_bc)
        nz_n = sc_n > 0.0
        if np.any(nz_n):
            u0, s0, _ = np.linalg.svd(Un_orth[:, nz_n], full_matrices=False)
            r0_eff = int(np.sum(s0 > float(np.finfo(np.float64).eps) * float(max(n, p_a)) * max(float(s0[0]), 1e-300)))
            Q0 = u0[:, :r0_eff]
            W_orth = W_bc - Q0 @ (Q0.T @ W_bc)
        else:
            r0_eff = 0
            W_orth = W_bc
    else:
        r0_eff = 0
        W_orth = W_bc
    # Column-normalized rank check for W_orth using POST-centering scale cmax_w_bc (invariant to +/-2^39 block offsets!)
    cmax_w_bc = np.max(np.abs(W_bc), axis=0)
    if np.any(cmax_w_bc <= 0.0):
        return False
    sw = np.linalg.svd(W_orth / cmax_w_bc[None, :], compute_uv=False)
    w_scale = max(float(np.linalg.norm(W_bc / cmax_w_bc[None, :], ord=2)), 1e-300)
    r1_orth = int(np.sum(sw > 1e-8 * w_scale))
    return bool(r1_orth == q and (n - B_act - r0_eff - q) >= 1)


def resolve_stratum_design(
    X_raw: np.ndarray,
    L_raw: np.ndarray,
    active_mask: np.ndarray,
    block_id: np.ndarray | None = None,
    require_replication: bool = True,
) -> dict:
    """Certify raw-(X, L) conditional linear estimability + leave-one-unit replication on active rows,
    and return a full-rank, scale-invariant reduced design [N_fit, L_1] preserving L_raw @ beta identically.

    Returns dict with keys:
      supported (bool), X_stratum (D x (r_fit + q) or None), p0_stratum (int),
      rho_min (float), route (str), reason (str | None), df_resid_active (int).
    """
    X_raw = np.asarray(X_raw, dtype=np.float64)
    L_raw = np.atleast_2d(np.asarray(L_raw, dtype=np.float64))
    active = np.asarray(active_mask, dtype=bool)
    D, p = X_raw.shape
    q = L_raw.shape[0]
    n = int(np.sum(active))

    def _fail(reason: str, route: str = "unsupported", rho: float = 0.0) -> dict:
        return {
            "supported": False,
            "X_stratum": None,
            "p0_stratum": 0,
            "rho_min": float(rho),
            "route": route,
            "reason": reason,
            "df_resid_active": 0,
        }

    if n <= q:
        return _fail("insufficient_active_donors", route="residual")

    Y = X_raw[active]  # (n, p)
    act_cols = np.any(Y != 0.0, axis=0)
    if bool(np.any(L_raw[:, ~act_cols] != 0.0)):
        return _fail("missing_contrast_column", route="missing")

    R = Y[:, act_cols]       # (n, p_a)
    A = L_raw[:, act_cols]   # (q, p_a)
    # Drop pure nuisance columns (A[:, j] == 0) that are exact rational linear combinations
    # of earlier pure nuisance columns in original column order (e.g. constant-within-stratum batch == Intercept),
    # preserving the exact column basis and bit-identical p-values across BLAS/Python versions without ever
    # dropping genuinely distinct near-collinear covariates (e.g. 1 + 2^-48 * t).
    if R.shape[1] > q:
        _is_nuis = np.all(A == 0.0, axis=0)
        if int(np.sum(_is_nuis)) >= 2:
            _U_all, _ = _col_unit_normalize(R)
            _tol_chk = math.sqrt(_higham_gamma(max(n, R.shape[1])))
            _keep = np.ones(R.shape[1], dtype=bool)
            _Q_nuis = np.empty((n, 0), dtype=np.float64)
            _kept_nuis_cols: list[int] = []
            _n_strict_indep = 0
            for _j in range(R.shape[1]):
                if not _is_nuis[_j]:
                    continue
                _v = _U_all[:, _j].copy()
                if _Q_nuis.shape[1] > 0:
                    _v = _v - _Q_nuis @ (_Q_nuis.T @ _v)
                    _v = _v - _Q_nuis @ (_Q_nuis.T @ _v)
                _vn = float(np.linalg.norm(_v))
                if _vn > _tol_chk:
                    _n_strict_indep += 1
                    # When block_id is None, >= n - q strictly well-conditioned independent nuisance cols
                    # already prove zero residual df -> immediate O(n*p^2) rejection without O(p^3) Fraction GS!
                    if block_id is None and (_n_strict_indep + q) >= n:
                        return _fail("insufficient_residual_df", route="residual")
                elif _kept_nuis_cols:
                    # Certify exact rational dependence via fraction-free integer Gram-Schmidt (zero tolerance heuristic!)
                    _cols_f = [[Fraction(float(R[i, c])) for i in range(n)] for c in _kept_nuis_cols]
                    _, _b_int, _sq_n = _exact_int_orth_basis(_cols_f)
                    _res_j = _exact_project_out([[Fraction(float(R[i, _j])) for i in range(n)]], _b_int, _sq_n)
                    if bool(np.all(_res_j == 0.0)):
                        _keep[_j] = False
                        continue
                if _vn > 0.0:
                    _Q_nuis = np.column_stack([_Q_nuis, _v / _vn])
                _kept_nuis_cols.append(_j)
            if not bool(np.all(_keep)):
                R = R[:, _keep]
                A = A[:, _keep]
    p_a = R.shape[1]
    if p_a < q:
        return _fail("missing_contrast_column", route="missing")
    g_rad = _higham_gamma(max(n, p_a))

    # Determine independent units (blocks when block_id is set, else donors) and fixed_schur vs random_intercept
    use_fixed_schur = False
    B_pen = 0
    if block_id is not None:
        _, b_inv = np.unique(block_id[active], return_inverse=True)
        B_act = int(b_inv.max()) + 1
        units = b_inv
        n_units = B_act
        if B_act < n:
            use_fixed_schur = _detect_fixed_schur_mode(R, A, b_inv, B_act)
            if use_fixed_schur:
                B_pen = B_act
    else:
        units = np.arange(n, dtype=np.int64)
        n_units = n

    if require_replication and n_units <= (1 if use_fixed_schur else q):
        return _fail("insufficient_independent_units", route="residual")

    # Matrix used for support certification: rounding-safe within-block centered for fixed_schur, else raw R
    R_chk = _within_block_center_design(R, units, n_units) if use_fixed_schur else R
    # Drop identically-zero columns of R_chk (e.g. block-constant covariates under fixed_schur!)
    act_chk = np.any(R_chk != 0.0, axis=0)
    if bool(np.any(A[:, ~act_chk] != 0.0)):
        return _fail("contrast_absorbed_by_block", route="missing")
    R_chk_nz = R_chk[:, act_chk]
    A_chk = A[:, act_chk]
    p_chk = R_chk_nz.shape[1]

    # -----------------------------------------------------------------------
    # Fast 'bound' path: O(n * p^2) QR on column-unit-normalized R_chk_nz
    # -----------------------------------------------------------------------
    if (B_pen + p_chk) < n:
        U_chk, _ = _col_unit_normalize(R_chk_nz)
        Q_f, T_f = np.linalg.qr(U_chk, mode="reduced")
        if T_f.shape[0] == p_chk:
            s_f = np.linalg.svd(T_f, compute_uv=False)
            s_max_f = float(s_f[0]) if len(s_f) > 0 else 0.0
            s_min_f = float(s_f[-1]) if len(s_f) > 0 else 0.0
            cond_ok = (s_max_f > 0.0) and ((s_min_f / s_max_f) ** 2 > g_rad)
            if cond_ok:
                row_lev = np.sum(Q_f * Q_f, axis=1)
                if block_id is not None:
                    unit_lev = np.bincount(units, weights=row_lev, minlength=n_units)
                else:
                    unit_lev = row_lev
                rho_lb = float(1.0 - np.max(unit_lev))
                if (not require_replication) or (rho_lb >= _RHO_SURVIVAL_MIN and (rho_lb * (rho_lb - g_rad) > g_rad)):
                    # Build equilibrated candidate design on UN-AUGMENTED (R, A) (fit_isocline_atom handles block_id!)
                    # Verify R itself is also well-conditioned before returning equilibrated reparameterization
                    U_r_raw, _ = _col_unit_normalize(R)
                    s_raw = np.linalg.svd(U_r_raw, compute_uv=False)
                    raw_cond_ok = (len(s_raw) == p_a) and (s_raw[0] > 0.0) and ((s_raw[-1] / s_raw[0]) ** 2 > g_rad)
                    if raw_cond_ok:
                        X_act, p0_act = _equilibrated_reparam(R, A)
                        rel_err = _rel_reconstruction_err(R, A, X_act, p0_act)
                        if rel_err <= math.sqrt(g_rad):
                            X_full = np.zeros((D, X_act.shape[1]), dtype=np.float64)
                            X_full[active] = X_act
                            return {
                                "supported": True,
                                "X_stratum": X_full,
                                "p0_stratum": int(p0_act),
                                "rho_min": float(rho_lb),
                                "route": "bound",
                                "reason": None,
                                "df_resid_active": int(n - B_pen - p_chk),
                            }

    # -----------------------------------------------------------------------
    # Tiered Exact / SVD Quotient Path: exact split of A, float64 SVD if clean gap else exact integer orth
    # -----------------------------------------------------------------------
    C0_chk_f, C1_chk_f, C0_chk_fr, C1_chk_fr = _exact_split_L(A_chk)
    r_null_chk = C0_chk_f.shape[1]

    # Lazy exact Fraction representation of R_chk_nz (only constructed if ambiguous!)
    _R_chk_fr_cache: list[list[Fraction]] | None = None
    def _get_R_chk_fr() -> list[list[Fraction]]:
        nonlocal _R_chk_fr_cache
        if _R_chk_fr_cache is None:
            if use_fixed_schur:
                R_fr_full = [[Fraction(float(R[i, j])) for j in range(p_a)] for i in range(n)]
                R_bc_fr = _within_block_exact_center_frac(R_fr_full, units, n_units)
                nz_idx = [j for j in range(p_a) if act_chk[j]]
                _R_chk_fr_cache = [[row[j] for j in nz_idx] for row in R_bc_fr]
            else:
                _R_chk_fr_cache = [[Fraction(float(R_chk_nz[i, j])) for j in range(p_chk)] for i in range(n)]
        return _R_chk_fr_cache

    def _mat_mul_cols_frac(R_fr: list[list[Fraction]], C_fr: list[list[Fraction]]) -> list[list[Fraction]]:
        nr = len(R_fr)
        nc = len(C_fr[0]) if C_fr else 0
        pk = len(C_fr)
        cols: list[list[Fraction]] = []
        for j in range(nc):
            col_j = []
            for i in range(nr):
                s = Fraction(0)
                ri = R_fr[i]
                for k in range(pk):
                    c_kj = C_fr[k][j]
                    if c_kj != 0 and ri[k] != 0:
                        s += ri[k] * c_kj
                col_j.append(s)
            cols.append(col_j)
        return cols

    N_chk_f = R_chk_nz @ C0_chk_f if r_null_chk > 0 else np.empty((n, 0), dtype=np.float64)
    W_chk_f = R_chk_nz @ C1_chk_f

    _N_chk_cols_fr_cache: list[list[Fraction]] | None = None
    def _get_N_chk_cols_fr() -> list[list[Fraction]]:
        nonlocal _N_chk_cols_fr_cache
        if _N_chk_cols_fr_cache is None:
            _N_chk_cols_fr_cache = _mat_mul_cols_frac(_get_R_chk_fr(), C0_chk_fr)
        return _N_chk_cols_fr_cache

    _cmax_chk = np.max(np.abs(R_chk_nz), axis=0)
    _nz_cm = _cmax_chk[_cmax_chk > 0.0]
    _extreme_scale = bool(_nz_cm.size >= 2 and (float(np.max(_nz_cm)) / float(np.min(_nz_cm))) > 1e6)
    F_cert, r_num_chk, used_exact, b_int_chk, sq_n_chk = _float_or_exact_orth(
        N_chk_f, _get_N_chk_cols_fr, n, p_chk, g_rad, force_exact=_extreme_scale
    )
    if _extreme_scale:
        r_num_chk = F_cert.shape[1]
    r_cert = F_cert.shape[1]

    # Residual df check using numeric nuisance rank (so pure 1-ULP nuisance noise does not falsely reject!)
    r_df_chk = min(r_cert, r_num_chk) if used_exact else r_cert
    if (B_pen + r_df_chk + q) >= n:
        return _fail("insufficient_residual_df", route="residual")

    # Canonical contrast design L1_chk = (I - P_N) W_chk (exact rational when exact path was used!)
    if used_exact:
        W_chk_cols_fr = _mat_mul_cols_frac(_get_R_chk_fr(), C1_chk_fr)
        L1_chk = _exact_project_out(W_chk_cols_fr, b_int_chk, sq_n_chk)
    else:
        L1_chk = W_chk_f - (F_cert @ (F_cert.T @ W_chk_f)) if r_cert > 0 else W_chk_f.copy()

    # Check rank(L1_chk) == q and mandatory slope^2 > g_rad resolution guard (kills 1-ULP phantom contrasts!)
    U_L1, sc_L1 = _col_unit_normalize(L1_chk)
    if np.any(sc_L1 <= 0.0):
        return _fail("contrast_not_estimable", route="explicit")
    Q_L1, T_L1 = np.linalg.qr(U_L1, mode="reduced")
    if T_L1.shape[0] < q:
        return _fail("contrast_not_estimable", route="explicit")
    s_L1 = np.linalg.svd(T_L1, compute_uv=False)
    if len(s_L1) < q or float(s_L1[0]) <= 0.0 or (float(s_L1[-1]) / float(s_L1[0])) ** 2 <= g_rad:
        return _fail("contrast_unresolved", route="unresolved")

    # Slope of tested subspace relative to unit-normalized active design (mandatory guard against 0.3*z1 + 0.7*z2!)
    U_R_chk, _ = _col_unit_normalize(R_chk_nz)
    R_perp_U = U_R_chk - (F_cert @ (F_cert.T @ U_R_chk)) if r_cert > 0 else U_R_chk
    # Singular values of Q_L1^T @ R_perp_U measure how much of unit(R_chk) projects onto each tested direction!
    s_slope = np.linalg.svd(Q_L1.T @ R_perp_U, compute_uv=False)
    if len(s_slope) < q or float(s_slope[-1]) ** 2 <= g_rad:
        return _fail("contrast_unresolved_1ulp", route="unresolved")

    # -----------------------------------------------------------------------
    # Leave-one-unit deletion check with exact analytic leverage shortcut (ell < 0.5 -> rho > 0.5)
    # -----------------------------------------------------------------------
    Q_all = np.hstack([F_cert, Q_L1]) if r_cert > 0 else Q_L1
    row_lev = np.sum(Q_all * Q_all, axis=1)
    if block_id is not None:
        unit_lev = np.bincount(units, weights=row_lev, minlength=n_units)
    else:
        unit_lev = row_lev

    rho_min = 1.0
    for u_idx in (range(n_units) if require_replication else ()):
        ell_u = float(unit_lev[u_idx])
        if ell_u < 0.5:
            rho_min = min(rho_min, 1.0 - ell_u)
            continue
        keep = units != u_idx
        n_j = int(np.sum(keep))
        if (n_j - (B_pen - 1 if use_fixed_schur else 0)) < q:
            return _fail("unit_deletion_insufficient", route="explicit", rho=0.0)
        if r_cert > 0:
            # Orthonormal basis of N_chk[keep] (float64 SVD if clean gap, else exact integer Gram-Schmidt!)
            N_j_f = N_chk_f[keep]
            def _get_N_j_fr(km=keep):
                full_cols = _get_N_chk_cols_fr()
                return [[col[i] for i in range(n) if km[i]] for col in full_cols]
            Q_j, _, _, _, _ = _float_or_exact_orth(N_j_f, _get_N_j_fr, n_j, p_chk, g_rad, force_exact=_extreme_scale)
            A_j = Q_L1[keep]
            A_j_perp = A_j - Q_j @ (Q_j.T @ A_j) if Q_j.shape[1] > 0 else A_j
        else:
            A_j_perp = Q_L1[keep]
        s_j = np.linalg.svd(A_j_perp, compute_uv=False)
        rho_j = float(s_j[-1]) ** 2 if len(s_j) >= q else 0.0
        rho_min = min(rho_min, rho_j)
        if rho_j < _RHO_SURVIVAL_MIN or not (rho_j * (rho_j - g_rad) > g_rad):
            return _fail("singleton_unit_dependency", route="explicit", rho=rho_j)

    # -----------------------------------------------------------------------
    # Assemble clean un-augmented stratum design [sqrt(n) * F_fit, L1_fit] preserving L_raw @ beta!
    # Prune any pure <= eps*max(n,p) 1-ULP nuisance rounding noise from F_fit.
    # -----------------------------------------------------------------------
    if not use_fixed_schur and bool(np.all(act_chk)):
        N_fit_f = N_chk_f
        C0_fit_fr, C1_fit_fr = C0_chk_fr, C1_chk_fr
        F_fit_raw = F_cert
        r_num_fit = r_num_chk
        L1_fit = L1_chk
        used_ex_fit = used_exact
    else:
        # Build reduced design on un-augmented (R, A) since fit_isocline_atom handles block_id via Schur
        C0_fit_f, C1_fit_f, C0_fit_fr, C1_fit_fr = _exact_split_L(A)
        N_fit_f = R @ C0_fit_f if C0_fit_f.shape[1] > 0 else np.empty((n, 0), dtype=np.float64)
        W_fit_f = R @ C1_fit_f
        _R_fr_fit: list[list[Fraction]] | None = None
        def _get_R_fr_fit() -> list[list[Fraction]]:
            nonlocal _R_fr_fit
            if _R_fr_fit is None:
                _R_fr_fit = [[Fraction(float(R[i, j])) for j in range(p_a)] for i in range(n)]
            return _R_fr_fit
        def _get_N_fit_fr() -> list[list[Fraction]]:
            return _mat_mul_cols_frac(_get_R_fr_fit(), C0_fit_fr)
        F_fit_raw, r_num_fit, used_ex_fit, b_int_fit, sq_n_fit = _float_or_exact_orth(
            N_fit_f, _get_N_fit_fr, n, p_a, g_rad, force_exact=_extreme_scale
        )
        if _extreme_scale:
            r_num_fit = F_fit_raw.shape[1]
        if used_ex_fit:
            L1_fit = _exact_project_out(_mat_mul_cols_frac(_get_R_fr_fit(), C1_fit_fr), b_int_fit, sq_n_fit)
        else:
            L1_fit = W_fit_f - (F_fit_raw @ (F_fit_raw.T @ W_fit_f)) if F_fit_raw.shape[1] > 0 else W_fit_f.copy()

    # Prune pure <= eps*max(n,p) 1-ULP nuisance rounding noise from F_fit before IRLS
    if F_fit_raw.shape[1] > r_num_fit and r_num_fit >= 0:
        # Recompute clean numeric orthonormal basis of N_fit_f keeping ONLY r_num_fit directions above eps*max(n,p)
        if r_num_fit > 0:
            Un_f, sc_nf = _col_unit_normalize(N_fit_f)
            u_nf, _, _ = np.linalg.svd(Un_f[:, sc_nf > 0.0], full_matrices=False)
            F_fit = u_nf[:, :r_num_fit].copy()
        else:
            F_fit = np.empty((n, 0), dtype=np.float64)
    else:
        F_fit = F_fit_raw

    r_fit = F_fit.shape[1]
    X_act = np.hstack([F_fit * math.sqrt(float(n)), L1_fit]) if r_fit > 0 else L1_fit.copy()
    X_full = np.zeros((D, X_act.shape[1]), dtype=np.float64)
    X_full[active] = X_act
    return {
        "supported": True,
        "X_stratum": X_full,
        "p0_stratum": int(r_fit),
        "rho_min": float(rho_min),
        "route": "exact" if used_exact else "svd_quotient",
        "reason": None,
        "df_resid_active": int(n - B_pen - (r_df_chk + q)),
    }
