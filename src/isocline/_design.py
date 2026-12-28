"""Designs: from a formula, a contrast and a table of samples to nuisance and tested columns."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import patsy
from scipy import linalg


def _match_contrast_token(cols: list[str], token: str) -> list[int]:
    """Match a contrast column name strictly (exact match or factor-level prefix — never substring)."""
    exact = [i for i, c in enumerate(cols) if c == token]
    if exact:
        return exact
    pref = [i for i, c in enumerate(cols) if c.startswith(f"{token}[") or c.startswith(f"C({token})[")]
    return pref


def _linear_contrast(X, L, cols):
    """Nuisance and tested columns for theta = L @ beta: the coefficients of q pivot columns are replaced by theta. Columns that L does not name stay as they are."""
    L = np.atleast_2d(np.asarray(L, dtype=np.float64))
    q, p = L.shape
    if p != X.shape[1]:
        raise ValueError(f"Contrast matrix has {p} columns but design matrix has {X.shape[1]} ({cols}).")
    if _colnorm_matrix_rank(L.T) < q:
        raise ValueError("Contrast matrix L is rank-deficient.")
    if q >= p:
        raise ValueError("Contrast rank q must be strictly smaller than design rank p.")
    pivot = np.sort(linalg.qr(L / np.max(np.abs(L), axis=1, keepdims=True), pivoting=True, mode="r")[1][:q])
    rest = np.setdiff1d(np.arange(p), pivot)
    X1 = np.linalg.solve(L[:, pivot].T, X[:, pivot].T).T
    return X[:, rest] - X1 @ L[:, rest], X1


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


def _coerce_design_metadata_to_numpy(meta_donor, formula=None):
    """Coerce pandas nullable/extension dtypes (Int64, Float64, boolean, string, ArrowDtype)
    into a clean Patsy-compatible dict of NumPy / Categorical / list arrays (pandas 2.x & 3.x).

    Rejects duplicate metadata column names referenced by `formula` while allowing unused duplicates.
    """
    if not isinstance(meta_donor, pd.DataFrame):
        return meta_donor
    dup_cols = set(meta_donor.columns[meta_donor.columns.duplicated()].tolist()) if not meta_donor.columns.is_unique else set()
    if dup_cols and formula is not None:
        try:
            desc = patsy.ModelDesc.from_formula(formula)
            codes = [f.code for t in (list(desc.lhs_termlist) + list(desc.rhs_termlist)) for f in t.factors]
        except Exception:
            codes = [str(formula)]
        ref_names = set()
        for code in codes:
            ref_names.add(code.strip())
            ref_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))
            for _, qn in re.findall(r"""Q\(\s*(['"])(.*?)\1\s*\)""", code):
                ref_names.add(qn)
        bad_dups = [c for c in dup_cols if c in ref_names or str(c) in ref_names]
        if bad_dups:
            raise ValueError(
                f"Metadata contains duplicate column(s) {bad_dups!r} referenced by formula {formula!r}; "
                "deduplicate metadata column names before calling isocline."
            )
    out = {}
    for j in range(meta_donor.shape[1]):
        col = meta_donor.columns[j]
        if col in dup_cols:
            continue
        s = meta_donor.iloc[:, j]
        dt = s.dtype
        if isinstance(dt, pd.CategoricalDtype):
            out[col] = s
        elif isinstance(dt, pd.api.extensions.ExtensionDtype) or str(dt) in ("str", "string"):
            if pd.api.types.is_bool_dtype(dt):
                out[col] = s.to_numpy(dtype=np.float64, na_value=np.nan) if s.isna().any() else s.to_numpy(dtype=bool)
            elif pd.api.types.is_numeric_dtype(dt):
                out[col] = s.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                na_mask = s.isna().to_numpy(dtype=bool)
                vals_obj = s.to_numpy(dtype=object, na_value=None)
                out[col] = [None if is_na else str(v) for v, is_na in zip(vals_obj, na_mask)]
        else:
            out[col] = s
    return out


def build_design_and_contrast(meta_donor, formula: str, contrast):
    """Design matrix of a formula, split into nuisance columns and the columns whose coefficients are tested. A contrast is a column or factor name, a list of
    them, `("factor", "B", "C")`, or a matrix L (L @ beta = 0). Returns nuisance columns, tested columns, names of the contrasts, factors of the formula."""
    design_data = _coerce_design_metadata_to_numpy(meta_donor, formula=formula)
    try:
        dmat = patsy.dmatrix(formula, data=design_data, return_type="dataframe", NA_action=patsy.NAAction(on_NA="raise"))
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
        X0, X1 = _linear_contrast(X_raw, L_arr, cols)
        coef_names = [f"contrast_{i}" for i in range(L_arr.shape[0])]
        return X0, X1, coef_names, factor_keys

    # 2. DESeq2-style pairwise level tuple: ("factor", "level_num", "level_den") -> beta[num] - beta[den]
    if isinstance(contrast, tuple) and len(contrast) == 3 and all(isinstance(x, str) for x in contrast):
        fac, lev_num, lev_den = contrast
        if fac in meta_donor.columns:
            col_vals = meta_donor[fac]
            str_to_raw = {str(v): v for v in col_vals.dropna().unique()}
            if lev_num not in str_to_raw:
                raise ValueError(f"Contrast level {lev_num!r} not found in metadata column {fac!r} ({sorted(str_to_raw)}).")
            if lev_den not in str_to_raw:
                raise ValueError(f"Contrast level {lev_den!r} not found in metadata column {fac!r} ({sorted(str_to_raw)}).")
            # Derive exact linear contrast directly from Patsy design_info (works for ~ cond, ~ 0 + cond, Treatment(), Sum(), Helmert(), etc.)
            probe = meta_donor.iloc[[0, 0]].copy()
            if isinstance(probe[fac].dtype, pd.CategoricalDtype):
                probe[fac] = pd.Categorical([str_to_raw[lev_num], str_to_raw[lev_den]], categories=probe[fac].cat.categories, ordered=probe[fac].cat.ordered)
            else:
                probe[fac] = [str_to_raw[lev_num], str_to_raw[lev_den]]
            P_mat = np.asarray(patsy.build_design_matrices([dmat.design_info], probe)[0], dtype=np.float64)
            L_vec = P_mat[0:1, :] - P_mat[1:2, :]
            if np.allclose(L_vec, 0.0):
                raise ValueError(f"Contrast tuple {contrast!r} produced a zero contrast vector.")
            X0, X1 = _linear_contrast(X_raw, L_vec, cols)
            return X0, X1, [f"{fac}:{lev_num}_vs_{lev_den}"], factor_keys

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
    return X_raw[:, idx0], X_raw[:, idx], [cols[i] for i in idx], factor_keys


def _is_float64_like_dtype(dt) -> bool:
    """Return True iff `dt` is a 64-bit IEEE float dtype (NumPy, nullable Float64, Arrow double, or Sparse float64).

    Intentionally excludes float16/float32 (where a few ULPs can span real biological or date increments).
    """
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


def snap_block_constant_metadata(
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
