"""Public user API for Isocline v0.3.0: unified Bulk, Discrete, Mixed/Blocked & Continuous Single-Cell DE."""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import re
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from ._backends import resolve_backend
from ._estimability import resolve_stratum_design
from .math_core import (
    canonicalize_sparse_checked,
    iter_row_chunks,
    build_design_and_contrast,
    build_design_and_contrast_full,
    compute_strata_sufficient_stats,
    fit_isocline_atom,
    fit_joint_stratum_global,
    smyth_phipson_eb,
    asymmetric_ash_shrink,
)
from .state_geometry import (
    pooled_hollow_chart,
    partition_arm_blind,
)
from .manifold import (
    _is_identifiable_donor_counts,
    build_pure_graph_manifold,
    classify_identifiable_strata,
    combine_weighted_simes,
    _diffuse_stratum_fields,
    interpolate_cell_isoclines,
)


@dataclass
class IsoclineResult:
    """Result container returned by `isocline.bulk()` and `isocline.de()`."""
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _stratum_se: pd.DataFrame | None = field(default=None, repr=False)
    _stratum_df: pd.DataFrame | None = field(default=None, repr=False)
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)

    def cell_isoclines(
        self, genes=None, shrunk: bool = True, smooth_steps: int = 2, compact: bool = False,
    ):
        """Return stratum-diffused cell-level log2FC fields (N cells x len(genes)).

        When `compact=True`, returns `(stratum_fields_df, strata_codes)` (shape `(K, len(genes))` and `(N,)`),
        which carries the exact same information in O(K * G + N) RAM instead of materializing dense N x G.
        Expand with masked indexing (`codes >= 0 -> fields.values[codes]`, `codes < 0 -> NaN`) so filtered
        all-zero cells (`strata == -1`) map to `NaN` rather than the last state.
        """
        if self._strata is None or self.stratum_log2fc is None:
            raise ValueError("Cell-level isoclines are only available for single-cell results from `isocline.de()`.")
        if shrunk and self.stratum_log2fc_shrunk is None:
            if self._stratum_se is not None and self._stratum_df is not None:
                K, G = self.stratum_log2fc.shape
                sh_mat = np.full((K, G), np.nan, dtype=np.float64)
                lfsr_mat = np.full((K, G), np.nan, dtype=np.float64)
                lfc_arr = self.stratum_log2fc.values
                se_arr = self._stratum_se.values
                df_arr = self._stratum_df.values
                for k in range(K):
                    if self._valid_strata is not None and not self._valid_strata[k]:
                        continue
                    sh_k, _, lf_k = asymmetric_ash_shrink(lfc_arr[k], se_arr[k], df_arr[k])
                    sh_mat[k] = sh_k
                    lfsr_mat[k] = lf_k
                self.stratum_log2fc_shrunk = pd.DataFrame(sh_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
                self.stratum_lfsr = pd.DataFrame(lfsr_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        if compact:
            v = _diffuse_stratum_fields(sub, self._valid_strata, K_coarse=self._K_coarse, n_smooth=smooth_steps)
            return pd.DataFrame(v, index=src.index, columns=genes), self._strata.copy()

        N_c = len(self._strata)
        if N_c * len(genes) > 250_000_000:
            warnings.warn(
                f"Materializing dense ({N_c:,} x {len(genes)}) cell_isoclines DataFrame (~{N_c * len(genes) * 8 / 1e9:.1f} GB). "
                "Pass compact=True to return exact (K x genes, strata) representation in O(K*G + N) memory.",
                ResourceWarning,
                stacklevel=2,
            )
        cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


def _bh_tested_only(pvals: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg strictly over tested/expressed genes (NaN for never-expressed genes)."""
    padj = np.full(len(pvals), np.nan, dtype=np.float64)
    if np.any(tested):
        _, q_t, _, _ = multipletests(pvals[tested], method="fdr_bh")
        padj[tested] = q_t
    return padj


def _deduplicate_names(names: list[str]) -> list[str]:
    if len(names) == len(set(names)):
        return names
    warnings.warn("Duplicate gene names detected in var_names; disambiguating with suffixes for internal tables.", UserWarning, stacklevel=3)
    used = set(names)
    seen: dict[str, int] = {}
    out: list[str] = []
    for g in names:
        c = seen.get(g, 0)
        if c == 0:
            out.append(g)
            seen[g] = 1
        else:
            cand = f"{g}_{c}"
            while cand in used:
                c += 1
                cand = f"{g}_{c}"
            used.add(cand)
            out.append(cand)
            seen[g] = c + 1
    return out


def _first_occurrence_positions(codes: np.ndarray, n_unique: int) -> np.ndarray:
    """Exact O(N) first-occurrence positions for integer codes in [0..n_unique-1] (replaces O(N*D) argmax loop!)."""
    # Reversing and writing indices overwrites with earliest index in a single vectorized O(N) pass!
    first = np.full(n_unique, -1, dtype=np.int64)
    first[codes[::-1]] = np.arange(len(codes) - 1, -1, -1, dtype=np.int64)
    return first


def _drop_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.remove_unused_categories()
    return out


def _subset_optional_dg_matrix(mat, present_mask: np.ndarray, present_ids: list[str], n_meta: int, G: int):
    if mat is None or bool(np.all(present_mask)):
        return mat
    if isinstance(mat, pd.DataFrame) and len(mat) == n_meta:
        idx_str = mat.index.astype(str)
        if not idx_str.has_duplicates and set(present_ids).issubset(set(idx_str)):
            out = mat.copy()
            out.index = idx_str
            return out.loc[present_ids]
        return mat.iloc[np.flatnonzero(present_mask)]
    arr = np.asarray(mat)
    if arr.ndim == 2 and arr.shape == (n_meta, G):
        return arr[present_mask]
    return mat


def _validate_optional_dg_matrix(mat, D: int, G: int, name: str, nonneg: bool = False) -> np.ndarray | None:
    if mat is None:
        return None
    arr = np.asarray(mat.values if isinstance(mat, pd.DataFrame) else mat, dtype=np.float64)
    if arr.shape != (D, G):
        raise ValueError(f"{name} must have shape ({D}, {G}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if nonneg and float(np.min(arr)) < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def bulk(
    counts,
    metadata: pd.DataFrame,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
) -> IsoclineResult:
    """Zero-tuning bulk RNA-seq differential expression (exact N=D limit of Isocline).

    Supports fixed-effect block-Schur paired/multi-timepoint designs (`block=`), exchangeable random-intercept
    repeated-measures designs (`block=` with between-block contrast), per-gene `offset` (e.g. tximport log-lengths),
    observation `weights` (e.g. quality weights), general linear contrasts `L @ beta = 0` or `("factor","B","C")`,
    and fold-change threshold testing (`lfc_threshold > 0`, TREAT).
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        if metadata.index.has_duplicates:
            dups = pd.Index(metadata.index[metadata.index.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"metadata.index contains duplicate sample IDs: {dups}.")
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta_aligned = _drop_unused_categories(metadata.loc[sample_ids])
        Y = np.asarray(counts.values, dtype=np.float64)
    else:
        Y = canonicalize_sparse_checked(counts)
        meta_aligned = _drop_unused_categories(metadata)
        if gene_names is None:
            gene_names = [f"G{g}" for g in range(Y.shape[1])]
        else:
            gene_names = [str(g) for g in gene_names]

    if Y.shape[0] != len(meta_aligned):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta_aligned)} rows.")

    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)

    block_id = None
    if block is not None:
        if block not in meta_aligned.columns:
            raise ValueError(f"block column {block!r} not found in metadata.")
        if meta_aligned[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_aligned[block], sort=True)
        block_id = block_id.astype(np.int32)

    donor_idx = np.arange(D, dtype=np.int64)
    stratum_idx = np.zeros(D, dtype=np.int64)
    X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_aligned, formula, contrast)

    st = compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K=1, D=D, backend=b)
    res = fit_isocline_atom(
        st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
        X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
        lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
    )
    padj = _bh_tested_only(res["pval"], res["tested"])
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res["log2fc"],
        "log2fc_shrunk": res["log2fc_shrunk"],
        "se": res["se"],
        "stat": res["stat"],
        "pval": res["pval"],
        "padj": padj,
        "lfsr": res["lfsr"],
        "pval_global": res["pval"],
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": np.ones(G, dtype=np.float64),
        "converged": res["converged"],
    })
    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": "bulk",
            "block_mode": res["block_mode"],
            "block_icc": float(res["block_icc"]),
            "backend": b,
            "n_samples": D,
            "n_genes": G,
            "n_genes_tested": int(np.sum(res["tested"])),
            "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res["d0_global"]),
            "kappa4_donor": float(res["kappa4_donor"]),
            "geff_ratio": float(res["geff_ratio"]),
            "gamma": res["gamma"],
            "frac_non_int": float(st["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
    )



def _discrete_contrast_level_masks(X1: np.ndarray, D: int) -> list[np.ndarray] | None:
    """Return per-level donor boolean masks if X1 encodes a discrete factor (2 <= M <= D//2), else None."""
    if X1.shape[1] < 1 or D < 4:
        return None
    uniq_rows = np.unique(np.round(X1, 8), axis=0)
    if 2 <= len(uniq_rows) <= max(2, D // 2):
        masks = [np.all(np.isclose(X1, row, atol=1e-7), axis=1) for row in uniq_rows]
        if all(int(np.sum(m)) >= 2 for m in masks):
            return masks
    return None


def _run_state_geometry_de(
    Y,
    donor_idx: np.ndarray,
    D: int,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    coef_cols: list[str],
    gene_names: list[str],
    obs_names: list[str],
    block_id: np.ndarray | None,
    off_dg: np.ndarray | None,
    wt_dg: np.ndarray | None,
    lfc_threshold: float,
    compute_stratum_shrink: bool,
    backend: str,
    chunk_size: int,
    t0: float,
    X_raw: np.ndarray | None = None,
    L_raw: np.ndarray | None = None,
) -> IsoclineResult:
    """Arm-blind donor-conditioned state geometry + per-state calibrated Firth QLF + Bonferroni + BH."""
    N_orig, G = Y.shape
    p0, q = X0.shape[1], X1.shape[1]

    # 0. Stream-validate finite nonnegative counts AND identify zero-total empty cells BEFORE spectral chart!
    L_cell_all = np.empty(N_orig, dtype=np.float64)
    if sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array):
        ip_v, da_v = Y.indptr, Y.data
        for pos0 in range(0, da_v.size, 2_000_000):
            sl = da_v[pos0:pos0 + 2_000_000]
            if not np.all(np.isfinite(sl)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(sl)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        for s_c in range(0, N_orig, 4096):
            e_c = min(N_orig, s_c + 4096)
            pos0, pos1 = int(ip_v[s_c]), int(ip_v[e_c])
            if pos1 == pos0:
                L_cell_all[s_c:e_c] = 0.0
            else:
                lens = np.diff(ip_v[s_c:e_c + 1])
                nz_r = lens > 0
                L_cell_all[s_c:e_c] = 0.0
                if np.any(nz_r):
                    offs = np.cumsum(lens[nz_r]) - lens[nz_r]
                    L_cell_all[s_c:e_c][nz_r] = np.add.reduceat(da_v[pos0:pos1].astype(np.float64, copy=False), offs)
    else:
        val_cs = min(chunk_size, 512) if not sp.issparse(Y) else chunk_size
        for s_c, e_c, blk_c in iter_row_chunks(Y, chunk_size=val_cs):
            if sp.issparse(blk_c):
                dat = blk_c.data
                if dat.size > 0:
                    if not np.all(np.isfinite(dat)):
                        raise ValueError("Input count matrix contains NaN or Inf values.")
                    if float(np.min(dat)) < -1e-9:
                        raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
                L_cell_all[s_c:e_c] = np.asarray(blk_c.sum(axis=1), dtype=np.float64).ravel()
            else:
                arr = np.asarray(blk_c, dtype=np.float64)
                if arr.size > 0:
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("Input count matrix contains NaN or Inf values.")
                    if float(np.min(arr)) < -1e-9:
                        raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
                L_cell_all[s_c:e_c] = np.sum(arr, axis=1)

    nz_mask = L_cell_all > 0.0
    n_zero_dropped = int(N_orig - int(np.sum(nz_mask)))
    if n_zero_dropped > 0:
        warnings.warn(
            f"Dropped {n_zero_dropped} zero-total (all-zero) cells ({100.0 * n_zero_dropped / max(N_orig, 1):.2f}%) "
            "before arm-blind state partitioning.",
            UserWarning,
            stacklevel=3,
        )
        Y_work = Y[nz_mask] if not hasattr(Y, "file") else Y[np.flatnonzero(nz_mask)]
        donor_work = donor_idx[nz_mask]
        L_work = L_cell_all[nz_mask]
    else:
        Y_work = Y
        donor_work = donor_idx
        L_work = L_cell_all

    N = Y_work.shape[0]
    if N == 0:
        strata_full = np.full(N_orig, -1, dtype=np.int64)
        strata_work = np.zeros(0, dtype=np.int64)
        K = 1
        chart_diag = {"rank": 0, "nmv": 0, "boundary": np.nan, "n_genes_active": 0}
        geo_diag = {"K": 1, "K_tree": 1, "frame": {"resolved": True}, "tree": []}
    else:
        # 1. Arm-blind donor-conditioned hollow correlation chart + rotation-invariant unimodal tree partition
        Z_chart, chart_diag = pooled_hollow_chart(Y_work, donor_work, D, chunk_size=chunk_size)
        _V_sc_chart = chart_diag.pop("V_sc", None)
        strata_work, geo_diag = partition_arm_blind(Z_chart, L_work, donor_work, Y_raw=Y_work, V_sc=_V_sc_chart)
        del _V_sc_chart
        K = int(geo_diag["K"])
        if n_zero_dropped > 0:
            strata_full = np.full(N_orig, -1, dtype=np.int64)
            strata_full[nz_mask] = strata_work
        else:
            strata_full = strata_work
    stratum_names = [f"state_{k}" for k in range(K)]

    # 2. Sufficient statistics + count validation (advisory binary/non-int/per-donor warnings)
    st_all = compute_strata_sufficient_stats(
        Y_work, donor_work, strata_work, K=K, D=D, backend=backend, chunk_size=chunk_size,
    )
    C_kdg, L_kd, cnt_kd = st_all["C"], st_all["L"], st_all["count"]

    # 3. Exact raw-(X, L) conditional linear estimability & leave-one-unit support certification
    level_masks = _discrete_contrast_level_masks(X1, D)  # diagnostic display only (not a support gate)
    X_raw_eff = X if X_raw is None else X_raw
    if L_raw is None:
        L_raw_eff = np.zeros((q, X_raw_eff.shape[1]), dtype=np.float64)
        L_raw_eff[:, p0:] = np.eye(q, dtype=np.float64)
    else:
        L_raw_eff = L_raw
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    unsupported_summary: list[dict] = []
    unsupported_cells = 0
    stratum_designs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    stratum_support_diag: list[dict] = []

    for k in range(K):
        d_cnt_k = cnt_kd[k]
        has_cells = (L_kd[k] > 0.0) & (d_cnt_k > 0)
        n_cells_k = int(np.sum(d_cnt_k))
        n_act_d = int(np.sum(has_cells))
        if K == 1:
            ok_k = True
            stratum_designs[k] = (X, X0, X1, max(n_act_d - X.shape[1], 1))
            stratum_support_diag.append({"stratum": stratum_names[k], "supported": True, "route": "single_stratum", "rho_min": 1.0, "nuisance_rank": p0, "reason": None})
        else:
            est_k = resolve_stratum_design(X_raw_eff, L_raw_eff, has_cells, block_id=block_id)
            ok_k = bool(est_k["supported"])
            stratum_support_diag.append({
                "stratum": stratum_names[k],
                "supported": ok_k,
                "route": est_k["route"],
                "rho_min": round(float(est_k["rho_min"]), 6),
                "nuisance_rank": int(est_k["p0_stratum"]),
                "reason": est_k["reason"],
            })
            if ok_k:
                Xk = est_k["X_stratum"]
                p0k = int(est_k["p0_stratum"])
                stratum_designs[k] = (Xk, Xk[:, :p0k], Xk[:, p0k:], int(est_k["df_resid_active"]))
        if ok_k:
            valid_strata[k] = True
        else:
            if n_cells_k > 0:
                da_only_strata[k] = True
                unsupported_cells += n_cells_k
                dpl = [int(np.sum(has_cells & lm)) for lm in level_masks] if level_masks is not None else None
                unsupported_summary.append({
                    "stratum": stratum_names[k],
                    "n_cells": n_cells_k,
                    "n_active_donors": n_act_d,
                    "donors_per_level": dpl,
                    "reason": stratum_support_diag[-1]["reason"],
                    "rho_min": stratum_support_diag[-1]["rho_min"],
                })

    if unsupported_summary:
        u_frac = float(unsupported_cells) / float(max(N, 1))
        dpl_str = ", ".join(
            f"{u['stratum']}({u['n_cells']} cells, donors_per_level={u['donors_per_level']})"
            for u in unsupported_summary[:5]
        )
        warnings.warn(
            f"Excluded {len(unsupported_summary)} design-unsupported state(s) covering {100.0 * u_frac:.1f}% of cells "
            f"[{dpl_str}]. Pass strata_key= (or an explicit basis=) if these represent the same cell type undergoing a strong shift.",
            UserWarning,
            stacklevel=3,
        )

    val_k = np.flatnonzero(valid_strata)
    inference_mode = "state_geometry_auto"
    fallback_reason = None
    if len(val_k) == 0 and K > 1:
        warnings.warn(
            f"None of the {K} discovered states met multi-donor design support; falling back to a whole-cohort K=1 test "
            "(diagnostics['inference_mode']='whole_cohort_fallback_no_supported_strata').",
            UserWarning,
            stacklevel=3,
        )
        inference_mode = "whole_cohort_fallback_no_supported_strata"
        fallback_reason = "no_design_supported_strata"
        strata_work = np.zeros(N, dtype=np.int64)
        strata_full = np.full(N_orig, -1, dtype=np.int64)
        if N > 0:
            strata_full[nz_mask] = 0
        K = 1
        stratum_names = ["state_0"]
        st_all = compute_strata_sufficient_stats(
            Y_work, donor_work, strata_work, K=1, D=D, backend=backend, chunk_size=chunk_size, validate_counts=False,
        )
        C_kdg, L_kd, cnt_kd = st_all["C"], st_all["L"], st_all["count"]
        valid_strata = np.array([True], dtype=bool)
        da_only_strata = np.array([False], dtype=bool)
        val_k = np.array([0], dtype=np.int64)
        stratum_designs = {0: (X, X0, X1, max(int(np.sum(L_kd[0] > 0.0)) - X.shape[1], 1))}
    strata = strata_full

    n_sup = len(val_k)
    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfsr = np.ones((K, G), dtype=np.float64)
    stratum_df = np.full((K, G), np.nan, dtype=np.float64)

    P_list, LFC_list, LFCS_list, SE_list, STAT_list, LFSR_list, TEST_list, CONV_list = [], [], [], [], [], [], [], []
    INFL_list, VPR_list, VPRE_list, VGG_list = [], [], [], []
    d0_vals, k4_vals, geff_vals, sup_p_list = [], [], [], []
    block_mode_out = "none"
    block_icc_out = 0.0

    cl_id_glob = None
    n_cl_glob = None
    if block_id is not None:
        _u_blk, cl_id_glob = np.unique(block_id, return_inverse=True)
        n_cl_glob = int(len(_u_blk))

    for k in val_k:
        C_in = C_kdg[k]
        L_in = L_kd[k]
        kap_in = st_all["kappa"][k]
        rho_in = st_all["rho"][k]
        psi_in = st_all["psi_cell"][k]

        X_k, X0_k, X1_k, _df_k = stratum_designs.get(int(k), (X, X0, X1, max(D - X.shape[1], 1)))
        sup_p_list.append(int(X_k.shape[1]))
        kap_dg_k = None
        if st_all.get("kappa_kg") is not None and st_all.get("depth_ratio_kd") is not None:
            kap_dg_k = np.maximum(1.0 + st_all["depth_ratio_kd"][k][:, None] * (st_all["kappa_kg"][k][None, :] - 1.0), 1.0)
        am = fit_isocline_atom(
            C_in, L_in, kap_in, rho_in, psi_in,
            X_k, X0_k, X1_k, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg, kappa_dg=kap_dg_k,
            lfc_threshold=float(lfc_threshold), run_shrink=(compute_stratum_shrink or n_sup == 1),
            warn_low_df=(n_sup == 1), return_influence=(n_sup > 1 and q == 1),
            cluster_id=cl_id_glob, n_clusters=n_cl_glob, backend=backend,
        )
        stratum_lfc[k] = am["log2fc"]
        stratum_lfc_s[k] = am["log2fc_shrunk"]
        stratum_se[k] = am["se"]
        stratum_p[k] = am["pval"]
        stratum_lfsr[k] = am["lfsr"]
        stratum_df[k] = am["df_total"]

        P_list.append(am["pval"])
        LFC_list.append(am["log2fc"])
        LFCS_list.append(am["log2fc_shrunk"])
        SE_list.append(am["se"])
        STAT_list.append(am["stat"])
        LFSR_list.append(am["lfsr"])
        TEST_list.append(am["tested"])
        CONV_list.append(am["converged"])
        if n_sup > 1 and q == 1 and ("infl_cl" in am):
            INFL_list.append(am["infl_cl"][0])
            VPR_list.append(am["v_prior_c"])
            VPRE_list.append(am["v_prior_eff_c"])
            VGG_list.append(am["v_gauge_c"])
        d0_vals.append(float(am["d0_global"]))
        k4_vals.append(float(am["kappa4_donor"]))
        geff_vals.append(float(am["geff_ratio"]))
        block_mode_out = am["block_mode"]
        block_icc_out = max(block_icc_out, float(am["block_icc"]))

    # 4. Combine across supported states: exact Bonferroni (min_k p_k * n_sup) + BH over tested genes!
    if n_sup == 1:
        p_out = P_list[0].copy()
        lfc_out = LFC_list[0].copy()
        lfcs_out = LFCS_list[0].copy()
        se_out = SE_list[0].copy()
        stat_out = STAT_list[0].copy()
        lfsr_out = LFSR_list[0].copy()
        tested_any = TEST_list[0].copy()
        conv_any = CONV_list[0].copy()
        p_global = p_out.copy()
    else:
        P_mat = np.vstack(P_list)        # (n_sup, G)
        LFC_mat = np.vstack(LFC_list)
        LFCS_mat = np.vstack(LFCS_list)
        SE_mat = np.vstack(SE_list)
        STAT_mat = np.vstack(STAT_list)
        LFSR_mat = np.vstack(LFSR_list)
        TEST_mat = np.vstack(TEST_list)
        CONV_mat = np.vstack(CONV_list)

        tested_any = np.any(TEST_mat, axis=0)
        conv_any = np.all(np.where(TEST_mat, CONV_mat, True), axis=0)
        P_eff = np.where(TEST_mat, np.nan_to_num(P_mat, nan=1.0), 1.0)
        p_min = np.min(P_eff, axis=0)
        p_out = np.where(tested_any, np.minimum(1.0, float(n_sup) * p_min), 1.0)

        # Symmetry-respecting tie-averaged effect/se/stat at winning state(s)
        tied = (P_eff == p_min[None, :]) & TEST_mat
        n_tied = np.sum(tied, axis=0)
        has_tie = n_tied > 0
        def _tie_avg(M_arr, fill_v):
            num = np.sum(np.where(tied, np.nan_to_num(M_arr, nan=0.0), 0.0), axis=0)
            return np.where(has_tie, num / np.maximum(n_tied, 1), fill_v)

        lfc_out = _tie_avg(LFC_mat, 0.0) if q == 1 else np.full(G, np.nan)
        lfcs_out = _tie_avg(LFCS_mat, 0.0) if (q == 1 and compute_stratum_shrink) else lfc_out.copy()
        se_out = _tie_avg(SE_mat, np.nan) if q == 1 else np.full(G, np.nan)
        stat_out = _tie_avg(STAT_mat, 0.0)
        lfsr_out = _tie_avg(LFSR_mat, np.nan) if (q == 1 and compute_stratum_shrink) else np.full(G, np.nan)

        # Calibrated donor-clustered equal-weight (1/K_sup) cross-state global summary (q == 1).
        # Primary inference remains pval / padj (Bonferroni across supported states + BH).
        if q == 1 and len(INFL_list) == n_sup:
            from .math_core import smyth_phipson_eb
            valid_g = TEST_mat & np.isfinite(SE_mat) & (SE_mat > 1e-12) & np.isfinite(LFC_mat)
            w_raw = valid_g.astype(np.float64)
            w_sum = np.sum(w_raw, axis=0)
            has_g = w_sum > 0.0
            w_norm = np.where(has_g[None, :], w_raw / np.maximum(w_sum[None, :], 1e-30), 0.0)
            b_glob = np.sum(w_norm * np.nan_to_num(LFC_mat, nan=0.0), axis=0)
            INFL_arr = np.stack(INFL_list, axis=0)  # (n_sup, D, G)
            Phi_dg = np.einsum("kg,kdg->dg", w_norm, INFL_arr)
            v_obs_cl = np.sum(Phi_dg * Phi_dg, axis=0)
            VPR_mat = np.vstack(VPR_list)
            VPRE_mat = np.vstack(VPRE_list)
            VGG_mat = np.vstack(VGG_list)
            w2 = w_norm * w_norm
            v_pr_glob = np.sum(w2 * VPR_mat, axis=0)
            v_pre_glob = np.sum(w2 * VPRE_mat, axis=0)
            s2_clus_raw = np.where(has_g & (v_pre_glob > 1e-24), v_obs_cl / np.maximum(v_pre_glob, 1e-30), np.nan)
            live_d_mask = np.sum(L_kd[val_k], axis=0) > 0.0
            D_live_glob = max(int(np.sum(live_d_mask)), 1)
            n_cl_live = int(len(np.unique(block_id[live_d_mask]))) if (block_id is not None and np.any(live_d_mask)) else n_cl_glob
            p_glob_eff = float(np.median(sup_p_list)) if sup_p_list else float(X.shape[1])
            if block_id is not None and n_cl_live is not None and block_mode_out == "random_intercept":
                df_cl_nom = max(float(n_cl_live) - p_glob_eff, 1.0)
            elif block_id is not None and n_cl_live is not None and block_mode_out == "fixed_schur":
                df_cl_nom = max(float(D_live_glob - n_cl_live) - max(p_glob_eff - 1.0, 0.0), 1.0)
            else:
                df_cl_nom = max(float(D_live_glob) - p_glob_eff, 1.0)
            k4_med = float(np.median(k4_vals)) if k4_vals else 0.0
            df_cl_arr = np.full(G, max(df_cl_nom / (1.0 + 0.5 * max(k4_med, 0.0)), 0.5), dtype=np.float64)
            C_tot_g = np.sum(C_kdg[val_k], axis=(0, 1))
            lm_g = np.log1p(C_tot_g / float(D_live_glob))
            eb_cl = smyth_phipson_eb(s2_clus_raw, df_cl_arr, log_mean=lm_g, robust=True)
            s2_cl_post = np.maximum(eb_cl["s2_post"], 1.0)
            df_cl_tot = eb_cl["df_total"]
            v_gg_glob = np.sum(w_norm * np.sqrt(np.maximum(VGG_mat, 0.0)), axis=0) ** 2
            se_cl_glob = np.sqrt(np.maximum(s2_cl_post * v_pr_glob + v_gg_glob, 1e-30))
            if lfc_threshold > 0.0:
                abs_b = np.abs(b_glob)
                t_hi = (abs_b - lfc_threshold) / np.maximum(se_cl_glob, 1e-12)
                t_lo = (abs_b + lfc_threshold) / np.maximum(se_cl_glob, 1e-12)
                p_global = np.where(has_g, np.clip(stats.t.sf(t_hi, df_cl_tot) + stats.t.sf(t_lo, df_cl_tot), 0.0, 1.0), 1.0)
            else:
                t_gl = np.abs(b_glob) / np.maximum(se_cl_glob, 1e-12)
                p_global = np.where(has_g, np.clip(2.0 * stats.t.sf(t_gl, df_cl_tot), 0.0, 1.0), 1.0)
        else:
            p_global = p_out.copy()

    padj = _bh_tested_only(p_out, tested_any)
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": lfc_out,
        "log2fc_shrunk": lfcs_out,
        "peak_log2fc": lfc_out,
        "se": se_out,
        "stat": stat_out,
        "pval": p_out,
        "padj": padj,
        "lfsr": lfsr_out,
        "pval_global": p_global,
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": p_out,
        "converged": conv_any,
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": inference_mode,
            "inference_mode": inference_mode,
            "fallback_reason": fallback_reason,
            "n_zero_total_cells_dropped": n_zero_dropped,
            "block_mode": block_mode_out,
            "block_icc": float(block_icc_out),
            "basis_used": "within_donor_pca",
            "reference_measure_mode": "bonferroni_supported_states",
            "backend": backend,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": int(np.sum(np.sum(L_kd[val_k], axis=0) > 0.0)),
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(tested_any & ~conv_any)),
            "contrast_cols": coef_cols,
            "d0_global": float(np.median(d0_vals)) if d0_vals else np.nan,
            "kappa4_donor": float(np.median(k4_vals)) if k4_vals else 0.0,
            "geff_ratio": float(np.median(geff_vals)) if geff_vals else 1.0,
            "n_strata_total": int(K),
            "n_strata_identifiable": int(n_sup),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_strata_unsupported": len(unsupported_summary),
            "unsupported_cell_frac": float(unsupported_cells) / max(float(N), 1.0),
            "unsupported_strata_summary": unsupported_summary,
            "stratum_support": stratum_support_diag,
            "state_geometry_rank": int(chart_diag["rank"]),
            "state_geometry_resolved": bool(geo_diag["frame"]["resolved"]),
            "n_components": int(K),
            "has_smooth": False,
            "has_rare": bool(n_sup > 1),
            "k_eff": 0,
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if (compute_stratum_shrink or n_sup == 1) else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if (compute_stratum_shrink or n_sup == 1) else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=None,
        _valid_strata=valid_strata,
    )


def de(
    adata,
    donor_key: str,
    formula: str,
    contrast,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: pd.DataFrame | None = None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    compute_stratum_shrink: bool = False,
    chunk_size: int = 100_000,
    backend: str = "auto",
) -> IsoclineResult:
    """Donor-aware single-cell differential expression across bulk, discrete cell types, or cluster-free cell states.

    With ``basis="auto"`` (default), Isocline partitions cells arm-blind using a within-donor hollow
    correlation chart, a donor-replicated unimodal valley tree, and one-step pooled-within-leaf
    Mahalanobis assignment, then runs calibrated donor-level Firth QLF per design-supported state
    combined by Bonferroni and Benjamini-Hochberg. Unimodal single-population shifts (and two-state
    composition shifts up to ~4 within-state SD apart) stay ``K = 1`` and are tested as global DE;
    pass an explicit embedding (e.g. ``basis="X_pca"``) to absorb continuous abundance gradients,
    or pass ``strata_key=`` when cell-type identity is known (including strong cell-type-specific
    shifts or disjoint condition-specific states). The secondary ``pval_global`` column reports a
    calibrated donor-clustered equal-weight cross-state summary (reducing identically to ``pval``
    when ``K = 1`` or for multi-coefficient contrasts ``q >= 2``), while primary inference uses ``pval`` and ``padj``.
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    Y = canonicalize_sparse_checked(adata.layers[layer] if layer is not None else adata.X)
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    obs_names = adata.obs_names

    if donor_key not in adata.obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if adata.obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    donor_col = adata.obs[donor_key]

    if donor_metadata is None:
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        sort_ord = np.argsort(uniq_strs)
        uniq_donors = [uniq_strs[i] for i in sort_ord]
        inv_ord = np.empty(len(sort_ord), dtype=np.int64)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        donor_idx = inv_ord[codes_raw].astype(np.int64)
        D = len(uniq_donors)
        # True O(N) first-row extraction (zero O(N*D) loop!)
        first_pos = _first_occurrence_positions(donor_idx, D)
        meta_donor = adata.obs.iloc[first_pos].copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, factor_keys, X_raw_d, L_raw_d = build_design_and_contrast_full(meta_donor, formula, contrast)
        formula_tokens = set()
        for fk in factor_keys:
            formula_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(fk.name())))
        if block is not None:
            formula_tokens.add(block)
        for col_c in adata.obs.columns:
            if col_c == donor_key or col_c not in formula_tokens:
                continue
            vals_c = adata.obs[col_c]
            c_codes, _ = pd.factorize(vals_c, use_na_sentinel=True)
            first_c = c_codes[first_pos]
            if np.any(c_codes != first_c[donor_idx]):
                bad_mask = c_codes != first_c[donor_idx]
                bad_d = [uniq_donors[i] for i in np.unique(donor_idx[bad_mask])[:3]]
                raise ValueError(
                    f"Design covariate {col_c!r} varies within donor_key={donor_key!r} (e.g. donors {bad_d}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. "
                    "`sample_id`) and pass `block='patient'` for O(G*D*p^2) block-Schur or random-intercept modeling."
                )
    else:
        meta_ids = donor_metadata.index.astype(str)
        if meta_ids.has_duplicates:
            dups = pd.Index(meta_ids[meta_ids.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"donor_metadata.index contains duplicate donor IDs: {dups}.")
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        present_set = set(uniq_strs)
        missing = sorted(present_set - set(meta_ids))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        present_mask = np.fromiter((d in present_set for d in meta_ids), dtype=bool, count=len(meta_ids))
        uniq_donors = [d for d, keep in zip(meta_ids, present_mask) if keep]
        d_map = {d: i for i, d in enumerate(uniq_donors)}
        remap = np.array([d_map[u] for u in uniq_strs], dtype=np.int64)
        donor_idx = remap[codes_raw]
        D = len(uniq_donors)
        meta_donor = _drop_unused_categories(donor_metadata.iloc[np.flatnonzero(present_mask)])
        meta_donor.index = uniq_donors
        offset = _subset_optional_dg_matrix(offset, present_mask, uniq_donors, len(meta_ids), G)
        weights = _subset_optional_dg_matrix(weights, present_mask, uniq_donors, len(meta_ids), G)
        X, X0, X1, coef_cols, _, X_raw_d, L_raw_d = build_design_and_contrast_full(meta_donor, formula, contrast)
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]

    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    block_id = None
    if block is not None:
        if block not in meta_donor.columns:
            raise ValueError(f"block column {block!r} not found in donor metadata.")
        if meta_donor[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_donor[block], sort=True)
        block_id = block_id.astype(np.int32)

    # Exact Bulk / Global Pseudobulk limit when N == D or both basis and strata_key are None!
    if strata_key is None and (N == D or basis is None):
        st = compute_strata_sufficient_stats(
            Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b, chunk_size=chunk_size,
        )
        kap_dg_0 = None
        if st.get("kappa_kg") is not None and st.get("depth_ratio_kd") is not None:
            kap_dg_0 = np.maximum(1.0 + st["depth_ratio_kd"][0][:, None] * (st["kappa_kg"][0][None, :] - 1.0), 1.0)
        res = fit_isocline_atom(
            st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
            X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg, kappa_dg=kap_dg_0,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
        padj = _bh_tested_only(res["pval"], res["tested"])
        table = pd.DataFrame({
            "gene": gene_names,
            "log2fc": res["log2fc"], "log2fc_shrunk": res["log2fc_shrunk"],
            "se": res["se"], "stat": res["stat"], "pval": res["pval"], "padj": padj, "lfsr": res["lfsr"],
            "pval_global": res["pval"], "pval_smooth": np.ones(G), "pval_rare": np.ones(G),
            "converged": res["converged"],
        })
        return IsoclineResult(
            table=table,
            diagnostics={
                "mode": "bulk_unified" if N == D else "global_pseudobulk",
                "block_mode": res["block_mode"],
                "block_icc": float(res["block_icc"]),
                "backend": b, "n_cells": N, "n_donors": D, "n_genes": G,
                "n_genes_tested": int(np.sum(res["tested"])),
                "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
                "contrast_cols": coef_cols, "d0_global": float(res["d0_global"]),
                "kappa4_donor": float(res["kappa4_donor"]), "geff_ratio": float(res["geff_ratio"]),
                "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
            },
        )

    # Build continuous manifold OR discrete cell-type strata
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        # Fast O(N) vectorized factorization (zero string sort on 50M cells!)
        codes_s, uniques_s = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes_s < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        s_strs = [str(u) for u in uniques_s]
        s_ord = np.argsort(s_strs)
        stratum_names = [s_strs[i] for i in s_ord]
        inv_s = np.empty(len(s_ord), dtype=np.int64)
        inv_s[s_ord] = np.arange(len(s_ord), dtype=np.int64)
        strata = inv_s[codes_s].astype(np.int64)
        K = len(stratum_names)
        mf = {"strata": strata, "K_strata": K, "K_coarse_full": None, "n_comp": K, "k_eff": 0}
        mode_name = "discrete_strata"
        basis_used = f"strata:{strata_key}"
    else:
        if basis in ("auto", "within_donor_pca"):
            return _run_state_geometry_de(
                Y, donor_idx, D, X, X0, X1, coef_cols, gene_names, obs_names,
                block_id, off_dg, wt_dg, float(lfc_threshold), bool(compute_stratum_shrink),
                b, chunk_size, t0, X_raw=X_raw_d, L_raw=L_raw_d,
            )
        elif basis in adata.obsm:
            Z = np.asarray(adata.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            raise KeyError(
                f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
                "Pass basis='within_donor_pca', basis='auto', or basis=None for global mode."
            )
        if Z.shape[1] == 0:
            mf = {"strata": np.zeros(N, dtype=np.int64), "K_strata": 1, "K_coarse_full": None, "n_comp": 1, "comp_labels": np.zeros(N, dtype=np.int64), "k_eff": 1}
        else:
            mf = build_pure_graph_manifold(Z, donor_idx, D, X, p0=p0)
        strata = mf["strata"]
        K = mf["K_strata"]
        stratum_names = [f"stratum_{k}" for k in range(K)]
        mode_name = "continuous_manifold"

    # Step 1: Streaming 2-pass zero-copy sufficient statistics
    st_all = compute_strata_sufficient_stats(
        Y, donor_idx, strata, K=K, D=D, backend=b, chunk_size=chunk_size,
    )
    C_kdg = st_all["C"]
    L_kd, kappa_kd, rho_kd, psi_kg = st_all["L"], st_all["kappa"], st_all["rho"], st_all["psi_cell"]
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    stratum_designs_sup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_i in range(K):
        has_k = L_kd[k_i] > 0.0
        if not np.any(has_k):
            continue
        est_k = resolve_stratum_design(X_raw_d, L_raw_d, has_k, block_id=block_id, require_replication=False)
        if est_k["supported"]:
            valid_strata[k_i] = True
            Xk = est_k["X_stratum"]
            p0k = int(est_k["p0_stratum"])
            stratum_designs_sup[k_i] = (Xk, Xk[:, :p0k], Xk[:, p0k:])
        else:
            da_only_strata[k_i] = True
    val_k = np.where(valid_strata)[0]
    Kv = len(val_k)

    # Precompute rotation-invariant smooth spectral eigenspace blocks on val_k
    R_s = 0
    U_sm_sub = None
    pi_sm = None
    sm_blocks = []
    if mf["K_coarse_full"] is not None and Kv >= 3:
        Kc = mf["K_coarse_full"][np.ix_(val_k, val_k)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c, evecs_c = evals_c[order], evecs_c[:, order]
        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        R_cand = min(int(np.sum(lam_c < 0.95)), 6)
        while R_cand > 0 and R_cand < len(lam_c) and R_cand < 12 and abs(float(lam_c[R_cand] - lam_c[R_cand - 1])) < 1e-3:
            R_cand += 1
        if R_cand > 0:
            pi_sm = L_kd[val_k].sum(axis=1)
            pi_sm = pi_sm / max(float(pi_sm.sum()), 1e-12)
            Phi_raw = evecs_c[:, 1:1 + R_cand] / np.sqrt(np.maximum(dc, 1e-12))[:, None]
            Phi_c = Phi_raw - (pi_sm @ Phi_raw)[None, :]
            lam_sel = lam_c[:R_cand]
            raw_blocks = []
            b_start = 0
            for b_i in range(1, R_cand):
                if abs(float(lam_sel[b_i] - lam_sel[b_i - 1])) >= 1e-2:
                    raw_blocks.append((b_start, b_i))
                    b_start = b_i
            raw_blocks.append((b_start, R_cand))
            U_parts = []
            col_cur = 0
            for bs, be in raw_blocks:
                Pb = Phi_c[:, bs:be]
                Wb = Pb * np.sqrt(np.maximum(pi_sm, 0.0))[:, None]
                Gb = Wb.T @ Wb
                ev_b, V_b = np.linalg.eigh(0.5 * (Gb + Gb.T))
                kp_b = ev_b > 1e-10 * max(float(ev_b[-1]), 1e-12)
                if np.any(kp_b):
                    Ub = Pb @ (V_b[:, kp_b] / np.sqrt(ev_b[kp_b])[None, :])
                    mb = int(Ub.shape[1])
                    U_parts.append(Ub)
                    sm_blocks.append((col_cur, col_cur + mb, float(np.mean(lam_sel[bs:be]))))
                    col_cur += mb
            if U_parts:
                U_sm_sub = np.hstack(U_parts)
                R_s = int(U_sm_sub.shape[1])

    # Cluster IDs for donor/block-clustered cross-stratum influence aggregation
    if block_id is not None:
        _, cl_id = np.unique(block_id, return_inverse=True)
        cl_id = cl_id.astype(np.int64)
        B_cl = int(np.max(cl_id)) + 1
    else:
        cl_id = np.arange(D, dtype=np.int64)
        B_cl = D

    # Accumulators for influence-function smooth spectral modes (zero extra IRLS calls!)
    need_smooth_inf = (R_s > 0) and (Kv >= 3)
    if need_smooth_inf:
        W_sm_g = np.zeros(G, dtype=np.float64)
        U_sm_g = np.zeros((R_s, G), dtype=np.float64)
        B_sm0 = np.zeros((q, G), dtype=np.float64)
        B_sm = np.zeros((R_s, q, G), dtype=np.float64)
        Psi_sm0 = np.zeros((q, B_cl, G), dtype=np.float64)
        Psi_sm = np.zeros((R_s, q, B_cl, G), dtype=np.float64)
        Vp_sm0 = np.zeros(G, dtype=np.float64)
        Vp_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vp_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vpe_sm0 = np.zeros(G, dtype=np.float64)
        Vpe_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vpe_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vg_sm0 = np.zeros(G, dtype=np.float64)
        Vg_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vg_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)

    # Step 2: Per-stratum native-count fits
    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    stratum_lfsr = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    tested_any = np.zeros(G, dtype=bool)

    gamma_k = np.zeros((Kv, D), dtype=np.float64)
    v_donor_k = np.zeros((Kv, D), dtype=np.float64)
    tau2_k = np.full((Kv, G), 0.05, dtype=np.float64)
    k4_list, geff_list = [], []
    block_mode_stratum = "none"
    p_rmg = np.ones((max(Kv, 1), G), dtype=np.float64)
    lfc_rmg = np.zeros((max(Kv, 1), G), dtype=np.float64)
    am_single = None

    for i_m, k in enumerate(val_k):
        X_k, X0_k, X1_k = stratum_designs_sup.get(int(k), (X, X0, X1))
        kap_dg_s = None
        if st_all.get("kappa_kg") is not None and st_all.get("depth_ratio_kd") is not None:
            kap_dg_s = np.maximum(1.0 + st_all["depth_ratio_kd"][k][:, None] * (st_all["kappa_kg"][k][None, :] - 1.0), 1.0)
        am = fit_isocline_atom(
            C_kdg[k], L_kd[k], kappa_kd[k], rho_kd[k], psi_kg[k],
            X_k, X0_k, X1_k, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg, kappa_dg=kap_dg_s,
            lfc_threshold=float(lfc_threshold),
            run_shrink=(compute_stratum_shrink or (Kv == 1)),
            warn_low_df=(Kv == 1),
            backend=b,
            return_influence=need_smooth_inf,
            cluster_id=cl_id,
            n_clusters=B_cl,
        )
        tested_any |= am["tested"]
        p_rmg[i_m] = am["pval"]
        lfc_rmg[i_m] = np.nan_to_num(am["log2fc"], nan=0.0)
        stratum_lfc[k] = am["log2fc"]
        stratum_se[k] = am["se"]
        stratum_df[k] = am["df_total"]
        stratum_p[k] = am["pval"]
        if compute_stratum_shrink:
            stratum_lfc_s[k] = am["log2fc_shrunk"]
            stratum_lfsr[k] = am["lfsr"]
        gamma_k[i_m] = am["gamma"]
        v_donor_k[i_m] = am["v_donor"]
        if "tau2_trend" in am:
            tau2_k[i_m] = am["tau2_trend"]
        if np.any(am["tested"]):
            k4_list.append(float(am["kappa4_donor"]))
            geff_list.append(float(am["geff_ratio"]))
            if block_mode_stratum == "none":
                block_mode_stratum = am["block_mode"]
        if Kv == 1:
            am_single = am
        if need_smooth_inf and "infl_cl" in am:
            tm = am["tested"] & np.isfinite(am["v_prior_c"]) & (am["v_prior_c"] > 1e-20)
            v_tot_k = np.maximum(am["v_prior_c"] + am["v_gauge_c"], 1e-12)
            wk = float(pi_sm[i_m]) * np.where(tm, 1.0 / v_tot_k, 0.0)
            wk2 = wk * wk
            u_k = U_sm_sub[i_m]
            uu_k = np.outer(u_k, u_k)
            bc_k = am["beta_c"]
            inf_k = am["infl_cl"]
            vp_k = wk2 * np.where(tm, am["v_prior_c"], 0.0)
            vpe_k = wk2 * np.where(tm, am["v_prior_eff_c"], 0.0)
            vg_k = wk2 * np.where(tm, am["v_gauge_c"], 0.0)
            wb_k = wk[None, :] * bc_k
            wi_k = wk[None, None, :] * inf_k
            W_sm_g += wk
            U_sm_g += u_k[:, None] * wk[None, :]
            B_sm0 += wb_k
            B_sm += u_k[:, None, None] * wb_k[None, :, :]
            Psi_sm0 += wi_k
            Psi_sm += u_k[:, None, None, None] * wi_k[None, :, :, :]
            Vp_sm0 += vp_k
            Vp_sm1 += u_k[:, None] * vp_k[None, :]
            Vp_sm2 += uu_k[:, :, None] * vp_k[None, None, :]
            Vpe_sm0 += vpe_k
            Vpe_sm1 += u_k[:, None] * vpe_k[None, :]
            Vpe_sm2 += uu_k[:, :, None] * vpe_k[None, None, :]
            Vg_sm0 += vg_k
            Vg_sm1 += u_k[:, None] * vg_k[None, :]
            Vg_sm2 += uu_k[:, :, None] * vg_k[None, None, :]

    # Step 3: Global test via joint stratum-blocked Firth QLF (zero synthetic direct-standardized pooling!)
    res_glob = None
    reference_measure_mode = "joint_stratum_blocked"
    n_donors_used_global = int(np.sum(L_kd[val_k].sum(axis=0) > 0)) if Kv >= 1 else int(np.sum(L_kd.sum(axis=0) > 0))
    if Kv == 1 and am_single is not None:
        res_glob = am_single
        reference_measure_mode = "single_stratum"
    elif Kv >= 2:
        k4_med = float(np.median(k4_list)) if k4_list else 0.0
        geff_med = float(np.median(geff_list)) if geff_list else 1.0
        res_glob = fit_joint_stratum_global(
            val_k, st_all, gamma_k, v_donor_k, tau2_k, X, X0, X1,
            block_id=block_id, block_mode_stratum=block_mode_stratum,
            offset_dg=off_dg, weights_dg=wt_dg, lfc_threshold=float(lfc_threshold),
            run_shrink=True, kappa4_prior=k4_med, geff_prior=geff_med, backend=b,
        )
        if res_glob is not None:
            n_donors_used_global = int(res_glob["n_donors_used"])
    if res_glob is None:
        warnings.warn(
            "No identifiable micro-stratum spans full donor design rank; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        C_g = C_kdg.sum(axis=0)
        L_g = L_kd.sum(axis=0)
        k_g = np.ones(D, dtype=np.float64)
        r_g = np.where(L_g > 0, np.sum(rho_kd * (L_kd ** 2), axis=0) / np.maximum(L_g ** 2, 1e-30), 1.0)
        psi_g = np.mean(psi_kg, axis=0)
        n_donors_used_global = int(np.sum(L_g > 0))
        res_glob = fit_isocline_atom(
            C_g, L_g, k_g, r_g, psi_g, X, X0, X1,
            block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
    p_global = res_glob["pval"]
    tested_any |= res_glob["tested"]

    # Step 4: Exact O(m)-rotation-invariant eigenvalue-block smooth F-tests + Weighted Simes combination
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    if need_smooth_inf and sm_blocks:
        ok_g = W_sm_g > 1e-12
        if np.any(ok_g):
            p_cl_sm = min(p - (1 if block_mode_stratum == "fixed_schur" else 0), B_cl - 1)
            df_cl_sm = max(float(B_cl - p_cl_sm), 1.0)
            k4_med = float(np.median(k4_list)) if k4_list else 0.0
            df_base_sm = max(df_cl_sm / (1.0 + 0.5 * k4_med), 0.5)

            wg = W_sm_g[ok_g]
            inv_w = 1.0 / wg
            inv_w2 = inv_w * inv_w
            ubar = U_sm_g[:, ok_g] * inv_w[None, :]
            theta_all = (B_sm[:, :, ok_g] - ubar[:, None, :] * B_sm0[None, :, ok_g]) * inv_w[None, None, :]
            psi_all = (Psi_sm[:, :, :, ok_g] - ubar[:, None, None, :] * Psi_sm0[None, :, :, ok_g]) * inv_w[None, None, None, :]
            ub_g = ubar.T
            Vp_1_all = Vp_sm1[:, ok_g].T; Vpe_1_all = Vpe_sm1[:, ok_g].T; Vg_1_all = Vg_sm1[:, ok_g].T
            Vp_2_all = Vp_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vpe_2_all = Vpe_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vg_2_all = Vg_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vp_0_o = Vp_sm0[ok_g]; Vpe_0_o = Vpe_sm0[ok_g]; Vg_0_o = Vg_sm0[ok_g]

            p_blk_list, w_blk_list = [], []
            for bs, be, lam_b in sm_blocks:
                mb = be - bs
                ub_b = ub_g[:, bs:be]
                ub_out = ub_b[:, :, None] * ub_b[:, None, :]
                th_b = theta_all[bs:be]
                ps_b = psi_all[bs:be]
                Vp_b = (Vp_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vp_1_all[:, None, bs:be] - Vp_1_all[:, bs:be, None] * ub_b[:, None, :] + Vp_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vpe_b = (Vpe_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vpe_1_all[:, None, bs:be] - Vpe_1_all[:, bs:be, None] * ub_b[:, None, :] + Vpe_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vg_b = (Vg_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vg_1_all[:, None, bs:be] - Vg_1_all[:, bs:be, None] * ub_b[:, None, :] + Vg_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vp_b = 0.5 * (Vp_b + Vp_b.transpose(0, 2, 1))
                Vpe_b = 0.5 * (Vpe_b + Vpe_b.transpose(0, 2, 1))
                Vg_b = 0.5 * (Vg_b + Vg_b.transpose(0, 2, 1))
                V_cl_b = np.einsum("rqcg,sqcg->grs", ps_b, ps_b) / float(q)

                ev_pe, U_pe = np.linalg.eigh(Vpe_b)
                ev_pe_max = np.maximum(ev_pe[:, -1], 0.0)
                keep_pe = ev_pe > (1e-8 * np.maximum(ev_pe_max, 1e-30))[:, None]
                r_eff_pe = np.sum(keep_pe, axis=1)
                inv_ev_pe = np.where(keep_pe, 1.0 / np.maximum(ev_pe, 1e-30), 0.0)
                u_vc_u = np.einsum("gri,grs,gsi->gi", U_pe, V_cl_b, U_pe)
                s2_b = np.where(r_eff_pe > 0, np.sum(inv_ev_pe * u_vc_u, axis=1) / np.maximum(r_eff_pe.astype(np.float64), 1.0), np.nan)
                df_b_vec = np.maximum(np.full(int(np.sum(ok_g)), df_base_sm, dtype=np.float64) * np.maximum(r_eff_pe.astype(np.float64), 1.0) / float(mb), 0.5)
                eb_b = smyth_phipson_eb(s2_b, df_b_vec, robust=True)
                s2_post_b = eb_b["s2_post"]
                df_tot_b = eb_b["df_total"]

                V_tot_b = s2_post_b[:, None, None] * Vp_b + Vg_b
                V_tot_b = 0.5 * (V_tot_b + V_tot_b.transpose(0, 2, 1))
                ev_t, U_t = np.linalg.eigh(V_tot_b)
                ev_t_max = np.maximum(ev_t[:, -1], 0.0)
                keep_t = ev_t > (1e-8 * np.maximum(ev_t_max, 1e-30))[:, None]
                r_eff_t = np.sum(keep_t, axis=1)
                inv_ev_t = np.where(keep_t, 1.0 / np.maximum(ev_t, 1e-30), 0.0)

                proj_t = np.einsum("gri,rqg->giq", U_t, th_b)
                q_form = np.sum(inv_ev_t[:, :, None] * (proj_t * proj_t), axis=(1, 2))
                if lfc_threshold > 0.0:
                    tr_inv_t = np.sum(inv_ev_t, axis=1)
                    tau_rad = float(lfc_threshold) * np.sqrt(np.maximum(tr_inv_t, 0.0))
                    q_form = np.maximum(np.sqrt(np.maximum(q_form, 0.0)) - tau_rad, 0.0) ** 2
                df1_b = np.maximum(r_eff_t.astype(np.float64) * float(q), 1.0)
                f_b = np.where(r_eff_t > 0, q_form / df1_b, 0.0)
                pm_b = np.ones(G, dtype=np.float64)
                pm_b[ok_g] = np.where(
                    r_eff_t > 0,
                    np.clip(np.nan_to_num(stats.f.sf(np.maximum(f_b, 0.0), df1_b, df_tot_b), nan=1.0), 0.0, 1.0),
                    1.0,
                )
                p_blk_list.append(pm_b)
                w_blk_list.append(float(mb) / (1.0 + lam_b))
            if p_blk_list:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_blk_list), np.array(w_blk_list, dtype=np.float64))

    # Step 5: Fine Micro-Strata / Rare Niche DE (Weighted Simes)
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["log2fc"].copy()
    if Kv > 1:
        has_rare = True
        p_rare = combine_weighted_simes(p_rmg, weights=None)
        best_r = np.argmin(p_rmg, axis=0)
        best_r_p = p_rmg[best_r, np.arange(G)]
        if q == 1:
            peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["log2fc"])

    active_p = [p_global]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)
    p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)
    padj = _bh_tested_only(p_omni, tested_any)

    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res_glob["log2fc"],
        "log2fc_shrunk": res_glob["log2fc_shrunk"],
        "peak_log2fc": peak_lfc,
        "se": res_glob["se"],
        "stat": res_glob["stat"],
        "pval": p_omni,
        "padj": padj,
        "lfsr": res_glob["lfsr"],
        "pval_global": p_global,
        "pval_smooth": p_smooth,
        "pval_rare": p_rare,
        "converged": res_glob["converged"],
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": mode_name,
            "block_mode": res_glob["block_mode"],
            "block_icc": float(res_glob["block_icc"]),
            "basis_used": basis_used,
            "reference_measure_mode": reference_measure_mode,
            "backend": b,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": n_donors_used_global,
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(res_glob["tested"] & ~res_glob["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res_glob["d0_global"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "n_strata_total": int(K),
            "n_strata_identifiable": int(len(val_k)),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": has_smooth,
            "has_rare": has_rare,
            "k_eff": int(mf["k_eff"]),
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=mf["K_coarse_full"],
        _valid_strata=valid_strata,
    )
