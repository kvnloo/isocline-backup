"""Public interface of Isocline: `bulk` for samples, `de` for single cells.

Both bring their input to counts per donor (and cell state) and hand them to the one model in `evidence`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from . import evidence as _ev
from ._backends import csr_scan_cpp, force_numpy_backend, resolve_backend
from ._design import build_design_and_contrast, snap_block_constant_metadata
from ._scale import _is_strictly_binary_matrix, linear_scale, scale_csr_columns
from .manifold import build_pure_graph_manifold, diffuse_stratum_fields, interpolate_cell_isoclines
from ._windows import RowWindows, row_windows
from .math_core import canonicalize_sparse_checked, compute_strata_sufficient_stats, iter_row_chunks
from .state_geometry import find_states, pooled_hollow_chart, strays


@dataclass
class IsoclineResult:
    """Result of `isocline.bulk()` and `isocline.de()`.

    table: one row per gene (`evidence` orders genes, `pval` and `padj` say which to believe; `pval_global` tests the average over cell states,
    `pval_disp` the variation between the cells of a donor); stratum_*: the same quantities by cell state (states x genes).
    """
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)
    _backend: str = field(default="auto", repr=False)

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
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        with force_numpy_backend(self._backend == "numpy"):
            if compact:
                v = diffuse_stratum_fields(sub, self._valid_strata, K_coarse=self._K_coarse, n_smooth=smooth_steps)
                return pd.DataFrame(v, index=src.index, columns=genes), self._strata.copy()

        N_c = len(self._strata)
        if N_c * len(genes) > 250_000_000:
            warnings.warn(
                f"Materializing dense ({N_c:,} x {len(genes)}) cell_isoclines DataFrame (~{N_c * len(genes) * 8 / 1e9:.1f} GB). "
                "Pass compact=True to return exact (K x genes, strata) representation in O(K*G + N) memory.",
                ResourceWarning,
                stacklevel=2,
            )
        with force_numpy_backend(self._backend == "numpy"):
            cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


# ---------------------------------------------------------------------------
# Tables and arguments
# ---------------------------------------------------------------------------
def _bh(p, use):
    """Benjamini-Hochberg over the tested genes; NaN for the others."""
    q = np.full(len(p), np.nan)
    if np.any(use):
        q[use] = multipletests(p[use], method="fdr_bh")[1]
    return q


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
    for j in range(out.shape[1]):
        s = out.iloc[:, j]
        if isinstance(s.dtype, pd.CategoricalDtype):
            out.isetitem(j, s.cat.remove_unused_categories())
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


def _block_of(meta, block):
    """Integer code of the block of every sample."""
    if block is None:
        return None
    if block not in meta.columns:
        raise ValueError(f"block column {block!r} not found in the metadata.")
    if int((meta.columns == block).sum()) > 1:
        raise ValueError(f"block column {block!r} is duplicated in the metadata; deduplicate column names first.")
    if meta[block].isna().any():
        raise ValueError(f"block column {block!r} contains missing (NaN) values.")
    return pd.factorize(meta[block], sort=True)[0].astype(np.int32)


def _test(st, states, X0, X1, block_id, off, wt, lfc_threshold, cells, backend):
    """Level test on the given states."""
    r = _ev.infer(st, states, X0, X1, block=block_id, off=off, wt=wt, delta=float(lfc_threshold) * _ev.LN2, cells=cells, backend=backend)
    repeated = block_id is not None and len(np.unique(block_id)) < len(X1)
    r["block_mode"] = "_and_".join(kind for kind in ("within", "between", "apart") if repeated and kind in r["kinds"]) or "none"
    if not r["nodes"]:
        warnings.warn("No residual degrees of freedom to learn how much donors vary (returning pval=1.0).", UserWarning, stacklevel=4)
    return r


def _spread(st, states, X0, X1, block_id, wt, tested, binary, backend):
    """P-values for a change in the variation between the cells of a donor (NaN without counts of single cells)."""
    p = np.full(len(tested), np.nan)
    if not (binary or st.get("squares") is None or float(st["frac_non_int"]) > 1e-4):
        g = _ev.infer(st, states, X0, X1, block=block_id, wt=wt, spread=True, backend=backend)["gene"]
        use = g["tested"] & tested
        p[use] = np.clip(g["pval"][use], 0.0, 1.0)
    return p, _bh(p, np.isfinite(p))


def _table(gene_names, r, spread=None):
    g, t = r["gene"], r["gene"]["tested"]
    p = np.clip(np.where(t, g["pval"], 1.0), 0.0, 1.0)
    floor = np.maximum(p, 1e-300)
    sign = np.sign(np.where(g["log2fc"] == 0.0, g["peak_log2fc"], g["log2fc"]))
    tab = {
        "gene": gene_names, "log2fc": g["log2fc"], "log2fc_shrunk": g["shrunk"], "peak_log2fc": g["peak_log2fc"], "se": g["se"],
        "stat": stats.chi2.isf(floor, r["q"]) if r["q"] > 1 else sign * stats.norm.isf(floor / 2.0),
        "evidence": g["evidence"], "pval": p, "padj": _bh(p, t), "lfsr": g["lfsr"], "pval_global": np.clip(np.where(t, g["pval_global"], 1.0), 0.0, 1.0),
    }
    if spread is not None:
        tab["pval_disp"], tab["padj_disp"] = spread
    return pd.DataFrame(tab)


def _state_tables(r, states, K, names, gene_names):
    """Per-state tables on the full list of states (NaN or 1 where a state was not used)."""
    out = {}
    for name, fill in (("log2fc", np.nan), ("shrunk", np.nan), ("pval", 1.0), ("lfsr", 1.0)):
        M = np.full((K, len(gene_names)), fill)
        M[np.asarray(states, dtype=int)] = np.where(r["tested_states"], r["states"][name], fill)
        out[name] = pd.DataFrame(M, index=names, columns=gene_names)
    return out


# ---------------------------------------------------------------------------
# Bulk
# ---------------------------------------------------------------------------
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
    with force_numpy_backend(str(backend).lower() == "numpy"):
        res = _bulk_impl(counts, metadata, formula, contrast, gene_names=gene_names, block=block, offset=offset, weights=weights, lfc_threshold=lfc_threshold, backend=backend)
        res._backend = str(backend).lower()
        return res


def _bulk_impl(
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
    """Differential expression between bulk samples, with no settings to tune.

    formula, contrast: the design and what to test in it (a column or factor name, a list of them, `("factor", "B", "C")`, or a matrix `L` for `L @ beta = 0`).
    block: column that names the patient (animal, plate) of every sample. A patient is one unit: samples under different conditions are compared inside the
    patient, patients under one condition with each other, and repeated samples under one condition count once.
    offset: log exposures (samples x genes), for example transcript lengths; weights: relative precision of the samples; lfc_threshold: test for a log2 fold
    change larger than this.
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
        meta = _drop_unused_categories(metadata.loc[sample_ids])
        Y = counts.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        Y = canonicalize_sparse_checked(counts)
        meta = _drop_unused_categories(metadata)
        gene_names = [f"G{g}" for g in range(Y.shape[1])] if gene_names is None else [str(g) for g in gene_names]
    if Y.shape[0] != len(meta):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta)} rows.")
    Y = linear_scale(Y, native=b != "numpy", single_cells=False)
    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    block_id = _block_of(meta, block)
    design = snap_block_constant_metadata(meta, block_id, exclude_cols={block} if block is not None else None, formula=formula)
    X0, X1, coef_cols, _ = build_design_and_contrast(design, formula, contrast)

    st = compute_strata_sufficient_stats(Y, np.arange(D), np.zeros(D, dtype=np.int64), K=1, D=D, backend=b)
    r = _test(st, [0], X0, X1, block_id, off, wt, lfc_threshold, None, b)
    gamma = np.zeros(D)
    if r["nodes"] and len(r["nodes"][0]["log_size"]) == D:
        gamma = r["nodes"][0]["log_size"] - np.log(np.maximum(st["L"][0], 1e-300))
        gamma -= gamma.mean()
    return IsoclineResult(
        table=_table(gene_names, r),
        diagnostics={
            "mode": "bulk", "block_mode": r["block_mode"], "backend": b, "n_samples": D, "n_genes": G, "n_genes_tested": int(np.sum(r["gene"]["tested"])),
            "contrast_cols": coef_cols, "gamma": gamma, "effect_prior": r["nodes"][0]["effect_prior"] if r["nodes"] else None,
            "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
        },
    )


def _pack_state_buffers(stats):
    """Use integer *storage* only where it saves more than a decoded plane.

    All arithmetic still uses double. A fractional value anywhere vetoes the
    cast; packing depends only on representability and storage, never on a fit.
    The extra bound guarantees that even the largest cross-plane count sum
    stays an exact integer when accumulated as float64.
    """
    for name in ("C",):
        a = stats[name]
        if a.size == 0 or a.shape[0] == 1:
            continue
        upper = float(a.max())
        if not np.isfinite(upper) or not (a.min() >= 0.) or not upper.is_integer():
            continue
        storage = np.min_scalar_type(int(upper))
        if (storage.kind != "u" or a.size * storage.itemsize + a[0].nbytes >= a.nbytes
                or int(upper)*a.shape[0]*a.shape[1] > 1 << (np.finfo(np.float64).nmant + 1)):
            continue
        compact = a.astype(storage)
        if all(np.array_equal(original, packed) for original, packed in zip(a, compact)):
            stats[name] = compact


# ---------------------------------------------------------------------------
# Cell states
# ---------------------------------------------------------------------------
class _ScaledColumns:
    """Row slices of a matrix on disk with every column multiplied by a weight."""
    def __init__(self, base, weights):
        self._base, self._w = base, weights
        self.shape, self.ndim, self.dtype = base.shape, 2, np.dtype(np.float32)

    def __getitem__(self, idx):
        b = self._base[idx]
        if sp.issparse(b):
            return b.tocsr().multiply(self._w[None, :]).tocsr()
        return np.asarray(b, dtype=np.float32) * self._w[None, :]


def _cell_totals(Y, chunk_size):
    """Total count of every cell; the input is checked on the way."""
    if isinstance(Y, RowWindows) and Y.lengths is not None:
        return Y.lengths.copy()
    scan = csr_scan_cpp(Y) if sp.issparse(Y) and Y.format == "csr" and Y.nnz else None
    if scan is not None:
        total, (finite, lowest, *_) = scan
        if not finite:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if lowest < -1e-9:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        return total
    total = np.empty(Y.shape[0])
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size if sp.issparse(Y) else min(chunk_size, 4096)):
        values = blk.data if sp.issparse(blk) else np.asarray(blk)
        if values.size and not np.all(np.isfinite(values)):
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if values.size and float(values.min()) < -1e-9:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        total[s:e] = np.asarray(blk.astype(np.float64).sum(axis=1)).ravel()
    return total


def _rare_genes_first(Y, chunk_size):
    """0/1 detections weighted by the log of the inverse share of cells that show the gene, and the weighted total of every cell."""
    N, G = Y.shape
    if sp.issparse(Y) or isinstance(Y, np.ndarray):
        Y = Y.tocsr() if sp.issparse(Y) else sp.csr_matrix(Y, dtype=np.float32)
        w = np.log1p(N / np.maximum(np.asarray(Y.sum(axis=0)).ravel().astype(np.float64), 1.0)).astype(np.float32)
        Y = scale_csr_columns(Y, w)
        return Y, np.asarray(Y.sum(axis=1)).ravel().astype(np.float64)
    seen = np.zeros(G)
    for _, _, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        seen += np.asarray((blk != 0).sum(axis=0)).ravel()
    w = np.log1p(N / np.maximum(seen, 1.0)).astype(np.float32)
    total = np.zeros(N)
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        total[s:e] = np.asarray(blk @ w.astype(np.float64)).ravel()
    return _ScaledColumns(Y, w), total


def _automatic_states(Y, donor_idx, D, X, block_id, total, binary, chunk_size, native=True):
    """States of cells, found without looking at the arms: correlations between genes within donors give a chart, splits that many donors share give the
    states. Patients, not their samples, vote when all samples of a patient have the same design."""
    if Y.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), 1, {"state_geometry_rank": 0, "state_geometry_resolved": True}
    if binary:
        Y, total = _rare_genes_first(Y, chunk_size)
    chart, info = pooled_hollow_chart(Y, donor_idx, D, chunk_size=chunk_size)
    voter = donor_idx
    if block_id is not None:
        _, first, inv = np.unique(block_id, return_index=True, return_inverse=True)
        if np.array_equal(X, X[first[inv.ravel()]]):
            voter = block_id[donor_idx]
    states, K = find_states(Y, chart, total, voter, axes=info.get("V_sc"), chunk_size=chunk_size, native=native)
    return states, K, {"state_geometry_rank": int(info["rank"]), "state_geometry_resolved": True}


def _donors_per_level(X1, here):
    """Donors of a state at every level of the tested factor (None for a continuous covariate)."""
    level, inv = np.unique(np.round(X1, 8), axis=0, return_inverse=True)
    if not 2 <= len(level) <= max(2, len(X1) // 2):
        return None
    return np.bincount(inv.ravel()[here], minlength=len(level)).tolist()


# ---------------------------------------------------------------------------
# Single cells
# ---------------------------------------------------------------------------
def _donors(adata, donor_key, formula, contrast, donor_metadata, block, offset, weights):
    """Donor of every cell, and the design over donors (in the order of their names, or of `donor_metadata`)."""
    obs = adata.obs
    if donor_key not in obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if int((obs.columns == donor_key).sum()) > 1:
        raise ValueError(f"donor_key column {donor_key!r} is duplicated in adata.obs; deduplicate column names first.")
    if obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    codes, names = pd.factorize(obs[donor_key], sort=False)
    names = [str(u) for u in names]
    exclude = {donor_key} | ({block} if block is not None else set())
    if donor_metadata is None:
        order = np.argsort(names)
        place = np.empty(len(order), dtype=np.int64)
        place[order] = np.arange(len(order))
        donor_idx, D = place[codes].astype(np.int64), len(names)
        first = _first_occurrence_positions(donor_idx, D)
        meta = obs.iloc[first].copy()
        meta.index = [names[i] for i in order]
    else:
        ids = donor_metadata.index.astype(str)
        if ids.has_duplicates:
            dups = pd.Index(ids[ids.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"donor_metadata.index contains duplicate donor IDs: {dups}.")
        missing = sorted(set(names) - set(ids))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        present = np.isin(np.asarray(ids), names)
        kept = [d for d, keep in zip(ids, present) if keep]
        place = {d: i for i, d in enumerate(kept)}
        donor_idx, D = np.array([place[u] for u in names], dtype=np.int64)[codes], len(kept)
        meta = _drop_unused_categories(donor_metadata.iloc[np.flatnonzero(present)])
        meta.index = kept
        offset = _subset_optional_dg_matrix(offset, present, kept, len(ids), adata.n_vars)
        weights = _subset_optional_dg_matrix(weights, present, kept, len(ids), adata.n_vars)
    block_id = _block_of(meta, block)
    design = snap_block_constant_metadata(meta, block_id, exclude_cols=exclude, formula=formula)
    X0, X1, coef_cols, factors = build_design_and_contrast(design, formula, contrast)
    if donor_metadata is None:  # what the design uses has to be a property of the donor
        used = {token for f in factors for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(f.name()))} | ({block} if block is not None else set())
        for j in np.flatnonzero(~obs.columns.duplicated()):
            col = obs.columns[j]
            if col == donor_key or col not in used:
                continue
            c = pd.factorize(obs.iloc[:, j], use_na_sentinel=True)[0]
            bad = c != c[first][donor_idx]
            if np.any(bad):
                raise ValueError(
                    f"Design covariate {col!r} varies within donor_key={donor_key!r} (e.g. donors {[meta.index[i] for i in np.unique(donor_idx[bad])[:3]]}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. `sample_id`) and `block='patient'`."
                )
    return donor_idx, D, X0, X1, coef_cols, block_id, offset, weights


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
    chunk_size: int = 100_000,
    backend: str = "auto",
    compute_stratum_shrink: bool | None = None,
) -> IsoclineResult:
    if compute_stratum_shrink is not None:
        warnings.warn(
            "compute_stratum_shrink is deprecated in isocline 1.0.0 (stratum empirical-Bayes shrinkage is always computed) and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
    with force_numpy_backend(str(backend).lower() == "numpy"):
        res = _de_impl(adata, donor_key, formula, contrast, basis=basis, strata_key=strata_key, layer=layer, donor_metadata=donor_metadata, block=block, offset=offset, weights=weights, lfc_threshold=lfc_threshold, chunk_size=chunk_size, backend=backend)
        res._backend = str(backend).lower()
        return res


def _de_impl(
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
    chunk_size: int = 100_000,
    backend: str = "auto",
) -> IsoclineResult:
    """Differential expression between donors from single cells, with no settings to tune.

    Cells are grouped into states, each state is compared between donors, and the evidence of a gene is summed over states. States come from
    `strata_key` (a column of cell types), from an embedding (`basis="X_pca"`), or, by default, from the data: `basis="auto"` splits cells where the
    distribution within many donors has a valley, without looking at the arms. A population that shifts as a whole stays one state. `basis=None` adds up
    all cells of a donor. A state counts if its donors allow the comparison; with automatic states also when any one donor is left out.

    Counts, 0/1 detections, logs of any base and normalised values are recognised from the matrix (`layer` or `adata.X`, in memory or on disk).
    donor_key: the sample a cell comes from; block: the patient a sample comes from, when patients gave several samples (see `bulk`);
    donor_metadata: covariates by donor, if they are not columns of `adata.obs`.
    """
    b = resolve_backend(backend)
    store = row_windows(canonicalize_sparse_checked(adata.layers[layer] if layer is not None else adata.X), chunk_size, native=b != "numpy")
    try:
        Y = linear_scale(store, native=b != "numpy", single_cells=adata.obs[donor_key].duplicated().any() if donor_key in adata.obs.columns else True)
        return _de(adata, Y, donor_key, formula, contrast, basis, strata_key, donor_metadata, block, offset, weights, lfc_threshold, chunk_size, b)
    finally:
        if isinstance(store, RowWindows):
            store.close()  # the copy of a matrix on disk in row order


def _de(adata, Y, donor_key, formula, contrast, basis, strata_key, donor_metadata, block, offset, weights, lfc_threshold, chunk_size, b):
    t0 = time.perf_counter()
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    donor_idx, D, X0, X1, coef_cols, block_id, offset, weights = _donors(adata, donor_key, formula, contrast, donor_metadata, block, offset, weights)
    off = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    binary = _is_strictly_binary_matrix(Y)

    # states of cells; -1: a cell without counts
    keep, graph, info, auto = slice(None), None, {}, False
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        codes, names = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        names = [str(u) for u in names]
        order = np.argsort(names)
        place = np.empty(len(order), dtype=np.int64)
        place[order] = np.arange(len(order))
        strata, K, names, mode, basis_used = place[codes], len(order), [names[i] for i in order], "discrete_strata", f"strata:{strata_key}"
    elif N == D or basis is None:
        strata, K, names, mode, basis_used = np.zeros(N, dtype=np.int64), 1, ["all"], "bulk_unified" if N == D else "global_pseudobulk", None
    elif basis in ("auto", "within_donor_pca"):
        auto, mode, basis_used = True, "state_geometry_auto", "within_donor_pca"
        total = _cell_totals(Y, chunk_size)
        full = total > 0.0
        info["n_zero_total_cells_dropped"] = int(np.sum(~full))
        if not full.all():
            warnings.warn(
                f"Dropped {np.sum(~full)} zero-total (all-zero) cells ({100.0 * np.mean(~full):.2f}%) before arm-blind state partitioning.", UserWarning, stacklevel=3)
            keep = np.flatnonzero(full)
            Y, donor_idx, total = Y[keep], donor_idx[keep], total[keep]
        strata, K, found = _automatic_states(Y, donor_idx, D, np.column_stack([X0, X1]), block_id, total, binary, chunk_size, native=(b != 'numpy'))
        info.update(found)
        names = [f"state_{k}" for k in range(K)]
    elif basis in adata.obsm:
        Z = np.asarray(adata.obsm[basis], dtype=np.float64)
        if not np.all(np.isfinite(Z)):
            raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
        mode, basis_used = "continuous_manifold", f"obsm:{basis}"
        if Z.shape[1] == 0:
            strata, K = np.zeros(N, dtype=np.int64), 1
        else:
            mf = build_pure_graph_manifold(Z, donor_idx, D, np.column_stack([X0, X1]), p0=X0.shape[1])
            strata, K, graph = mf["strata"], mf["K_strata"], mf["K_coarse_full"]
        names = [f"stratum_{k}" for k in range(K)]
    else:
        raise KeyError(
            f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
            "Pass basis='auto', an embedding, or basis=None for all cells of a donor together."
        )

    def add_up():
        st = compute_strata_sufficient_stats(Y, donor_idx, strata, K=K, D=D, backend=b, chunk_size=chunk_size)
        if auto and K > 1:
            strays(st, strata, donor_idx, native=(b != 'numpy'))
        _pack_state_buffers(st)
        return st

    st = add_up()
    here = np.asarray(st["L"]) > 0.0
    usable = np.array([K == 1 or _ev.testable(X0[h], X1[h], None if block_id is None else block_id[h], replicated=auto) for h in here])
    n_cells = np.asarray(st["count"]).sum(axis=1)
    left_out = [
        {"stratum": names[k], "n_cells": int(n_cells[k]), "n_active_donors": int(here[k].sum()), "donors_per_level": _donors_per_level(X1, here[k])}
        for k in np.flatnonzero(~usable) if n_cells[k] > 0
    ]
    info.update(
        n_strata_total=int(K), n_strata_da_only=len(left_out), n_strata_unsupported=len(left_out), unsupported_strata_summary=left_out,
        unsupported_cell_frac=float(sum(u["n_cells"] for u in left_out)) / max(float(n_cells.sum()), 1.0),
    )
    if left_out and auto:
        listed = ", ".join(f"{u['stratum']} ({u['n_cells']} cells, donors_per_level={u['donors_per_level']})" for u in left_out[:5])
        warnings.warn(
            f"Excluded {len(left_out)} design-unsupported state(s) covering {100.0 * info['unsupported_cell_frac']:.1f}% of cells [{listed}]. "
            "Pass strata_key= (or an explicit basis=) if these represent the same cell type undergoing a strong shift.", UserWarning, stacklevel=3)
    fallback = None
    if not usable.any():
        warnings.warn(f"None of the {K} states has donors enough for the comparison; all cells of a donor are added up instead.", UserWarning, stacklevel=3)
        fallback, strata, K, names, graph, usable = "no_design_supported_strata", np.zeros(len(strata), dtype=np.int64), 1, ["all"], None, np.array([True])
        st = add_up()
    states = [int(k) for k in np.flatnonzero(usable)]

    cells = (strata, donor_idx, st["ell"]) if binary and N > D else None
    r = _test(st, states, X0, X1, block_id, off, wt, lfc_threshold, cells, b)
    spread = _spread(st, states, X0, X1, block_id, wt, r["gene"]["tested"], binary, b)
    per_state = {}
    if mode not in ("bulk_unified", "global_pseudobulk"):
        t = _state_tables(r, states, K, names, gene_names)
        code = strata
        if not isinstance(keep, slice):
            code = np.full(N, -1, dtype=np.int64)
            code[keep] = strata
        per_state = dict(
            stratum_log2fc=t["log2fc"], stratum_log2fc_shrunk=t["shrunk"], stratum_pval=t["pval"], stratum_lfsr=t["lfsr"],
            _obs_names=adata.obs_names, _strata=code, _K_coarse=graph, _valid_strata=usable,
        )
    return IsoclineResult(
        table=_table(gene_names, r, spread),
        diagnostics={
            "mode": mode, "inference_mode": mode if fallback is None else "whole_cohort_fallback_no_supported_strata", "fallback_reason": fallback,
            "block_mode": r["block_mode"], "basis_used": basis_used, "backend": b, "n_cells": int(Y.shape[0]), "n_donors": D,
            "n_donors_used_global": int(np.sum(np.asarray(st["L"])[states].sum(axis=0) > 0.0)), "n_genes": G, "n_genes_tested": int(np.sum(r["gene"]["tested"])),
            "contrast_cols": coef_cols, "n_strata_identifiable": len(r["used"]), **info, "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
        },
        **per_state,
    )
