"""Scale of the input: raw counts, 0/1 detections, logs of any base, and library-size normalised values."""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from scipy import optimize

from ._backends import csr_scan_cpp, umi_rows_cpp
from ._windows import RowWindows
from .math_core import iter_row_chunks


def _is_strictly_binary_matrix(Y) -> bool:
    """Detect strictly binary 0/1 presence-absence count matrices in O(chunk) memory with immediate fast-exit."""
    if isinstance(Y, RowWindows) and Y.lengths is not None:
        return Y.maximum == 1
    if sp.issparse(Y):
        if Y.nnz == 0:
            return False
        d = Y.data
        any_nz = False
        for s0 in range(0, d.size, 1_000_000):
            dc = d[s0:min(s0 + 1_000_000, d.size)]
            if not bool(np.all(np.isfinite(dc))):
                return False
            nz = dc[dc != 0]
            if nz.size > 0:
                any_nz = True
                if not bool(np.all(np.abs(nz - 1.0) <= 1e-6)):
                    return False
        return any_nz
    if isinstance(Y, np.ndarray):
        if Y.ndim != 2 or Y.size == 0:
            return False
        if not bool(np.all(np.isfinite(Y))):
            return False
        nz = Y[Y != 0]
        if nz.size == 0:
            return False
        return bool(np.all(np.abs(nz - 1.0) <= 1e-6))
    # Backed AnnData CSRDataset / CSCDataset / h5py.Dataset / Zarr: stream row chunks with O(chunk) memory!
    if hasattr(Y, "shape") and len(Y.shape) == 2 and Y.shape[0] > 0 and Y.shape[1] > 0:
        any_nz = False
        for _, _, blk in iter_row_chunks(Y, chunk_size=16384):
            if sp.issparse(blk):
                d = blk.data
                if d.size == 0:
                    continue
                if not bool(np.all(np.isfinite(d))):
                    return False
                nz = d[d != 0]
            else:
                arr = np.asarray(blk)
                if not bool(np.all(np.isfinite(arr))):
                    return False
                nz = arr[arr != 0]
            if nz.size == 0:
                continue
            any_nz = True
            if not bool(np.all(np.abs(nz - 1.0) <= 1e-6)):
                return False
        return any_nz
    return False


def scale_csr_columns(X, weights):
    """Multiply by column weights without building an nnz-sized COO matrix."""
    if not X.has_canonical_format:
        return X.multiply(weights[None, :]).tocsr()
    values = np.empty(X.nnz, dtype=np.result_type(X.dtype, weights.dtype))
    for start in range(0, X.nnz, 1_000_000):
        block = slice(start, min(start + 1_000_000, X.nnz))
        np.multiply(X.data[block], weights[X.indices[block]], out=values[block])
    return _csr_counts(X, values)


# Shared by the row reference and its batched implementation. These are the
# existing float32 certificate tolerances, not backend-dependent decisions.
_UMI_GAP_REL, _UMI_GAP_FLOOR, _UMI_Q_CAP, _UMI_Q_ATOL, _UMI_Q_RTOL = 1e-4, 1e-12, 0.15, 5e-3, 5e-4
_UMI_TOL = (_UMI_GAP_REL, _UMI_GAP_FLOOR, _UMI_Q_CAP, _UMI_Q_ATOL, _UMI_Q_RTOL)


def _row_umi_step_1d(z: np.ndarray) -> float:
    """Scale-free 1-UMI step estimator s_i = min(min(z), min_pos_diff(sort(z))), filtering float32 rounding jitter."""
    s_min = float(z.min())
    if s_min <= 0.0:
        return 0.0
    if z.size >= 2:
        zs = np.sort(z)
        dz = np.diff(zs)
        pos_dz = dz[dz > _UMI_GAP_REL * np.maximum(zs[:-1], _UMI_GAP_FLOOR)]
        if pos_dz.size > 0:
            d_min = float(pos_dz.min())
            if d_min < s_min:
                s_min = d_min
    return s_min


def _csr_counts(blk_csr, new_data):
    # Conversion preserves every entry. Share the largest structural
    # buffer read-only; only when already canonical, so no later sorting
    # or deduplication can write through to caller-owned storage.
    indices = blk_csr.indices[:blk_csr.nnz]
    if blk_csr.has_canonical_format:
        indices.flags.writeable = False
    else:
        indices = indices.copy()
    return sp.csr_matrix((new_data, indices, blk_csr.indptr.copy()), shape=blk_csr.shape, copy=False)


def _invert_csr_chunk_umi(blk_csr: sp.csr_matrix, is_logged: bool, steps=None, *, native=True) -> sp.csr_matrix:
    """Invert a single CSR row chunk of log1p- or library-normalized UMI counts back to float32 integer UMI counts."""
    if blk_csr.nnz == 0:
        return blk_csr
    if np.count_nonzero(blk_csr.data[:blk_csr.nnz]) != blk_csr.nnz:
        blk_csr = blk_csr.copy()
        blk_csr.eliminate_zeros()
        if blk_csr.nnz == 0:
            return blk_csr
    n_r = blk_csr.shape[0]
    new_data = umi_rows_cpp(blk_csr, is_logged, _UMI_TOL, convert=True, steps=steps) if native else None
    if new_data is not None:
        return _csr_counts(blk_csr, new_data)
    new_data = np.empty(blk_csr.nnz, dtype=np.float32)
    indptr = blk_csr.indptr
    data = blk_csr.data
    for r in range(n_r):
        p0, p1 = int(indptr[r]), int(indptr[r + 1])
        if p1 <= p0:
            continue
        d_row = data[p0:p1].astype(np.float64)
        z = np.expm1(d_row) if is_logged else d_row
        step = _row_umi_step_1d(z)
        new_data[p0:p1] = np.rint(z / step).astype(np.float32) if step > 0.0 else 0.0
    return sp.csr_matrix((new_data, blk_csr.indices[:blk_csr.nnz].copy(), indptr.copy()), shape=blk_csr.shape)


class _BackedRecoveredMatrix:
    """Streaming row-slice wrapper for backed h5ad/Zarr matrices whose UMI counts are recovered chunk-by-chunk."""
    def __init__(self, base, is_logged: bool, steps=None, native=True):
        self._steps = steps
        self._native = native
        self._base = base
        self._is_logged = bool(is_logged)
        self.shape = base.shape
        self.ndim = 2
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, idx):
        blk = self._base[idx]
        steps = self._steps[idx] if self._steps is not None and isinstance(idx, slice) else None
        if sp.issparse(blk):
            if not getattr(blk, 'has_canonical_format', False):
                steps = None
            return _invert_csr_chunk_umi(blk.tocsr(), self._is_logged, steps=steps, native=self._native)
        arr = np.asarray(blk)
        if arr.ndim == 2:
            return _invert_csr_chunk_umi(sp.csr_matrix(arr, dtype=np.float64), self._is_logged, steps=steps, native=self._native)
        return arr


def _row_totals(data, indptr, tested):
    """Apply the same float64 pairwise sum as each individual np.sum.

    Rows of equal width share calls, keeping the reduction axis contiguous.
    A flat reduceat has a different reduction order at the normalization bound.
    """
    idx = np.flatnonzero(tested)
    if not len(idx):
        return np.empty(0, dtype=np.float64)
    widths = np.diff(indptr)[idx]
    if len(idx) == len(tested) and np.all(widths == widths[0]):
        # Match the scalar cast before summing, even for very wide rows.
        width = int(widths[0])
        slab = data.reshape(len(idx), width)
        rows = max(1, 1_000_000 // width)
        out = np.empty(len(idx), np.float64)
        for pos in range(0, len(idx), rows):
            out[pos:pos+rows] = np.ascontiguousarray(slab[pos:pos+rows], dtype=np.float64).sum(axis=1)
        return out
    order = np.argsort(widths, kind='stable')
    widths = widths[order]
    out = np.empty(len(idx), np.float64)
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(widths)), len(idx)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        width = int(widths[start])
        rows = max(1, 1_000_000 // width)
        offsets = np.arange(width)
        for pos in range(start, end, rows):
            slot = order[pos:min(pos+rows, end)]
            slab = data[indptr[idx[slot], None] + offsets]
            out[slot] = slab.astype(np.float64, copy=False).sum(axis=1)
    return out


def _maybe_recover_log1p_umi_counts(Y, *, native=True):
    """Exact ALL-ROW-validated scale-free inversion of normalize_total(S) + log1p, log1p(raw_counts), OR unlogged
    normalize_total(S) back to raw UMI counts across sparse, dense, AND backed h5ad/Zarr matrices.

    Validates EVERY non-empty row (>= 3 nonzeros) across the full matrix before converting so mixed UMI + TPM
    matrices never corrupt non-UMI rows. Non-invertible continuous matrices (e.g., TPM, log2(x+1), log TPM, or
    mixed matrices) fail the all-row integrality certificate and are returned untouched.
    """
    is_sp = sp.issparse(Y)
    is_dense = isinstance(Y, np.ndarray)
    is_backed = (not is_sp) and (not is_dense)
    if is_dense:
        if Y.ndim != 2 or Y.size == 0 or not np.issubdtype(Y.dtype, np.floating):
            return Y, False
        if not bool(np.all(np.isfinite(Y))) or float(Y.min()) < 0.0:
            return Y, False
        nz_vals = Y[Y > 0]
        if nz_vals.size == 0:
            return Y, False
        frac_ni = float(np.mean(np.abs(nz_vals - np.rint(nz_vals)) > 1e-4))
        max_nz = float(nz_vals.max())
        Y_csr = sp.csr_matrix(Y, dtype=np.float64)
    elif is_sp:
        Y_csr = Y.tocsr() if not (sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)) else Y
        if Y_csr.nnz == 0 or not np.issubdtype(Y_csr.data.dtype, np.floating):
            return Y, False
        scan = csr_scan_cpp(Y_csr) if native else None
        if scan is not None:
            _rs_chk, (finite, lower, max_nz, n_zero, n_ni_tot) = scan
            if not finite or lower < 0.0:
                return Y, False
            has_exp_zero, n_nz_tot = n_zero > 0, int(Y_csr.nnz) - n_zero
        else:
            # O(chunk) streaming scan (<= 8 MB peak RAM, zero full-nnz float64 allocation!)
            d_raw = Y_csr.data[:Y_csr.nnz]
            n_nz_tot = 0
            n_ni_tot = 0
            has_exp_zero = False
            max_nz = 0.0
            for s0 in range(0, d_raw.size, 1_000_000):
                dc = d_raw[s0:min(s0 + 1_000_000, d_raw.size)]
                lower = float(dc.min())
                if not bool(np.all(np.isfinite(dc))) or lower < 0.0:
                    return Y, False
                nz = dc if lower > 0.0 else dc[dc != 0]
                if nz.size != dc.size:
                    has_exp_zero = True
                if nz.size == 0:
                    continue
                n_nz_tot += int(nz.size)
                n_ni_tot += int(np.sum(np.abs(nz - np.rint(nz)) > 1e-4))
                cm = float(nz.max())
                if cm > max_nz:
                    max_nz = cm
            _rs_chk = np.asarray(Y_csr.sum(axis=1)).ravel()
        if n_nz_tot == 0:
            return Y, False
        frac_ni = float(n_ni_tot) / float(n_nz_tot)
        # Fast O(1) pre-check on raw integer sparse matrices (frac_ni < 0.05):
        # unlogged normalize_total(S) MUST have constant row sums across non-empty rows!
        if frac_ni < 0.05:
            _rs_pos = _rs_chk[_rs_chk > 0.0]
            if _rs_pos.size >= 5:
                _med_c = float(np.median(_rs_pos))
                if float(np.mean(np.abs(_rs_pos - _med_c) <= 0.02 * max(_med_c, 1e-12))) < 0.90:
                    return Y, False
        if has_exp_zero:
            Y_csr = Y_csr.copy()
            Y_csr.eliminate_zeros()
    else:
        if not (hasattr(Y, "shape") and len(Y.shape) == 2 and Y.shape[0] > 0 and Y.shape[1] > 0):
            return Y, False
        if hasattr(Y, "dtype") and not np.issubdtype(np.dtype(Y.dtype), np.floating):
            return Y, False
        # Fast chunked summary pass over backed matrix for finiteness, non-negativity, frac_ni, max_nz
        n_nz_tot = 0
        n_ni_tot = 0
        max_nz = 0.0
        for _, _, blk in iter_row_chunks(Y, chunk_size=16384):
            d = blk.data if sp.issparse(blk) else np.asarray(blk).ravel()
            if d.size == 0:
                continue
            if not np.issubdtype(d.dtype, np.floating):
                return Y, False
            if not bool(np.all(np.isfinite(d))) or float(d.min()) < 0.0:
                return Y, False
            nz = d[d > 0]
            if nz.size == 0:
                continue
            n_nz_tot += int(nz.size)
            n_ni_tot += int(np.sum(np.abs(nz - np.rint(nz)) > 1e-4))
            m_b = float(nz.max())
            if m_b > max_nz:
                max_nz = m_b
        if n_nz_tot == 0:
            return Y, False
        frac_ni = float(n_ni_tot) / float(n_nz_tot)
        Y_csr = None

    # Candidate modes: (1) log1p-normalized (max <= 20), (2) unlogged normalize_total(S) (requires constant row sums S!)
    cands = ([True, False] if max_nz <= 20.0 else [False]) if frac_ni >= 0.05 else [False]
    chosen_logged = None
    candidate_steps = candidate_counts = None
    # Raw integer-valued rows can satisfy every row check yet subsequently
    # fail the matrix-level step test. Defer their full float32 output buffer.
    fuse_counts = not is_backed and frac_ni >= 0.05

    def _validate_all_rows(is_logged: bool) -> bool:
        nonlocal candidate_steps, candidate_counts
        candidate_steps = candidate_counts = None
        n_eval = 0
        n_pass = 0
        n_step_gt1 = 0
        row_sums = []
        chunks_it = [(0, Y_csr.shape[0], Y_csr)] if (Y_csr is not None) else iter_row_chunks(Y, chunk_size=16384)
        cached = np.empty(Y.shape[0], dtype=np.float64) if is_backed and native else None
        for row0, row1, blk in chunks_it:
            b_csr = blk.tocsr() if sp.issparse(blk) else sp.csr_matrix(np.asarray(blk), dtype=np.float64)
            if is_backed and b_csr.nnz > 0 and np.count_nonzero(b_csr.data) != b_csr.nnz:
                b_csr = b_csr.copy(); b_csr.eliminate_zeros()
            indp = b_csr.indptr
            dat = b_csr.data[:b_csr.nnz]
            min_counts, min_fraction = 3, .95
            batched = umi_rows_cpp(
                b_csr, is_logged, _UMI_TOL, convert=fuse_counts,
                certificate=(min_counts, min_fraction),
            ) if native else None
            if batched is False:
                return False
            if batched is not None:
                steps, candidate_counts = batched
                tested = np.diff(indp) >= min_counts
                if not is_logged:
                    row_sums.extend(_row_totals(dat, indp, tested))
                n_eval += int(tested.sum())
                n_pass += int(tested.sum())
                n_step_gt1 += int(np.sum(steps[tested] > 1.01))
                if cached is not None:
                    cached[row0:row1] = steps
                elif not is_backed and not fuse_counts:
                    candidate_steps = steps
                continue
            cached = None
            for r in range(b_csr.shape[0]):
                p0, p1 = int(indp[r]), int(indp[r + 1])
                if p1 - p0 < min_counts:
                    continue
                d_row = dat[p0:p1].astype(np.float64)
                if not is_logged:
                    row_sums.append(float(np.sum(d_row)))
                z = np.expm1(d_row) if is_logged else d_row
                if not bool(np.all(np.isfinite(z))):
                    return False
                step = _row_umi_step_1d(z)
                if step <= 0.0:
                    return False
                n_eval += 1
                if step > 1.01:
                    n_step_gt1 += 1
                q = z / step
                if float(np.mean(np.abs(q - np.rint(q)) < np.minimum(_UMI_Q_CAP, _UMI_Q_ATOL + _UMI_Q_RTOL * np.abs(q)))) >= min_fraction:
                    n_pass += 1
                else:
                    # Strict 100% all-row integrality: reject immediately if ANY non-empty row fails (zero TPM row corruption!)
                    return False
        if is_backed:
            candidate_steps = cached
        if n_eval < 5:
            return False
        if not is_logged and frac_ni < 0.05:  # whole numbers may be raw counts that happen to share a factor: only equal totals show that they are not
            rs_arr = np.asarray(row_sums, dtype=np.float64)
            med_s = float(np.median(rs_arr))
            if med_s <= 0.0 or float(np.mean(np.abs(rs_arr - med_s) <= 0.02 * med_s)) < 0.99 or float(n_step_gt1) / float(n_eval) < 0.50:
                return False
        return True

    for is_logged in cands:
        if _validate_all_rows(is_logged):
            chosen_logged = is_logged
            break

    if chosen_logged is None:
        return Y, False

    kind_msg = (
        "log1p-normalized UMI counts; inverted each cell via expm1(X) / row_step"
        if chosen_logged
        else "library-size-normalized UMI counts; inverted each cell via X / row_step"
    )
    warnings.warn(
        f"Detected {kind_msg} back to raw UMI counts for depth-invariant count modeling. Pass raw UMI counts directly when available.",
        UserWarning,
        stacklevel=3,
    )
    if is_backed:
        return _BackedRecoveredMatrix(Y, chosen_logged, candidate_steps, native=native), True
    Y_rec = (_csr_counts(Y_csr, candidate_counts) if candidate_counts is not None
             else _invert_csr_chunk_umi(Y_csr, chosen_logged, steps=candidate_steps, native=native))
    return (Y_rec if is_sp else Y_rec.toarray()), True


def _normalised(Y):
    """Values that were normalised to one total per cell, and perhaps logged, on a linear scale and in a unit near one count: y = log_b(1 + x) with any base becomes
    expm1(t y) / t, t = ln b.

    Once cells are normalised they all have the same total, whatever their depth, and the number of genes seen in a cell tells its depth. t is the value at which
    the totals of expm1(t y) / t neither rise nor fall with the number of genes seen: smaller t leaves the compression of the log in (deep cells have larger
    totals), larger t lets the few largest values of shallow cells dominate. The proof is that the totals are equal there, in most cells to 5%. The unit is then
    the median value: most genes seen in a cell are seen once or twice. Without the proof the values (corrected or expected counts, some genes only) stay exactly
    as they are. Returns the matrix, t, and whether there was a proof."""
    values = Y.data[: Y.nnz] if sp.issparse(Y) else np.asarray(Y)
    M = Y if sp.issparse(Y) and Y.format == "csr" and values.min() > 0.0 else sp.csr_matrix(Y, copy=True)
    M.eliminate_zeros()
    n = np.diff(M.indptr)
    seen = n > 0
    if not np.any(seen) or int(n[seen].min()) == int(n[seen].max()):
        return Y, 0.0, False
    x, first = np.log(n[seen].astype(np.float64)), M.indptr[:-1][seen]
    x -= x.mean()
    y, top = M.data, float(M.data.max())

    def totals(t):  # relative to the largest value: no overflow
        return np.add.reduceat(y if t == 0.0 else np.exp(t * (y - top)) * -np.expm1(-t * y), first, dtype=np.float64)

    def slope(t):
        return float(x @ np.log(np.maximum(totals(t), 1e-300))) / max(float(x @ x), 1e-300)

    t = 0.0
    if slope(0.0) > 1e-6:
        lo, hi = 0.0, 1.0 / (64.0 * top)
        while slope(hi) > 0.0:
            lo, hi = hi, 2.0 * hi
            if hi * top > 80.0:
                return Y, 0.0, False
        t = float(optimize.brentq(slope, lo, hi, xtol=1e-14, rtol=1e-9))
    s = totals(t)
    if np.median(np.abs(s / np.median(s) - 1.0)) > 0.05:
        return Y, 0.0, False
    z = np.expm1(t * y.astype(np.float64)) / t if t > 0.0 else y.astype(np.float64)
    return sp.csr_matrix((z / np.median(z), M.indices, M.indptr), shape=M.shape), t, True


def _whole_rows(Y):
    """Rows whose values are all whole numbers, and rows with others."""
    whole = other = 0
    for _, _, blk in iter_row_chunks(Y):
        blk = blk.tocsr() if sp.issparse(blk) else sp.csr_matrix(np.asarray(blk))
        n, off = np.diff(blk.indptr), np.abs(blk.data - np.rint(blk.data)) > 1e-4
        if not off.any():
            whole += int(np.count_nonzero(n))
            continue
        odd = np.bincount(np.repeat(np.arange(blk.shape[0]), n), weights=off, minlength=blk.shape[0]) > 0
        whole, other = whole + int(np.sum(~odd & (n > 0))), other + int(np.sum(odd))
    return whole, other


def _counts_behind_log(Y, native):
    """Counts of which Y holds logs to base 2 or 10 (natural logs are recognised before): tried on a hundred rows, then done for all."""
    if isinstance(Y, RowWindows) or not (Y.data.max() if sp.issparse(Y) else Y.max()) <= 30.0:
        return Y, False
    few = Y[np.linspace(0, Y.shape[0] - 1, min(100, Y.shape[0])).astype(np.int64)]
    for base in (2.0, 10.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if _maybe_recover_log1p_umi_counts(few * few.dtype.type(np.log(base)), native=native)[1]:
                Z, ok = _maybe_recover_log1p_umi_counts(Y * Y.dtype.type(np.log(base)), native=native)
                if ok:
                    return Z, True
    return Y, False


def linear_scale(Y, native=True, single_cells=True):
    """Counts, or values proportional to counts within every row, whatever scale the matrix came on. Values that are whole numbers times one unit per
    row give the counts back exactly. A log of unknown base is undone for single cells, where the number of genes seen tells the depth of a cell."""
    if isinstance(Y, RowWindows) and Y.unit_steps:
        return Y  # whole numbers, and most cells have a gene counted once: counts
    Y, recovered = _maybe_recover_log1p_umi_counts(Y, native=native)
    if recovered or not (sp.issparse(Y) or isinstance(Y, np.ndarray)) or not np.issubdtype(Y.dtype, np.floating):
        return Y
    scan = csr_scan_cpp(Y) if native and sp.issparse(Y) and Y.format == "csr" and Y.nnz else None
    if scan is not None and (not scan[1][0] or scan[1][1] < 0.0 or scan[1][4] == 0):
        return Y  # counts, or refused with a message where the sums are made
    values = Y.data if sp.issparse(Y) else Y
    if values.size == 0 or not np.isfinite(values).all() or values.min() < 0.0:
        return Y
    whole, other = _whole_rows(Y)
    if other == 0:
        return Y
    if whole > 0:
        warnings.warn(f"{other} of {whole + other} rows have values that are not whole numbers, the others hold counts: is everything on one scale?", UserWarning, stacklevel=3)
        return Y
    if not single_cells:
        if values.max() < 30.0:
            warnings.warn("The values look like logarithms; counts, or expected counts on a linear scale, are needed.", UserWarning, stacklevel=3)
        return Y
    Y, counts = _counts_behind_log(Y, native)
    if counts:
        warnings.warn("Input holds logs of counts; the counts are recovered.", UserWarning, stacklevel=3)
        return Y
    Y, base, proof = _normalised(Y)
    if base > 0.0:
        warnings.warn(f"Input is on a log scale (base {np.exp(base):.3g}); it is taken back to a linear scale.", UserWarning, stacklevel=3)
    elif not proof and values.max() < 30.0:
        warnings.warn("The values are no whole numbers and none is above 30: if they are logarithms, give counts instead.", UserWarning, stacklevel=3)
    return Y
