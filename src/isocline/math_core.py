"""Reading a cell x gene matrix from memory or disk, and its sums over the cells of every donor and state."""
from __future__ import annotations
import ctypes as ct
import numpy as np
import scipy.sparse as sp

from ._backends import accumulate_csr_chunk, csr_accum_disp_indexed_cpp, csr_accum_disp_tile_zero_copy_cpp, csr_pgf_integral_indexed_cpp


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


def _count_tiles(Y, chunk_size):
    """Read-only count tiles. Keep CSR values and indices in their original buffers.

    This iterator is private to the two accumulation passes, which only read
    their input. Never expose aliased data to conversion or duplicate removal.
    """
    if not ((sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)) and Y.has_canonical_format):
        yield from iter_row_chunks(Y, chunk_size)
        return
    n, g = Y.shape
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        if start == 0 and end == n:
            yield start, end, Y
        else:
            a, b = int(Y.indptr[start]), int(Y.indptr[end])
            ptr = Y.indptr[start:end+1] - a
            data, idx = Y.data[a:b], Y.indices[a:b]
            data.flags.writeable = idx.flags.writeable = False
            # Construct the header separately. SciPy's tuple constructor can
            # silently prune (copy) small views even with copy=False.
            tile = sp.csr_matrix((end-start, g), dtype=Y.dtype)
            tile.data, tile.indices, tile.indptr = data, idx, ptr
            tile.has_canonical_format = True
            yield start, end, tile


def read_rows(Y, start, end):
    """Rows of a matrix in memory or on disk (AnnData, h5py, Zarr, Dask): CSR if it is sparse, else an array."""
    if sp.issparse(Y):
        return canonicalize_sparse_checked(Y if Y.format == "csr" and start == 0 and end == Y.shape[0] else Y[start:end].tocsr())
    block = Y[start:end]
    if not isinstance(Y, np.ndarray) and hasattr(block, "compute"):
        block = block.compute()
    return canonicalize_sparse_checked(block.tocsr()) if sp.issparse(block) else np.asarray(block)


def iter_row_chunks(Y, chunk_size: int = 100_000):
    for start in range(0, Y.shape[0], chunk_size):
        end = min(Y.shape[0], start + chunk_size)
        yield start, end, read_rows(Y, start, end)


class _Squares:
    """Sums over the cells of every donor in one state: squared counts, counts times cell size, and (on demand) singleton/nonzero-depth sums."""

    LIMIT = 16_000_000

    def __init__(self, Y, donor_idx, stratum_idx, ell, shape, chunk_size, backend, packed=None):
        self.Y, self.donor, self.state, self.ell, self.shape, self.chunk, self.backend = Y, donor_idx, stratum_idx, ell, shape, chunk_size, backend
        self.first, self.held, self.packed = 0, None, packed
        self._idx_built = False
        self._st_ptr = self._st_rows = self._donor_i32 = self._state_i32 = self._ell_f64 = self._csr_fast = None

    def _ensure_index(self):
        if self._idx_built:
            return
        self._idx_built = True
        K = self.shape[0]
        if self.packed is None and self.backend != "numpy" and sp.isspmatrix_csr(self.Y) and K >= 1 and self.Y.shape[0] <= 2_147_483_647:
            st32 = np.ascontiguousarray(self.state, dtype=np.int32)
            ok = (st32 >= 0) & (st32 < K)
            rows_ok = np.flatnonzero(ok).astype(np.int32)
            if rows_ok.size > 0:
                st_ok = st32[rows_ok]
                order = np.argsort(st_ok, kind="stable")
                self._st_rows = np.ascontiguousarray(rows_ok[order], dtype=np.int32)
                cnt = np.bincount(st_ok, minlength=K)
                self._st_ptr = np.empty(K + 1, dtype=np.int64)
                self._st_ptr[0] = 0
                np.cumsum(cnt, out=self._st_ptr[1:])
                self._donor_i32 = np.ascontiguousarray(self.donor, dtype=np.int32)
                self._state_i32 = st32
                self._ell_f64 = np.ascontiguousarray(self.ell, dtype=np.float64)
                self._csr_fast = self.Y if self.Y.data.dtype in (np.float32, np.float64) else self.Y.astype(np.float64)

    def __call__(self, k):
        K, D, G = self.shape
        if self.held is not None and self.first <= k < self.first + len(self.held[0]):
            return self.held[0][k - self.first], self.held[1][k - self.first]
        self.held = None
        self._ensure_index()
        self.first, n = k, min(max(1, self.LIMIT // max(D * G, 1)), K - k)
        out, side = np.zeros((n, D, G)), np.zeros((n, D, G))
        use = np.ones((n, D), dtype=bool)
        if self._st_ptr is not None:
            p0, p1 = int(self._st_ptr[k]), int(self._st_ptr[k + n])
            if p1 > p0 and csr_accum_disp_indexed_cpp(
                self._csr_fast, self._st_rows[p0:p1], self._donor_i32, self._state_i32, self._ell_f64, k, use, out, side
            ):
                self.held = out, side
                return out[0], side[0]
            if p1 == p0:
                self.held = out, side
                return out[0], side[0]
        local = np.where((self.state >= k) & (self.state < k + n), self.state - k, -1).astype(np.int32)
        if self.packed is not None:
            at, L, *_ = self.Y.groups(self.donor, local, n, D, self.chunk)
            self.Y.reduce(at, L, self.chunk, self.packed[k:k + n], valid=use, Q=out, T=side)
            self.held = out, side
            return out[0], side[0]
        for s, e, blk in _count_tiles(self.Y, self.chunk):
            if not np.any(local[s:e] >= 0):
                continue
            blk = _csr(blk)
            if self.backend != "numpy":
                fl = blk if blk.data.dtype in (np.float32, np.float64) else blk.astype(np.float64)
                if csr_accum_disp_tile_zero_copy_cpp(fl, self.donor[s:e], local[s:e], self.ell[s:e], use, out, side):
                    continue
            y = blk.astype(np.float64)
            i = np.flatnonzero(local[s:e] >= 0)
            row = local[s:e][i].astype(np.int64) * D + self.donor[s:e][i]
            for a, w, x in ((out, np.ones(i.size), y.power(2)), (side, self.ell[s:e][i], y)):
                a += (sp.csr_matrix((w, (row, i)), shape=(n * D, blk.shape[0])) @ x).toarray().reshape(n, D, G)
        self.held = out, side
        return out[0], side[0]

    def pgf_summary(self, k, C_k, y2_k):
        """Three balanced quadratic sums and their centered constant term's sum of squares, per donor."""
        self._ensure_index()
        if self._st_ptr is not None:
            a, b = self._st_ptr[k:k + 2]
            moments = np.zeros((C_k.shape[0], 4))
            unit = np.zeros(len(moments), dtype=np.uint8)
            if a == b or csr_pgf_integral_indexed_cpp(
                self._csr_fast, self._st_rows[a:b], self._donor_i32, self._state_i32, self._ell_f64, k, C_k, y2_k, moments, None, None, unit
            ):
                return moments, unit

    def pgf_integral(self, k, C_k, y2_k):
        """Per-donor x gene exact leave-one-cell-out integrated PGF quadratic (d_g, b_g, a_g) for state k."""
        K, D, G = self.shape
        self._ensure_index()
        C_f = np.ascontiguousarray(C_k, dtype=np.float64)
        y2_f = np.ascontiguousarray(y2_k, dtype=np.float64)
        d_out = np.zeros((D, G), dtype=np.float64)
        b_out = np.zeros((D, G), dtype=np.float64)
        a_out = np.zeros((D, G), dtype=np.float64)
        has_unit = np.zeros(D, dtype=np.uint8)
        if self._st_ptr is not None:
            p0, p1 = int(self._st_ptr[k]), int(self._st_ptr[k + 1])
            if p1 > p0 and csr_pgf_integral_indexed_cpp(
                self._csr_fast, self._st_rows[p0:p1], self._donor_i32, self._state_i32, self._ell_f64, k, C_f, y2_f, d_out, b_out, a_out, has_unit
            ):
                return d_out, b_out, a_out, has_unit
            if p1 == p0:
                return d_out, b_out, a_out, has_unit
        # Portable exact NumPy fallback (identical O(nnz) formula, works for NumPy backend, dense, CSC, and backed RowWindows!)
        ok_all = (self.state == k) & (self.ell > 0.0)
        if not np.any(ok_all):
            return d_out, b_out, a_out, has_unit
        d_all = self.donor[ok_all]
        e_all = self.ell[ok_all].astype(np.float64)
        n_d = np.bincount(d_all, minlength=D).astype(np.int64)
        sum_e = np.bincount(d_all, weights=e_all, minlength=D)
        inv_mean = np.where((n_d >= 3) & (sum_e > 0.0), n_d / np.maximum(sum_e, 1e-300), 0.0)
        r_norm_all = e_all * inv_mean[d_all]
        t_d = np.bincount(d_all, weights=r_norm_all, minlength=D)
        u_d = np.bincount(d_all, weights=r_norm_all * r_norm_all, minlength=D)
        M0_d = np.bincount(d_all, weights=r_norm_all * (t_d[d_all] - r_norm_all) * (u_d[d_all] - r_norm_all * r_norm_all), minlength=D)
        sub_m0 = np.zeros((D, G), dtype=np.float64)
        for s, e, blk in _count_tiles(self.Y, self.chunk):
            loc = np.flatnonzero((self.state[s:e] == k) & (self.ell[s:e] > 0.0))
            if loc.size == 0:
                continue
            don_loc = self.donor[s:e][loc].astype(np.int64)
            keep_m = n_d[don_loc] >= 3
            if not np.any(keep_m):
                continue
            loc = loc[keep_m]
            don_loc = don_loc[keep_m]
            sub = _csr(blk)[loc]
            if sub.nnz == 0:
                continue
            r_loc = self.ell[s:e][loc].astype(np.float64) * inv_mean[don_loc]
            row_rep = np.repeat(np.arange(loc.size, dtype=np.int64), np.diff(sub.indptr))
            col_nz = sub.indices.astype(np.int64)
            y_nz = sub.data.astype(np.float64)
            pos = y_nz > 0.0
            if not np.any(pos):
                continue
            row_rep, col_nz, y_nz = row_rep[pos], col_nz[pos], y_nz[pos]
            d_nz = don_loc[row_rep]
            u_mask = y_nz < 2.0
            if np.any(u_mask):
                has_unit[d_nz[u_mask]] = 1
            rv = r_loc[row_rep]
            R = t_d[d_nz] - rv
            U = u_d[d_nz] - rv * rv
            P = R * R - U
            flat = d_nz * G + col_nz
            np.add.at(sub_m0.ravel(), flat, rv * R * U)
            S = C_f[d_nz, col_nz] - y_nz
            T = y2_f[d_nz, col_nz] - y_nz * y_nz
            SS_T = S * S - T
            A = S * P * U
            B = SS_T * R * U
            Dv = ((T - S) * P - SS_T * U) * R
            H = S * P * R
            inv1 = 1.0 / (1.0 + y_nz)
            d2 = 2.0 * inv1 / (2.0 + y_nz)
            np.add.at(d_out.ravel(), flat, rv * inv1 * B - A - rv * inv1 * Dv)
            np.add.at(b_out.ravel(), flat, 2.0 * inv1 * (rv * H - A) - rv * d2 * Dv)
            np.add.at(a_out.ravel(), flat, d2 * (2.0 * rv * H - A))
        valid_d = n_d >= 3
        if np.any(valid_d):
            d_out[valid_d] += (C_f[valid_d] * C_f[valid_d] - y2_f[valid_d]) * (M0_d[valid_d, None] - sub_m0[valid_d])
        return d_out, b_out, a_out, has_unit

def _csr(blk):
    return blk.tocsr() if sp.issparse(blk) else sp.csr_matrix(np.asarray(blk))


def compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K, D, backend="auto", chunk_size=100_000):
    """Sums over the cells of every donor (D) in every state (K), read in chunks from memory or disk; the input is checked on the way.

    C: counts (K x D x G); L, S2, S3, S4: sums of cell size and its powers; count, full: cells, and cells with a count; ell: size of every cell;
    frac_non_int: share of stored values that are not whole; squares(k): sums of squared counts, and of counts times cell size, of state k."""
    N, G = Y.shape
    donor_idx, stratum_idx = np.asarray(donor_idx), np.asarray(stratum_idx)
    from ._windows import RowWindows

    if backend != "numpy" and isinstance(Y, RowWindows) and not hasattr(Y, "_parent") and np.dtype(np.intp).itemsize == 8:
        reduced = Y.moments_for_test(donor_idx, stratum_idx, K, D, chunk_size)
        if reduced is not None:
            return reduced
    grouped = ordered(Y, donor_idx, stratum_idx, K, D, chunk_size, backend)
    if grouped is not None:
        return grouped
    packed = Y.groups(donor_idx, stratum_idx, K, D, chunk_size) if isinstance(Y, RowWindows) and backend != "numpy" and np.dtype(np.intp).itemsize == 8 else None
    if packed is not None:
        at, L, S2, S3, count = packed
        C = np.zeros((K, D, G), dtype=np.uint32)
        Y.reduce(at, L, chunk_size, C)
        return _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, Y.lengths, 0.0, chunk_size, backend, C)
    C, L, S2, S3 = np.zeros((K, D, G)), np.zeros((K, D)), np.zeros((K, D)), np.zeros((K, D))
    count, ell = np.zeros((K, D), dtype=np.int64), np.empty(N)
    part = stored = 0
    for s, e, blk in _count_tiles(Y, chunk_size=chunk_size if sp.issparse(Y) else min(chunk_size, 4096)):
        blk, d = _csr(blk), donor_idx[s:e]
        ell[s:e], fractional, not_finite, negative = accumulate_csr_chunk(blk, d, stratum_idx[s:e], K, D, G, C, L, S2, S3, count, backend=backend)
        if not_finite:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if negative:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        part, stored = part + int(np.sum(fractional)), stored + int(blk.indptr[-1])
    return _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, ell, part / max(stored, 1), chunk_size, backend)


def _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, ell, frac_non_int, chunk_size, backend, packed=None):
    K, D, G = C.shape
    at = (stratum_idx >= 0) & (ell > 0.0)
    group = stratum_idx[at].astype(np.int64) * D + donor_idx[at]
    full, S4 = (np.bincount(group, weights=w, minlength=K * D).reshape(K, D) for w in (None, ell[at] ** 4))
    return {
        "C": C, "L": L, "S2": S2, "S3": S3, "S4": S4, "count": count, "full": full, "ell": ell, "frac_non_int": frac_non_int,
        "squares": _Squares(Y, donor_idx, stratum_idx, ell, (K, D, G), chunk_size, backend, packed) if full.max(initial=0) > 1 else None,
    }


def kernels(lib):
    return lib.law_cells_index_c, lib.law_cells_gather_c, lib.law_cells_moment_c


def _ptr_typed(x):
    if x.dtype == np.int64: return x.ctypes.data_as(ct.POINTER(ct.c_int64))
    if x.dtype == np.uint32: return x.ctypes.data_as(ct.POINTER(ct.c_uint32))
    return x.ctypes.data_as(ct.POINTER(ct.c_double))


def address(x): return _ptr_typed(x)


class OrderedCells(_Squares):
    def __init__(self,Y,sample,state,K,D,lib):
        self.n,self.G=Y.shape;self.K,self.D=K,D
        self.group,self.gather,self.moment=kernels(lib)
        self.indices=np.require(Y.indices,dtype=Y.indices.dtype,requirements='CA')
        self.values=np.require(Y.data,dtype=Y.data.dtype,requirements='CA')
        self.indptr=np.require(Y.indptr,dtype=np.int64,requirements='CA')
        self.arrays=_ptr_typed(self.indptr),ct.c_void_p(self.indices.ctypes.data),self.indices.itemsize,ct.c_void_p(self.values.ctypes.data),self.values.itemsize
        self.d=np.require(sample,dtype=np.int64,requirements='CA');self.state=state
        self.initial=np.array(state,dtype=np.int64,order='C',copy=True)
        self.index=np.empty(K*D+1,np.int64);self.rows=np.empty(self.n,np.int64)
        self.ell=np.empty(self.n);self.cache=None;self.which=None

    def arrange(self,state):
        s=np.require(state,dtype=np.int64,requirements='CA')
        if self.group(self.n,self.K,self.D,*map(address,(self.d,s,self.index,self.rows))):
            raise ValueError('Cell state or donor outside the count matrix.')

    def collect(self,Y,chunk,backend):
        self.arrange(self.initial)
        K,D,G=self.K,self.D,self.G
        C=np.empty((K,D,G),np.uint32);L,S2,S3=(np.empty((K,D))for _ in range(3));count=np.empty((K,D),np.int64)
        ok=self.gather(self.n,G,K,D,chunk,*self.arrays,*map(address,(self.index,self.rows,self.ell,C,L,S2,S3,count)))
        if ok<0:raise RuntimeError('Unknown count buffer type.')
        if not ok:return None
        st=_sums(Y,self.d,self.state,C,L,S2,S3,count,self.ell,0.,chunk,backend)
        if st['squares'] is not None:
            super().__init__(Y, self.d, self.state, self.ell, (K, D, G), chunk, backend)
            st['squares'] = self
        return st

    def __call__(self,k):
        if not 0<=k<self.K:raise IndexError('Invalid state.')
        if self.which==k:return self.cache
        # Initial measurements precede state reassignment; later questions use
        # the final state of every cell, in the same original cell order.
        if self.initial is not None:
            if not np.array_equal(self.state,self.initial):self.arrange(self.state)
            self.initial=None
        self.cache=None;self.which=None
        a,b=(np.empty((self.D,self.G))for _ in range(2));at=self.index[k*self.D:]
        if self.moment(self.D,self.G,*self.arrays,*map(address,(at,self.rows,self.ell,a,b))):
            raise RuntimeError('Cannot compute ordered count moments.')
        self.cache=a,b;self.which=k
        return self.cache


def ordered(Y,sample,state,K,D,chunk,backend):
    if backend=='numpy'or not (sp.isspmatrix_csr(Y)and Y.has_canonical_format):return None
    if Y.data.dtype not in (np.dtype(np.float32),np.dtype(np.float64))or Y.indices.dtype not in (np.dtype(np.int32),np.dtype(np.int64)):return None
    if not 0<D<=2**53//np.iinfo(np.uint32).max or K<=0 or chunk<=0 or Y.shape[1]==0:return None
    n=Y.shape[0]
    if sample.shape!=(n,)or state.shape!=(n,)or not n:return None
    from ._backends import _load_cpp_lib
    lib=_load_cpp_lib()
    if lib is None or not hasattr(lib,"law_cells_gather_c"):return None
    return OrderedCells(Y,sample,state,K,D,lib).collect(Y,chunk,backend)
