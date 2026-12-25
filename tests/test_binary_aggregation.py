"""Exact group-count twins for the binary occupancy model."""
import numpy as np
import pytest
import scipy.sparse as sp

from isocline.api import (_binary_group_counts, _binary_row_sizes,
                          _compute_binary_pava_stratum_offsets, _scale_csr_columns)


class _Reader:
    """Allow contiguous reads only; no whole-file array conversion."""
    def __init__(self, x):
        self.x = x
        self.shape, self.dtype = x.shape, x.dtype
        self.requests = []

    def __getitem__(self, key):
        assert isinstance(key, slice)
        start, stop, step = key.indices(self.shape[0])
        assert step == 1 and stop - start < self.shape[0]
        self.requests.append((start, stop))
        return self.x[key]


def _input(dtype):
    rng = np.random.default_rng(23007)
    a = (rng.random((16603, 23)) < rng.random((16603, 1))).astype(dtype)
    a[:, 0] = 1
    a[:, 1] = 0
    a[::117] = 0
    x = sp.csr_matrix(a)
    x.data[9::53] = 0
    if np.issubdtype(dtype, np.floating):
        nz = np.flatnonzero(x.data)
        x.data[nz[::4]] = 1. + 7.e-7
        x.data[nz[1::5]] = 1. - 5.e-7
    return x


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int32, np.int64, np.float32, np.float64])
def test_binary_counts_preserve_sparse_order(dtype):
    x = _input(dtype)
    dense = x.toarray()
    original = [a.copy() for a in (x.data, x.indices, x.indptr)]
    rows = np.flatnonzero(np.arange(x.shape[0]) % 5 != 2)
    donors = rows % 6
    bins = (rows * 17) % 9
    selected = x[rows].copy()
    selected.eliminate_zeros()
    expected = [np.asarray(selected.sum(axis=0)).ravel()]
    for ids, size in ((donors, 7), (bins, 11)):
        expected.append(np.vstack([np.asarray(selected[ids == i].sum(axis=0)).ravel()
                                   for i in range(size)]))
    np.testing.assert_array_equal(_binary_row_sizes(x), np.count_nonzero(dense, axis=1))
    reader = _Reader(x)
    for y, csr in ((x, x), (sp.csr_array(x), sp.csr_array(x)), (reader, None)):
        actual = _binary_group_counts(y, csr, rows, donors, bins, 7, 11)
        for got, ref in zip(actual, expected):
            assert got.dtype == ref.dtype and got.shape == ref.shape
            assert got.tobytes() == ref.tobytes()
    assert reader.requests[0][0] == 0 and reader.requests[-1][-1] == len(dense)
    for a, ref in zip((x.data, x.indices, x.indptr), original):
        assert a.flags.writeable
        np.testing.assert_array_equal(a, ref)


@pytest.mark.parametrize("dtype", [bool, np.int32, np.float32, np.float64])
def test_scaled_matrix_shares_only_immutable_indices(dtype):
    x = _input(dtype)
    scale = np.linspace(0.01, 3.5, x.shape[1], dtype=np.float32)
    expected = x.multiply(scale[None, :]).tocsr()
    for matrix in (x, sp.csr_array(x)):
        got = _scale_csr_columns(matrix, scale)
        assert np.shares_memory(got.indices, matrix.indices)
        assert not got.indices.flags.writeable and matrix.indices.flags.writeable
        assert not np.shares_memory(got.data, matrix.data)
        assert got.dtype == expected.dtype
        for key in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(got, key), getattr(expected, key))
        np.testing.assert_array_equal(np.asarray(got.sum(axis=1)).ravel(),
                                      np.asarray(expected.sum(axis=1)).ravel())


@pytest.mark.parametrize("dense", [False, True])
def test_backed_binary_exposures_match_full_input(dense):
    x = _input(np.float64)
    if dense:
        x = x.toarray()
    rows = np.arange(x.shape[0])
    donor, strata = rows % 5, rows % 3
    reader = _Reader(x)
    def count(y):
        return _compute_binary_pava_stratum_offsets(y, donor, 5, strata, np.arange(3))
    expected, actual = count(x), count(reader)
    for k in range(3):
        for a, b in zip(expected[k], actual[k]):
            np.testing.assert_array_equal(a, b)


def test_binary_counts_do_not_slice_a_whole_stratum(monkeypatch):
    x = _input(np.float32)
    rows = np.arange(x.shape[0])
    original = sp.csr_matrix.__getitem__
    def no_copy(self, key):
        assert self is not x, "the original CSR must be projected, not subsetted"
        return original(self, key)
    monkeypatch.setattr(sp.csr_matrix, "__getitem__", no_copy)
    for a in (x.indptr, x.data, x.indices):
        a.flags.writeable = False
    result = _compute_binary_pava_stratum_offsets(x, rows % 4, 4, rows % 3, np.arange(3))
    assert set(result) == {0, 1, 2}
    for _, _, offset in result.values():
        assert np.isfinite(offset).all()


def test_excluded_genes_single_donor_and_tiny_strata():
    a = np.column_stack((np.zeros(13), np.ones(13), np.arange(13) % 2)).astype(np.float32)
    x = sp.csc_matrix(a)
    state = np.repeat([0, 1, 2], [3, 4, 6])
    donor = np.arange(13) % 2
    donor[state == 1] = 0
    got = _compute_binary_pava_stratum_offsets(x, donor, 2, state, np.arange(3))
    np.testing.assert_array_equal(got[0][0].sum(axis=0), a[:3].sum(axis=0))
    np.testing.assert_array_equal(got[0][2], 0.)
    np.testing.assert_array_equal(got[1][0], 0.)
    np.testing.assert_array_equal(got[1][2], 0.)
    np.testing.assert_array_equal(got[2][0][:, :2], 0.)
    np.testing.assert_array_equal(got[2][2][:, :2], 0.)
    assert got[2][0][:, 2].sum() == 3


def test_binary_trailing_storage_not_a_row():
    a = sp.csr_matrix(np.tile(np.eye(4, dtype=np.float32), (2, 1)))
    x = a.copy()
    x.indices = np.r_[x.indices, np.zeros(3, dtype=x.indices.dtype)]
    x.data = np.r_[x.data, np.zeros(3, dtype=x.data.dtype)]
    w = np.arange(1, 5, dtype=np.float32)
    np.testing.assert_array_equal(_binary_row_sizes(x), np.diff(a.indptr))
    np.testing.assert_array_equal(_scale_csr_columns(x, w).toarray(), a.toarray() * w)
    np.testing.assert_array_equal(x.data, np.r_[a.data, 0., 0., 0.])
