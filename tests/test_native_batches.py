"""Adversarial equivalence cases for the native batched operators."""
import numpy as np
import pytest
import scipy.sparse as sp

from isocline import api, _backends as be


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('logged', [True, False])
def test_native_umi_matches_row_reference(dtype, logged, monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(217)
    y = rng.poisson(1.5, (100, 63)).astype(dtype)
    y[:, 0] = 1.
    y[:3] = 0.
    y[1, 0] = 1.
    y[2, :2] = (2., 4.)
    y[3] = 2.
    y[3, 1] = 3.
    z = y * (10000. / np.maximum(1., y.sum(1)))[:, None]
    if logged:
        z = np.log1p(z)
    M = sp.csr_matrix(z)
    checksum = M.data.copy()
    steps, frac = be.umi_rows_cpp(M, logged, api._UMI_TOL)
    for i, (l, r) in enumerate(zip(M.indptr[:-1], M.indptr[1:])):
        values = M.data[l:r].astype(float)
        if logged:
            values = np.expm1(values)
        if values.size == 0:
            assert steps[i] == frac[i] == 0.
            continue
        assert steps[i] == api._row_umi_step_1d(values)
        q = values / steps[i]
        assert frac[i] == np.mean(np.abs(q - np.rint(q)) < np.minimum(.15, .005 + .0005 * np.abs(q)))
    with pytest.warns(UserWarning, match='Detected'):
        fast, accepted = api._maybe_recover_log1p_umi_counts(M)
    assert accepted
    np.testing.assert_array_equal(M.data, checksum)
    with monkeypatch.context() as p:
        p.setattr(api, 'umi_rows_cpp', lambda *a, **kw: None)
        with pytest.warns(UserWarning, match='Detected'):
            twin, ok = api._maybe_recover_log1p_umi_counts(M)
    assert ok
    for part in ('indptr','indices','data'):
        np.testing.assert_array_equal(getattr(fast, part), getattr(twin, part))
    # A single bad final row must veto the complete inversion, not just itself.
    bad = M.copy()
    bad.data[bad.indptr[-2]:] *= rng.uniform(.3, 1.5, bad.indptr[-1] - bad.indptr[-2])
    unchanged, ok = api._maybe_recover_log1p_umi_counts(bad)
    assert not ok and unchanged is bad


def test_native_umi_preserves_row_boundaries_and_input_storage():
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(2881)
    values = np.array([1., 1.0001, 1.0002, 4., *rng.integers(1, 10, size=4031)])
    M = sp.csr_matrix(np.broadcast_to(values, (249, len(values))))
    assert M.nnz > 1_000_000
    M.data.flags.writeable = False
    steps, _ = be.umi_rows_cpp(M, False, api._UMI_TOL)
    np.testing.assert_array_equal(steps, np.full(M.shape[0], api._row_umi_step_1d(values)))
    with pytest.raises(ValueError):
        be.umi_rows_cpp(M, False, api._UMI_TOL, convert=True, steps=steps[:-1])


@pytest.mark.parametrize('logged', [True, False])
def test_native_umi_abort_late_and_never_touch_shared_buffers(logged):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    # Multiple tiles; near-constant spacing repeated on both sides of a boundary.
    x = np.tile(np.arange(1, 11, dtype=float), (2001, 51))
    x *= 1.e4 / x[0].sum()
    y = sp.csr_matrix(np.log1p(x) if logged else x)
    original = y.copy()
    with pytest.warns(UserWarning, match='Detected'):
        recovered, ok = api._maybe_recover_log1p_umi_counts(y)
    assert ok and not recovered.indices.flags.writeable
    assert np.shares_memory(recovered.indices, y.indices)
    assert not np.shares_memory(recovered.data, y.data)
    np.testing.assert_array_equal(recovered.data, np.tile(np.arange(1, 11), 2001*51))
    for key in ('indptr', 'indices', 'data'):
        assert getattr(y, key).flags.writeable
        np.testing.assert_array_equal(getattr(y, key), getattr(original, key))
    y.data[y.indptr[-2]:] += np.linspace(0.05, 0.5, x.shape[1])
    bad, ok = api._maybe_recover_log1p_umi_counts(y)
    assert bad is y and not ok


def test_native_umi_sparse_structural_contract(monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rows = np.tile([.1, .2, .3, .4], (10, 1))
    z = sp.csr_matrix(rows)
    z.indptr[1] = -1
    with pytest.raises(ValueError, match='row pointers'):
        be.umi_rows_cpp(z, False, api._UMI_TOL)
    z = sp.csr_matrix(np.log1p(rows))
    def should_not_call(*a, **kw):
        raise AssertionError('Explicit NumPy cannot use previously loaded kernels')
    monkeypatch.setattr(api, 'umi_rows_cpp', should_not_call)
    with pytest.warns(UserWarning, match='Detected'):
        recovered, ok = api._maybe_recover_log1p_umi_counts(z, native=False)
    assert ok
    np.testing.assert_array_equal(recovered.toarray(), np.tile([1, 2, 3, 4], (10, 1)))


def test_native_umi_paired_sums_on_strided_and_wide_rows():
    r = np.random.default_rng(4356)
    for sizes in ([0, 2, 3, 4, 11, 7, 3, 32771], [15157]*7):
        p = np.r_[0, np.cumsum(sizes)]
        x = r.lognormal(1., 10., int(p[-1]) * 2).astype(np.float32)[::2]
        gold = np.array([np.sum(x[a:b].astype(np.float64)) for a, b in zip(p, p[1:]) if b-a >= 3])
        np.testing.assert_array_equal(api._row_totals(x, p, np.diff(p) >= 3), gold)


@pytest.mark.parametrize("logged", [False, True])
def test_spare_csr_capacity_is_not_input(logged):
    if be._load_cpp_lib() is None:
        pytest.skip("requires native library")
    raw = np.tile([1., 2., 3., 4.], (8, 1))
    y = sp.csr_matrix(np.log1p(0.1 * raw) if logged else 0.1 * raw)
    # Legal overallocated CSR: neither the logical row lengths nor the used
    # entries change. Conversion must trim only the *result*, never the input.
    y.indices = np.r_[y.indices, np.zeros(5, dtype=y.indices.dtype)]
    y.data = np.r_[y.data, [3., 1., 4., 1., 5.]]
    assert len(y.data) > y.nnz
    y.data.flags.writeable = y.indices.flags.writeable = False
    steps, counts = be.umi_rows_cpp(y, logged, api._UMI_TOL, convert=True,
                                     certificate=(3, .95))
    assert steps.shape == (len(raw),) and counts.size == y.nnz
    np.testing.assert_array_equal(counts, raw.ravel())
    with pytest.warns(UserWarning, match="Detected"):
        recovered, ok = api._maybe_recover_log1p_umi_counts(y)
    assert ok
    np.testing.assert_array_equal(recovered.toarray(), raw)
    assert y.data.size == y.indices.size == raw.size + 5
    assert not y.indices.flags.writeable and not y.data.flags.writeable
    bad = y.copy()
    bad.indptr[-1] = len(bad.data) + 1
    with pytest.raises(ValueError, match="row pointers"):
        be.umi_rows_cpp(bad, logged, api._UMI_TOL, convert=True)


def test_integer_depth_delays_conversion_until_acceptance(monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip("requires native library")
    original = be.umi_rows_cpp
    seen = []
    def trace(*args, **kwargs):
        seen.append((kwargs.get("convert", False), kwargs.get("steps") is not None))
        return original(*args, **kwargs)
    monkeypatch.setattr(api, "umi_rows_cpp", trace)
    y = sp.csr_matrix(np.tile(np.arange(1, 9, dtype=np.float32), (64, 1)))
    unchanged, accepted = api._maybe_recover_log1p_umi_counts(y)
    assert unchanged is y and not accepted
    assert seen == [(False, False)]
    seen.clear()
    with pytest.warns(UserWarning, match="Detected"):
        recovered, ok = api._maybe_recover_log1p_umi_counts(3 * y)
    assert ok and seen == [(False, False), (True, True)]
    np.testing.assert_array_equal(recovered.toarray(), y.toarray())
