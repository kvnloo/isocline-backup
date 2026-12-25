"""Bitwise twins for full, reduced, warm and delayed mixed-effects fits."""
import numpy as np
import pytest

from isocline import _backends as be
from isocline.math_core import _solve_random_intercept_gls as solve


def _case(n, copies, genes, p):
    r = np.random.default_rng(10 + n + copies + p + genes)
    groups = np.arange(n) // copies
    if copies > 2:  # repeated, unbalanced, singleton
        groups[-copies+1:] = 0
    r.shuffle(groups)
    x = np.column_stack([np.ones(n), r.normal(size=(n, p - 1))])
    rate = r.lognormal(0.5, 0.7, (n, genes))
    y = np.asfortranarray(r.poisson(rate).astype(np.float64))
    l = r.lognormal(1.2, 0.31, n)
    k = np.maximum(1., r.lognormal(size=n))
    phi = r.random((n, genes))[:, ::-1]
    rho = r.uniform(0., .9, genes)
    rho[::5] = 0.
    guess = r.normal(0., .02, (p, genes))
    weights = r.random((n, genes))
    weights[weights < .2] = 0.
    weights[:, 0] = 0.
    off = r.normal(0., .2, (n, genes))[:, ::-1]
    return y, l, k, phi, x, x[:, :p-1], groups, rho, guess, off, weights


@pytest.mark.parametrize("n,copies,genes,p", [(28, 2, 29, 2), (32, 4, 1027, 3),
                                               (36, 3, 1025, 2), (120, 5, 17, 4)])
def test_mixed_score_matches_reference(n, copies, genes, p):
    lib = be._load_cpp_lib()
    if lib is None:
        pytest.skip("native backend unavailable")
    assert hasattr(lib, 'pql_size_c')
    args = _case(n, copies, genes, p)
    for a in args:
        a.flags.writeable = False
    reference = solve(*args, max_iter=5, _native=False)
    for flags in ({}, {"_warm": True}, {"_defer_lrt": True}):
        got = solve(*args, max_iter=5, **flags)
        if flags.get("_defer_lrt"):
            got["delta_D"] = got["delta_D"]()
        if flags.get("_warm"):
            assert set(got) == {"beta", "mu", "w", "Finv"}
        else:
            assert set(got) == set(reference)
        for key, value in got.items():
            expected = reference[key]
            assert value.shape == expected.shape and value.dtype == expected.dtype
            np.testing.assert_array_equal(value, expected, err_msg=key)


def test_mixed_rejects_bad_buffers_before_native_use():
    if be._load_cpp_lib() is None:
        pytest.skip("native backend unavailable")
    y, _, k, phi, x, _, group, sig, _, _, prec = _case(12, 2, 15, 2)
    u = np.zeros((6, 15))
    z = np.eye(6)[group].T.copy()
    args = [y, k, phi, prec, sig, group, x, u, True, z]
    f = be._pql_score(*args)
    assert f is not None
    with pytest.raises(ValueError):
        f(y.T)
    for i, bad in [(1, k[:-1]), (2, phi[:, :2]), (3, prec.T), (4, sig[:-1]),
                   (5, group + 1), (6, x[1:]), (7, u[:, ::-1]), (9, z.T)]:
        invalid = args.copy()
        invalid[i] = bad
        with pytest.raises(ValueError):
            be._pql_score(*invalid)
    np.testing.assert_array_equal(u, 0.)


def test_tiles_do_not_change_blas_policy(monkeypatch):
    import threading
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    ids = []
    be._pql_tiles(range(4), lambda i: ids.append(threading.get_ident()), parallel=True)
    assert ids == [threading.get_ident()] * 4
