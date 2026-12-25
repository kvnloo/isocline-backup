"""Reference-reduction invariants for bounded working memory."""
import numpy as np
import pytest
import scipy.sparse as sp

from isocline import api
from isocline import math_core as mc


def test_pack_only_exact_representations():
    r = np.random.default_rng(88)
    for bound, expected in [(256, 1), (65536, 2), (65537, 4)]:
        raw = r.integers(0, bound, (5, 13, 127)).astype(float)
        raw[0, 0, 0] = bound - 1
        frac = raw.copy()
        frac[-1, -1, -1] = 0.25
        large = raw.copy()
        large[2, 4, 5] = 2. ** 54
        d = {'C': raw, 'sum_y2_kdg': frac, 'sum_ye_kdg': large}
        api._pack_state_buffers(d)
        assert d['C'].dtype.itemsize == expected
        np.testing.assert_array_equal(d['C'], raw)
        assert d['sum_y2_kdg'] is frac and d['sum_ye_kdg'] is large


def test_sliced_counts_are_immutable_and_match_full_reads():
    m = sp.csr_matrix(np.arange(70.).reshape(10, 7))
    original = m.copy()
    for start, end, tile in mc._count_tiles(m, 3):
        np.testing.assert_array_equal(tile.toarray(), original[start:end].toarray())
        assert np.shares_memory(tile.data, m.data)
        assert not tile.data.flags.writeable and not tile.indices.flags.writeable
    for name in ('data', 'indices', 'indptr'):
        assert getattr(m, name).flags.writeable
        np.testing.assert_array_equal(getattr(m, name), getattr(original, name))


@pytest.mark.parametrize('normalize', [True, False])
@pytest.mark.parametrize('changed', [True, False])
@pytest.mark.parametrize('G', [1, 71])
def test_streamed_influence_and_support_replay(normalize, changed, G):
    r = np.random.default_rng(444)
    K, D = 13, 39
    v = r.normal(size=(K, D, G))
    v[:, :5] = 0.
    v[0] = 0.
    v[1] = -v[2]  # cancellation when weights match
    w = r.random((K, G))
    w[1] = w[2]
    se = r.lognormal(size=(K, G))
    se[1] = se[2]
    fits = [{'infl_cl': row[None], 'se': s} for row, s in zip(v, se)]
    calls = []
    def fit_again(k):
        calls.append(k)
        return fits[k]
    guess = w.copy()
    if changed:
        guess[-1, -1] = 0.
    agg = api._InfluenceSum(guess, np.arange(K), fit_again, normalize)
    for fit in fits:
        agg.append(fit)
    assert agg.total.shape == (D, G)
    actual = w * se if normalize else w
    out, live = agg.variance(actual)
    if normalize:
        norm = np.sqrt(np.sum(v*v, axis=1, keepdims=True))
        v = np.where(norm > 1e-30, v / np.maximum(norm, 1e-30), 0.)
        assert live == D - 5
    # Separate multiply and add must match the streamed operations exactly.
    # einsum can fuse them (notably ARM64), changing the last bits. Check
    # that reference as well, against the rounding bound for two dot products.
    terms = actual[:, None, :] * v
    serial = np.add.accumulate(terms, axis=0)[-1]
    np.testing.assert_array_equal(out, np.sum(serial*serial, axis=0))
    full = np.einsum('kg,kdg->dg', actual, v)
    bound = 2 * K * np.finfo(float).eps * np.sum(np.abs(terms), axis=0)
    assert np.all(np.abs(full - serial) <= bound)
    assert calls == (list(range(K)) if changed else [])


def test_same_singletons_and_numpy_block_stops():
    for n in [1, 201, 2049, 12002, 20001]:
        for observations in [120, 4000, 7861, 71000, 500000]:
            base = max(256, min(2048, 12_000_000 // observations))
            old = [(s, min(n, s + base)) for s in range(0, n, base)]
            def tiles(backend):
                return list(mc._joint_tiles(n, observations, 1, False, False, backend))
            assert tiles('numpy') == old
            new = tiles('cpp')
            assert [s for s, e in new if e == s + 1] == [s for s, e in old if e == s + 1]
            assert [g for a, b in new for g in range(a, b)] == list(range(n))


@pytest.mark.parametrize("paired", [False, True])
def test_joint_design_prepared_once_across_tiles_and_support_replay(monkeypatch, paired):
    import anndata as ad
    import pandas as pd
    from isocline import _backends as be

    if be._load_cpp_lib() is None:
        pytest.skip("requires independently converged native genes")
    d, k, genes = 16, 3, 91
    rng = np.random.default_rng(197)
    donor = np.repeat(np.arange(d), 4*k)
    cell_type = np.tile(np.repeat(np.arange(k), 4), d)
    obs = pd.DataFrame(dict(d=donor, ct=cell_type, arm=donor % 2, pair=donor // 2),
                       index=np.arange(len(donor)).astype(str))
    matrix = sp.csr_matrix(1 + rng.poisson(2., (len(donor), genes)))
    data = ad.AnnData(X=matrix, obs=obs)
    def run():
        return api.de(data, "d", "~ arm", "arm", block="pair" if paired else None,
                      strata_key="ct", backend="cpp")
    baseline = run()
    assert baseline.diagnostics["reference_measure_mode"] == "joint_stratum_blocked"
    state = {"designs": 0, "fits": 0, "widths": []}
    qr, einsum = be._orthonormalize_design, np.einsum
    atom, plan = api.fit_isocline_atom, api._state_weight_plan

    def orthogonalize(x, x0):
        if len(x) == d*k:
            state["designs"] += 1
        return qr(x, x0)

    def contract(*args, **kw):
        if args[0] == "ca,cg,cb->gab":
            state["widths"].append(args[2].shape[1])
        return einsum(*args, **kw)

    def record_fit(*args, **kw):
        state["fits"] += 1
        return atom(*args, **kw)

    def wrong_guess(*args, **kw):
        weights, avg = plan(*args, **kw)
        assert weights[0, 0] > 0
        weights[0, 0] = 0.
        return weights, avg

    def tiles(n, *args):
        for s in range(0, n, 7):
            yield s, min(s+7, n)

    monkeypatch.setattr(be, "_orthonormalize_design", orthogonalize)
    monkeypatch.setattr(np, "einsum", contract)
    monkeypatch.setattr(mc, "_joint_tiles", tiles)
    monkeypatch.setattr(api, "_state_weight_plan", wrong_guess)
    monkeypatch.setattr(api, "fit_isocline_atom", record_fit)
    actual = run()
    assert state["fits"] == 2*k  # once for estimates and once for certified support
    assert (state["designs"], state["widths"]) == (1, [genes]), "repeated joint preparation"
    pd.testing.assert_frame_equal(actual.table, baseline.table, check_exact=True)
