"""Hardening, c_contiguous, and spread-calibration regression tests for Isocline v1.0.0."""

import warnings
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline import _backends


def test_v100_binary_multistate_standard_average_cpp_numpy_parity():
    """Multi-state binary 0/1 standard_average / log2fc must match between C++ and NumPy (catches non-C-contiguous off)."""
    rng = np.random.default_rng(129641)
    D, G, K = 12, 80, 3
    n_per = 40
    N = D * K * n_per
    don = np.repeat(np.arange(D), K * n_per)
    st = np.tile(np.repeat(np.arange(K), n_per), D)
    arm = don >= D // 2
    base_rate = np.exp(rng.uniform(-2.2, 0.2, (K, G)))
    lfc = np.zeros((K, G))
    lfc[:, :15] = rng.choice([-1.0, 1.0], (K, 15)) * 1.1
    mu = base_rate[st] * np.exp(arm[:, None] * lfc[st])
    X = (rng.poisson(mu) > 0).astype(np.float32)
    X[:, -5:] = 0.0
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in don],
        "grp": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"]),
        "ct": [f"CT{k}" for k in st],
    }, index=[f"C{i}" for i in range(N)])
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs)
    rc = isocline.de(adata, "donor", "~ grp", "grp[T.case]", strata_key="ct", backend="cpp").table
    rn = isocline.de(adata, "donor", "~ grp", "grp[T.case]", strata_key="ct", backend="numpy").table
    for col in ("log2fc", "log2fc_shrunk", "pval", "pval_global"):
        a, b = rc[col].values, rn[col].values
        m = np.isfinite(a) & np.isfinite(b)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a[m], b[m], rtol=0.0, atol=5e-4, err_msg=f"binary multistate {col} mismatch")


def test_v100_backend_numpy_zero_cpp_calls(monkeypatch):
    """backend='numpy' must execute 0 native C++ calls across bulk(), de(), and cell_isoclines()."""
    calls = []
    orig_load = _backends._load_cpp_lib

    def spy_load():
        calls.append("cpp")
        return orig_load()

    monkeypatch.setattr(_backends, "_load_cpp_lib", spy_load)
    rng = np.random.default_rng(101)
    Y = rng.poisson(12.0, (8, 40)).astype(float)
    meta = pd.DataFrame({"g": pd.Categorical(["a"] * 4 + ["b"] * 4, ["a", "b"])}, index=[f"S{i}" for i in range(8)])
    rb = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ g", "g[T.b]", backend="numpy")
    assert len(rb.table) == 40
    assert calls == []

    N, G, D = 240, 40, 8
    X_raw = rng.poisson(1.5, (N, G)).astype(np.float32)
    X_raw[: N // 2, :15] = rng.poisson(15.0, (N // 2, 15)).astype(np.float32)
    X_raw[N // 2 :, 15:30] = rng.poisson(15.0, (N - N // 2, 15)).astype(np.float32)
    X = sp.csr_matrix(X_raw)
    d = np.arange(N) % D
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d],
        "grp": pd.Categorical(["a" if i < 4 else "b" for i in d], ["a", "b"]),
        "ct": [f"CT{i % 2}" for i in range(N)],
    }, index=[f"C{i}" for i in range(N)])
    adata = ad.AnnData(X=X, obs=obs)
    rd = isocline.de(adata, "donor", "~ grp", "grp[T.b]", strata_key="ct", backend="numpy")
    rd_auto = isocline.de(adata, "donor", "~ grp", "grp[T.b]", basis="auto", backend="numpy")
    assert len(rd_auto.table) == G and rd_auto.diagnostics["n_strata_total"] >= 2 and calls == []
    assert len(rd.table) == G
    ci = rd.cell_isoclines(genes=list(rd.table["gene"].iloc[:5]), compact=True)
    assert ci[0].shape[1] == 5
    assert calls == []


def test_v100_compute_stratum_shrink_deprecated_noop():
    """Deprecated compute_stratum_shrink kwarg on de() emits DeprecationWarning and runs cleanly."""
    rng = np.random.default_rng(102)
    N, G, D = 160, 30, 8
    X = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float32))
    d = np.arange(N) % D
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d],
        "grp": pd.Categorical(["a" if i < 4 else "b" for i in d], ["a", "b"]),
        "ct": "S0",
    }, index=[f"C{i}" for i in range(N)])
    adata = ad.AnnData(X=X, obs=obs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = isocline.de(adata, "donor", "~ grp", "grp[T.b]", strata_key="ct", compute_stratum_shrink=True, backend="cpp")
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert len(r.table) == G


def test_v100_planted_level_de_does_not_inflate_pval_disp():
    """Planted level DE shifting case library sizes must not trigger untouched dispersion false calls."""
    rng = np.random.default_rng(20261225)
    D, G, n_per_d = 24, 300, 120
    N = D * n_per_d
    don = np.repeat(np.arange(D, dtype=np.int32), n_per_d)
    X = rng.geometric(0.65, size=(N, G)).astype(np.float32) * (rng.random((N, G)) < 0.25)
    case_mask = don >= D // 2
    X[case_mask, -20:] += rng.poisson(3.0, size=(int(case_mask.sum()), 20)).astype(np.float32)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in don],
        "grp": pd.Categorical(["ctrl" if i < D // 2 else "case" for i in don], ["ctrl", "case"]),
        "ct": "S0",
    })
    t = isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ grp", "grp[T.case]", strata_key="ct", backend="cpp").table
    untouched_fp = int((t["padj_disp"].iloc[:-20].fillna(1.0) < 0.05).sum())
    assert untouched_fp <= 1  # <=5% BH FDP among 20 dispersion-shifted + 280 untouched genes under exact unpooled p_own


def test_v100_w4b_asymmetric_pcr_and_spread_twins():
    """Asymmetric PCR amplification (1.0 vs 2.64x) must not cause massive dispersion false alarms."""
    def marked(mu, p, psi, rng):
        scale = np.broadcast_to(psi, mu.shape)
        pos = scale > 0.0
        rates = mu * p
        rates[pos] *= rng.gamma(1.0 / scale[pos], scale[pos])
        ev = rng.poisson(rates)
        ok = (p < 1.0) & (ev > 0)
        if np.any(ok):
            ev[ok] += rng.negative_binomial(ev[ok], np.broadcast_to(p, mu.shape)[ok])
        return ev

    rng = np.random.default_rng(45372)
    Dw, Gw = 14, 600
    arm = np.arange(Dw) % 2
    nv = np.array([65, 118, 300, 300, 180, 220, 118, 65, 300, 180, 220, 118, 180, 300])
    cnt = np.repeat(np.arange(Dw), nv)
    N = len(cnt)
    depth = np.exp(rng.uniform(-0.65, 0.65, N)) * (1.0 + 1.8 * arm[cnt])
    pv = np.where(arm, 0.55, 1.0)
    rate = np.exp(rng.uniform(np.log(0.05), np.log(3.0), Gw))
    inter = rng.uniform(0.08, 0.7, Gw)
    slope = 1.0 - inter
    vm = rng.normal(0.0, 0.25, (Dw, Gw))
    Yw = np.zeros((N, Gw), dtype=np.float32)
    for d in range(Dw):
        sel = cnt == d
        ld = depth[sel]
        mu = (inter[None, :] + slope[None, :] * (ld[:, None] / ld.mean())) * rate[None, :] * np.exp(vm[d])[None, :]
        Yw[sel] = marked(mu, np.full((sel.sum(), Gw), pv[d]), np.full((sel.sum(), Gw), 0.15), rng).astype(np.float32)
    obs = pd.DataFrame({
        "d": [f"D{j}" for j in cnt],
        "g": pd.Categorical(["ctrl" if arm[j] == 0 else "case" for j in cnt], ["ctrl", "case"]),
        "ct": "S0",
    })
    t = isocline.de(ad.AnnData(X=sp.csr_matrix(Yw), obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
    fp = int((t["padj_disp"].fillna(1.0) < 0.05).sum())
    assert fp <= 5


def test_v100_unequal_cell_counts_zero_disp_false_calls():
    """5x unequal cell counts per donor between arms must yield <= 2 dispersion false calls."""
    rng = np.random.default_rng(77123)
    D, G = 20, 400
    arm = np.arange(D) >= D // 2
    n_cells = np.where(arm, 300, 60)
    don = np.repeat(np.arange(D), n_cells)
    N = len(don)
    rate = np.exp(rng.uniform(np.log(0.05), np.log(2.5), G))
    depth = np.exp(rng.normal(0.0, 0.4, N))
    vm = rng.normal(0.0, 0.2, (D, G))
    mu = depth[:, None] * rate[None, :] * np.exp(vm[don])
    X = rng.poisson(mu).astype(np.float32)
    obs = pd.DataFrame({
        "d": [f"D{i}" for i in don],
        "g": pd.Categorical(["case" if arm[i] else "ctrl" for i in don], ["ctrl", "case"]),
        "ct": "S0",
    })
    t = isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
    fp = int((t["padj_disp"].fillna(1.0) < 0.05).sum())
    assert fp <= 2


def test_v100_law_apart_zero_weight_nonzero_count_parity():
    """law_apart_c must map gene indices via law::offset even when C > 0 has wt == 0."""
    from isocline import evidence as ev
    lib = ev._lib("cpp")
    assert lib is not None
    D, G = 8, 16
    rg = np.random.default_rng(1845)
    C = rg.poisson(20.0, (D, G)).astype(np.float64)
    C[0, 0] = 50.0
    C[:, 1] = 200000.0
    C[0, 1] = 800000.0
    wt = np.ones((D, G), dtype=np.float64)
    wt[0, 0] = 0.0
    L = np.log(C.sum(axis=1))
    X, q, _ = ev.orthogonal_design(np.ones((D, 1)), (np.arange(D) >= 4).astype(float)[:, None])
    order = np.arange(G, dtype=np.int64)
    E = np.full(G, 0.05)
    fc = ev.Fits(ev.Counts(C), L.copy(), X, q, None, wt, None, order, lib)
    fn = ev._FitsNumpy(ev.Counts(C), L.copy(), X, q, None, wt, None, order, None)
    fc.fit(E)
    fn.fit(E)
    fc.apart(E, X, 1e-4)
    fn.apart(E, X, 1e-4)
    bc, vc, _ = fc.scores(E)
    bn, vn, _ = fn.scores(E)
    np.testing.assert_allclose(bc, bn, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(vc, vn, rtol=0.0, atol=1e-12)
    # Public-API isocline.bulk(..., weights=wt) with dominant gene + zero weights on nonzero counts (D=10, G=200)
    Db, Gb = 10, 200
    rb = np.random.default_rng(1846)
    Cb = rb.poisson(40.0, (Db, Gb)).astype(np.float64)
    Cb[:, 0] = 500000.0
    Cb[0, 0] = 2000000.0
    wtb = np.ones((Db, Gb), dtype=np.float64)
    for di, gi in ((0, 1), (1, 2), (2, 3), (0, 5)):
        Cb[di, gi] = max(Cb[di, gi], 10.0)
        wtb[di, gi] = 0.0
    mdb = pd.DataFrame({"g": pd.Categorical(["a"] * 5 + ["b"] * 5, ["a", "b"])}, index=[f"S{i}" for i in range(Db)])
    tc = isocline.bulk(pd.DataFrame(Cb, index=mdb.index), mdb, "~ g", "g[T.b]", weights=wtb, backend="cpp").table
    tn = isocline.bulk(pd.DataFrame(Cb, index=mdb.index), mdb, "~ g", "g[T.b]", weights=wtb, backend="numpy").table
    np.testing.assert_allclose(tc["pval"].fillna(1.0).values, tn["pval"].fillna(1.0).values, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(tc["log2fc"].fillna(0.0).values, tn["log2fc"].fillna(0.0).values, rtol=0.0, atol=1e-5)


def test_v100_law_table_endpoint_peak_bounds():
    """law_table_c must stay finite and in-bounds when profile likelihood peaks sharply at endpoints."""
    from isocline import evidence as ev
    rg = np.random.default_rng(1949)
    D, G = 400, 8
    C = np.full((D, G), 50000.0, dtype=np.float64)
    C[:, 0] = rg.poisson(50000.0, D).astype(np.float64)
    C[0, 1] = 1e8
    C[1:, 1] = 1.0
    C[0, 2] = 0.0
    C[1:, 2] = 1e6
    L = np.log(C.sum(axis=1))
    X, q, _ = ev.orthogonal_design(np.ones((D, 1)), (np.arange(D) >= D // 2).astype(float)[:, None])
    nc = ev.fit_node(ev.Counts(C), L, X, q, backend="cpp")
    nn = ev.fit_node(ev.Counts(C), L, X, q, backend="numpy")
    assert np.all(np.isfinite(nc["evidence"]))
    np.testing.assert_allclose(nc["evidence"], nn["evidence"], rtol=1e-4, atol=1e-5)
    # Sharp weighted endpoint peak (D=20, G=8, C=1000, wt=100 -> ll-max=[0, -93, -358, ...]; crashed unguarded law_table_c under ASan!)
    Dw, Gw = 20, 8
    Cw = np.full((Dw, Gw), 1000.0, dtype=np.float64)
    wtw = np.full((Dw, Gw), 100.0, dtype=np.float64)
    Xw, qw, _ = ev.orthogonal_design(np.ones((Dw, 1)), (np.arange(Dw) >= Dw // 2).astype(float)[:, None])
    ncw = ev.fit_node(ev.Counts(Cw), np.log(Cw.sum(axis=1)), Xw, qw, wt=wtw, backend="cpp")
    nnw = ev.fit_node(ev.Counts(Cw), np.log(Cw.sum(axis=1)), Xw, qw, wt=wtw, backend="numpy")
    assert np.all(np.isfinite(ncw["evidence"]))
    np.testing.assert_allclose(ncw["evidence"], nnw["evidence"], rtol=1e-4, atol=1e-5)
    # Public-API isocline.bulk() extreme-spike shapes (constant 1e7, alternating [1e8, 0], single-donor [1e8, 1]) across D=6 & D=80
    for D_b in (6, 80):
        Cb = np.full((D_b, 12), 1e7, dtype=np.float64)
        Cb[:, 0] = np.where(np.arange(D_b) % 2 == 0, 1e8, 0.0)
        Cb[:, 1] = 1e7
        Cb[0, 2] = 1e8; Cb[1:, 2] = 1.0
        Cb[:, 3:] = rg.poisson(500.0, (D_b, 9)).astype(np.float64)
        md = pd.DataFrame({"g": pd.Categorical(["a"] * (D_b // 2) + ["b"] * (D_b - D_b // 2), ["a", "b"])}, index=[f"S{i}" for i in range(D_b)])
        tb = isocline.bulk(pd.DataFrame(Cb, index=md.index), md, "~ g", "g[T.b]", backend="cpp").table
        assert np.all(np.isfinite(tb["pval"].fillna(1.0).values))


def test_v100_venter_asym45_mode_initializer():
    """Venter shortest-interval mode initializer keeps 45% one-sided DE calibrated (FDP <= 0.10, TPR >= 0.95)."""
    rg = np.random.default_rng(3145)
    D, G = 12, 2000
    arm = np.arange(D) >= 6
    n_de = int(round(0.45 * G))
    base_g = np.exp(rg.normal(4.0, 1.0, G))
    lfc = np.zeros(G)
    lfc[:n_de] = rg.uniform(1.0, 2.0, n_de) * np.log(2.0)
    rates = base_g[None, :] * np.exp(np.outer(arm.astype(float), lfc) + rg.normal(0.0, 0.25, (D, G)))
    rates /= rates.sum(axis=1, keepdims=True)
    Y = rg.poisson(rg.uniform(1e6, 3e6, D)[:, None] * rates).astype(float)
    md = pd.DataFrame({"g": pd.Categorical(["case" if a else "ctrl" for a in arm], ["ctrl", "case"])}, index=[f"S{i}" for i in range(D)])
    t = isocline.bulk(pd.DataFrame(Y, index=md.index), md, "~ g", "g[T.case]", backend="cpp").table
    sig = t["padj"].fillna(1.0).values < 0.05
    tp = int(sig[:n_de].sum())
    fp = int(sig[n_de:].sum())
    fdp = fp / max(tp + fp, 1)
    tpr = tp / n_de
    assert fdp <= 0.10 and tpr >= 0.95, f"asym_45pct failed: fdp={fdp:.4f}, tpr={tpr:.4f}"


def test_v100_duplicated_arm_identical_copy_zero_fp():
    """T-289: Identical copies of donors/counts across both arms must yield 0 level and 0 spread false calls."""
    rg = np.random.default_rng(289)
    # 1. Bulk: 6 donors duplicated verbatim into ctrl and case
    D0, G = 6, 400
    Y0 = rg.poisson(np.exp(rg.normal(4.0, 1.0, G))[None, :] * np.exp(rg.normal(0.0, 0.3, (D0, G)))).astype(float)
    Y_dup = np.vstack([Y0, Y0])
    md = pd.DataFrame({"g": pd.Categorical(["ctrl"] * D0 + ["case"] * D0, ["ctrl", "case"])}, index=[f"S{i}" for i in range(2 * D0)])
    tb = isocline.bulk(pd.DataFrame(Y_dup, index=md.index), md, "~ g", "g[T.case]", backend="cpp").table
    assert int((tb["padj"].fillna(1.0) < 0.05).sum()) == 0

    # 2. Single-cell (both strata_key and basis='auto'): 6 donors x 60 cells duplicated verbatim across both arms
    nc = 60
    N0 = D0 * nc
    don0 = np.repeat(np.arange(D0), nc)
    st0 = np.tile(np.repeat(np.arange(2), nc // 2), D0)
    X0 = rg.poisson(np.exp(rg.uniform(-1.5, 0.5, (2, G)))[st0] * np.exp(rg.normal(0.0, 0.3, (N0, 1)))).astype(np.float32)
    X_dup = sp.csr_matrix(np.vstack([X0, X0]))
    don_dup = np.concatenate([don0, don0 + D0])
    st_dup = np.concatenate([st0, st0])
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in don_dup],
        "grp": pd.Categorical(["ctrl"] * N0 + ["case"] * N0, ["ctrl", "case"]),
        "ct": [f"CT{i}" for i in st_dup],
    }, index=[f"C{i}" for i in range(2 * N0)])
    ad_dup = ad.AnnData(X=X_dup, obs=obs)
    for kw in ({"strata_key": "ct"}, {"basis": "auto"}):
        td = isocline.de(ad_dup, "donor", "~ grp", "grp[T.case]", backend="cpp", **kw).table
        assert int((td["padj"].fillna(1.0) < 0.05).sum()) == 0
        if "padj_disp" in td:
            assert int((td["padj_disp"].fillna(1.0) < 0.05).sum()) == 0
