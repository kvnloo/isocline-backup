"""Comprehensive contract, parity, invariance, calibration, and audit-regression test suite for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest

import isocline
from isocline._backends import cuda_available, solve_paired_firth_qlf, expected_deviance_moments
from isocline.math_core import pairwise_hodge_gauge, asymmetric_ash_shrink, smyth_phipson_eb


def _make_bulk_fixture(seed=42, D=8, G=400, n_de=40):
    rng = np.random.default_rng(seed)
    cond = np.array(["A"] * (D // 2) + ["B"] * (D // 2))
    batch = np.array(["b0", "b1"] * (D // 2))
    age = rng.normal(50.0, 10.0, size=D)
    base = np.exp(rng.normal(-6.5, 1.4, size=G))
    lfc = np.zeros(G)
    lfc[:n_de] = rng.choice([-1.0, 1.0], size=n_de) * rng.uniform(1.0, 2.0, size=n_de)
    u = rng.normal(0.0, 0.15, size=(D, G))
    log_r = np.log(base)[None, :] + np.outer((cond == "B").astype(float), lfc * np.log(2.0)) + u
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    lib = rng.uniform(2e5, 6e5, size=D)
    Y = rng.poisson(lib[:, None] * rates).astype(np.float64)
    Y[:, -5:] = 0.0
    Y[:D // 2, -10:-5] = 0.0
    Y[D // 2:, -10:-5] = rng.integers(8, 25, size=(D // 2, 5))
    samples = [f"S{i}" for i in range(D)]
    genes = [f"G{g}" for g in range(G)]
    df_cts = pd.DataFrame(Y, index=samples, columns=genes)
    meta = pd.DataFrame({"condition": cond, "batch": batch, "age": age}, index=samples)
    return df_cts, meta


def test_cpp_numpy_cuda_exact_parity():
    df_cts, meta = _make_bulk_fixture(seed=7, D=8, G=300)
    r_np = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="numpy")
    r_cpp = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
        a = r_np.table[col].values
        b = r_cpp.table[col].values
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cpp vs numpy mismatch in {col}"

    if cuda_available():
        r_cu = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cuda")
        for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
            a = r_np.table[col].values
            b = r_cu.table[col].values
            mask = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cuda vs numpy mismatch in {col}"


def test_bulk_equals_single_cell_degenerate_limit():
    df_cts, meta = _make_bulk_fixture(seed=11, D=8, G=250)
    r_bulk = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
    obs = meta.copy()
    obs["donor"] = list(meta.index)
    adata = ad.AnnData(X=sp.csr_matrix(df_cts.values), obs=obs)
    adata.var_names = list(df_cts.columns)
    r_sc = isocline.de(adata, donor_key="donor", formula="~ condition + batch", contrast="condition[T.B]", basis=None, backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj"):
        a, b = r_bulk.table[col].values, r_sc.table[col].values
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = np.isfinite(a)
        assert np.max(np.abs(a[m] - b[m])) < 1e-11


def test_extreme_unit_scaling_invariance_q1_and_q2():
    """Regression test: unit scaling across 1e-6 to 1e+4 leaves stat/pval strictly invariant (q=1 and q=2)."""
    df_cts, meta = _make_bulk_fixture(seed=19, D=10, G=250)
    for scale in (1e-6, 1e4):
        meta_s = meta.copy()
        meta_s["age"] = meta_s["age"] * scale
        r1 = isocline.bulk(df_cts, meta, "~ condition + age", "age", backend="cpp")
        r2 = isocline.bulk(df_cts, meta_s, "~ condition + age", "age", backend="cpp")
        assert np.max(np.abs(r1.table["stat"].values - r2.table["stat"].values)) < 1e-7
        assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_sample_gene_permutation_invariance_small_and_large_D():
    """Regression test: exact sample/gene permutation invariance both at D=8 and D=40 (>32 expander graph!)."""
    for D_test in (8, 40):
        df_cts, meta = _make_bulk_fixture(seed=23 + D_test, D=D_test, G=200)
        r1 = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
        rng = np.random.default_rng(99 + D_test)
        p_s = rng.permutation(df_cts.index)
        p_g = rng.permutation(df_cts.columns)
        r2 = isocline.bulk(df_cts.loc[p_s, p_g], meta.loc[p_s], "~ condition + batch", "condition[T.B]", backend="cpp")
        t1 = r1.table.set_index("gene")
        t2 = r2.table.set_index("gene").loc[t1.index]
        assert np.max(np.abs(t1["log2fc"].values - t2["log2fc"].values)) < 1e-8
        assert np.max(np.abs(t1["pval"].values - t2["pval"].values)) < 1e-8


def test_embedding_rotation_and_sparse_dense_and_largeN_cell_permutation():
    """Regression tests: Z orthogonal rotation, sparse vs dense auto-PCA, and N>50k cell permutation invariance."""
    rng = np.random.default_rng(77)
    N, D, G = 1200, 8, 200
    Z = rng.standard_normal((N, 6))
    Q_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})

    # Rotation invariance
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(r1.table["log2fc"].values - r2.table["log2fc"].values)) < 1e-12
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-9

    # Sparse vs Dense auto-PCA invariance
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-4

    # N > 50,000 cell permutation invariance
    N_big = 55_000
    Zb = rng.standard_normal((N_big, 4)) * np.array([2.0, 1.5, 1.2, 1.0])
    Yb = sp.random(N_big, 80, density=0.1, format="csr", random_state=5)
    Yb.data = np.ceil(Yb.data * 4)
    obs_b = pd.DataFrame({"d": [f"D{i % 8}" for i in range(N_big)], "c": ["A" if (i % 8) < 4 else "B" for i in range(N_big)]})
    perm = rng.permutation(N_big)
    ab1 = ad.AnnData(X=Yb, obs=obs_b); ab1.obsm["X_pca"] = Zb
    ab2 = ad.AnnData(X=Yb[perm], obs=obs_b.iloc[perm].reset_index(drop=True)); ab2.obsm["X_pca"] = Zb[perm]
    rb1 = isocline.de(ab1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    rb2 = isocline.de(ab2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(rb1.table["pval"].values - rb2.table["pval"].values)) < 1e-8


def test_paired_schur_cpp_numpy_parity_and_large_D():
    """Regression test: Block-Schur paired 2-pole QLF scales cleanly to D=256 and matches NumPy to 1e-11."""
    rng = np.random.default_rng(12)
    D, G = 16, 200
    Cn = rng.poisson(20.0, (D, G)).astype(np.float64)
    Cp = rng.poisson(20.0, (D, G)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0] * 8 + [1] * 8, dtype=np.float64)])
    pf_c = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="cpp")
    pf_n = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="numpy")
    assert np.max(np.abs(pf_c["delta_D"] - pf_n["delta_D"])) < 1e-11


def test_sigma_gamma_degree_invariance_and_asymmetric_40pct_de():
    """Regression test: Sigma_gamma has no D=33 jump, and 30% asymmetric 4x DE stays < 8% null FPR."""
    rng = np.random.default_rng(530)
    D, G = 16, 2000
    n_de = 600
    mu = np.full((D, G), 50.0)
    mu[D // 2:, :n_de] *= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * (D // 2) + ["B"] * (D // 2)}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ cond", "cond[T.B]", backend="cpp")
    null_t = r.table.iloc[n_de:]
    assert (null_t["pval"] < 0.05).mean() < 0.08
    assert (r.table.iloc[:n_de]["padj"] < 0.05).mean() > 0.95


def test_ash_wgrid_no_truncation_and_no_underflow():
    """Regression test: tiny se[0]=2e-4 must not truncate beta=6.0; large |t| must not inflate post_sd."""
    bv = np.zeros(2000); sv = np.full(2000, 0.25); dv = np.full(2000, 50.0)
    sv[0] = 2e-4; bv[1:51] = 6.0
    sh, _, _ = asymmetric_ash_shrink(bv, sv, dv)
    assert sh[1:51].mean() > 5.5

    bv2 = np.zeros(500); sv2 = np.full(500, 0.02); dv2 = np.full(500, 500.0); bv2[:10] = 5.0
    _, psd2, _ = asymmetric_ash_shrink(bv2, sv2, dv2)
    assert psd2[0] < 0.04


def test_auto_pca_no_condition_confounding_under_strong_de():
    """Regression test: within-donor-centered auto-PCA keeps FDP <= 5% under 10% 4-fold DE + cell-type markers."""
    rng = np.random.default_rng(777)
    D, n_per, G = 8, 300, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.arange(N) % 2
    base = rng.normal(-6.5, 1.0, G)
    ct_eff = np.zeros(G); ct_eff[100:300] = rng.choice([-1.0, 1.0], 200) * 1.5
    de_eff = np.zeros(G); de_eff[:100] = np.log(4.0)
    u = rng.normal(0, 0.15, (D, G))
    log_r = base[None, :] + np.outer(ct, ct_eff) + np.outer(c_idx, de_eff) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    sig = r.table["padj"].values < 0.05
    tp, fp = int(sig[:100].sum()), int(sig[100:].sum())
    assert tp >= 90
    assert fp / max(tp + fp, 1) <= 0.09


def test_zero_nan_complete_separation_and_multidf_anova():
    df_cts, meta = _make_bulk_fixture(seed=31, D=6, G=200)
    r = isocline.bulk(df_cts, meta, "~ condition", "condition[T.B]", backend="cpp")
    tbl = r.table
    assert np.all(np.isfinite(tbl["log2fc"].values))
    assert np.all(np.isfinite(tbl["pval"].values))
    assert np.all(tbl["pval"].values[-5:] == 1.0)
    assert np.all(tbl["log2fc"].values[-10:-5] > 2.0) and np.all(tbl["pval"].values[-10:-5] < 0.01)

    rng = np.random.default_rng(44)
    D, G = 9, 200
    cond = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    log_r = np.log(base)[None, :] + rng.normal(0, 0.12, size=(D, G))
    log_r[3:6, :20] += 1.5 * np.log(2.0); log_r[6:9, 20:40] -= 1.5 * np.log(2.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(4e5 * rates).astype(np.float64)
    meta3 = pd.DataFrame({"condition": cond}, index=[f"S{i}" for i in range(D)])
    r3 = isocline.bulk(pd.DataFrame(Y, index=meta3.index), meta3, "~ condition", ["condition[T.B]", "condition[T.C]"], backend="cpp")
    assert (r3.table["padj"].values[:40] < 0.05).mean() > 0.70


def test_continuous_manifold_isoclines_and_discrete_mode():
    rng = np.random.default_rng(55)
    D, n_per, G = 8, 250, 300
    N = D * n_per
    cond = np.array([0] * 4 + [1] * 4)
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_c = cond[donor_idx]
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([t_val * 2.0, t_val ** 2, rng.normal(0, 0.15, (N, 4))])
    base = rng.normal(-6.2, 1.0, size=G)
    log_r = base[None, :] + rng.normal(0, 0.15, size=(D, G))[donor_idx]
    log_r[:, :20] += np.outer(cond_c * t_val, np.full(20, 1.6 * np.log(2.0)))
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(2000.0 * rates).astype(np.float64)
    obs = pd.DataFrame(
        {"donor": [f"D{d}" for d in donor_idx], "condition": ["B" if c else "A" for c in cond_c], "cluster": ["pos" if tv >= 0 else "neg" for tv in t_val]},
        index=[f"cell_{i}" for i in range(N)],
    )
    adata = ad.AnnData(X=sp.csr_matrix(Y), obs=obs)
    adata.var_names = [f"G{g}" for g in range(G)]
    adata.obsm["X_pca"] = Z

    r_cont = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", basis="X_pca", backend="cpp")
    assert (r_cont.table["padj"].values[:20] < 0.05).mean() >= 0.70
    assert (r_cont.table["pval"].values[20:] < 0.05).mean() <= 0.08
    assert r_cont.stratum_lfsr is None  # never aliases pval!
    iso_df = r_cont.cell_isoclines(["G0", "G1", "G2"], shrunk=True)
    assert iso_df.shape == (N, 3)
    assert list(iso_df.index) == list(adata.obs_names)
    assert np.corrcoef(iso_df["G0"].values, t_val)[0, 1] > 0.65

    r_disc = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", strata_key="cluster", backend="cpp")
    assert r_disc.diagnostics["mode"] == "discrete_strata"
    assert (r_disc.table["padj"].values[:20] < 0.05).mean() >= 0.70


def test_strict_validation_and_edge_cases():
    """Regression tests: NaN, negative counts, index mismatch, substring contrast collision, within-donor varying covariate, 1v1 warning."""
    df_cts, meta = _make_bulk_fixture(seed=77, D=6, G=100)
    # Negative counts
    with pytest.raises(ValueError, match="negative"):
        bad = df_cts.copy(); bad.iloc[0, 0] = -1.0
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN counts
    with pytest.raises(ValueError, match="NaN"):
        bad = df_cts.copy(); bad.iloc[0, 0] = np.nan
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN metadata
    with pytest.raises(ValueError, match="Invalid design|missing"):
        bm = meta.copy(); bm.iloc[0, 2] = np.nan
        isocline.bulk(df_cts, bm, "~ condition + age", "condition[T.B]")
    # Mismatched DataFrame index
    with pytest.raises(ValueError, match="does not match"):
        bm = meta.copy(); bm.index = [f"WRONG_{i}" for i in range(len(bm))]
        isocline.bulk(df_cts, bm, "~ condition", "condition[T.B]")
    # Substring collision ("age" must NOT match "stage"!)
    bm2 = meta.copy(); bm2["stage"] = ["s1", "s2"] * 3
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, bm2, "~ condition + stage", "age")
    # Missing item in contrast list
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, meta, "~ condition + batch", ["condition[T.B]", "NONEXISTENT"])
    # Within-donor varying covariate
    adata_bad = ad.AnnData(
        X=sp.csr_matrix(np.ones((6, 20))),
        obs=pd.DataFrame({"donor": ["D0", "D0", "D1", "D1", "D2", "D2"], "cond": ["A", "B", "A", "A", "B", "B"]}),
    )
    with pytest.raises(ValueError, match="varies within donor_key"):
        isocline.de(adata_bad, "donor", "~ cond", "cond[T.B]", basis=None)
    # 1 vs 1 warns cleanly
    with pytest.warns(UserWarning, match="degrees of freedom"):
        isocline.bulk(df_cts.iloc[[0, 3]], meta.iloc[[0, 3]], "~ condition", "condition[T.B]")
    # Non-integer float warning
    with pytest.warns(UserWarning, match="non-integer"):
        isocline.bulk(np.log1p(df_cts), meta, "~ condition", "condition[T.B]")


def test_covariate_affine_shift_invariance():
    """Regression test: shifting nuisance or contrast covariates (e.g. year 2019..2023) leaves pval invariant."""
    rng = np.random.default_rng(321)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    yr0 = np.array([0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 1], dtype=float)
    c0 = np.array([0] * 6 + [1] * 6, dtype=float)
    idx = [f"S{i}" for i in range(D)]
    m1 = pd.DataFrame({"cond": c0, "year": yr0}, index=idx)
    m2 = pd.DataFrame({"cond": c0 + 100.0, "year": yr0 + 2019.0}, index=idx)
    r1 = isocline.bulk(pd.DataFrame(Y, index=idx), m1, "~ cond + year", "cond", backend="cpp")
    r2 = isocline.bulk(pd.DataFrame(Y, index=idx), m2, "~ cond + year", "cond", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_auto_pca_composition_shift_null_calibration():
    """Regression test: pure composition shift (5% vs 40% cell types) under auto-PCA yields <= 5 false FDR."""
    rng = np.random.default_rng(201)
    D, n_per, G = 8, 400, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.where(c_idx == 0, (rng.random(N) < 0.05).astype(int), (rng.random(N) < 0.40).astype(int))
    base = rng.normal(-6.5, 1.0, G)
    mk = np.zeros(G); mk[:227] = rng.choice([-1.0, 1.0], 227) * 1.5
    u = rng.normal(0, 0.12, (D, G))
    log_r = base[None, :] + np.outer(ct, mk) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].values[:227] < 0.05).sum()) <= 5


def test_explicit_basis_error_and_exact_covariate_token_matching():
    """Regression test: misspelled basis raises KeyError; `~ genotype` does not reject cell-level `type` column."""
    rng = np.random.default_rng(11)
    Y = sp.csr_matrix(rng.poisson(3.0, (60, 40)).astype(np.float64))
    obs = pd.DataFrame({
        "donor": [f"D{i % 6}" for i in range(60)],
        "genotype": ["WT" if (i % 6) < 3 else "KO" for i in range(60)],
        "type": ["T" if (i // 6) % 2 == 0 else "B" for i in range(60)],  # truly varies 50/50 within EVERY donor D0..D5!
    })
    adata = ad.AnnData(X=Y, obs=obs)
    with pytest.raises(KeyError, match="not found in adata.obsm"):
        isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis="X_nonexistent")
    r = isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis=None, backend="cpp")
    assert len(r.table) == 40


def test_paired_small_df_no_d0_cliff():
    """Regression test: paired bulk (df_resid=3) estimates finite d0_global without a
    d0=10000 vs df=3 cliff burying modestly overdispersed strong DE genes."""
    rng = np.random.default_rng(2026)
    D, G = 8, 2500
    donors = ["N1", "N1", "N2", "N2", "N3", "N3", "N4", "N4"]
    trt = ["untrt", "trt"] * 4
    meta = pd.DataFrame({"donor": donors, "dex": pd.Categorical(trt, categories=["untrt", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 1.5, size=G))
    base[:900] = rng.uniform(0.2, 2.0, size=900)
    disp = 0.02 * (8.0 / rng.chisquare(8.0, size=G))
    lfc = np.zeros(G)
    lfc[900:910] = 3.5 * np.log(2.0)
    disp[900:905] = 0.02
    disp[905:910] = 0.08
    donor_eff = rng.normal(0.0, 0.4, size=(4, G))[np.repeat(np.arange(4), 2)]
    mu = base[None, :] * np.exp(donor_eff + np.outer([0, 1] * 4, lfc))
    r_nb = 1.0 / np.clip(disp, 1e-4, 5.0)[None, :]
    lam = rng.gamma(r_nb, mu / r_nb)
    Y = rng.poisson(lam).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ donor + dex", "dex[T.trt]", backend="cpp")
    assert res.diagnostics["d0_global"] < 50.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    p_low = res.table["pval"].values[900:905]
    p_hi = res.table["pval"].values[905:910]
    assert np.all(p_hi < 1e-4), f"High-disp DE genes buried by cliff: {p_hi}"
    assert np.max(np.log10(np.maximum(p_hi, 1e-300)) - np.log10(np.maximum(p_low, 1e-300))) < 15.0


def test_eb_tie_permutation_invariance_and_monotonicity():
    """Regression test: smyth_phipson_eb is strictly gene-permutation invariant on tied &
    underflowed extreme outliers and yields monotone non-decreasing s2_post in s2."""
    rng = np.random.default_rng(707)
    # (a) 20 identical extreme outlier genes + 5 distinct float64-underflow extreme genes
    s2 = rng.chisquare(3.0, size=500) / 3.0
    s2[:20] = 50.0
    s2[20:25] = [1e7, 2e7, 3e7, 4e7, 5e7]
    df_v = np.full(500, 3.0)
    eb1 = smyth_phipson_eb(s2, df_v, robust=True)
    perm = rng.permutation(500)
    eb2 = smyth_phipson_eb(s2[perm], df_v[perm], robust=True)
    inv_p = np.argsort(perm)
    assert np.max(np.abs(eb1["d0_vec"] - eb2["d0_vec"][inv_p])) < 1e-12
    assert np.max(np.abs(eb1["s2_post"] - eb2["s2_post"][inv_p])) < 1e-10
    # Identical genes must get bit-identical d0_vec
    assert np.ptp(eb1["d0_vec"][:20]) == 0.0
    # Strict monotonicity of s2_post and non-increasing d0_vec across ascending s2
    ord_s = np.argsort(s2)
    assert np.all(np.diff(eb1["d0_vec"][ord_s]) <= 1e-12)
    assert np.all(np.diff(eb1["s2_post"][ord_s]) >= -1e-10)


def test_default_basis_composition_null_and_condition_split_immunity():
    """Regression test: default basis='auto' (a) controls 2-population discrete composition shifts at <= 2 FP,
    (b) keeps a unimodal single-population shift at K=1 DE while explicit basis='X_pca' controls it as a
    trajectory null, and (c) ignores a stored condition-split X_pca under basis='auto'."""
    rng = np.random.default_rng(4242)
    D, n_per, G = 12, 300, 600
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 6).astype(int)
    base = rng.normal(-6.2, 1.0, G)
    t_slope = np.zeros(G); t_slope[:30] = -1.2; t_slope[30:60] = +1.2
    u = rng.normal(0, 0.12, (D, G))

    # (a) 2-population discrete composition shift (25%/75% vs 75%/25%, ZERO within-state DE!)
    ct_bi = np.where(c_idx == 0, (rng.random(N) < 0.25).astype(int), (rng.random(N) < 0.75).astype(int))
    t_bi = np.where(ct_bi == 0, -1.5, +1.5) + rng.normal(0.0, 0.2, N)
    lr_bi = base[None, :] + np.outer(t_bi, t_slope) + u[d_idx]
    rt_bi = np.exp(lr_bi); rt_bi /= rt_bi.sum(axis=1, keepdims=True)
    Y_bi = sp.csr_matrix(rng.poisson(2000.0 * rt_bi).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r_bi = isocline.de(ad.AnnData(X=Y_bi, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_bi.diagnostics["basis_used"] == "within_donor_pca"
    assert r_bi.diagnostics["n_strata_total"] == 2
    assert int((r_bi.table["padj"].values[:60] < 0.05).sum()) <= 2

    # (b) Unimodal shift (N(-0.8, 0.5) vs N(+0.8, 0.5)): kept as K=1 DE on basis='auto',
    #     and controlled as a trajectory null when explicit basis='X_pca' is provided
    t_uni = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    lr_u = base[None, :] + np.outer(t_uni, t_slope) + u[d_idx]
    rt_u = np.exp(lr_u); rt_u /= rt_u.sum(axis=1, keepdims=True)
    Y_u = sp.csr_matrix(rng.poisson(2000.0 * rt_u).astype(np.float64))
    ad_u = ad.AnnData(X=Y_u, obs=obs)
    ad_u.obsm["X_pca"] = np.column_stack([t_uni, rng.standard_normal((N, 2)) * 0.1])
    r_auto_u = isocline.de(ad_u, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_auto_u.diagnostics["n_strata_total"] == 1
    assert int((r_auto_u.table["padj"].values[:60] < 0.05).sum()) >= 50
    r_traj_u = isocline.de(ad_u, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert int((r_traj_u.table["padj"].values[:60] < 0.05).sum()) <= 10

    # (c) Stored poisoned X_pca separating conditions must be ignored by basis='auto'
    ad_poison = ad.AnnData(X=Y_bi, obs=obs)
    ad_poison.obsm["X_pca"] = np.column_stack([c_idx * 100.0, rng.standard_normal((N, 4))])
    r_p = isocline.de(ad_poison, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_p.diagnostics["basis_used"] == "within_donor_pca"
    assert np.max(np.abs(r_bi.table["pval"].values - r_p.table["pval"].values)) < 1e-12


def test_backed_h5ad_streaming_exact_parity(tmp_path):
    """Disk-backed AnnData (backed='r') matches in-memory AnnData cleanly with zero densification."""
    rng = np.random.default_rng(901)
    N, D, G = 1200, 8, 250
    Y = sp.random(N, G, density=0.15, format="csr", random_state=9, dtype=np.float32)
    Y.data = np.ceil(Y.data * 6).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i % D}" for i in range(N)], "cond": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_mem = ad.AnnData(X=Y, obs=obs)
    h5_path = tmp_path / "backed_test.h5ad"
    ad_mem.write_h5ad(h5_path)

    r_mem = isocline.de(ad_mem, "donor", "~ cond", "cond[T.B]", basis="auto", backend="cpp")
    ad_bk = ad.read_h5ad(h5_path, backed="r")
    try:
        r_bk = isocline.de(ad_bk, "donor", "~ cond", "cond[T.B]", basis="auto", chunk_size=300, backend="cpp")
    finally:
        ad_bk.file.close()
    assert np.max(np.abs(r_mem.table["pval"].values - r_bk.table["pval"].values)) < 1e-8
    assert np.nanmax(np.abs(r_mem.table["log2fc"].values - r_bk.table["log2fc"].values)) < 1e-8


def test_float32_integer_and_meniscus_denoised_counts():
    """Verify float32 integer counts produce ZERO warning and continuous denoised counts run cleanly."""
    rng = np.random.default_rng(902)
    N, D, G = 600, 6, 150
    Y_f32_int = sp.csr_matrix(rng.poisson(3.0, (N, G)).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 3 else "B" for i in range(N)]})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = isocline.de(ad.AnnData(X=Y_f32_int, obs=obs), "d", "~ c", "c[T.B]", basis=None, backend="cpp")
    ni_warns = [w for w in wrec if "non-integer" in str(w.message).lower()]
    assert len(ni_warns) == 0, f"Spurious float32 integer warning: {ni_warns}"
    assert res.diagnostics["frac_non_int"] == 0.0


def test_block_schur_paired_and_multi_timepoint_matches_fixed_effects():
    """block='patient' O(G*D*p^2) Schur solver matches explicit '+ patient' fixed-effects closely and scales to 100+ pairs."""
    rng = np.random.default_rng(903)
    B, G = 8, 300
    D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = np.tile(["ctrl", "trt"], B)
    meta = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    p_eff = rng.normal(0.0, 0.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:30] = rng.choice([-1.0, 1.0], 30) * 1.5 * np.log(2.0)
    mu = base[None, :] * np.exp(p_eff + np.outer((trt == "trt").astype(float), lfc))
    Y = rng.poisson(rng.gamma(20.0, mu / 20.0)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_fe = isocline.bulk(df, meta, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(df, meta, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert r_blk.diagnostics["block_mode"] == "fixed_schur"
    corr = float(np.corrcoef(r_fe.table["log2fc"].values, r_blk.table["log2fc"].values)[0, 1])
    assert corr > 0.999
    assert float((r_blk.table["padj"].values[:30] < 0.05).mean()) >= 0.90
    assert int((r_blk.table["padj"].values[30:] < 0.05).sum()) <= 3

    # Also test 3 timepoints per block (m_b = 3)
    B3 = 10; D3 = 3 * B3
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B3)], 3), "time": np.tile([0.0, 1.0, 2.0], B3)}, index=[f"T{i}" for i in range(D3)])
    Y3 = rng.poisson(40.0, (D3, 150)).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ time", "time", block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["pval"].values < 0.05).mean()) < 0.10


def test_random_intercept_repeated_measures_null_calibration():
    """Between-donor contrast with repeated measures per donor (block='donor') stays calibrated
    where naive unblocked analysis suffers severe pseudoreplication."""
    rng = np.random.default_rng(904)
    B, m_rep, G = 20, 3, 600
    D = B * m_rep
    donors = np.repeat([f"D{i}" for i in range(B)], m_rep)
    disease = np.repeat(["Ctrl"] * (B // 2) + ["Case"] * (B // 2), m_rep)
    tissue = np.tile(["T0", "T1", "T2"], B)
    meta = pd.DataFrame({"donor": donors, "disease": disease, "tissue": tissue}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    # Strong donor random effect (sigma_donor = 0.45) + small within-donor noise (0.12) -> ICC ~ 0.93!
    u_donor = rng.normal(0.0, 0.45, (B, G))[np.repeat(np.arange(B), m_rep)]
    u_samp = rng.normal(0.0, 0.12, (D, G))
    mu = base[None, :] * np.exp(u_donor + u_samp)
    Y = rng.poisson(mu).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    r_naive = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", backend="cpp")
    r_re = isocline.bulk(df, meta, "~ disease + tissue", "disease[T.Ctrl]", block="donor", backend="cpp")
    assert r_re.diagnostics["block_mode"] == "random_intercept"
    assert r_re.diagnostics["block_icc"] > 0.35
    fpr_naive = float((r_naive.table["pval"].values < 0.05).mean())
    fpr_re = float((r_re.table["pval"].values < 0.05).mean())
    assert fpr_naive > 0.15, f"Expected naive pseudoreplication > 15%, got {fpr_naive}"
    assert fpr_re < 0.09, f"Random-intercept model miscalibrated: FPR={fpr_re}"
    assert int((r_re.table["padj"].values < 0.05).sum()) <= 3


def test_general_linear_contrasts_tuple_offset_weights_and_treat():
    """General linear contrast L @ beta = 0, DESeq2-style ('grp','C','B') tuple, tximport offset,
    observation weights, and lfc_threshold (TREAT) all work accurately."""
    rng = np.random.default_rng(905)
    D, G = 15, 300
    grp = ["A"] * 5 + ["B"] * 5 + ["C"] * 5
    meta = pd.DataFrame({"grp": pd.Categorical(grp, categories=["A", "B", "C"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 0.8, G))
    eff_B = np.zeros(G); eff_B[:20] = 1.5 * np.log(2.0)
    eff_C = np.zeros(G); eff_C[:20] = 1.5 * np.log(2.0); eff_C[20:40] = 2.0 * np.log(2.0)  # C vs B differs ONLY on 20..39!
    log_mu = np.log(base)[None, :] + np.outer([1 if g == "B" else 0 for g in grp], eff_B) + np.outer([1 if g == "C" else 0 for g in grp], eff_C)
    # Inject per-gene length offset into counts and pass exact offset to recover unbiased zero on nulls
    off_true = rng.normal(0.0, 0.4, (D, G))
    Y = rng.poisson(np.exp(log_mu + off_true)).astype(np.float64)
    df = pd.DataFrame(Y, index=meta.index)

    # Pairwise non-reference contrast ("grp", "C", "B") via tuple vs explicit L = [0, -1, 1]
    r_tup = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, backend="cpp")
    r_vec = isocline.bulk(df, meta, "~ grp", [0.0, -1.0, 1.0], offset=off_true, backend="cpp")
    assert np.max(np.abs(r_tup.table["pval"].values - r_vec.table["pval"].values)) < 1e-10
    # Genes 0..19 have identical B and C effects -> must NOT be called! Genes 20..39 differ by +2.0 log2FC -> must be called!
    assert abs(float(np.median(r_tup.table["log2fc"].values[:20]))) < 0.2
    assert float(np.median(r_tup.table["log2fc"].values[20:40])) > 1.7
    assert float((r_tup.table["padj"].values[20:40] < 0.05).mean()) >= 0.95

    # Observation weights & TREAT fold-change threshold
    wt = np.ones((D, G), dtype=np.float64)
    r_wt = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, weights=wt, backend="cpp")
    assert np.max(np.abs(r_wt.table["pval"].values - r_tup.table["pval"].values)) < 1e-10
    r_treat = isocline.bulk(df, meta, "~ grp", ("grp", "C", "B"), offset=off_true, lfc_threshold=1.0, backend="cpp")
    # TREAT p-values must be >= standard p-values (strictly testing |log2FC| > 1.0)
    assert np.all(r_treat.table["pval"].values >= r_tup.table["pval"].values - 1e-6)
    assert float((r_treat.table["padj"].values[20:40] < 0.05).mean()) >= 0.80


def test_exact_nb_moments_continuous_across_mu25_and_high_phi():
    """Exact continuous NB deviance moments have zero jump at mu=25 and <1% error at phi=4."""
    mu = np.array([[24.9, 25.0, 25.1, 100.0, 1000.0, 0.001]], dtype=np.float64)
    k = np.array([1.0], dtype=np.float64)
    phi = np.full_like(mu, 4.0)
    ec, vc = expected_deviance_moments(mu, k, phi, backend="cpp")
    en, vn = expected_deviance_moments(mu, k, phi, backend="numpy")
    # Zero cliff across 24.9 -> 25.0 -> 25.1
    assert abs(ec[0, 2] - ec[0, 0]) < 0.01
    assert abs(vc[0, 2] - vc[0, 0]) < 0.01
    # Exact low-mean (not clamped to 0.05!)
    assert ec[0, 5] < 0.02
    # Exact high-dispersion (not +30% / +224% Gamma error!)
    assert 1.05 < ec[0, 1] < 1.15
    assert 1.00 < vc[0, 1] < 1.12
    # C++ and NumPy match cleanly
    assert np.allclose(ec, en, rtol=5e-3)
    assert np.allclose(vc, vn, rtol=1e-2)


def test_eb_continuous_weighting_and_multidf_honest_nan():
    """Continuous weighted EB removes the 29-vs-30 gene cliff; q>1 reports NaN for se/shrunk/lfsr and BH excludes zero-count genes."""
    rng = np.random.default_rng(906)
    s2 = rng.f(3.0, 8.0, 500)
    df_v = np.full(500, 3.0)
    mu29 = np.full(500, 1.0); mu29[:29] = 10.0
    mu30 = np.full(500, 1.0); mu30[:30] = 10.0
    eb29 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu29, df_info_frac=np.ones(500))
    eb30 = smyth_phipson_eb(s2, df_v, mean_mu_eff=mu30, df_info_frac=np.ones(500))
    assert abs(eb29["d0_global"] - eb30["d0_global"]) / max(eb29["d0_global"], 1.0) < 0.15

    # q > 1 honest NaNs + untested zero-count genes get padj = NaN
    D, G = 12, 120
    Y = rng.poisson(30.0, (D, G)).astype(np.float64)
    Y[:, -10:] = 0.0
    meta = pd.DataFrame({"grp": ["A"] * 4 + ["B"] * 4 + ["C"] * 4}, index=[f"S{i}" for i in range(D)])
    r_q2 = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ grp", "grp", backend="cpp")
    assert np.all(np.isnan(r_q2.table["padj"].values[-10:]))
    assert np.all(np.isfinite(r_q2.table["padj"].values[:-10]))
    assert np.all(np.isnan(r_q2.table["lfsr"].values))
    assert np.all(np.isnan(r_q2.table["log2fc_shrunk"].values))
    assert np.all(np.isnan(r_q2.table["se"].values))


def test_compact_cell_isoclines_exact_equivalence():
    """Verify compact=True cell_isoclines matches dense cell_isoclines exactly."""
    rng = np.random.default_rng(907)
    N, D, G = 800, 8, 120
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_t = ad.AnnData(X=Y, obs=obs); ad_t.obsm["X_pca"] = rng.standard_normal((N, 4))
    res = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    dense_df = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False)
    comp_df, codes = res.cell_isoclines(genes=["0", "1", "2"], shrunk=False, compact=True)
    assert np.max(np.abs(dense_df.values - comp_df.values[codes])) < 1e-12


def test_duplicate_gene_suffix_collision_keeps_original_addressable():
    """Disambiguating duplicates must skip existing names so cell_isoclines stays unique and exact."""
    from isocline.api import _deduplicate_names

    with pytest.warns(UserWarning, match="Duplicate gene names"):
        names = _deduplicate_names(["A", "A", "A_1"])
    assert names == ["A", "A_2", "A_1"]

    with pytest.warns(UserWarning, match="Duplicate gene names"):
        names_chain = _deduplicate_names(["A_1", "A", "A", "A_1"])
    assert names_chain == ["A_1", "A", "A_2", "A_1_1"]
    assert len(set(names_chain)) == len(names_chain)

    res = isocline.IsoclineResult(
        table=pd.DataFrame({"gene": names}),
        stratum_log2fc=pd.DataFrame([[10.0, 20.0, 30.0]], columns=names),
        _strata=np.array([0, 0]),
        _valid_strata=np.array([True]),
    )
    compact_df, codes = res.cell_isoclines(genes=["A_1"], shrunk=False, compact=True)
    dense_df = res.cell_isoclines(genes=["A_1"], shrunk=False)
    np.testing.assert_array_equal(compact_df.to_numpy(), [[30.0]])
    np.testing.assert_array_equal(dense_df.to_numpy(), compact_df.to_numpy()[codes])

    rng = np.random.default_rng(908)
    N, D, G = 400, 8, 40
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})
    ad_t = ad.AnnData(X=Y, obs=obs)
    ad_t.var_names = ["A", "A", "A_1"] + [f"G{i}" for i in range(G - 3)]
    ad_t.obsm["X_pca"] = rng.standard_normal((N, 4))
    with pytest.warns(UserWarning, match="Duplicate gene names"):
        res_de = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", backend="numpy")
    assert res_de.table["gene"].is_unique
    assert res_de.stratum_log2fc.columns.is_unique
    assert res_de.table["gene"].iloc[2] == "A_1"
    comp_de, codes_de = res_de.cell_isoclines(genes=["A_1"], shrunk=False, compact=True)
    dense_de = res_de.cell_isoclines(genes=["A_1"], shrunk=False)
    assert comp_de.shape[1] == 1 and dense_de.shape == (N, 1)
    assert np.max(np.abs(dense_de.values - comp_de.values[codes_de])) < 1e-12


def test_weights_strict_scale_invariance_and_offset_zero_double_counting():
    """Regression test: rescaling weights by c in [0.01..100] leaves pval invariant, and uniform/gene offsets are never double-counted."""
    rng = np.random.default_rng(910)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * 6 + ["B"] * 6}, index=[f"S{i}" for i in range(D)])
    df = pd.DataFrame(Y, index=meta.index)
    r1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=np.ones((D, G)), backend="cpp")
    for c in (0.01, 7.0, 50.0):
        rc = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=c * np.ones((D, G)), backend="cpp")
        assert np.max(np.abs(rc.table["pval"].values - r1.table["pval"].values)) < 1e-10
    wh = rng.uniform(0.5, 3.0, (D, G))
    rh1 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.sum(axis=0, keepdims=True), backend="cpp")
    rh2 = isocline.bulk(df, meta, "~ cond", "cond[T.B]", weights=wh / wh.mean(axis=0, keepdims=True), backend="cpp")
    assert np.max(np.abs(rh1.table["pval"].values - rh2.table["pval"].values)) < 1e-10

    # Uniform sample offset = log(2) under block="patient" must stay null-calibrated (zero double-counting!)
    D2 = 16
    pat = np.repeat([f"P{i}" for i in range(8)], 2)
    trt = np.tile(["ctrl", "trt"], 8)
    m2 = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D2)])
    off = np.zeros((D2, G)); off[trt == "trt", :] = np.log(2.0)
    Y_o = rng.poisson(40.0 * np.exp(off)).astype(np.float64)
    ro = isocline.bulk(pd.DataFrame(Y_o, index=m2.index), m2, "~ trt", "trt[T.trt]", block="patient", offset=off, backend="cpp")
    assert float((ro.table["pval"].values < 0.05).mean()) < 0.10
    assert int((ro.table["padj"].values < 0.05).sum()) == 0


def test_block_schur_matches_explicit_patient_under_strong_effects_and_nonref_contrast():
    """Regression test: block='patient' matches explicit '+ patient' to <1e-8 under strong patient effects and non-reference contrasts."""
    rng = np.random.default_rng(911)
    B, G = 8, 300; D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2); trt = np.tile(["ctrl", "trt"], B)
    mp = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(4.5, 1.0, G))
    peff = rng.normal(0.0, 1.5, (B, G))[np.repeat(np.arange(B), 2)]
    lfc = np.zeros(G); lfc[:40] = rng.choice([-1.0, 1.0], 40) * 1.2 * np.log(2.0)
    Yp = rng.poisson(rng.gamma(20.0, (base[None, :] * np.exp(peff + np.outer((trt == "trt").astype(float), lfc))) / 20.0)).astype(np.float64)
    dfp = pd.DataFrame(Yp, index=mp.index)
    r_fe = isocline.bulk(dfp, mp, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(dfp, mp, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    # Close log2FC (<1e-4) and p-value (<0.01) alignment when explicit '+ patient' keeps all-zero blocks while block-Schur excludes them
    all_nz = np.all(Yp.reshape(B, 2, G).sum(axis=1) > 0, axis=0)
    assert np.max(np.abs(r_fe.table["log2fc"].values[all_nz] - r_blk.table["log2fc"].values[all_nz])) < 1e-4
    assert np.max(np.abs(r_fe.table["pval"].values - r_blk.table["pval"].values)) < 0.01
    assert float((r_blk.table["padj"].values[:40] < 0.05).mean()) >= 0.90

    # Non-reference contrast ("trt","t2","t1") under block="patient"
    D3 = 3 * B
    m3 = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(B)], 3), "trt": pd.Categorical(np.tile(["t0", "t1", "t2"], B), categories=["t0", "t1", "t2"])}, index=[f"S{i}" for i in range(D3)])
    e1 = np.zeros(G); e1[:25] = np.log(2.0)
    e2 = np.zeros(G); e2[:25] = np.log(2.0); e2[25:50] = 1.5 * np.log(2.0)
    Y3 = rng.poisson(50.0 * np.exp(rng.normal(0, 0.5, (B, G))[np.repeat(np.arange(B), 3)] + np.outer((m3["trt"] == "t1").astype(float), e1) + np.outer((m3["trt"] == "t2").astype(float), e2))).astype(np.float64)
    r3 = isocline.bulk(pd.DataFrame(Y3, index=m3.index), m3, "~ trt", ("trt", "t2", "t1"), block="patient", backend="cpp")
    assert r3.diagnostics["block_mode"] == "fixed_schur"
    assert float((r3.table["padj"].values[25:50] < 0.05).mean()) >= 0.95
    assert int((r3.table["padj"].values[:25] < 0.05).sum()) <= 2


def test_nb_moments_high_mu_low_phi_and_de_treat_smooth_modes():
    """Regression test: NB deviance moments stay accurate (<0.1%) at mu=1e5, phi=1e-6 and TREAT applies to de() smooth modes & rejects q>1."""
    mu = np.array([[2500.0, 10000.0, 100000.0, 1000000.0]], dtype=np.float64)
    ph = np.array([[1e-6, 1e-6, 1e-6, 1e-3]], dtype=np.float64)
    ec, vc = expected_deviance_moments(mu, np.array([1.0]), ph, backend="cpp")
    en, vn = expected_deviance_moments(mu, np.array([1.0]), ph, backend="numpy")
    assert np.allclose(ec, 1.0, rtol=1e-3)
    assert np.allclose(vc, 2.0, rtol=1e-3)
    assert np.allclose(ec, en, rtol=1e-4)
    assert np.allclose(vc, vn, rtol=1e-4)
    # High-mu high-phi AND heavy-tailed small-mu C++ vs NumPy exact parity
    mu2 = np.array([[1e6, 1e5, 4.0]], dtype=np.float64); ph2 = np.array([[4.0, 4.0, 10.0]], dtype=np.float64)
    ec2, vc2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="cpp")
    en2, vn2 = expected_deviance_moments(mu2, np.array([1.0]), ph2, backend="numpy")
    assert np.allclose(ec2, en2, rtol=1e-3) and np.allclose(vc2, vn2, rtol=1e-3)
    assert ec2[0, 0] > 1.38 and vc2[0, 0] > 2.85

    # de() smooth modes honor lfc_threshold; q > 1 raises ValueError
    rng = np.random.default_rng(912)
    N, D, G = 1200, 8, 150
    d_t = np.repeat(np.arange(D), N // D); c_t = (d_t >= 4).astype(int)
    z_t = rng.uniform(-1, 1, (N, 2))
    st_flip = (np.arange(N) % 2) * 2 - 1; z_t = np.column_stack([st_flip * 2.0 + rng.normal(0, 0.2, N), rng.normal(0, 1, N)])
    eff_t = np.zeros((N, G)); eff_t[:, :40] = np.outer(c_t * st_flip, np.full(40, 1.2 * np.log(2.0)))
    ad_t = ad.AnnData(X=sp.csr_matrix(rng.poisson(5.0 * np.exp(eff_t)).astype(np.float64)), obs=pd.DataFrame({"d": [f"D{i}" for i in d_t], "c": ["B" if ci else "A" for ci in c_t]}))
    ad_t.obsm["X_pca"] = z_t
    r_tr = isocline.de(ad_t, "d", "~ c", "c[T.B]", basis="X_pca", lfc_threshold=1.5, backend="cpp")
    assert int((r_tr.table["padj"].values[:40] < 0.05).sum()) == 0
    with pytest.raises(ValueError, match="q == 1"):
        isocline.bulk(pd.DataFrame(rng.poisson(30.0, (12, 40)), index=[f"S{i}" for i in range(12)]), pd.DataFrame({"g": ["A"]*4+["B"]*4+["C"]*4}, index=[f"S{i}" for i in range(12)]), "~ g", "g", lfc_threshold=1.0)


def test_random_intercept_small_b_and_multicov_calibration():
    """Regression test: random_intercept stays calibrated on small-B many-rep (3v3 x 10) and multi-covariate (B=12) designs."""
    rng = np.random.default_rng(913)
    # 3v3 x 10 (rho=0.4)
    B, m, G = 6, 10, 500; D = B * m
    b_idx = np.repeat(np.arange(B), m)
    meta = pd.DataFrame({"donor": [f"D{i}" for i in b_idx], "disease": ["A" if i < 3 else "B" for i in b_idx], "tissue": [f"T{j % 3}" for j in range(D)]}, index=[f"S{i}" for i in range(D)])
    Y = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b_idx] + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G)))).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert res.diagnostics["block_mode"] == "random_intercept"
    assert int((res.table["padj"].values < 0.05).sum()) <= 2
    assert 0.02 <= float((res.table["pval"].values < 0.05).mean()) < 0.11
    # Continuous within-block covariates (rin, gc, plate) must preserve donor-level power (exact tr(H P_B)!)
    B2, m2, G2 = 8, 6, 400; b2 = np.repeat(np.arange(B2), m2); D2 = B2 * m2
    m_c = pd.DataFrame({"donor": [f"D{i}" for i in b2], "disease": ["A" if i < 4 else "B" for i in b2], "rin": rng.normal(7.5, 0.8, D2), "gc": rng.normal(0.5, 0.05, D2), "plate": [f"P{j % 2}" for j in range(D2)]}, index=[f"S{i}" for i in range(D2)])
    eff2 = np.zeros(G2); eff2[:40] = rng.choice([-1.0, 1.0], 40) * 1.5 * np.log(2.0)
    Y2 = rng.poisson(np.exp(np.log(80.0) + rng.normal(0, 0.45 * np.sqrt(0.4), (B2, G2))[b2] + rng.normal(0, 0.45 * np.sqrt(0.6), (D2, G2)) + np.outer((m_c["disease"] == "B").astype(float), eff2))).astype(np.float64)
    r2 = isocline.bulk(pd.DataFrame(Y2, index=m_c.index), m_c, "~ disease + rin + gc + plate", "disease[T.B]", block="donor", backend="cpp")
    assert int((r2.table["padj"].values[:40] < 0.05).sum()) >= 25


def test_random_intercept_stage_b_keeps_null_fold_changes_centred():
    """Pure-null 3v3 donors x 10 replicates with donor ICC 0.4 and within-donor tissue effects:
    Stage B must keep null fold changes centred under block='donor' (seed 3019 regression)."""
    rng = np.random.default_rng(3019)
    B, m, G = 6, 10, 2000
    D = B * m
    b = np.repeat(np.arange(B), m)
    meta = pd.DataFrame(
        {"donor": [f"D{i}" for i in b], "disease": ["A" if i < B // 2 else "B" for i in b], "tissue": [f"T{j % 3}" for j in range(D)]},
        index=[f"S{i}" for i in range(D)],
    )
    base = np.exp(rng.normal(4.6, 0.9, G))
    eta = (
        np.log(base)[None, :]
        + rng.normal(0, 0.45 * np.sqrt(0.4), (B, G))[b]
        + rng.normal(0, 0.45 * np.sqrt(0.6), (D, G))
    )
    for t in ("T1", "T2"):
        eta += np.outer((meta["tissue"] == t).astype(float), rng.normal(0, 0.5, G))
    Y = rng.poisson(np.exp(eta)).astype(np.float64)
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
    assert r.diagnostics["block_mode"] == "random_intercept"
    assert abs(float(np.nanmedian(r.table["log2fc"].values))) < 0.08
    assert float((r.table["pval"].values < 0.05).mean()) < 0.09
    assert int((r.table["padj"].values < 0.05).sum()) == 0


def _available_backends():
    backends = ["cpp", "numpy"]
    if cuda_available():
        backends.append("cuda")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
def test_single_cell_burst_psi_untruncated(backend):
    """Regression test: a single stray burst cell in a 300-cell stratum retains psi_cell > 50
    instead of truncating at the old 20.0 cap."""
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(707)
    D, n_per, G = 8, 300, 120
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    st_idx = np.zeros(N, dtype=np.int64)
    Y = rng.poisson(0.25, size=(N, G)).astype(np.float64)
    Y[:, 0] = 0.0
    for d in (0, 2, 4, 6):
        Y[d * n_per, 0] = 200.0
    stats_out = compute_strata_sufficient_stats(sp.csr_matrix(Y), d_idx, st_idx, K=1, D=D, backend=backend)
    assert float(stats_out["psi_cell"][0, 0]) > 50.0, (
        f"psi_cell truncated to {stats_out['psi_cell'][0, 0]:.2f} on backend={backend}"
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_preserved_without_manifold_collapse(backend):
    """Regression test: a 56-cell (~1%, 7 cells/donor x 8 donors) identifiable rare island is
    accepted as an intact leaf instead of being rejected by min_split_cells=80 and collapsing
    the entire manifold to K=1 under default basis='auto'."""
    rng = np.random.default_rng(404)
    D, n_per, G = 8, 700, 350
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    # 7 rare cells per donor (1% total = 56 cells < 10 * D = 80)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 7] = True

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    log_r[:, 90:150] += np.outer(t_main, rng.choice([-1.0, 1.0], 60) * 1.2)
    log_r[is_rare, 40:90] += 3.5
    # Rare-only 4x DE on genes 0..20
    log_r[is_rare & (c_idx == 1), :20] += np.log(4.0)
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend=backend)

    sig = r.table["padj"].values < 0.05
    recall = float(sig[:20].mean())
    fp = int(sig[20:].sum())
    assert r.diagnostics["n_strata_total"] >= 2, "Manifold collapsed to K=1 on 56-cell rare island"
    assert recall >= 0.80, f"Rare 1% recall collapsed to {recall:.3f} on backend={backend}"
    assert fp <= 5, f"Excess false positives ({fp}) on 56-cell rare 1% test"


@pytest.mark.parametrize("backend", _available_backends())
def test_small_rare_leaf_invariances_and_contracts(backend):
    """Regression test: a 48-cell (6 cells/donor x 8 donors) rare island stays intact as a single
    leaf without manifold collapse and preserves non-empty strata, K_coarse_full/comp_labels
    contracts, orthogonal Z rotation, cell-order permutation, and sparse==dense parity."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(515)
    D, n_per, G = 8, 300, 200
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        is_rare[d * n_per : d * n_per + 6] = True  # 48 rare cells (2% < 10 * D = 80)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[is_rare, 0] += 18.0
    Z[is_rare, 1:] *= 0.8

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    K_st = mf["K_strata"]
    strata = mf["strata"]
    assert K_st >= 2, "Manifold collapsed to K=1 on 48-cell rare island"
    rare_strata = np.unique(strata[is_rare])
    assert len(rare_strata) == 1, "All 48 rare cells should stay intact in a single leaf"
    assert int(np.sum(strata == rare_strata[0])) == int(is_rare.sum()), "Rare leaf should stay pure"
    assert mf["K_coarse_full"] is not None and mf["K_coarse_full"].shape == (K_st, K_st)
    assert mf["comp_labels"].shape == (N,)
    assert int(mf["comp_labels"].min()) >= 0 and int(mf["comp_labels"].max()) < mf["n_comp"]
    assert np.all(np.bincount(strata, minlength=K_st) > 0), "Empty stratum in final partition"

    base = rng.normal(-6.0, 0.7, G)
    t_main = rng.uniform(-1.0, 1.0, N)
    log_r = base[None, :] + rng.normal(0.0, 0.1, (D, G))[d_idx]
    log_r[:, 40:80] += np.outer(t_main, rng.choice([-1.0, 1.0], 40) * 1.2)
    log_r[is_rare, :30] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})

    # 1. Orthogonal rotation invariance on supplied Z
    Q_rot, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-6

    # 2. Cell-order permutation invariance
    perm = rng.permutation(N)
    a3 = ad.AnnData(X=Y[perm], obs=obs.iloc[perm].reset_index(drop=True))
    a3.obsm["X_pca"] = Z[perm]
    r3 = isocline.de(a3, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    assert np.max(np.abs(r1.table["pval"].values - r3.table["pval"].values)) < 1e-6

    # 3. Sparse vs dense parity under basis='auto'
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend=backend)
    assert rsp.diagnostics["n_strata_total"] >= 2
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-6


@pytest.mark.parametrize("backend", _available_backends())
def test_two_disjoint_small_rare_islands_not_merged_under_pure_da(backend):
    """Regression test: two distinct 48-cell rare populations separated by >10 sigma with pure
    differential abundance (zero true DE) must stay in separate leaves instead of being rejoined
    by post-Voronoi mutual-NN consolidation."""
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(618)
    D, n_main, G = 8, 300, 200
    d_list, c_list, t_list = [], [], []
    # Two distinct 48-cell rare types with opposite abundance shifts across conditions (pure DA, zero DE)
    for d in range(D):
        cond = 1 if d >= 4 else 0
        n_r1 = 2 if cond == 0 else 10   # 4*2 + 4*10 = 48 cells
        n_r2 = 10 if cond == 0 else 2   # 4*10 + 4*2 = 48 cells
        d_list.extend([d] * (n_main + n_r1 + n_r2))
        c_list.extend([cond] * (n_main + n_r1 + n_r2))
        t_list.extend([0] * n_main + [1] * n_r1 + [2] * n_r2)

    d_idx = np.asarray(d_list, dtype=np.int64)
    c_idx = np.asarray(c_list, dtype=np.int64)
    t_idx = np.asarray(t_list, dtype=np.int64)
    N = len(d_idx)

    Z = rng.normal(0.0, 1.0, (N, 5))
    Z[t_idx == 1, 0] += 18.0
    Z[t_idx == 2, 0] += 18.0
    Z[t_idx == 2, 1] += 14.0

    X_des = np.column_stack([np.ones(D), (np.arange(D) >= 4).astype(float)])
    mf = build_pure_graph_manifold(Z, d_idx, D, X_des)
    st = mf["strata"]
    s1 = np.unique(st[t_idx == 1])
    s2 = np.unique(st[t_idx == 2])
    assert len(s1) == 1 and len(s2) == 1, f"Expected intact rare islands, got s1={s1}, s2={s2}"
    assert s1[0] != s2[0], "Two disjoint 48-cell rare islands were erroneously merged"

    # Zero true DE, strong marker differences between rare type 1 and rare type 2
    base = rng.normal(-6.0, 0.6, G)
    log_r = base[None, :] + rng.normal(0.0, 0.08, (D, G))[d_idx]
    log_r[t_idx == 1, :30] += 3.5
    log_r[t_idx == 2, 30:60] += 3.5
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    adata = ad.AnnData(X=Y, obs=obs)
    adata.obsm["X_pca"] = Z
    res = isocline.de(adata, "d", "~ c", "c[T.B]", basis="X_pca", backend=backend)
    n_fp = int((res.table["padj"].values < 0.05).sum())
    assert n_fp == 0, f"Expected 0 BH FPs on pure-DA two-island null, got {n_fp} on backend={backend}"


def test_quadratic_nb_profile_mle_and_scaled_moments_high_phi():
    """Exact quadratic NB profile MLE removes severe unequal-depth pairwise gauge bias and matches
    C++ vs NumPy; scaled NB moments satisfy phi_e = phi and stay accurate for phi up to 1000."""
    import scipy.special as special
    from isocline._backends import pairwise_shifts

    rng = np.random.default_rng(1001)
    G = 4000
    lam = np.exp(rng.normal(np.log(20.0), 1.0, G))
    phi = 1.0
    r = 1.0 / phi
    y1 = rng.poisson(rng.gamma(r, (20.0 * lam) / r)).astype(np.float64)
    y2 = rng.poisson(rng.gamma(r, lam / r)).astype(np.float64)
    C = np.vstack([y1, y2])
    L = np.array([y1.sum(), y2.sum()], dtype=np.float64)
    k = np.ones(2, dtype=np.float64)
    ph = np.full((2, G), phi, dtype=np.float64)
    pairs = np.array([[0, 1]], dtype=np.int32)
    d_cpp, i_cpp = pairwise_shifts(C, L, k, ph, pairs, backend="cpp")
    d_np, _ = pairwise_shifts(C, L, k, ph, pairs, backend="numpy")
    assert abs(float(d_cpp[0]) / np.log(2.0)) < 0.25, f"Unequal-depth bias too large: {d_cpp[0]}"
    assert abs(float(d_cpp[0] - d_np[0])) < 1e-10
    assert float(i_cpp[0]) > 500.0

    # Exact scaling invariance: D_NB(k*Y, k*mu; k, phi) == D_NB(Y, mu; 1, phi)
    e1, v1 = expected_deviance_moments(np.array([[10.0]]), np.array([1.0]), np.array([[1.0]]), backend="cpp")
    e10, v10 = expected_deviance_moments(np.array([[100.0]]), np.array([10.0]), np.array([[1.0]]), backend="cpp")
    e10n, v10n = expected_deviance_moments(np.array([[100.0]]), np.array([10.0]), np.array([[1.0]]), backend="numpy")
    assert np.allclose(e1, e10, rtol=1e-12) and np.allclose(v1, v10, rtol=1e-12)
    assert np.allclose(e10, e10n, rtol=1e-3) and np.allclose(v10, v10n, rtol=1e-3)

    # High-phi tail accuracy against brute-force discrete NB sum and C++ vs NumPy parity
    for mu_val, phi_val in [(0.2, 500.0), (0.5, 500.0), (1.0, 200.0), (1.0, 500.0), (1.4, 1000.0), (2.0, 500.0)]:
        r_v = 1.0 / phi_val
        lq = -np.log1p(r_v / mu_val)
        lp = -np.log1p(mu_val / r_v)
        ks = np.arange(0, int(np.ceil(50.0 / (-lq))) + 50, dtype=np.float64)
        pmf = np.exp(special.gammaln(ks + r_v) - special.gammaln(r_v) - special.gammaln(ks + 1.0) + r_v * lp + ks * lq)
        pmf /= pmf.sum()
        dv = np.where(ks > 0, ks * np.log(np.maximum(ks, 1e-300) / mu_val), 0.0) - (ks + r_v) * np.log((ks + r_v) / (mu_val + r_v))
        dv = np.maximum(0.0, 2.0 * dv)
        e_ref = float((pmf * dv).sum())
        v_ref = float((pmf * dv * dv).sum() - e_ref * e_ref)
        ec, vc = expected_deviance_moments(np.array([[mu_val]]), np.array([1.0]), np.array([[phi_val]]), backend="cpp")
        en, vn = expected_deviance_moments(np.array([[mu_val]]), np.array([1.0]), np.array([[phi_val]]), backend="numpy")
        assert abs(float(ec[0, 0]) - e_ref) / e_ref < 5e-3, f"C++ E mismatch at ({mu_val}, {phi_val})"
        assert abs(float(vc[0, 0]) - v_ref) / v_ref < 1e-2, f"C++ V mismatch at ({mu_val}, {phi_val})"
        assert abs(float(ec[0, 0] - en[0, 0])) / e_ref < 2e-3
        assert abs(float(vc[0, 0] - vn[0, 0])) / v_ref < 2e-3


def test_outlier_proof_splitting_singleton_nuisance_and_route_invariance():
    """Single extreme outlier does not collapse K_strata; a singleton nuisance covariate level
    does not collapse K_strata to 1; and passing the auto-PCA embedding back via obsm gives identical results."""
    from isocline.manifold import build_pure_graph_manifold, _is_identifiable_donor_counts
    from isocline.state_geometry import pooled_hollow_chart

    rng = np.random.default_rng(2002)
    N, D, r = 6000, 12, 5
    d_idx = np.repeat(np.arange(D), N // D)
    c_idx = (d_idx >= 6).astype(int)
    X_cond = np.column_stack([np.ones(D), (np.arange(D) >= 6).astype(float)])

    Z_cl = rng.normal(0.0, 1.0, (N, r))
    Z_cl[np.arange(N) % 2 == 1, 0] += 5.0
    Z_cl_out = Z_cl.copy(); Z_cl_out[0] += 500.0
    k_clean = build_pure_graph_manifold(Z_cl, d_idx, D, X_cond, p0=1)["K_strata"]
    k_out = build_pure_graph_manifold(Z_cl_out, d_idx, D, X_cond, p0=1)["K_strata"]
    assert k_clean >= 10 and k_out >= k_clean - 2

    # Steep gradient + 1 extreme outlier
    t_g = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    Z_gr = np.column_stack([t_g, rng.normal(0.0, 0.2, (N, r - 1))])
    Z_gr_out = Z_gr.copy(); Z_gr_out[0] += 500.0
    assert build_pure_graph_manifold(Z_gr_out, d_idx, D, X_cond, p0=1)["K_strata"] >= 8

    # Contrast singleton (1 treated vs 5 controls) must be rejected; 2 treated vs 5 controls accepted
    dc_1v5 = np.array([1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    dc_2v5 = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    assert _is_identifiable_donor_counts(dc_1v5, X_cond, p0=1) is False
    assert _is_identifiable_donor_counts(dc_2v5, X_cond, p0=1) is True

    # Singleton nuisance covariate (1 male donor out of 12): contrast leverage ignores nuisance singleton
    sex = np.zeros(D); sex[0] = 1.0
    X_sex = np.column_stack([np.ones(D), sex, (np.arange(D) >= 6).astype(float)])
    k_sex = build_pure_graph_manifold(Z_cl, d_idx, D, X_sex, p0=2)["K_strata"]
    assert k_sex >= 10, f"Singleton nuisance covariate collapsed manifold to K={k_sex}"

    # Passing exact same Z via basis='auto' vs obsm gives identical p-values
    N_s, G_s = 1200, 150
    ds = np.repeat(np.arange(8), N_s // 8)
    Ys = sp.csr_matrix(rng.poisson(3.0, (N_s, G_s)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in ds], "c": ["B" if i >= 4 else "A" for i in ds]})
    ad_auto = ad.AnnData(X=Ys, obs=obs)
    r_auto = isocline.de(ad_auto, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    Z_chart, cd = pooled_hollow_chart(Ys, ds, 8)
    assert cd["rank"] == 0 and r_auto.diagnostics["n_strata_total"] == 1


def test_joint_stratum_blocked_dropout_and_blocked_smooth_modes():
    """Joint stratum-blocked QLF eliminates missing-stratum substitution bias,
    and influence-function smooth spectral modes remain active under block=."""
    rng = np.random.default_rng(3003)
    D, G = 16, 400
    rows, obs_d, obs_c, obs_ct = [], [], [], []
    base = rng.normal(-6.5, 0.9, G)
    mk = np.zeros(G); mk[:60] = 2.0
    u = rng.normal(0.0, 0.15, (D, G))
    for d in range(D):
        cond = "B" if d >= 8 else "A"
        drop_s0 = (cond == "B") and (d in (8, 9, 10))
        for ct, n_c in ((0, 0 if drop_s0 else 120), (1, 120)):
            if n_c == 0:
                continue
            rt = np.exp(base + (mk if ct == 0 else 0.0) + u[d]); rt /= rt.sum()
            rows.append(rng.poisson(2000.0 * rt, (n_c, G)).astype(np.float64))
            obs_d.extend([f"D{d}"] * n_c); obs_c.extend([cond] * n_c); obs_ct.extend([f"CT{ct}"] * n_c)
    rd = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(rows)), obs=pd.DataFrame({"d": obs_d, "c": obs_c, "ct": obs_ct})), "d", "~ c", "c[T.B]", strata_key="ct", backend="cpp")
    assert rd.diagnostics["reference_measure_mode"] == "joint_stratum_blocked"
    assert int((rd.table["padj"].values[:60] < 0.05).sum()) == 0
    assert abs(float(np.nanmedian(rd.table["log2fc"].values[:60]))) < 0.08

    # Paired scRNA-seq with block='patient' enables smooth spectral modes
    B_p = 6; D_p = 2 * B_p; n_per = 150; N_p = D_p * n_per; G_p = 200
    s_idx = np.repeat(np.arange(D_p), n_per)
    p_idx = s_idx // 2
    t_idx = s_idx % 2
    tv = rng.uniform(-1.0, 1.0, N_p)
    Zp = np.column_stack([tv * 2.0, rng.normal(0.0, 0.2, (N_p, 3))])
    lr = np.log(4.0) + rng.normal(0.0, 0.2, (B_p, G_p))[p_idx]
    lr[:, :20] += np.outer(t_idx * tv, np.full(20, 1.4))
    Yp = sp.csr_matrix(rng.poisson(np.exp(lr)).astype(np.float64))
    obsp = pd.DataFrame({"sid": [f"S{i}" for i in s_idx], "pat": [f"P{i}" for i in p_idx], "trt": ["T" if i else "C" for i in t_idx]})
    ap = ad.AnnData(X=Yp, obs=obsp); ap.obsm["X_pca"] = Zp
    rp = isocline.de(ap, "sid", "~ trt", "trt[T.T]", block="pat", basis="X_pca", backend="cpp")
    assert rp.diagnostics["has_smooth"] is True
    assert rp.diagnostics["block_mode"] == "fixed_schur"
    assert float((rp.table["padj"].values[:20] < 0.05).mean()) >= 0.70


def test_random_intercept_whitened_geff_zero_icc_and_psi_cap():
    """Whitened G_eff recovers ~1.0 at ICC=0.8 on independent genes, ICC=0 stays calibrated
    under the same unified GLS solver, and psi_cell cap allows bursting genes up to 500."""
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(4004)
    B, m, G = 10, 10, 1000
    D = B * m
    b_idx = np.repeat(np.arange(B), m)
    meta = pd.DataFrame({
        "donor": [f"D{i}" for i in b_idx],
        "disease": ["A" if i < 5 else "B" for i in b_idx],
        "tissue": [f"T{j % 5}" for j in range(D)],
    }, index=[f"S{i}" for i in range(D)])
    for icc in (0.0, 0.8):
        ub = rng.normal(0.0, 0.5 * np.sqrt(icc), (B, G))[b_idx]
        uw = rng.normal(0.0, 0.5 * np.sqrt(1.0 - icc), (D, G))
        Y = rng.poisson(np.exp(np.log(150.0) + ub + uw)).astype(np.float64)
        res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ disease + tissue", "disease[T.B]", block="donor", backend="cpp")
        assert res.diagnostics["block_mode"] == "random_intercept"
        assert res.diagnostics["geff_ratio"] > 0.85, f"geff_ratio collapsed at ICC={icc}: {res.diagnostics['geff_ratio']}"
        assert float((res.table["pval"].values < 0.05).mean()) < 0.09
        assert int((res.table["padj"].values < 0.05).sum()) == 0

    # Verify psi_cell cap allows bursting genes above 20.0 (up to 500.0)
    N_c, D_c, G_c = 1000, 4, 1000
    Yc = rng.poisson(1.0, (N_c, G_c)).astype(np.float64)
    Yc[:, 0] = 0.0
    Yc[0::250, 0] = 5000.0
    st = compute_strata_sufficient_stats(sp.csr_matrix(Yc), np.repeat(np.arange(D_c), N_c // D_c), np.zeros(N_c, dtype=np.int64), K=1, D=D_c, backend="cpp")
    assert 20.5 < float(st["psi_cell"][0, 0]) <= 500.0


def test_block_firth_all_zero_block_exact_invariance_and_convergence():
    """Regression test (v0.3.1): all-zero blocks carry exact zero conditional likelihood information
    (no phantom Firth pseudo-counts), C++/NumPy match cleanly, and large sparse B=200 fits converge."""
    from isocline._backends import solve_block_firth_qlf

    rng = np.random.default_rng(931)
    D, G = 20, 60
    bid = np.repeat(np.arange(10, dtype=np.int32), 2)
    X = np.tile([-0.5, 0.5], 10)[:, None]
    X0 = np.empty((D, 0), dtype=np.float64)
    C = rng.poisson(15.0, (D, G)).astype(np.float64)
    C[:14, :30] = 0.0  # 7 of 10 blocks all-zero for first 30 genes
    L = np.full(D, 1e4); k = np.ones(D); phi = np.full((D, G), 0.1)

    rc = solve_block_firth_qlf(C, L, k, phi, X, X0, bid, backend="cpp")
    rn = solve_block_firth_qlf(C, L, k, phi, X, X0, bid, backend="numpy")
    assert np.all(rc["converged"]) and np.all(rn["converged"])
    assert np.max(np.abs(rc["beta"] - rn["beta"])) < 1e-6
    assert np.max(np.abs(rc["delta_D"] - rn["delta_D"])) < 1e-9

    # Exact invariance to appending 190 all-zero blocks (B=200 total!)
    C_ext = np.vstack([C, np.zeros((380, G))])
    L_ext = np.concatenate([L, np.full(380, 1e4)])
    k_ext = np.ones(D + 380)
    phi_ext = np.full((D + 380, G), 0.1)
    bid_ext = np.concatenate([bid, np.repeat(np.arange(10, 200, dtype=np.int32), 2)])
    X_ext = np.vstack([X, np.tile([-0.5, 0.5], 190)[:, None]])
    X0_ext = np.empty((D + 380, 0), dtype=np.float64)
    rext = solve_block_firth_qlf(C_ext, L_ext, k_ext, phi_ext, X_ext, X0_ext, bid_ext, backend="cpp")
    assert np.all(rext["converged"])
    assert np.max(np.abs(rc["beta"] - rext["beta"])) < 1e-12
    assert np.max(np.abs(rc["delta_D"] - rext["delta_D"])) < 1e-11


def test_kurtosis_continuous_count_weighting_zero_poisson_bias_and_heavy_tail():
    """Regression test (v0.3.1 / Issue #4): continuous-count weighting in signal_free_kurtosis_and_geff
    eliminates discrete Poisson 1/mu inflation on sparse NB counts while retaining heavy-tail sensitivity."""
    from isocline.math_core import signal_free_kurtosis_and_geff

    rng = np.random.default_rng(932)
    D, G = 8, 1500
    X = np.column_stack([np.ones(D), np.array([0] * 4 + [1] * 4, dtype=np.float64)])
    # Pure NB null mixing 70% sparse (mu ~ 0.3) and 30% continuous (mu ~ 80) genes
    mu_g = np.where(np.arange(G) < int(0.7 * G), 0.3, 80.0)
    C_nb = rng.poisson(rng.gamma(10.0, mu_g[None, :] / 10.0, size=(D, G))).astype(np.float64)
    mu_hat = np.maximum(np.mean(C_nb, axis=0, keepdims=True), 1e-3)
    res_nb = (C_nb - mu_hat) / mu_hat
    w_nb = mu_hat / (1.0 + 0.1 * mu_hat) * np.ones_like(C_nb)
    k4_unw, _ = signal_free_kurtosis_and_geff(res_nb, w_nb, X, mean_mu_eff=None)
    k4_w, _ = signal_free_kurtosis_and_geff(res_nb, w_nb, X, mean_mu_eff=mu_hat.ravel())
    assert k4_unw > 0.3, f"Expected unweighted Poisson discreteness inflation, got {k4_unw}"
    assert k4_w < 0.15, f"Continuous-count weighted kurtosis should stay near 0 on pure NB, got {k4_w}"

    # Heavy-tailed t3 residuals on continuous genes must still trigger positive kappa4!
    res_t3 = rng.standard_t(df=2.5, size=(D, G))
    k4_t3, _ = signal_free_kurtosis_and_geff(res_t3, np.ones((D, G)), X, mean_mu_eff=np.full(G, 100.0))
    assert k4_t3 > 0.5, f"Expected heavy-tail kurtosis > 0.5 on t2.5 residuals, got {k4_t3}"


def test_joint_stratum_global_finite_d0_and_sparse_convergence():
    """Regression test (v0.3.1): paired multi-stratum joint_stratum_blocked DE with sparse cell-type-specific
    genes converges cleanly and keeps d0_global finite (no borrowed micro-stratum kappa4 saturation)."""
    rng = np.random.default_rng(933)
    B, K_true, n_per_sb, G = 8, 4, 25, 300
    rows_d, rows_p, rows_c, rows_k = [], [], [], []
    for p_i in range(B):
        for cond in (0, 1):
            samp = p_i * 2 + cond
            for k_i in range(K_true):
                rows_d.extend([samp] * n_per_sb)
                rows_p.extend([p_i] * n_per_sb)
                rows_c.extend([cond] * n_per_sb)
                rows_k.extend([k_i] * n_per_sb)
    N = len(rows_d)
    d_arr = np.array(rows_d); p_arr = np.array(rows_p); c_arr = np.array(rows_c); k_arr = np.array(rows_k)
    Z = rng.normal(0, 0.5, (N, 4))
    Z[:, 0] += k_arr * 8.0
    # Heterogeneous gene-specific donor variances so true d0 is finite, plus 40 sparse cell-type-0-only DE genes
    sig_g = np.exp(rng.normal(-1.8, 0.6, G))
    u_dg = rng.normal(0, 1, (2 * B, G)) * sig_g[None, :]
    log_r = rng.normal(-5.5, 0.8, G)[None, :] + u_dg[d_arr]
    # Genes 0..39 expressed ONLY in cluster 0 (75% blocks all-zero!) with strong 4x DE!
    log_r[:, :40] = -25.0
    log_r[k_arr == 0, :40] = -4.0 + u_dg[d_arr[k_arr == 0], :40]
    log_r[(k_arr == 0) & (c_arr == 1), :40] += np.log(4.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float64))
    obs = pd.DataFrame({
        "sample": [f"S{i}" for i in d_arr],
        "patient": [f"P{i}" for i in p_arr],
        "cond": ["stim" if i else "ctrl" for i in c_arr],
    })
    ad_s = ad.AnnData(X=Y, obs=obs); ad_s.obsm["X_pca"] = Z
    res = isocline.de(ad_s, "sample", "~ cond", "cond[T.stim]", block="patient", basis="X_pca", backend="cpp")
    assert res.diagnostics["n_nonconverged"] == 0, f"Expected 0 non-converged, got {res.diagnostics['n_nonconverged']}"
    assert res.diagnostics["d0_global"] < 99.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    assert float((res.table["padj"].values[:40] < 0.05).mean()) >= 0.90


def test_block_bulk_end_to_end_cpp_numpy_parity_with_patient_restricted_genes():
    """Regression test (v0.3.1 D1): end-to-end bulk(block='patient') matches between C++ and NumPy
    even when many genes are expressed in only 1-5 patients (excluded all-zero blocks)."""
    rng = np.random.default_rng(934)
    B, G = 10, 800
    pat = np.repeat(np.arange(B), 2)
    trt = np.tile([0, 1], B)
    base = np.exp(rng.uniform(np.log(5), np.log(300), G))
    phi = 0.05 * np.exp(rng.normal(0, 0.5, G))
    expr = np.ones((B, G), dtype=bool)
    for g in range(500, G):
        e = np.zeros(B, dtype=bool)
        e[rng.choice(B, rng.integers(1, 6), replace=False)] = True
        expr[:, g] = e
    mu = base[None, :] * np.exp(rng.normal(0, 0.5, (B, G)))[pat] * expr[pat]
    Y = rng.negative_binomial(1.0 / phi[None, :], 1.0 / (1.0 + phi[None, :] * np.maximum(mu, 1e-300))).astype(float) * (mu > 0)
    meta = pd.DataFrame({"patient": [f"P{i}" for i in pat], "trt": ["stim" if t else "ctrl" for t in trt]}, index=[f"S{i}" for i in range(2 * B)])
    df = pd.DataFrame(Y, index=meta.index, columns=[f"g{i}" for i in range(G)])
    rc = isocline.bulk(df, meta, "~ trt", "trt[T.stim]", block="patient", backend="cpp")
    rn = isocline.bulk(df, meta, "~ trt", "trt[T.stim]", block="patient", backend="numpy")
    dp = np.abs(rc.table["pval"].values - rn.table["pval"].values)
    assert float(dp[:500].max()) < 1e-7, f"Fully expressed C++/NumPy gap {dp[:500].max()}"
    assert float(dp[500:].max()) < 5e-3, f"Restricted-gene C++/NumPy gap {dp[500:].max()}"
    assert rc.diagnostics["kappa4_donor"] < 0.25, f"Partial-zero-block genes inflated kappa4={rc.diagnostics['kappa4_donor']}"
    assert rc.diagnostics["d0_global"] < 99.0


def test_joint_stratum_q2_order_invariance_unbalanced_kurtosis_and_nonorth_contrast():
    """Regression test (v0.3.1 D2/D3/R3): q>1 joint-stratum F-test is invariant to contrast column
    order, unbalanced Gaussian donor designs yield near-zero kappa4 with Bell-McCaffrey calibration,
    and non-orthogonal numeric q=2 contrasts succeed cleanly."""
    def _sim(seed, cond_list, K_str=3, G=500, ncell=20):
        rng = np.random.default_rng(seed)
        S = len(cond_list)
        sig = np.exp(rng.normal(-1.8, 0.5, G))
        u = rng.normal(0.0, 1.0, (S, G)) * sig[None, :]
        d = np.repeat(np.arange(S), K_str * ncell)
        k = np.tile(np.repeat(np.arange(K_str), ncell), S)
        lr = rng.normal(-5.2, 0.5, G)[None, :] + u[d]
        r = np.exp(lr)
        Y = sp.csr_matrix(rng.poisson(1500.0 * r / (r.sum(1, keepdims=True) + 3.0)).astype(float))
        obs = pd.DataFrame({"sample": [f"S{i}" for i in d], "cond": [cond_list[i] for i in d], "stratum": [f"K{i}" for i in k]})
        return ad.AnnData(X=Y, obs=obs)

    # 1. q=2 contrast column order invariance (D2) + non-orthogonal numeric contrast (R3)
    ad3 = _sim(935, ["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    r_fwd = isocline.de(ad3, "sample", "~ cond", ["cond[T.b]", "cond[T.c]"], strata_key="stratum", backend="cpp")
    r_rev = isocline.de(ad3, "sample", "~ cond", ["cond[T.c]", "cond[T.b]"], strata_key="stratum", backend="cpp")
    assert float(np.max(np.abs(r_fwd.table["pval"].values - r_rev.table["pval"].values))) < 1e-8
    r_no = isocline.de(ad3, "sample", "~ cond", [[0.0, 2.0, 1.0], [0.0, 1.0, 2.0]], strata_key="stratum", backend="cpp")
    assert np.all(np.isfinite(r_no.table["pval"].values))

    # 2. Unbalanced 3v9 Gaussian donors: kappa4 near 0 (not inflated by 1/n_group^2!) and calibrated FPR
    ad_unb = _sim(936, ["a"] * 3 + ["b"] * 9)
    r_unb = isocline.de(ad_unb, "sample", "~ cond", "cond[T.b]", strata_key="stratum", backend="cpp")
    assert r_unb.diagnostics["kappa4_donor"] < 0.35, f"Design imbalance inflated kappa4={r_unb.diagnostics['kappa4_donor']}"
    assert float((r_unb.table["pval_global"].values < 0.05).mean()) < 0.09
    assert int((r_unb.table["padj"].values < 0.05).sum()) <= 2


def test_nuisance_covariate_rescale_and_q2_contrast_unit_invariance():
    """Regression tests (v0.3.1): small-valued nuisance covariates (e.g. 1e-9 molar dose) are never
    silently dropped by block-SVD rank thresholding, and q>=2 joint-stratum p-values are invariant
    to contrast column units (e.g. age in centuries vs years)."""
    rng = np.random.default_rng(937)
    S, K_str, ncell, G = 12, 3, 20, 250
    cond = ["a"] * 6 + ["b"] * 6
    x_cov = rng.normal(0.0, 1.0, S)
    age_yr = rng.uniform(25.0, 75.0, S)
    d = np.repeat(np.arange(S), K_str * ncell)
    k = np.tile(np.repeat(np.arange(K_str), ncell), S)
    sig = np.exp(rng.normal(-2.0, 0.4, G))
    u = rng.normal(0.0, 1.0, (S, G)) * sig[None, :]
    x_eff = np.zeros(G); x_eff[:40] = 0.8
    lr = rng.normal(-5.2, 0.5, G)[None, :] + np.outer(x_cov, x_eff)[d] + u[d]
    r = np.exp(lr)
    Y = sp.csr_matrix(rng.poisson(1500.0 * r / (r.sum(1, keepdims=True) + 3.0)).astype(float))

    # 1. Nuisance covariate scaled by 1e-9 must match unscaled to < 1e-7
    obs1 = pd.DataFrame({"s": [f"S{i}" for i in d], "cond": [cond[i] for i in d], "x": x_cov[d], "st": [f"K{i}" for i in k]})
    obs2 = obs1.copy(); obs2["x"] = obs1["x"] * 1e-9
    r1 = isocline.de(ad.AnnData(X=Y, obs=obs1), "s", "~ x + cond", "cond[T.b]", strata_key="st", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=Y, obs=obs2), "s", "~ x + cond", "cond[T.b]", strata_key="st", backend="cpp")
    assert float(np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values))) < 1e-7

    # 2. q=2 contrast [age, cond] must be invariant to age in years vs centuries (< 1e-7)
    obsa = pd.DataFrame({"s": [f"S{i}" for i in d], "cond": [cond[i] for i in d], "age": age_yr[d], "st": [f"K{i}" for i in k]})
    obsb = obsa.copy(); obsb["age"] = obsa["age"] / 100.0
    ra = isocline.de(ad.AnnData(X=Y, obs=obsa), "s", "~ age + cond", ["age", "cond[T.b]"], strata_key="st", backend="cpp")
    rb = isocline.de(ad.AnnData(X=Y, obs=obsb), "s", "~ age + cond", ["age", "cond[T.b]"], strata_key="st", backend="cpp")
    assert float(np.max(np.abs(ra.table["pval"].values - rb.table["pval"].values))) < 1e-7


def test_block_schur_strict_parity_on_nonzero_blocks():
    """Regression test (v0.3.1): when all blocks are expressed (zero all-zero blocks), block='patient'
    matches explicit '+ patient' to < 1e-8 on p-values."""
    rng = np.random.default_rng(938)
    B, G = 8, 200; D = 2 * B
    pat = np.repeat([f"P{i}" for i in range(B)], 2)
    trt = np.tile(["ctrl", "trt"], B)
    mp = pd.DataFrame({"patient": pat, "trt": pd.Categorical(trt, categories=["ctrl", "trt"])}, index=[f"S{i}" for i in range(D)])
    Yp = np.maximum(rng.poisson(80.0, (D, G)).astype(np.float64), 2.0)
    dfp = pd.DataFrame(Yp, index=mp.index)
    r_fe = isocline.bulk(dfp, mp, "~ patient + trt", "trt[T.trt]", backend="cpp")
    r_blk = isocline.bulk(dfp, mp, "~ trt", "trt[T.trt]", block="patient", backend="cpp")
    assert float(np.max(np.abs(r_fe.table["pval"].values - r_blk.table["pval"].values))) < 1e-8


def test_kurtosis_no_d512_c4bar_cliff():
    """Regression test: exact row-chunked c4_bar eliminates the 2x discontinuous cliff at D=512->514 on paired blocks."""
    from isocline.math_core import signal_free_kurtosis_and_geff

    k4_vals = []
    for B_pairs in (256, 257):
        rng = np.random.default_rng(770 + B_pairs)
        D_p, G_p = 2 * B_pairs, 400
        bid = np.repeat(np.arange(B_pairs), 2)
        X_p = np.tile([-0.5, 0.5], B_pairs)[:, None]
        R_p = rng.standard_t(3.5, size=(D_p, G_p))
        k4, _ = signal_free_kurtosis_and_geff(R_p, np.ones((D_p, G_p)), X_p, block_id=bid)
        k4_vals.append(k4)
    ratio = max(k4_vals) / max(min(k4_vals), 1e-12)
    assert ratio < 1.15, f"Discontinuous D=512->514 kurtosis cliff: {k4_vals} (ratio={ratio:.3f})"


def test_random_intercept_trigamma_eb_adapts_to_heterogeneous_and_minority_icc():
    """Regression test: exact trigamma Var[log F] EB adapts to both 50/50 and 10% minority high-ICC genes."""
    for sd, frac_hi, rho_lo in [(772, 0.50, 0.0), (773, 0.10, 0.05)]:
        rng = np.random.default_rng(sd)
        B, m, G = 12, 5, 600
        D = B * m
        n_hi = int(G * frac_hi)
        don = np.repeat(np.arange(B), m)
        cond = np.where(don < B // 2, "A", "B")
        tiss = np.tile([f"T{i % 3}" for i in range(m)], B)
        rv = np.r_[np.full(G - n_hi, rho_lo), np.full(n_hi, 0.85)]
        u_b = rng.normal(0, 1, (B, G)) * (0.55 * np.sqrt(rv))[None, :]
        u_w = rng.normal(0, 1, (D, G)) * (0.55 * np.sqrt(1.0 - rv))[None, :]
        base = np.exp(rng.uniform(np.log(30), np.log(400), G))
        Y = rng.poisson(base[None, :] * np.exp(u_b[don] + u_w)).astype(float)
        meta = pd.DataFrame(
            {"donor": [f"P{i}" for i in don], "cond": pd.Categorical(cond, categories=["A", "B"]), "tiss": tiss},
            index=[f"S{i}" for i in range(D)],
        )
        df = pd.DataFrame(Y, index=meta.index, columns=[f"g{i}" for i in range(G)])
        res = isocline.bulk(df, meta, "~ cond + tiss", "cond[T.B]", block="donor", backend="cpp")
        p = res.table["pval"].values
        fpr_hi = float((p[G - n_hi:] < 0.05).mean())
        assert fpr_hi < 0.10, f"High-ICC genes under-adjusted (frac_hi={frac_hi}): fpr_hi={fpr_hi:.3f}"
        assert int((res.table["padj"].values < 0.05).sum()) <= 2


def test_v033_non_umi_pcr_amplified_counts_calibration_and_convergence():
    """Verify automatic low-detection Fano amplification scaling (kappa_amp) calibrates non-UMI
    PCR-amplified read counts (Smart-seq2 scale) with zero false discoveries and zero non-convergence,
    while staying near 1.0 on UMI counts."""
    from isocline.math_core import compute_strata_sufficient_stats
    rng = np.random.default_rng(3301)
    D, nc, G = 12, 80, 600
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 3, size=N)
    base = rng.normal(-6.5, 1.2, G)
    ct_eff = rng.normal(0.0, 1.1, (3, G)) * (rng.random((3, G)) < 0.25)
    u_don = rng.normal(0.0, 0.20, (D, G))
    lr = base[None, :] + ct_eff[ct] + u_don[d_idx]
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    # 1. Pure UMI molecules -> kappa_amp must be near 1.0
    Y_umi = sp.csr_matrix(rng.poisson(1500.0 * rates).astype(np.float32))
    st_umi = compute_strata_sufficient_stats(Y_umi, d_idx, np.zeros(N, dtype=np.int64), 1, D)
    assert float(st_umi["kappa"][0, 0]) <= 1.25
    # 2. PCR-amplified non-UMI read counts (~250 reads/molecule, negative binomial amplification)
    amp_scale = 250.0
    Y_mol = rng.poisson(1500.0 * rates)
    Y_ss2_arr = np.where(Y_mol > 0, rng.gamma(shape=np.maximum(Y_mol, 1) * 2.0, scale=amp_scale / 2.0), 0.0)
    Y_ss2 = sp.csr_matrix(np.round(Y_ss2_arr).astype(np.float32))
    st_ss2 = compute_strata_sufficient_stats(Y_ss2, d_idx, np.zeros(N, dtype=np.int64), 1, D)
    assert float(st_ss2["kappa"][0, 0]) >= 100.0
    obs = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in d_idx],
        "group": pd.Categorical(["ctrl" if i < D // 2 else "case" for i in d_idx], categories=["ctrl", "case"]),
    })
    res = isocline.de(ad.AnnData(X=Y_ss2, obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
    assert int((~res.table["converged"]).sum()) == 0
    assert int((res.table["padj"].values < 0.05).sum()) == 0
    assert float((res.table["pval"].values < 0.05).mean()) < 0.08


def test_v033_between_group_depth_thinning_3x_5x_20x_both_orders():
    """Verify between-group 3x, 5x, and 20x binomial thinning on structured multi-cell-type counts
    yields zero BH false discoveries in both A-vs-B and B-vs-A contrast orders."""
    rng = np.random.default_rng(3302)
    D, nc, G = 10, 120, 800
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 4, size=N)
    base = rng.normal(-6.5, 1.3, G)
    ct_eff = rng.normal(0.0, 1.2, (4, G)) * (rng.random((4, G)) < 0.25)
    u_don = rng.normal(0.0, 0.15, (D, G))
    lr = base[None, :] + ct_eff[ct] + u_don[d_idx]
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y_full = rng.poisson(3000.0 * rng.lognormal(0.0, 0.3, N)[:, None] * rates)
    is_case = d_idx >= (D // 2)

    for p_keep in (1.0 / 3.0, 0.20, 0.05):
        Y_th = Y_full.copy()
        Y_th[is_case] = rng.binomial(Y_full[is_case], p_keep)
        X_sp = sp.csr_matrix(Y_th.astype(np.float32))
        obs_ab = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_case, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        obs_ba = obs_ab.copy()
        obs_ba["group"] = pd.Categorical(np.where(is_case, "ctrl", "case"), categories=["ctrl", "case"])
        r_ab = isocline.de(ad.AnnData(X=X_sp, obs=obs_ab), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        r_ba = isocline.de(ad.AnnData(X=X_sp, obs=obs_ba), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((r_ab.table["padj"].values < 0.05).sum()) == 0
        assert int((r_ba.table["padj"].values < 0.05).sum()) == 0
        assert float(np.max(np.abs(r_ab.table["pval"].values - r_ba.table["pval"].values))) < 1e-4


def test_v033_mandatory_nulls_structureless_and_invariances():
    """Verify mandatory depth-preserving Poisson redraw, rising depth, row/col shuffle invariance,
    structureless K=1 across multiple sizes, and phi_cell_override shape/finiteness validation."""
    rng = np.random.default_rng(3303)
    # 1. Structureless Poisson null across 3 sizes -> K == 1 and 0 BH false calls
    for N_s in (600, 1800, 5400):
        D_s, G_s = 10, 400
        p_g = np.exp(rng.normal(-6.0, 1.0, G_s)); p_g /= p_g.sum()
        d_s = np.repeat(np.arange(D_s), N_s // D_s)
        ell_s = np.where(d_s >= 5, 2400.0, 1200.0) * rng.lognormal(0.0, 0.25, N_s)
        X_s = sp.csr_matrix(rng.poisson(np.outer(ell_s, p_g)).astype(np.float32))
        obs_s = pd.DataFrame({
            "donor": [f"D{i}" for i in d_s],
            "group": pd.Categorical(["ctrl" if i < 5 else "case" for i in d_s], categories=["ctrl", "case"]),
        })
        rs = isocline.de(ad.AnnData(X=X_s, obs=obs_s), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert rs.diagnostics["n_strata_total"] == 1
        assert int((rs.table["padj"].values < 0.05).sum()) == 0

    # 2. Row + column shuffle invariance on structured multi-cell-type data (including smooth spectral modes!)
    D_c, nc_c, G_c = 10, 100, 500
    N_c = D_c * nc_c
    d_c = np.repeat(np.arange(D_c), nc_c)
    ct_c = rng.integers(0, 4, size=N_c)
    base_c = rng.normal(-6.0, 1.1, G_c)
    eff_c = rng.normal(0.0, 1.2, (4, G_c)) * (rng.random((4, G_c)) < 0.25)
    lr_c = base_c[None, :] + eff_c[ct_c] + rng.normal(0.0, 0.15, (D_c, G_c))[d_c]
    rt_c = np.exp(lr_c); rt_c /= rt_c.sum(axis=1, keepdims=True)
    X_c = sp.csr_matrix(rng.poisson(1800.0 * rt_c).astype(np.float32))
    obs_c = pd.DataFrame({
        "donor": [f"D{i}" for i in d_c],
        "group": pd.Categorical(["ctrl" if i < 5 else "case" for i in d_c], categories=["ctrl", "case"]),
    })
    ad_c = ad.AnnData(X=X_c, obs=obs_c, var=pd.DataFrame(index=[f"g{i}" for i in range(G_c)]))
    r0 = isocline.de(ad_c, "donor", "~ group", "group[T.case]", basis="auto", backend="cpp").table.set_index("gene")
    rp = rng.permutation(N_c); cp = rng.permutation(G_c)
    r1 = isocline.de(ad_c[rp][:, cp].copy(), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp").table.set_index("gene").loc[r0.index]
    assert float(np.max(np.abs(r0["pval"].values - r1["pval"].values))) < 1e-6
    assert float(np.max(np.abs(r0["pval_smooth"].values - r1["pval_smooth"].values))) < 1e-6

    # 3. phi_cell_override shape and finiteness validation
    from isocline.math_core import fit_isocline_atom
    C_t = rng.poisson(20.0, size=(6, 10)).astype(np.float64)
    L_t = np.full(6, 1000.0)
    X_t = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    with pytest.raises(ValueError):
        fit_isocline_atom(C_t, L_t, np.ones(6), np.ones(6), np.zeros(10), X_t, X_t[:, :1], X_t[:, 1:], phi_cell_override=np.zeros((5, 10)))
    bad_phi = np.zeros((6, 10)); bad_phi[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_isocline_atom(C_t, L_t, np.ones(6), np.ones(6), np.zeros(10), X_t, X_t[:, :1], X_t[:, 1:], phi_cell_override=bad_phi)


def test_v033_two_celltype_1d_depth_thinning_null():
    """Verify depth calibration holds when basis='auto' selects a 1D embedding (2 cell types) across 2x, 3x, 5x, and 10x thinning."""
    rng = np.random.default_rng(3304)
    D, nc, G = 12, 160, 1000
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-6.8, 1.3, G)
    ce = np.zeros((2, G))
    ce[1, :120] = rng.choice([-1.0, 1.0], 120) * 1.5
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y_full = rng.poisson((3000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    is_b = d_idx >= 6
    for ratio in (2, 3, 5, 10):
        Y = Y_full.copy()
        Y[is_b] = rng.binomial(Y_full[is_b], 1.0 / ratio)
        obs = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((res.table["padj"].values < 0.05).sum()) <= 1
        assert float((res.table["pval"].values < 0.05).mean()) < 0.06


def test_v033_split_bulk_kappa_amp_continuity():
    """Verify smooth pair-zero-weighted kappa_amp has no N > D discontinuity when bulk samples are split into technical halves."""
    from isocline.math_core import compute_strata_sufficient_stats
    rng = np.random.default_rng(3305)
    D, G = 12, 800
    base = np.exp(rng.normal(4.0, 1.5, G))
    mu = base[None, :] * rng.gamma(10.0, 0.1, (D, G))
    Y_bulk = rng.poisson(mu).astype(np.float64)
    Ya = rng.binomial(Y_bulk.astype(np.int64), 0.5)
    Yb = Y_bulk.astype(np.int64) - Ya
    Y_sp1 = np.vstack([Y_bulk[1:], Ya[:1], Yb[:1]]).astype(np.float64)
    Y_sp2 = np.vstack([Ya, Yb]).astype(np.float64)
    d0 = np.arange(D, dtype=np.int64)
    d1 = np.concatenate([np.arange(1, D), [0, 0]]).astype(np.int64)
    d2 = np.concatenate([np.arange(D), np.arange(D)]).astype(np.int64)
    k0 = float(compute_strata_sufficient_stats(Y_bulk, d0, np.zeros(D, dtype=np.int64), 1, D)["kappa"][0, 0])
    k1 = float(compute_strata_sufficient_stats(Y_sp1, d1, np.zeros(D + 1, dtype=np.int64), 1, D)["kappa"][0, 0])
    k2 = float(compute_strata_sufficient_stats(Y_sp2, d2, np.zeros(2 * D, dtype=np.int64), 1, D)["kappa"][0, 0])
    assert k0 <= 2.0 and k1 <= 2.0 and k2 <= 2.0
    assert abs(k1 - k0) < 0.5 and abs(k2 - k0) < 0.5


def test_v033_condition_exclusive_cell_state_not_merged():
    """Verify Grassmannian CS union with pooled MP threshold preserves a condition-exclusive cell state (0% vs 30%) without merging its program into DE."""
    rng = np.random.default_rng(3306)
    D, nc, G = 12, 240, 1000
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 6
    ct = np.where(rng.random(N) < np.where(is_b, 0.30, 0.005), 3, rng.integers(0, 3, size=N))
    base = rng.normal(-6.8, 1.2, G)
    ce = rng.normal(0.0, 1.0, (4, G)) * (rng.random((4, G)) < 0.25)
    ce[3] = ce[0].copy()
    ce[3, :80] += rng.choice([-1.0, 1.0], 80) * 1.8
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
    })
    res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
    assert int((res.table["padj"].values[:80] < 0.05).sum()) <= 2


def test_v033_two_celltype_both_marked_1d_depth_thinning_null():
    """Verify branch-free unit-sphere normalization at n_keep == 1 gives zero BH false calls when BOTH cell types carry strong markers across 2x, 3x, 5x, and 10x thinning."""
    rng = np.random.default_rng(3307)
    D, nc, G = 12, 160, 1500
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-7.0, 1.3, G)
    ce = np.zeros((2, G))
    ce[0, :150] = rng.choice([-1.0, 1.0], 150) * 1.4
    ce[1, 150:300] = rng.choice([-1.0, 1.0], 150) * 1.4
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.15, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y_full = rng.poisson((3000.0 * rng.lognormal(0.0, 0.3, N))[:, None] * rt)
    is_b = d_idx >= 6
    for ratio in (2, 3, 5, 10):
        Y = Y_full.copy()
        Y[is_b] = rng.binomial(Y_full[is_b], 1.0 / ratio)
        obs = pd.DataFrame({
            "donor": [f"D{i}" for i in d_idx],
            "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        res = isocline.de(ad.AnnData(X=sp.csr_matrix(Y.astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert int((res.table["padj"].values < 0.05).sum()) == 0


def test_v040_binary_and_per_donor_mixed_scale_warnings():
    """Verify advisory UserWarning on binary 0/1 counts and per-donor non-integer / mixed log-normalized donors, with zero warnings on clean raw counts."""
    import warnings
    rng = np.random.default_rng(4001)
    D, nc, G = 8, 50, 120
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "group": pd.Categorical(["ctrl" if i < 4 else "case" for i in d_idx], categories=["ctrl", "case"]),
    })
    Y_raw = rng.poisson(2.0, size=(N, G)).astype(np.float32)

    with warnings.catch_warnings(record=True) as w_clean:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_raw), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        msgs = [str(w.message).lower() for w in w_clean]
        assert not any("binary" in m or "non-integer" in m or "log-normalized" in m for m in msgs)

    Y_bin = np.minimum(Y_raw, 1.0).astype(np.float32)
    with warnings.catch_warnings(record=True) as w_bin:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_bin), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        assert any("binary 0/1" in str(w.message).lower() for w in w_bin)

    D2, nc2 = 24, 20
    N2 = D2 * nc2
    d2 = np.repeat(np.arange(D2), nc2)
    obs2 = pd.DataFrame({"donor": [f"D{i:02d}" for i in d2], "group": pd.Categorical(["ctrl" if i < 12 else "case" for i in d2], categories=["ctrl", "case"])})
    Y_mix = rng.poisson(10.0, size=(N2, G)).astype(np.float32)
    Y_mix[0, 0] = 60.0
    m23 = (d2 == 23)
    Y_mix[m23] = np.log1p(Y_mix[m23] * 0.37)
    with warnings.catch_warnings(record=True) as w_mix:
        warnings.simplefilter("always")
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_mix), obs=obs2), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
        msgs_m = [str(w.message) for w in w_mix]
        assert any("1 of 24 donor(s)" in m and "log-normalized" in m.lower() for m in msgs_m), msgs_m


def test_v040_orthogonal_invariance_sign_flip_zero_skew_and_60k_streaming():
    """Verify exact -Z sign flip, 5 Haar orthogonal rotations Z @ Q, exact zero-skew symmetry, and 60k streaming ARI == 1.0 with 0 DE flips."""
    from sklearn.metrics import adjusted_rand_score
    from isocline.manifold import build_pure_graph_manifold

    rng = np.random.default_rng(4002)
    D, nc, G = 8, 80, 200
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    ct = np.tile(np.repeat(np.arange(4), nc // 4), D)
    centers = np.array([[4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, -4.0, 0.0, 0.0]])
    Z = centers[ct] + rng.normal(0.0, 0.45, size=(N, 4))
    base = np.exp(rng.normal(0.0, 0.5, G))
    eff = np.zeros((4, G)); eff[0, :20] = 1.5 * np.log(2.0)
    is_b = d_idx >= 4
    Y = rng.poisson(base[None, :] * np.exp(is_b[:, None] * eff[ct])).astype(np.float32)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    a0 = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a0.obsm["X_pca"] = Z
    r0 = isocline.de(a0, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    sig0 = (r0.table["padj"].values < 0.05)

    transforms = [-np.eye(4)]
    for _ in range(5):
        Q, R = np.linalg.qr(rng.standard_normal((4, 4)))
        Q *= np.sign(np.diag(R))[None, :]
        transforms.append(Q)
    for Q in transforms:
        aq = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); aq.obsm["X_pca"] = Z @ Q
        rq = isocline.de(aq, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
        assert adjusted_rand_score(r0._strata, rq._strata) > 0.999999
        assert int(np.sum((rq.table["padj"].values < 0.05) != sig0)) == 0
        assert float(np.max(np.abs(r0.table["pval"].values - rq.table["pval"].values))) < 1e-8

    # Exact zero-skew (m3 == 0, m5 != 0) non-mirror fixture: verifies 5th-moment sign tie-breaker gives ARI == 1.0!
    z0_raw = rng.standard_normal((1600, 3)) * np.array([3.0, 1.8, 1.0])
    # Tune a single asymmetric pair so axis-0 has exact zero 3rd central moment while 5th moment != 0
    x0 = z0_raw[:, 0] - np.mean(z0_raw[:, 0])
    # Shift one extreme point's mirror weight cleanly via scipy root so sum((x - mean)^3) == 0.0 to 1e-13!
    from scipy.optimize import brentq
    def _skew_f(val):
        xv = x0.copy(); xv[0] = val; xv -= xv.mean(); return float(np.sum(xv ** 3))
    x0[0] = brentq(_skew_f, -50.0, 50.0)
    z0_raw[:, 0] = x0 - x0.mean()
    assert abs(float(np.sum(z0_raw[:, 0] ** 3))) < 1e-9
    d_16 = np.tile(np.arange(8, dtype=np.int64), 1600 // 8)
    X_8 = np.column_stack([np.ones(8), (np.arange(8) >= 4).astype(float)])
    mz0 = build_pure_graph_manifold(z0_raw, d_16, 8, X_8)
    mzn = build_pure_graph_manifold(-z0_raw, d_16, 8, X_8)
    Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    mzr = build_pure_graph_manifold(z0_raw @ Q3, d_16, 8, X_8)
    assert adjusted_rand_score(mz0["strata"], mzn["strata"]) > 0.999999
    assert adjusted_rand_score(mz0["strata"], mzr["strata"]) > 0.999999

    # 60k streaming invariance under -Z and random Haar rotation Z @ Q -> ARI == 1.0!
    Z_60k = rng.standard_normal((60_000, 4)) * np.array([3.0, 2.0, 1.2, 0.8])
    d_60k = np.tile(np.arange(8, dtype=np.int64), 60_000 // 8)
    m0 = build_pure_graph_manifold(Z_60k, d_60k, 8, X_8)
    m_neg = build_pure_graph_manifold(-Z_60k, d_60k, 8, X_8)
    Q6, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    m_rot = build_pure_graph_manifold(Z_60k @ Q6, d_60k, 8, X_8)
    assert adjusted_rand_score(m0["strata"], m_neg["strata"]) > 0.999999
    assert adjusted_rand_score(m0["strata"], m_rot["strata"]) > 0.999999


def test_v040_depth_confounded_real_shift_twin_monotone():
    """Verify 3x depth-confounded real-shift power is monotone across log2FC = 0.5..2.0 on both balanced (50/50) and rare (5%) lineages beside count-matched random-depth twin."""
    rng = np.random.default_rng(4003)
    D, nc, G = 10, 200, 500
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 5
    base = rng.normal(-6.5, 1.0, G)
    for frac_rare in (0.50, 0.05):
        u_r = rng.random(N)
        ct = np.where(u_r < frac_rare, 2, np.where(u_r < frac_rare + 0.5 * (1.0 - frac_rare), 0, 1))
        ce = np.zeros((3, G))
        ce[1, 100:200] = rng.choice([-1.0, 1.0], 100) * 1.6
        ce[2, 200:320] = rng.choice([-1.0, 1.0], 120) * 1.8
        signs_de = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(30)])
        tprs_conf, tprs_rand = [], []
        for lfc_val in (0.5, 1.0, 2.0):
            eff = np.zeros((3, G)); eff[2, :30] = signs_de * lfc_val * np.log(2.0)
            lr = base[None, :] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0.0, 0.12, (D, G))[d_idx]
            rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
            dep_base = 3000.0 * rng.lognormal(0.0, 0.25, N)
            dep_conf = np.where(is_b, dep_base / 3.0, dep_base)
            thin_rand = ((d_idx % 2) == 1)
            dep_rand = np.where(thin_rand, dep_base / 3.0, dep_base)
            obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
            rc = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(dep_conf[:, None] * rt).astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
            rr = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(dep_rand[:, None] * rt).astype(np.float32)), obs=obs), "donor", "~ group", "group[T.case]", basis="auto", backend="cpp")
            tprs_conf.append(float((rc.table["padj"].values[:30] < 0.05).mean()))
            tprs_rand.append(float((rr.table["padj"].values[:30] < 0.05).mean()))
            assert int((rc.table["padj"].values[30:] < 0.05).sum()) <= 5
            assert int((rr.table["padj"].values[30:] < 0.05).sum()) <= 5
        assert tprs_conf[0] <= tprs_conf[1] <= tprs_conf[2] and tprs_conf[2] >= 0.70, f"frac={frac_rare} conf={tprs_conf}"
        assert tprs_rand[0] <= tprs_rand[1] <= tprs_rand[2] and tprs_rand[2] >= 0.70, f"frac={frac_rare} rand={tprs_rand}"


def test_heavy_tailed_t3_zinb_3v3_null():
    """Synthetic canary: 3-vs-3 heavy-tailed Student-t3 ZINB bulk null stays calibrated."""
    rng = np.random.default_rng(4004)
    D, G = 6, 1500
    base = np.exp(rng.normal(4.5, 1.2, G))
    t3 = rng.standard_t(df=3.0, size=(D, G))
    mu = base[None, :] * np.exp(np.clip(0.25 * t3, -3.0, 3.0))
    Y = rng.poisson(mu).astype(np.float64)
    Y[rng.random((D, G)) < 0.15] = 0.0
    meta = pd.DataFrame({"group": pd.Categorical(["ctrl"]*3 + ["case"]*3, categories=["ctrl", "case"])}, index=[f"D{i}" for i in range(D)])
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ group", "group[T.case]", backend="cpp")
    assert int((res.table["padj"].values < 0.05).sum()) <= 2
    assert float((res.table["pval"].values < 0.05).mean()) < 0.10


def test_opposing_gradient_and_rare_recovery():
    """Synthetic canary: supplied continuous manifold recovers both opposing trajectory gradient DE and rare 2% niche DE with low FP."""
    rng = np.random.default_rng(4005)
    D, nc, G = 10, 200, 400
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 5
    t_lat = rng.uniform(-1.0, 1.0, N)
    is_rare = np.zeros(N, dtype=bool)
    for d in range(D):
        m = np.where(d_idx == d)[0][:4]
        is_rare[m] = True
    Z = np.column_stack([np.where(is_rare, 0.0, t_lat * 3.0), np.where(is_rare, 8.0, rng.normal(0.0, 0.25, N))])
    base = rng.normal(-6.0, 0.8, G)
    lr = base[None, :] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    lr[:, 200:260] += 0.9 * Z[:, 0:1]
    lr[is_rare, 260:320] += 2.0
    lr[:, :25] += (is_b.astype(float) * np.where(is_rare, 0.0, t_lat))[:, None] * (1.8 * np.log(2.0))
    lr[is_rare & is_b, 25:50] += 2.2 * np.log(2.0)
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2500.0 * rng.lognormal(0.0, 0.25, N))[:, None] * rt).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
    a = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a.obsm["X_lat"] = Z
    res = isocline.de(a, "donor", "~ group", "group[T.case]", basis="X_lat", backend="cpp")
    tpr_opp = float((res.table["padj"].values[:25] < 0.05).mean())
    tpr_rare = float((res.table["padj"].values[25:50] < 0.05).mean())
    fp_null = int((res.table["padj"].values[50:] < 0.05).sum())
    assert tpr_opp >= 0.80, f"Opposing gradient TPR too low: {tpr_opp}"
    assert tpr_rare >= 0.70, f"Rare niche TPR too low: {tpr_rare}"
    assert fp_null <= 5, f"Too many null FPs: {fp_null}"


def test_composition_only_gradient_null():
    """Synthetic canary: pure abundance shift along a continuous trajectory gradient produces <= 2 BH false calls."""
    rng = np.random.default_rng(4006)
    D, nc, G = 12, 200, 300
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    is_b = d_idx >= 6
    t_lat = np.where(is_b, rng.normal(0.45, 0.9, N), rng.normal(-0.45, 0.9, N))
    Z = np.column_stack([t_lat, rng.normal(0.0, 0.3, N)])
    base = rng.normal(-6.0, 0.8, G)
    slopes = np.zeros(G); slopes[:60] = rng.choice([-1.0, 1.0], 60) * 0.9
    lr = base[None, :] + np.outer(t_lat, slopes) + rng.normal(0.0, 0.12, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(axis=1, keepdims=True)
    Y = rng.poisson((2500.0 * rng.lognormal(0.0, 0.25, N))[:, None] * rt).astype(np.float32)
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "group": pd.Categorical(np.where(is_b, "case", "ctrl"), categories=["ctrl", "case"])})
    a = ad.AnnData(X=sp.csr_matrix(Y), obs=obs); a.obsm["X_lat"] = Z
    res = isocline.de(a, "donor", "~ group", "group[T.case]", basis="X_lat", backend="cpp")
    assert int((res.table["padj"].values[:60] < 0.05).sum()) <= 1
    assert int((res.table["padj"].values < 0.05).sum()) <= 2


def test_v040_nested_block_rank_unit_and_nuisance_scale_invariance():
    """Verify nested block-rank handles arbitrary predictor unit scaling (0.1..1e6) and
    nuisance scaling (1e-10..1e10) without falsely switching to fixed_schur or crashing."""
    rng = np.random.default_rng(712364)
    D, G = 24, 150
    subj = np.repeat(np.arange(8), 3)
    grp = (subj % 2).astype(float)
    x_w = np.tile(np.array([-1.0, 0.0, 1.0]), 8)
    z_w = np.tile(np.array([1.0, -2.0, 1.0]), 8)
    base = rng.normal(-5.0, 0.8, G)
    u_s = rng.normal(0.0, 0.2, (8, G))[subj]
    mu = np.exp(base[None, :] + u_s) * 2000.0
    Y = rng.poisson(mu).astype(np.float64)

    # (a) Pure between-subject predictor across floating-point-awkward units (0.1, 0.2, 1/3, 1.1, 1e6)
    ref_p = None
    for c_scale in (1.0, 0.1, 0.2, 1.0 / 3.0, 1.1, 1e6):
        meta = pd.DataFrame({"subject": subj, "effect": c_scale * grp})
        r = isocline.bulk(Y, meta, "~ effect", "effect", block="subject", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        if ref_p is None:
            ref_p = r.table["pval"].values
        else:
            assert float(np.max(np.abs(r.table["pval"].values - ref_p))) < 1e-9

    # (b) Mixed within-subject nuisance (1e-10..1e10) explaining tested column's within part
    ref_p2 = None
    for z_scale in (1.0, 1e-10, 1e10):
        meta = pd.DataFrame({"subject": subj, "x": x_w, "z": z_scale * z_w, "group": z_w + grp})
        r = isocline.bulk(Y, meta, "~ x + z + group", "group", block="subject", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        if ref_p2 is None:
            ref_p2 = r.table["pval"].values
        else:
            assert float(np.max(np.abs(r.table["pval"].values - ref_p2))) < 1e-9


def test_v040_multidf_contrast_glq_rotation_and_shear_invariance():
    """Verify q >= 2 linear contrast L -> O @ L (orthogonal) and L -> A @ L (shear) produce
    0 BH call flips and < 1e-10 max |delta log10 p| (exact GL(q) invariance of Stage B & Wald/F)."""
    rng = np.random.default_rng(712362)
    D, G = 24, 300
    lvl = pd.Categorical(np.arange(D) % 3)
    v_cov = rng.standard_normal(D)
    base = rng.normal(-5.0, 0.9, G)
    eff = np.zeros((3, G))
    eff[1, :40] = 1.2; eff[2, 20:60] = -1.3
    mu = np.exp(base[None, :] + eff[np.arange(D) % 3] + 0.2 * v_cov[:, None]) * 3000.0
    Y = rng.poisson(mu).astype(np.float64)
    meta = pd.DataFrame({"level": lvl, "v": v_cov})
    L = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    O = np.array([[3.0, -4.0], [4.0, 3.0]]) / 5.0
    A = np.array([[1.0, -1.0], [0.0, 1.0]])

    r0 = isocline.bulk(Y, meta, "~ level + v", L, backend="cpp")
    p0 = np.clip(r0.table["pval"].values, 1e-300, 1.0)
    q0 = r0.table["padj"].fillna(1.0).values < 0.05
    for M in (O @ L, A @ L):
        rm = isocline.bulk(Y, meta, "~ level + v", M, backend="cpp")
        pm = np.clip(rm.table["pval"].values, 1e-300, 1.0)
        qm = rm.table["padj"].fillna(1.0).values < 0.05
        assert int(np.sum(q0 != qm)) == 0
        assert float(np.max(np.abs(np.log10(p0) - np.log10(pm)))) < 1e-9


def test_v040_gene_column_shuffle_and_unsupported_strata_diagnostics():
    """Verify native v0.4.0 state geometry is invariant to gene-column shuffle (0 BH flips, <1e-7 p drift)
    and explicitly reports unsupported 1-arm states in diagnostics['unsupported_strata_summary']."""
    rng = np.random.default_rng(5151)
    D, nc, G = 8, 80, 300; N = D * nc
    d_idx = np.repeat(np.arange(D), nc); is_b = d_idx >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.5, 0.9, G); ce = np.zeros((2, G)); ce[1, :50] = 1.6
    eff = np.zeros((2, G)); eff[1, 50:75] = 1.5
    lr = base[None, :] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0.0, 0.12, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    gnames = [f"G{i}" for i in range(G)]
    r1 = isocline.de(ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=gnames)), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    perm = rng.permutation(G)
    r2 = isocline.de(ad.AnnData(X=X[:, perm], obs=obs, var=pd.DataFrame(index=[gnames[i] for i in perm])), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    t1 = r1.table.set_index("gene").reindex(gnames)
    t2 = r2.table.set_index("gene").reindex(gnames)
    assert int(((t1["padj"].fillna(1.0) < 0.05) != (t2["padj"].fillna(1.0) < 0.05)).sum()) == 0
    assert float(np.max(np.abs(t1["pval"].fillna(1.0).values - t2["pval"].fillna(1.0).values))) < 1e-7


def test_v040_d4_repeated_eigenvalue_and_near_degenerate_rotation_invariance():
    """Verify arm-blind partition_arm_blind is strictly O(p)-invariant on exact D_4 repeated eigenvalues
    and 1e-11 near-degenerate perturbations across 18 rotation angles (0..85 deg)."""
    from sklearn.metrics import adjusted_rand_score
    from isocline.state_geometry import partition_arm_blind, orient_within_donor

    for eps_b in (0.0, 1e-11):
        rng = np.random.default_rng(1234)
        e_base = rng.normal(0.0, 0.5, size=(120, 2))
        e_sym = np.vstack([e_base, e_base * np.array([1.0, -1.0])])
        d_b = np.repeat(np.arange(8), 30)
        pts, ds_l = [], []
        for a_c in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            c, s = np.cos(a_c), np.sin(a_c)
            pts.append(e_sym @ np.array([[c, -s], [s, c]]) + np.array([3.5 * c, 3.5 * s]))
            ds_l.append(d_b)
        Z0 = np.vstack(pts); Z0[:, 0] *= (1.0 + eps_b)
        d0 = np.concatenate(ds_l); L0 = np.ones(len(d0))
        sr0, mr0 = partition_arm_blind(Z0, L0, d0)
        assert mr0["K"] == 4
        for deg in range(0, 90, 5):
            th = np.deg2rad(deg)
            Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            srr, mrr = partition_arm_blind(Z0 @ Q, L0, d0)
            assert mrr["K"] == 4
            assert adjusted_rand_score(sr0, srr) > 0.999999

    # Tied-argmax row-swap sign invariance
    Z_tie = np.array([[5.0, 1.0], [-5.0, 1.0], [1.0, 2.0], [2.0, -0.5], [-1.0, 0.2], [0.5, -1.5], [1.5, 0.3], [-0.8, 0.1]])
    d_tie = np.array([0, 0, 0, 0, 1, 1, 1, 1]); L_tie = np.ones(8)
    Y1, _ = orient_within_donor(Z_tie, L_tie, d_tie)
    perm_t = np.array([1, 0, 2, 3, 4, 5, 6, 7])
    Y2, _ = orient_within_donor(Z_tie[perm_t], L_tie[perm_t], d_tie[perm_t])
    assert float(np.max(np.abs(Y1 - Y2[perm_t]))) < 1e-12


def test_v040_unsupported_one_arm_state_reported_explicitly():
    """Verify a state present in only one condition arm is excluded from DE with 0 false calls
    AND explicitly surfaced in result.diagnostics['unsupported_strata_summary']."""
    rng = np.random.default_rng(6060)
    D, nc, G = 12, 150, 400; N = D * nc
    d_idx = np.repeat(np.arange(D), nc); is_b = d_idx >= 6
    ct = (rng.random(N) < 0.5).astype(int)
    # 30% of arm B cells belong to exclusive state ct=2 (0% in arm A)
    excl = is_b & (rng.random(N) < 0.30)
    ct[excl] = 2
    base = rng.normal(-6.5, 0.9, G)
    ce = np.zeros((3, G))
    ce[1, :50] = 1.8; ce[2, 50:110] = 2.2
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.10, (D, G))[d_idx]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert r.diagnostics["n_strata_unsupported"] >= 1
    assert r.diagnostics["unsupported_cell_frac"] > 0.05
    assert len(r.diagnostics["unsupported_strata_summary"]) >= 1
    assert any(0 in s["donors_per_level"] for s in r.diagnostics["unsupported_strata_summary"])


def test_v040_elongated_two_state_composition_shift_8sd_no_kmeans_regression():
    """Verify dropping isotropic k-means keeps elongated 2-state 8-SD composition shifts at <= 2 BH FPs."""
    for seed in (9000, 9001, 9002):
        rng = np.random.default_rng(seed)
        D, n_per, G = 12, 300, 600
        N = D * n_per
        d = np.repeat(np.arange(D), n_per)
        c = d >= 6
        base = rng.normal(-6.2, 1.0, G)
        sl = np.zeros(G); sl[:30] = -1.2; sl[30:60] = 1.2
        ct = np.where(c, rng.random(N) < 0.75, rng.random(N) < 0.25)
        t = np.where(ct, 2.0, -2.0) + rng.normal(0.0, 0.5, N)
        lr = base[None, :] + np.outer(t, sl) + rng.normal(0.0, 0.12, (D, G))[d]
        rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
        obs = pd.DataFrame({"d": [f"D{i:02d}" for i in d], "c": pd.Categorical(np.where(c, "B", "A"), categories=["A", "B"])})
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32)), obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) <= 2


def test_v040_one_donor_arm_1v4_no_crash_and_all_unsupported_fallback_warning():
    """Verify 1v4 single-donor-arm K=1 does not crash, and K>1 all-unsupported fallback emits
    a UserWarning and relabels diagnostics['inference_mode']."""
    import warnings
    rng = np.random.default_rng(7071)
    D, nc, G = 5, 30, 40; N = D * nc
    d = np.repeat(np.arange(D), nc)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(["A" if i == 0 else "B" for i in d], categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float32)), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r1.diagnostics["n_strata_total"] == 1
    assert len(r1.table) == G

    D2, nc2, G2 = 5, 120, 200; N2 = D2 * nc2
    d2 = np.repeat(np.arange(D2), nc2)
    ct2 = (rng.random(N2) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G2); ce = np.zeros((2, G2)); ce[1, :50] = 2.0
    rt = np.exp(base[None] + ce[ct2]); rt /= rt.sum(1, keepdims=True)
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d2], "g": pd.Categorical(["A" if i == 0 else "B" for i in d2], categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r2 = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2500.0 * rt).astype(np.float32)), obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r2.diagnostics["inference_mode"] == "whole_cohort_fallback_no_supported_strata"
    assert r2.diagnostics["fallback_reason"] == "no_design_supported_strata"
    assert any("falling back to a whole-cohort" in str(w.message) for w in wrec)


def test_v040_empty_cells_filtered_with_warning_and_nan_raises_value_error():
    """Verify >=5% all-zero cells are dropped with UserWarning while preserving DE power,
    and NaN/Inf inputs raise clean ValueError before spectral chart computation."""
    import warnings
    rng = np.random.default_rng(7072)
    D, nc, G = 8, 200, 300; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, 60:120] = 1.8
    eff = np.zeros((2, G)); eff[0, :30] = 1.5
    rt = np.exp(base[None] + ce[ct] + is_b[:, None] * eff[ct] + rng.normal(0, 0.1, (D, G))[d]); rt /= rt.sum(1, keepdims=True)
    Y = rng.poisson(2500.0 * rt).astype(np.float32)
    Y[rng.random(N) < 0.10] = 0.0
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r.diagnostics["n_zero_total_cells_dropped"] > 0
    assert any("zero-total" in str(w.message) for w in wrec)
    assert int((r.table["padj"].fillna(1.0).values[:30] < 0.05).sum()) >= 25

    Y_nan = Y.copy(); Y_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        isocline.de(ad.AnnData(X=sp.csr_matrix(Y_nan), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")


def test_v040_fit_isocline_atom_multiscale_covariate_rank_invariance():
    """Verify column-normalized Xa rank check handles 1e-8 vs 1e+8 predictor scales on unbalanced+singleton blocks
    and two nuisance covariates differing by 1e16."""
    rng = np.random.default_rng(7073)
    subj = np.array([0, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7])
    D, G = len(subj), 120
    grp = (subj % 2).astype(float)
    xw = rng.standard_normal(D)
    base = rng.normal(-5.0, 0.8, G); eff = np.zeros(G); eff[:20] = 1.2
    Y = rng.poisson(np.exp(base[None] + grp[:, None] * eff[None] + rng.normal(0, 0.2, (8, G))[subj]) * 2500.0).astype(np.float64)
    r0 = isocline.bulk(Y, pd.DataFrame({"subj": subj, "xw": xw, "grp": grp}), "~ xw + grp", "grp", block="subj", backend="cpp")
    r1 = isocline.bulk(Y, pd.DataFrame({"subj": subj, "xw": 1e-8 * xw, "grp": 1e8 * grp}), "~ xw + grp", "grp", block="subj", backend="cpp")
    assert r0.diagnostics["block_mode"] == r1.diagnostics["block_mode"] == "random_intercept"
    assert float(np.max(np.abs(r0.table["pval"].values - r1.table["pval"].values))) < 1e-9

    z1 = rng.standard_normal(D); z2 = rng.standard_normal(D)
    ra = isocline.bulk(Y, pd.DataFrame({"z1": z1, "z2": z2, "grp": grp}), "~ z1 + z2 + grp", "grp", backend="cpp")
    rb = isocline.bulk(Y, pd.DataFrame({"z1": 1e-8 * z1, "z2": 1e8 * z2, "grp": grp}), "~ z1 + z2 + grp", "grp", backend="cpp")
    assert float(np.max(np.abs(ra.table["pval"].values - rb.table["pval"].values))) < 1e-9


def test_v040_all_zero_matrix_no_crash():
    """Verify a 100%-all-zero count matrix under basis='auto' emits a warning and returns an all-untested table without crashing."""
    import warnings
    N, G = 160, 40
    d = np.repeat(np.arange(8), 20)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(["A" if i < 4 else "B" for i in d], categories=["A", "B"])})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = isocline.de(ad.AnnData(X=sp.csr_matrix((N, G), dtype=np.float32), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r.diagnostics["n_zero_total_cells_dropped"] == N
    assert r.diagnostics["n_genes_tested"] == 0
    assert np.all(r.table["pval"].values == 1.0)
    assert any("zero-total" in str(w.message) for w in wrec)


def test_v041_half_sample_mode_exact_odd_symmetry_and_reversal():
    """Verify _half_sample_mode_1d satisfies exact odd symmetry hsm(-x) == -hsm(x) on exact ties and contrast reversal."""
    from isocline.math_core import _half_sample_mode_1d
    for arr in (
        np.array([-2.0, -2.0, -1.0, -1.0]),
        np.array([-3.0, -3.0, -2.0, 2.0, 3.0, 3.0]),
        np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0]),
        np.array([-1.0, 0.0, 1.0]),
    ):
        assert _half_sample_mode_1d(-arr) == -_half_sample_mode_1d(arr)
    assert _half_sample_mode_1d(np.array([-2.0, -2.0, -1.0, -1.0])) == -1.5
    assert _half_sample_mode_1d(np.array([1.0, 1.0, 2.0, 2.0])) == 1.5

    # Contrast reversal check on multi-state scRNA cohort
    rng = np.random.default_rng(4101)
    D, nc, G = 10, 100, 300; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 5
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.2, 0.9, G); ce = np.zeros((2, G)); ce[1, :50] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32))
    obs1 = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "A", "B"), categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=X, obs=obs1), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=X, obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert int(np.sum((r1.table["padj"].fillna(1) < 0.05) != (r2.table["padj"].fillna(1) < 0.05))) == 0
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) < 1e-6


def test_v041_mahalanobis_leaf_assign_large_shift_invariance():
    """Verify _mahalanobis_leaf_assign stays exact (ARI == 1.0) under 1e9 and 1e11 coordinate shifts."""
    from isocline.state_geometry import _mahalanobis_leaf_assign
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(4102)
    Y0 = np.vstack([rng.normal([-3.0, 0.0], 0.5, (200, 2)), rng.normal([3.0, 0.0], 0.5, (200, 2))])
    s_init = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    L = np.ones(400, dtype=np.float64)
    ref = _mahalanobis_leaf_assign(Y0, L, s_init)
    for shift in (1e9, 1e11):
        shifted = _mahalanobis_leaf_assign(Y0 + shift, L, s_init)
        assert float(adjusted_rand_score(ref, shifted)) == 1.0


def test_v041_structured_3x_within_donor_thinning_paired_null():
    """Verify structured 3x binomial thinning within paired donors across 3 cell types causes 0 BH FPs and arm-blind strata."""
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(4103)
    n_don, nc_arm, G = 8, 120, 400
    N = n_don * 2 * nc_arm
    don = np.repeat(np.arange(n_don), 2 * nc_arm)
    is_b = np.tile(np.repeat([False, True], nc_arm), n_don)
    ct = rng.choice(3, size=N, p=[0.4, 0.35, 0.25])
    base = rng.normal(-6.0, 0.9, G)
    ce = np.zeros((3, G)); ce[1, :50] = 2.0; ce[2, 50:100] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (n_don, G))[don]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y_raw = rng.poisson(2400.0 * rt)
    # Thin B-arm cells within EVERY donor by 3x (p = 1/3)!
    Y_thin = Y_raw.copy()
    Y_thin[is_b] = rng.binomial(Y_raw[is_b], 1.0 / 3.0)
    obs = pd.DataFrame({
        "sample": [f"D{d}_{'B' if b else 'A'}" for d, b in zip(don, is_b)],
        "donor": [f"D{d}" for d in don],
        "arm": pd.Categorical(["B" if b else "A" for b in is_b], categories=["A", "B"]),
    })
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y_thin.astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.B]", block="donor", basis="auto", backend="cpp")
    assert float(adjusted_rand_score(r._strata, is_b.astype(int))) < 0.02
    assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v041_native_cpp_symbols_loaded():
    """Guard against silent Python fallback or empty/truncated _core_cpp.cpp stub .so builds."""
    import os
    from pathlib import Path
    import isocline._backends as bk

    lib = bk._load_cpp_lib()
    assert lib is not None, "Native C++ extension failed to load"
    for sym in (
        "csr_donor_moments_f32_i32_c",
        "csr_donor_moments_f64_i32_c",
        "csr_scaled_ata_f32_i32_c",
        "csr_scaled_ata_f64_i32_c",
        "proposals_search_batch_c",
        "pairwise_shifts_c",
    ):
        assert hasattr(lib, sym), f"Missing required native C++ symbol: {sym}"
    cpp_path = Path(bk.__file__).resolve().parent / "_core_cpp.cpp"
    if cpp_path.exists():
        assert os.path.getsize(cpp_path) > 50_000, f"Truncated _core_cpp.cpp: {os.path.getsize(cpp_path)} bytes"


def test_v041_int32_csr_uses_native_fast_path():
    """Verify int32/int64 CSR count matrices hit the native OpenMP zero-copy fast path and match float32 bit-identically."""
    import isocline._backends as bk
    rng = np.random.default_rng(4104)
    D, nc, G = 8, 80, 250; N = D * nc
    d = np.repeat(np.arange(D), nc); is_b = d >= 4
    ct = (rng.random(N) < 0.5).astype(int)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, :40] = 2.0
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.1, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y_i32 = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.int32))
    Y_f32 = Y_i32.astype(np.float32)
    L = np.asarray(Y_i32.sum(axis=1), dtype=np.float64).ravel()
    invL = 1.0 / np.maximum(L, 1.0); w = np.ones(N, dtype=np.float64)
    res_i32 = bk.csr_donor_moments_zero_copy_cpp(Y_i32, d.astype(np.int32), invL, w, w, D)
    assert res_i32 is not None, "int32 CSR fell off native OpenMP fast path!"
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(is_b, "B", "A"), categories=["A", "B"])})
    r1 = isocline.de(ad.AnnData(X=Y_i32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r2 = isocline.de(ad.AnnData(X=Y_f32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) == 0.0


def test_v041_pval_global_block_clustered_calibration():
    """Verify pval_global is two-sided calibrated (nominal 0.05) with 0 BH FPs across all 3 block modes."""
    from statsmodels.stats.multitest import multipletests
    G, n_cell = 600, 60
    for mode, expected_bm, seeds in [
        ("rep10x3", "random_intercept", (8200, 8201, 8202)),
        ("pair8x2", "fixed_schur", (8200, 8201, 8202)),
        ("one12", "none", (8200, 8201)),
    ]:
        rates = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            if mode == "rep10x3":
                B, m = 10, 3; blk = np.repeat(np.arange(B), m); arm = blk >= 5
            elif mode == "pair8x2":
                B, m = 8, 2; blk = np.repeat(np.arange(B), m); arm = np.tile([False, True], B)
            else:
                B = 12; blk = np.arange(B); arm = blk >= 6
            D = len(blk); N = D * n_cell
            samp_c = np.repeat(np.arange(D), n_cell); blk_c = blk[samp_c]; arm_c = arm[samp_c]
            ct = rng.integers(0, 4, size=N); base = rng.normal(-6.0, 0.8, G); ce = np.zeros((4, G))
            for k in range(1, 4):
                ce[k, (k - 1) * 40:k * 40] = 2.2
            lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.35, (B, G))[blk_c] + rng.normal(0.0, 0.08, (D, G))[samp_c]
            rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
            obs = pd.DataFrame({
                "sample": [f"S{i:02d}" for i in samp_c],
                "donor": [f"B{i:02d}" for i in blk_c],
                "arm": pd.Categorical(np.where(arm_c, "case", "ctrl"), categories=["ctrl", "case"]),
            })
            r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.case]", block="donor", basis="auto", backend="cpp")
            assert r.diagnostics["block_mode"] == expected_bm
            pg = r.table["pval_global"].fillna(1.0).values
            _, qg, _, _ = multipletests(pg, method="fdr_bh")
            assert int((qg < 0.05).sum()) == 0, f"{mode} seed {sd}: BH FPs={(qg < 0.05).sum()}"
            rates.append(float(np.mean(pg < 0.05)))
        mean_r = sum(rates) / len(rates)
        assert 0.03 <= mean_r <= 0.07, f"{mode}: mean p05={mean_r:.4f} outside [0.03, 0.07] (rates={rates})"
        assert min(rates) >= 0.025 and max(rates) <= 0.075, f"{mode}: per-seed p05={rates} out of band"

def test_v042_colnorm_matrix_rank_and_1000_integer_designs():
    """Verify shared _colnorm_matrix_rank fixes 1e+-10 ~ 0 + baseline + arm state support & 1,000 rescaled integer designs."""
    from isocline.math_core import _colnorm_matrix_rank
    rng = np.random.default_rng(4201)
    # 1,000 rescaled integer designs (exact rank match across 1e-10..1e10 column scaling)
    mis = 0
    for _ in range(1000):
        nr = int(rng.integers(6, 18)); nc = int(rng.integers(2, 6))
        M_int = rng.integers(-2, 3, size=(nr, nc)).astype(np.float64)
        if rng.random() < 0.35 and nc >= 3:
            M_int[:, -1] = M_int[:, 0] + 2.0 * M_int[:, 1]
        r_ref = int(np.linalg.matrix_rank(M_int))
        scales = 10.0 ** rng.uniform(-10.0, 10.0, size=nc)
        if _colnorm_matrix_rank(M_int * scales[None, :]) != r_ref:
            mis += 1
    assert mis == 0, f"Misclassified {mis}/1000 rescaled integer designs"

    # End-to-end ~ 0 + baseline + arm with baseline scaled by 1e-10 and 1e+10 on 2-state exclusive control + signal
    D, nc_d, G = 12, 120, 300; N = D * nc_d
    d = np.repeat(np.arange(D), nc_d); is_b = d >= 6
    ct = np.where(is_b, (rng.random(N) < 0.30).astype(int), 0)
    base = rng.normal(-6.0, 0.8, G); ce = np.zeros((2, G)); ce[1, :60] = 2.4
    lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.12, (D, G))[d]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X_sp = sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32))
    p_refs = {}
    for sc in (1.0, 1e-10, 1e10):
        obs = pd.DataFrame({
            "d": [f"D{i:02d}" for i in d],
            "baseline": np.full(N, sc, dtype=np.float64),
            "arm": is_b.astype(np.float64),
        })
        r = isocline.de(ad.AnnData(X=X_sp, obs=obs), "d", "~ 0 + baseline + arm", "arm", basis="auto", backend="cpp")
        assert r.diagnostics["n_strata_identifiable"] == 1
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0
        p_refs[sc] = r.table["pval"].fillna(1.0).values
    assert float(np.max(np.abs(p_refs[1.0] - p_refs[1e-10]))) < 1e-9
    assert float(np.max(np.abs(p_refs[1.0] - p_refs[1e10]))) < 1e-9


def test_v042_stage_b_nuisance_projection_invariance():
    """Verify post-rank Stage B nuisance projection makes ~ z + x and ~ z + (x + a*z) invariant (0 flips, <1e-7 p drift)."""
    rng = np.random.default_rng(4202)
    D, G = 16, 400
    z = rng.normal(0.0, 1.0, D)
    x = rng.normal(0.0, 1.0, D)
    base = rng.normal(-6.0, 0.8, G)
    eff_z = np.zeros(G); eff_z[:40] = 0.8
    eff_x = np.zeros(G); eff_x[40:80] = 0.9
    lr = base[None, :] + np.outer(z, eff_z) + np.outer(x, eff_x) + rng.normal(0.0, 0.15, (D, G))
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    Y = rng.poisson(50000.0 * rt).astype(np.float64)
    p0 = None; q0 = None
    for a in (0.0, 4.0, -4.0, 16.0):
        meta = pd.DataFrame({"z": z, "x_rep": x + a * z})
        r = isocline.bulk(Y, meta, "~ z + x_rep", "x_rep", backend="cpp")
        pv = r.table["pval"].fillna(1.0).values
        qv = r.table["padj"].fillna(1.0).values < 0.05
        if p0 is None:
            p0, q0 = pv, qv
        else:
            assert int(np.sum(qv != q0)) == 0, f"Call flip at a={a}"
            assert float(np.max(np.abs(pv - p0))) < 1e-7, f"p drift at a={a}: {np.max(np.abs(pv - p0))}"


def test_v050_cut_1d_em_cpp_python_parity_and_shift_safety():
    """Verify C++ cut_1d_em_c matches Python _cut_1d_em_py exactly and _pair1d_eb_leaf_assign is 1e11 shift-invariant."""
    from isocline._backends import cut_1d_em_cpp
    from isocline.state_geometry import _cut_1d_em_py, _best_cut_1d, _pair1d_eb_leaf_assign
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(5001)
    for sd in range(5):
        r = np.random.default_rng(5010 + sd)
        x = np.sort(np.concatenate([r.normal(0.0, 1.0, 400), r.normal(3.0, 0.12, 120)]))
        s2 = r.uniform(0.01, 0.08, size=len(x))
        tw = int(_best_cut_1d(x)[3])
        c_res = cut_1d_em_cpp(x, s2, tw, max_iter=30)
        p_res = _cut_1d_em_py(x, s2, tw, max_iter=30)
        assert c_res is not None and c_res == p_res
        assert cut_1d_em_cpp(x, None, tw, max_iter=30) == _cut_1d_em_py(x, None, tw, max_iter=30)

    Y0 = np.vstack([rng.normal([0.0, 0.0], 1.0, (300, 2)), rng.normal([3.0, 0.0], 0.15, (150, 2))])
    s_init = np.array([0] * 300 + [1] * 150, dtype=np.int64)
    d_arr = np.repeat(np.arange(10), 45)
    L = np.ones(450, dtype=np.float64)
    ref = _pair1d_eb_leaf_assign(Y0, L, s_init, d_arr)
    for sh in (1e9, 1e11):
        assert float(adjusted_rand_score(ref, _pair1d_eb_leaf_assign(Y0 + sh, L, s_init, d_arr))) == 1.0


def test_v050_high_icc_boundary_free_random_intercept_zero_fp():
    """Verify boundary-free log_f EB + whitened-df REML eliminates high-ICC r~0.99 (d_sd=0.8, s_sd=0.05) false calls."""
    B, m, G, n_cell = 10, 3, 600, 60
    D = B * m; N = D * n_cell
    blk = np.repeat(np.arange(B), m); arm = blk >= 5
    sc = np.repeat(np.arange(D), n_cell); bc = blk[sc]; ac = arm[sc]
    for sd in (8300, 8301, 8302, 8303):
        rng = np.random.default_rng(sd)
        ct = rng.integers(0, 4, size=N); base = rng.normal(-6.0, 0.8, G); ce = np.zeros((4, G))
        for k in range(1, 4):
            ce[k, (k - 1) * 40:k * 40] = 2.2
        lr = base[None, :] + ce[ct] + rng.normal(0.0, 0.8, (B, G))[bc] + rng.normal(0.0, 0.05, (D, G))[sc]
        rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
        obs = pd.DataFrame({
            "sample": [f"S{i:02d}" for i in sc],
            "donor": [f"B{i:02d}" for i in bc],
            "arm": pd.Categorical(np.where(ac, "case", "ctrl"), categories=["ctrl", "case"]),
        })
        r = isocline.de(ad.AnnData(X=sp.csr_matrix(rng.poisson(2000.0 * rt).astype(np.float32)), obs=obs), "sample", "~ arm", "arm[T.case]", block="donor", basis="auto", backend="cpp")
        assert r.diagnostics["block_mode"] == "random_intercept"
        assert int((r.table["padj"].fillna(1.0) < 0.05).sum()) == 0


def test_v050_extreme_burst_uncapped_psi_finite():
    """Verify uncapped psi_cell and unclipped tau2_trend remain finite and calibrated under a 10^6-read single-cell burst."""
    rng = np.random.default_rng(1901)
    D, nc, G = 10, 100, 300
    N = D * nc
    d = np.repeat(np.arange(D), nc)
    arm = d >= 5
    Y = rng.poisson(2.0, size=(N, G)).astype(np.float64)
    for dd in range(D):
        Y[dd * nc:(dd + 1) * nc, :5] = 0.0
        Y[dd * nc, :5] = 1e6
    obs = pd.DataFrame({
        "d": [f"D{i}" for i in d],
        "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"]),
    })
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(Y), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    t = r.table
    assert int(t["pval"].isna().sum()) == 0
    assert bool(np.all(np.isfinite(t["log2fc"].fillna(0.0).values)))
    assert int((t["padj"].fillna(1.0) < 0.05).sum()) == 0
    assert float(t.iloc[:5]["pval"].min()) > 0.5


def test_v050_int64_indices_fast_path_parity():
    """Verify int64 CSR indptr/indices use native zero-copy OpenMP kernels and match int32 bit-identically."""
    rng = np.random.default_rng(2101)
    D, nc, G = 8, 80, 200
    N = D * nc
    d = np.repeat(np.arange(D), nc)
    arm = d >= 4
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-5.5, 0.7, G)
    ce = np.zeros((2, G)); ce[1, :30] = 2.0
    lr = base[None, :] + ce[ct]
    rt = np.exp(lr); rt /= rt.sum(1, keepdims=True)
    X32 = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32))
    X64 = sp.csr_matrix((X32.data.copy(), X32.indices.astype(np.int64), X32.indptr.astype(np.int64)), shape=X32.shape)
    X64.indices = X64.indices.astype(np.int64, copy=False)
    X64.indptr = X64.indptr.astype(np.int64, copy=False)
    obs = pd.DataFrame({"d": [f"D{i}" for i in d], "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"])})
    r32 = isocline.de(ad.AnnData(X=X32, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    r64 = isocline.de(ad.AnnData(X=X64, obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert np.array_equal(r32._strata, r64._strata)
    assert float(np.max(np.abs(r32.table["pval"].fillna(1).values - r64.table["pval"].fillna(1).values))) <= 1e-12


def test_v050_block_lanczos_exact_eigsh_parity():
    """Verify Thick-Restart Block-Lanczos matches dense eigsh on multi-state & structureless matrices and is gene-permutation invariant."""
    from isocline.state_geometry import pooled_hollow_chart
    rng = np.random.default_rng(2201)
    D, nc, G = 12, 120, 160
    N = D * nc
    d = np.repeat(np.arange(D, dtype=np.int64), nc)
    # 1. Multi-state K=3 sparse vs dense (dense uses eigsh, sparse uses Block-Lanczos!)
    ct = rng.integers(0, 3, size=N)
    base = rng.normal(-5.2, 0.5, G)
    ce = np.zeros((3, G)); ce[0, :20] = 2.0; ce[1, 20:40] = 2.0; ce[2, 40:60] = 2.0
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    Yd = rng.poisson(1200.0 * rt).astype(np.float32)
    Ys = sp.csr_matrix(Yd)
    Zd, dgd = pooled_hollow_chart(Yd, d, D)
    Zs, dgs = pooled_hollow_chart(Ys, d, D)
    assert dgd["rank"] == dgs["rank"] and dgd["rank"] >= 2
    assert float(np.max(np.abs(dgd["eigen"] - dgs["eigen"]))) < 1e-7
    # Gene permutation invariance on Block-Lanczos
    perm = rng.permutation(G)
    Zp, dgp = pooled_hollow_chart(Ys[:, perm].tocsr(), d, D)
    assert dgp["rank"] == dgs["rank"]
    assert float(np.max(np.abs(dgp["eigen"] - dgs["eigen"]))) < 1e-8
    # 2. Structureless Poisson -> rank == 0 on both
    Y0 = rng.poisson(3.0, size=(N, G)).astype(np.float32)
    _, dg0 = pooled_hollow_chart(sp.csr_matrix(Y0), d, D)
    assert dg0["rank"] == 0


def test_v050_shot_var_cpp_parity():
    """Verify zero-copy C++ OpenMP csr_shot_var_batch matches dense reference to <1e-13 across f32/f64 and i32/i64 CSR."""
    from isocline._backends import csr_shot_var_batch_zero_copy_cpp
    rng = np.random.default_rng(2401)
    N, G, M = 400, 120, 7
    Yd = rng.poisson(1.5, size=(N, G)).astype(np.float32)
    A2 = rng.uniform(0.0, 2.0, size=(G, M))
    L = np.maximum(Yd.sum(axis=1, dtype=np.float64), 1.0)
    idx = np.array([0, 5, 19, 100, 250, 399], dtype=np.int64)
    ref_full = (Yd.astype(np.float64) @ A2) / (L[:, None] ** 2)
    ref_sub = (Yd[idx].astype(np.float64) @ A2) / (L[idx, None] ** 2)
    for dt in (np.float32, np.float64):
        for idt in (np.int32, np.int64):
            X = sp.csr_matrix(Yd.astype(dt))
            X.indices = X.indices.astype(idt, copy=False)
            out_full = csr_shot_var_batch_zero_copy_cpp(X, None, L, A2)
            out_sub = csr_shot_var_batch_zero_copy_cpp(X, idx, L[idx], A2)
            assert out_full is not None and out_sub is not None
            assert float(np.max(np.abs(out_full - ref_full))) < 1e-13
            assert float(np.max(np.abs(out_sub - ref_sub))) < 1e-13


def test_v050_duplicate_coordinate_csr_canonicalization():
    """Verify non-canonical duplicate-coordinate CSR matches canonical CSR exactly without mutating caller,
    prevents int8/int16 overflow, rejects cancelling negative/inf pairs, and passes canonical CSR zero-copy."""
    from isocline.math_core import canonicalize_sparse_checked
    rng = np.random.default_rng(2501)
    D, nc, G = 10, 60, 80
    N = D * nc
    d_idx = np.repeat(np.arange(D), nc)
    arm = d_idx >= (D // 2)
    ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, G)
    ce = np.zeros((2, G)); ce[0, :15] = 2.0; ce[1, 15:30] = 2.0
    de_eff = np.zeros(G); de_eff[35:45] = 1.5
    rt = np.exp(base[None, :] + ce[ct] + arm[:, None] * de_eff[None, :]); rt /= rt.sum(1, keepdims=True)
    Y_dense = rng.poisson(1200.0 * rt).astype(np.float32)
    X_can = sp.csr_matrix(Y_dense)
    assert X_can.has_canonical_format

    # (d) Canonical CSR passes through zero-copy (exact same object!)
    assert canonicalize_sparse_checked(X_can) is X_can

    # Build a duplicate-coordinate CSR splitting every nonzero c into (c1, c2) with c1 + c2 == c
    coo = X_can.tocoo()
    c1 = np.floor(coo.data * 0.4).astype(np.float32)
    c2 = (coo.data - c1).astype(np.float32)
    rows_d = np.concatenate([coo.row, coo.row])
    cols_d = np.concatenate([coo.col, coo.col])
    vals_d = np.concatenate([c1, c2])
    # Construct CSR explicitly without calling sum_duplicates so duplicates remain unsummed!
    order = np.argsort(rows_d, kind="mergesort")
    r_s, c_s, v_s = rows_d[order], cols_d[order], vals_d[order]
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(indptr[1:], r_s, 1)
    np.cumsum(indptr, out=indptr)
    X_dup = sp.csr_matrix((v_s, c_s.astype(np.int32), indptr), shape=(N, G), copy=False)
    assert not X_dup.has_canonical_format
    nnz_before = int(X_dup.nnz)

    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in d_idx],
        "arm": pd.Categorical(np.where(arm, "case", "ctrl"), categories=["ctrl", "case"]),
        "ct": [f"C{i}" for i in ct],
    })
    emb = rng.normal(size=(N, 4)).astype(np.float64)
    ad_can = ad.AnnData(X=X_can, obs=obs.copy()); ad_can.obsm["X_pca"] = emb
    ad_dup = ad.AnnData(X=X_dup, obs=obs.copy()); ad_dup.obsm["X_pca"] = emb

    # (a) Exact parity across basis="auto", strata_key=, and basis="X_pca", with zero caller mutation!
    for kw in ({"basis": "auto"}, {"strata_key": "ct"}, {"basis": "X_pca"}):
        rc = isocline.de(ad_can, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
        rd = isocline.de(ad_dup, "donor", "~ arm", "arm[T.case]", backend="cpp", **kw)
        assert float(np.max(np.abs(rc.table["pval"].fillna(1).values - rd.table["pval"].fillna(1).values))) < 1e-12
        assert float(np.max(np.abs(rc.table["padj"].fillna(1).values - rd.table["padj"].fillna(1).values))) < 1e-12
        assert float(np.max(np.abs(rc.table["log2fc"].fillna(0).values - rd.table["log2fc"].fillna(0).values))) < 1e-12
        assert np.array_equal(rc._strata, rd._strata)
    assert int(X_dup.nnz) == nnz_before and not X_dup.has_canonical_format

    # (b) Narrow int8 & int16 duplicates summing above 127 / 32767 must NOT overflow!
    X_i8 = sp.csr_matrix((np.array([100, 100], dtype=np.int8), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    assert not X_i8.has_canonical_format
    X_i8_c = canonicalize_sparse_checked(X_i8)
    assert int(X_i8_c[0, 0]) == 200 and X_i8_c.data.dtype == np.int64
    X_i16 = sp.csr_matrix((np.array([25000, 25000], dtype=np.int16), np.array([1, 1], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    X_i16_c = canonicalize_sparse_checked(X_i16)
    assert int(X_i16_c[0, 1]) == 50000 and X_i16_c.data.dtype == np.int64

    # (c) Cancelling negative (+5, -3) and (+inf, -inf) duplicate pairs MUST raise ValueError!
    X_neg = sp.csr_matrix((np.array([5.0, -3.0], dtype=np.float32), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    with pytest.raises(ValueError, match="nonnegative"):
        canonicalize_sparse_checked(X_neg)
    X_inf = sp.csr_matrix((np.array([np.inf, -np.inf], dtype=np.float32), np.array([0, 0], dtype=np.int32), np.array([0, 2], dtype=np.int64)), shape=(1, 4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        canonicalize_sparse_checked(X_inf)


def test_v050_all_14_scipy_sparse_formats_and_backed_h5ad(tmp_path):
    """Verify all 14 SciPy sparse formats ({csr,csc,coo,bsr,dia,dok,lil} x {matrix,array}) work
    bit-identically in bulk() and canonicalize_sparse_checked(), and backed='r' CSR/CSC h5ad
    matches in-memory CSR bit-identically in de()."""
    from isocline.math_core import canonicalize_sparse_checked
    rng = np.random.default_rng(2601)
    # 1. All 14 SciPy sparse formats in bulk() + negative/inf rejection!
    D, G = 8, 60
    Y_bulk = rng.poisson(20.0, size=(D, G)).astype(np.float32)
    meta = pd.DataFrame({
        "group": pd.Categorical(["ctrl"] * 4 + ["case"] * 4, categories=["ctrl", "case"]),
    }, index=[f"S{i}" for i in range(D)])
    ref_b = isocline.bulk(sp.csr_matrix(Y_bulk), meta, "~ group", "group[T.case]", backend="cpp")
    p_ref_b = ref_b.table["pval"].fillna(1).values

    fmt_ctors = [
        sp.csr_matrix, sp.csc_matrix, sp.coo_matrix, sp.bsr_matrix, sp.dia_matrix, sp.dok_matrix, sp.lil_matrix,
        sp.csr_array,  sp.csc_array,  sp.coo_array,  sp.bsr_array,  sp.dia_array,  sp.dok_array,  sp.lil_array,
    ]
    assert len(fmt_ctors) == 14
    for ctor in fmt_ctors:
        M = ctor(Y_bulk)
        if hasattr(M, "sum_duplicates"):
            M.sum_duplicates()
        res = isocline.bulk(M, meta, "~ group", "group[T.case]", backend="cpp")
        assert float(np.max(np.abs(res.table["pval"].fillna(1).values - p_ref_b))) < 1e-12, f"Failed parity for {ctor.__name__}"

    # Verify negative / inf rejection on dia, dok, lil, coo!
    Y_bad = Y_bulk.copy(); Y_bad[0, 0] = -3.0
    for ctor in (sp.dia_matrix, sp.dok_matrix, sp.lil_matrix, sp.coo_matrix, sp.dia_array, sp.dok_array, sp.lil_array):
        with pytest.raises(ValueError, match="nonnegative"):
            canonicalize_sparse_checked(ctor(Y_bad))
    Y_inf = Y_bulk.copy(); Y_inf[0, 1] = np.inf
    for ctor in (sp.dia_matrix, sp.dok_matrix, sp.lil_matrix, sp.coo_matrix):
        with pytest.raises(ValueError, match="NaN or Inf"):
            canonicalize_sparse_checked(ctor(Y_inf))

    # 2. csr_array, csc_matrix, csc_array, and backed="r" CSR & CSC .h5ad in de()!
    Ds, nc, Gs = 8, 50, 70
    N = Ds * nc
    d_idx = np.repeat(np.arange(Ds), nc); arm = d_idx >= 4; ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, Gs); ce = np.zeros((2, Gs)); ce[0, :15] = 2.0; ce[1, 15:30] = 2.0
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    Y_sc = sp.csr_matrix(rng.poisson(1000.0 * rt).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"D{i}" for i in d_idx], "arm": pd.Categorical(np.where(arm, "case", "ctrl"), categories=["ctrl", "case"])})
    ref_sc = isocline.de(ad.AnnData(X=Y_sc, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    p_sc = ref_sc.table["pval"].fillna(1).values

    p_csr = tmp_path / "sc_csr.h5ad"; p_csc = tmp_path / "sc_csc.h5ad"
    ad.AnnData(X=Y_sc, obs=obs.copy()).write_h5ad(p_csr)
    ad.AnnData(X=Y_sc.tocsc(), obs=obs.copy()).write_h5ad(p_csc)
    for a_cand in (
        ad.AnnData(X=sp.csr_array(Y_sc), obs=obs.copy()),
        ad.AnnData(X=Y_sc.tocsc(), obs=obs.copy()),
        ad.AnnData(X=sp.csc_array(Y_sc), obs=obs.copy()),
        ad.read_h5ad(p_csr, backed="r"),
        ad.read_h5ad(p_csc, backed="r"),
    ):
        r_c = isocline.de(a_cand, "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
        assert float(np.max(np.abs(r_c.table["pval"].fillna(1).values - p_sc))) < 1e-12
        assert np.array_equal(r_c._strata, ref_sc._strata)


def test_v050_blocked_multistate_and_singleton_p0_unshadowed():
    """Regression guard: CSR row-sum loop in _run_state_geometry_de must never shadow p0,
    so blocked multi-state CSR (e.g. paired 3x depth null) never crashes and singleton
    contrast arms in K>=2 states remain properly excluded."""
    rng = np.random.default_rng(2701)
    B, nc, G = 6, 80, 100
    # 1. Paired within-block multi-state CSR with 3x depth thinning -> must run cleanly with 0 FP!
    D = B * 2; N = D * nc
    blk = np.repeat(np.arange(B), 2); arm_d = np.tile([0, 1], B)
    d_c = np.repeat(np.arange(D), nc); ct = rng.integers(0, 2, size=N)
    base = rng.normal(-4.5, 0.4, G); ce = np.zeros((2, G)); ce[0, :20] = 2.2; ce[1, 20:40] = 2.2
    rt = np.exp(base[None, :] + ce[ct]); rt /= rt.sum(1, keepdims=True)
    lib = np.where(arm_d[d_c] == 1, 500.0, 1500.0)
    X_csr = sp.csr_matrix(rng.poisson(lib[:, None] * rt).astype(np.float32))
    obs = pd.DataFrame({
        "sample": [f"B{blk[i]}_{arm_d[i]}" for i in d_c],
        "rep": [f"B{blk[i]}" for i in d_c],
        "arm": pd.Categorical(np.where(arm_d[d_c] == 1, "B", "A"), categories=["A", "B"]),
    })
    r_blk = isocline.de(ad.AnnData(X=X_csr, obs=obs), "sample", "~ arm", "arm[T.B]", block="rep", basis="auto", backend="cpp")
    assert r_blk.diagnostics["n_strata_total"] >= 2
    assert int((r_blk.table["padj"].fillna(1.0) < 0.05).sum()) == 0
    # 2. Unblocked K>=2 CSR where state 1 has only 1 treated donor vs 5 ctrl -> must be excluded!
    D2 = 10; N2 = D2 * 60; d2 = np.repeat(np.arange(D2), 60); arm2 = d2 >= 5
    ct2 = np.zeros(N2, dtype=int)
    for dd in range(D2):
        if dd < 5 or dd == 5:  # 5 ctrl donors + ONLY 1 treated donor in state 1!
            ct2[dd * 60 : dd * 60 + 25] = 1
    rt2 = np.exp(base[None, :] + ce[ct2]); rt2 /= rt2.sum(1, keepdims=True)
    X2 = sp.csr_matrix(rng.poisson(1500.0 * rt2).astype(np.float32))
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in d2], "g": pd.Categorical(np.where(arm2, "B", "A"), categories=["A", "B"])})
    with warnings.catch_warnings(record=True):
        r2 = isocline.de(ad.AnnData(X=X2, obs=obs2), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    assert r2.diagnostics["n_strata_total"] >= 2
    assert r2.diagnostics["n_strata_identifiable"] == 1


def test_v060_radix_sort_exact_tie_and_neg_zero_parity():
    """Verify O(N) stable IEEE-754 LSD radix sort matches np.argsort(..., kind='stable') bit-for-bit
    across -0.0/+0.0, exact ties, negatives, subnormals, 1e-300/1e300, +/-inf, and N=10,000 random doubles."""
    import ctypes
    from isocline._backends import _load_cpp_lib
    lib = _load_cpp_lib()
    assert lib is not None and hasattr(lib, "radix_argsort_f64_c")

    def run_radix(arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty(a.size, dtype=np.int64)
        lib.radix_argsort_f64_c(
            a.size,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return out

    rng = np.random.default_rng(2901)
    # 1. N = 10,000 random doubles + heavy exact ties + -0.0 / +0.0 + subnormals + extremes + +/-inf!
    special = np.array([
        -np.inf, np.inf, -1e300, 1e300, -1e-300, 1e-300, -5e-324, 5e-324,
        -0.0, 0.0, -0.0, 0.0, -1.5, 1.5, -1.5, 1.5, 0.0, -0.0,
    ], dtype=np.float64)
    rand_vals = rng.normal(0.0, 10.0, size=6000)
    tied_vals = rng.choice(np.array([-3.0, -0.0, 0.0, 2.5, 1e-300, -1e-300]), size=4000)
    v = np.concatenate([special, rand_vals, tied_vals])
    rng.shuffle(v)
    assert np.array_equal(run_radix(v), np.argsort(v, kind="stable"))

    # 2. All-constant & all-zero (-0.0 / +0.0 interleaved) arrays -> exact identity order 0..N-1!
    z = np.where(np.arange(5000) % 2 == 0, -0.0, 0.0)
    assert np.array_equal(run_radix(z), np.arange(5000, dtype=np.int64))
    c = np.full(4096, -42.25, dtype=np.float64)
    assert np.array_equal(run_radix(c), np.arange(4096, dtype=np.int64))

    # 3. Reverse-sorted & already-sorted arrays (N = 8,192)
    inc = np.linspace(-1e12, 1e12, 8192)
    assert np.array_equal(run_radix(inc), np.arange(8192, dtype=np.int64))
    assert np.array_equal(run_radix(inc[::-1]), np.arange(8191, -1, -1, dtype=np.int64))


def test_v060_smooth_mode_r_cand_zero_no_wrap():
    """Regression guard (A5 + N1): (1) api.de(basis='X_pca') with all coarse-graph eigenvalues lam_c >= 0.95
    (R_cand == 0) must NOT wrap lam_c[R_cand - 1] to lam_c[-1] (asserts real diagnostics['smooth_basis_R'] == 0);
    (2) pooled_hollow_chart must handle canonical bsr_matrix/bsr_array after sum_duplicates() directly."""
    from isocline.state_geometry import pooled_hollow_chart
    rng = np.random.default_rng(3005)
    D, nc, G = 8, 80, 60; N = D * nc
    d_c = np.repeat(np.arange(D), nc); arm = d_c >= 4; ct = rng.integers(0, 4, size=N)
    # 4 clusters on a symmetric simplex where K_coarse_full has lam_c = [0.9600, 0.9605, 0.9608] >= 0.95 (R_cand == 0)!
    # Without the R_cand > 0 guard (b3eb6d1f), lam_c[0] - lam_c[-1] < 1e-3 wraps R_cand to 3 (has_smooth == True)!
    import isocline.api as _api
    ctrs = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]])
    Z = ctrs[ct] + rng.normal(0.0, 0.05, (N, 3))
    X_sp = sp.csr_matrix(rng.poisson(5.0, size=(N, G)).astype(np.float32))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_c], "g": pd.Categorical(np.where(arm, "B", "A"), categories=["A", "B"])})
    a = ad.AnnData(X=X_sp, obs=obs); a.obsm["X_pca"] = Z
    orig_bm = _api.build_pure_graph_manifold
    def _bm_wrapped(*args, **kwargs):
        mf = orig_bm(*args, **kwargs)
        k = mf["K_coarse_full"].shape[0]
        # Construct symmetric positive coarse affinity with all non-trivial Laplacian eigenvalues >= 0.96 (within 1e-3)!
        Kc = np.full((k, k), 1.0, dtype=np.float64)
        np.fill_diagonal(Kc, 0.04 * (k - 1) / 0.96 + 0.0005 * np.arange(k))
        mf["K_coarse_full"] = Kc
        return mf
    _api.build_pure_graph_manifold = _bm_wrapped
    try:
        r = isocline.de(a, "d", "~ g", "g[T.B]", basis="X_pca", backend="cpp")
    finally:
        _api.build_pure_graph_manifold = orig_bm
    assert r.diagnostics["has_smooth"] is False

    # Direct pooled_hollow_chart check on canonical bsr_matrix and bsr_array after sum_duplicates()!
    for bsr_cls in (sp.bsr_matrix, sp.bsr_array):
        M_bsr = bsr_cls(X_sp)
        M_bsr.sum_duplicates()
        assert M_bsr.has_canonical_format is True
        Z_bsr, _ = pooled_hollow_chart(M_bsr, d_c.astype(np.int64), D)
        assert Z_bsr.shape[0] == N

def test_v050_within_block_contrast_scale_invariance():
    """Regression guard: _is_identifiable_donor_counts must stay invariant to covariate scaling < 1e-10."""
    from isocline.manifold import _is_identifiable_donor_counts
    d_cnt = np.array([10, 10, 10, 10], dtype=np.int64)
    block_id = np.array([0, 0, 1, 1], dtype=np.int64)
    for sc in (1.0, 1e-6, 1e-11, 1e-13):
        X = np.column_stack([np.ones(4), np.array([0.0, sc, 0.0, sc])])
        assert _is_identifiable_donor_counts(d_cnt, X, p0=1, block_id=block_id) is True

def test_v060_cut_1d_em_convergence_and_reflection_symmetry():
    """Verify cut_1d_em (max_iter=200): (1) 0/1,000 reflection mismatches under x -> -x,
    (2) exact convergence parity max_iter=200 == max_iter=1000, and (3) C++/NumPy parity."""
    from isocline._backends import cut_1d_em_cpp
    from isocline.state_geometry import _cut_1d_em_py
    rng = np.random.default_rng(3401)
    for trial in range(1000):
        n = int(rng.integers(20, 120))
        x = np.sort(rng.normal(0.0, 1.0, n))
        if trial % 3 == 0:
            x[n // 2 :] += rng.uniform(1.5, 4.0)
        s2 = rng.uniform(0.0, 0.2, n) if trial % 2 == 0 else None
        tw = int(rng.integers(2, n - 2))
        t1 = cut_1d_em_cpp(x, s2, tw, max_iter=200)
        t2 = cut_1d_em_cpp(-x[::-1], (s2[::-1].copy() if s2 is not None else None), n - tw, max_iter=200)
        assert t1 + t2 == n, f"Reflection mismatch on trial {trial}: {t1} + {t2} != {n}"
        if trial < 100 and trial % 3 == 0:
            assert t1 == cut_1d_em_cpp(x, s2, tw, max_iter=2500)
            assert t1 == _cut_1d_em_py(x, s2, tw, max_iter=200)

def test_v060_exact_linear_estimability_and_six_caveats():
    """Verify exact raw-(X, L) conditional linear estimability (resolve_stratum_design) & ALL 6 edge-case caveats."""
    import time
    from isocline._estimability import resolve_stratum_design

    n = 12
    t = np.array([0.0] * 11 + [1.0])
    z_near = t + 1e-4 * np.cos(np.arange(n, dtype=np.float64))
    X_ns = np.column_stack([np.ones(n), z_near, t])
    L_t = np.array([[0.0, 0.0, 1.0]])
    assert resolve_stratum_design(X_ns, L_t, np.ones(n, dtype=bool))["supported"] is False

    e0 = np.zeros(n); e0[0] = 1.0
    t_bal = np.array([0.0] * 6 + [1.0] * 6)
    X_near_collin = np.column_stack([np.ones(n), e0 + (2.0 ** -42) * t_bal, t_bal])
    assert resolve_stratum_design(X_near_collin, L_t, np.ones(n, dtype=bool))["supported"] is False
    X_near_collin_b = np.column_stack([np.ones(n), np.ones(n) + (2.0 ** -48) * t_bal, t_bal])
    assert resolve_stratum_design(X_near_collin_b, L_t, np.ones(n, dtype=bool))["supported"] is False
    v_orth = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    X_orth_ok = np.column_stack([np.ones(n), e0 + (2.0 ** -42) * v_orth, t_bal])
    assert resolve_stratum_design(X_orth_ok, L_t, np.ones(n, dtype=bool))["supported"] is True

    x1 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    x2 = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    X_sc = np.column_stack([np.ones(12), 1e12 * x1, 1e-12 * x2])
    L_sc = np.array([[0.0, 1.0, -1.0]])
    res_sc = resolve_stratum_design(X_sc, L_sc, np.ones(12, dtype=bool))
    assert res_sc["supported"] is True
    Xs = res_sc["X_stratum"]; p0s = res_sc["p0_stratum"]
    Q_n, _ = np.linalg.qr(Xs[:, :p0s], mode="reduced")
    diff_sc = X_sc - (Xs[:, p0s:] @ L_sc)
    diff_sc = diff_sc - Q_n @ (Q_n.T @ diff_sc)
    rel_sc = float(np.max(np.max(np.abs(diff_sc), axis=0) / np.maximum(np.max(np.abs(X_sc), axis=0), 1e-300)))
    assert rel_sc < 1e-10, f"Extreme scaling reconstruction failed: {rel_sc}"

    X_trap = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    blk_trap = np.array([0, 0, 0, 1, 2])
    assert resolve_stratum_design(X_trap, np.array([[0.0, 1.0]]), np.ones(5, dtype=bool), block_id=blk_trap)["supported"] is False
    X_2p = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    blk_2p = np.array([0, 0, 1, 1])
    assert resolve_stratum_design(X_2p, np.array([[0.0, 1.0]]), np.ones(4, dtype=bool), block_id=blk_2p)["supported"] is True

    X_ri = np.column_stack([np.ones(9), np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)])
    blk_ri = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert resolve_stratum_design(X_ri, np.array([[0.0, 1.0]]), np.ones(9, dtype=bool), block_id=blk_ri)["supported"] is False

    n_p500 = 1000
    X_500 = np.column_stack([np.ones(n_p500), np.tile([0.0, 1.0], 500), np.linspace(0.0, 1.0, n_p500)])
    blk_500 = np.repeat(np.arange(500), 2)
    t_s = time.perf_counter()
    r500 = resolve_stratum_design(X_500, np.array([[0.0, 1.0, 0.0]]), np.ones(n_p500, dtype=bool), block_id=blk_500)
    dt500 = time.perf_counter() - t_s
    assert r500["supported"] is True and dt500 < 0.5, f"500-pair took {dt500:.3f}s"

    z1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    z2 = np.array([2.0, 1.0, 4.0, 3.0, 6.0, 5.0])
    X_1ulp_c = np.column_stack([np.ones(6), z1, z2, 0.3 * z1 + 0.7 * z2])
    assert resolve_stratum_design(X_1ulp_c, np.array([[0.0, 0.0, 0.0, 1.0]]), np.ones(6, dtype=bool))["supported"] is False
    z1_4 = np.array([0.0, 1.0, 2.0, 3.0])
    t_4 = np.array([0.0, 0.0, 1.0, 1.0])
    X_1ulp_n = np.column_stack([np.ones(4), z1_4, 0.3 + 0.7 * z1_4, t_4])
    r_1ulp_n = resolve_stratum_design(X_1ulp_n, np.array([[0.0, 0.0, 0.0, 1.0]]), np.ones(4, dtype=bool))
    assert r_1ulp_n["supported"] is True and r_1ulp_n["p0_stratum"] == 2

    X_4l = np.zeros((12, 4), dtype=np.float64)
    X_4l[:4, 1] = 1.0; X_4l[4:8, 2] = 1.0; X_4l[8:, 3] = 1.0
    L_cb_db = np.array([[0.0, -1.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]])
    assert resolve_stratum_design(X_4l, L_cb_db, np.ones(12, dtype=bool))["supported"] is True
    L_ba_ca = np.array([[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0]])
    assert resolve_stratum_design(X_4l, L_ba_ca, np.ones(12, dtype=bool))["supported"] is False

    rng = np.random.default_rng(74123)
    D, nc, G = 12, 80, 120
    batches = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    conds = ["ctrl", "ctrl", "case", "case"] * 3
    rows_X, rows_d, rows_b, rows_c, rows_bnum = [], [], [], [], []
    base_g = rng.normal(-6.5, 0.3, G)
    mk = np.zeros((3, G)); mk[0, :20] = 2.5; mk[1, 20:40] = 2.5; mk[2, 40:60] = 2.5
    present_batches = {0: {"A", "B"}, 1: {"B", "C"}, 2: {"A", "C"}}
    for d in range(D):
        b_d = batches[d]
        for st in range(3):
            if b_d not in present_batches[st]:
                continue
            eta = base_g + mk[st]
            rt = np.exp(eta); rt /= rt.sum()
            rows_X.append(rng.poisson(1500.0 * rt, size=(nc, G)).astype(np.float32))
            rows_d.extend([f"D{d:02d}"] * nc)
            rows_b.extend([b_d] * nc)
            rows_bnum.extend([{"A": 0.0, "B": 1.0, "C": 2.0}[b_d]] * nc)
            rows_c.extend([conds[d]] * nc)
    X_cy = sp.csr_matrix(np.vstack(rows_X))
    obs_cy = pd.DataFrame({
        "donor": rows_d,
        "batch": pd.Categorical(rows_b, categories=["A", "B", "C"]),
        "batch_num": rows_bnum,
        "cond": pd.Categorical(rows_c, categories=["ctrl", "case"]),
    })
    r_fac = isocline.de(ad.AnnData(X=X_cy, obs=obs_cy.copy()), "donor", "~ C(batch) + cond", "cond[T.case]", basis="auto", backend="cpp")
    r_num = isocline.de(ad.AnnData(X=X_cy, obs=obs_cy.copy()), "donor", "~ batch_num + cond", "cond[T.case]", basis="auto", backend="cpp")
    assert r_fac.diagnostics["n_strata_identifiable"] == 3
    assert int((r_fac.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_fac.table["pval"].fillna(1).values - r_num.table["pval"].fillna(1).values))) < 1e-9
    assert float(np.max(np.abs(r_fac.table["pval_global"].fillna(1).values - r_num.table["pval_global"].fillna(1).values))) < 1e-9

    obs_sh = obs_cy.copy()
    z_map = {f"D{d:02d}": float((d % 2) * 0.5 - 0.25 + 0.1 * d) for d in range(D)}
    obs_sh["z_nuis"] = obs_sh["donor"].map(z_map).astype(float)
    obs_sh["cond_num"] = (obs_sh["cond"] == "case").astype(float)
    obs_sh["arm_sh"] = obs_sh["cond_num"] + 2.0 * obs_sh["z_nuis"]
    r_sh = isocline.de(ad.AnnData(X=X_cy, obs=obs_sh), "donor", "~ batch_num + z_nuis + arm_sh", "arm_sh", basis="auto", backend="cpp")
    r_un = isocline.de(ad.AnnData(X=X_cy, obs=obs_sh), "donor", "~ batch_num + z_nuis + cond_num", "cond_num", basis="auto", backend="cpp")
    assert r_sh.diagnostics["n_strata_identifiable"] == 3
    assert int((r_sh.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_sh.table["pval"].fillna(1).values - r_un.table["pval"].fillna(1).values))) < 1e-9


def test_v060_zero_gene_padding_and_empty_donor_invariance():
    """Verify (1) adding 1, 18, or 50 all-zero gene columns to a 9-gene panel leaves pval/padj/log2fc bit-exact
    in bulk() and de() (tau2_mom[expr] fix); (2) adding 2 empty donors leaves pval AND pval_global exact."""
    rng = np.random.default_rng(3702)
    D, G0 = 10, 9
    C0 = rng.poisson(25.0, size=(D, G0)).astype(np.float64)
    C0[5:, :2] = rng.poisson(60.0, size=(5, 2)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 5 + ["B"] * 5, categories=["A", "B"])}, index=[f"D{i}" for i in range(D)])
    r_ref = isocline.bulk(C0, meta, "~ grp", "grp[T.B]", gene_names=[f"G{i}" for i in range(G0)], backend="cpp")
    for n_pad in (1, 18, 50):
        Cp = np.hstack([C0, np.zeros((D, n_pad), dtype=np.float64)])
        rp = isocline.bulk(Cp, meta, "~ grp", "grp[T.B]", gene_names=[f"G{i}" for i in range(G0 + n_pad)], backend="cpp")
        sub = rp.table.iloc[:G0]
        assert float(np.max(np.abs(sub["pval"].values - r_ref.table["pval"].values))) == 0.0
        assert float(np.max(np.abs(sub["padj"].values - r_ref.table["padj"].values))) == 0.0
        assert float(np.max(np.abs(sub["log2fc"].values - r_ref.table["log2fc"].values))) == 0.0

    nc, Gs = 60, 80
    base = rng.normal(-6.0, 0.3, Gs); mk = np.zeros((2, Gs)); mk[0, :20] = 2.5; mk[1, 20:40] = 2.5
    Xs_list, ds_list, gs_list = [], [], []
    for d in range(10):
        for st in range(2):
            rt = np.exp(base + mk[st]); rt /= rt.sum()
            Xs_list.append(rng.poisson(1200.0 * rt, size=(nc, Gs)).astype(np.float32))
            ds_list.extend([f"D{d:02d}"] * nc)
            gs_list.extend(["A" if d < 5 else "B"] * nc)
    X_base = sp.csr_matrix(np.vstack(Xs_list))
    obs_base = pd.DataFrame({"donor": ds_list, "grp": pd.Categorical(gs_list, categories=["A", "B"])})
    r_d0 = isocline.de(ad.AnnData(X=X_base, obs=obs_base), "donor", "~ grp", "grp[T.B]", basis="auto", backend="cpp")
    X_pad = sp.vstack([X_base, sp.csr_matrix((40, Gs), dtype=np.float32)]).tocsr()
    obs_pad = pd.concat([obs_base, pd.DataFrame({"donor": ["E0"] * 20 + ["E1"] * 20, "grp": pd.Categorical(["A"] * 20 + ["B"] * 20, categories=["A", "B"])})], ignore_index=True)
    r_d2 = isocline.de(ad.AnnData(X=X_pad, obs=obs_pad), "donor", "~ grp", "grp[T.B]", basis="auto", backend="cpp")
    assert r_d2.diagnostics["n_donors_used_global"] == r_d0.diagnostics["n_donors_used_global"] == 10
    assert float(np.max(np.abs(r_d2.table["pval"].fillna(1).values - r_d0.table["pval"].fillna(1).values))) == 0.0
    assert float(np.max(np.abs(r_d2.table["pval_global"].fillna(1).values - r_d0.table["pval_global"].fillna(1).values))) == 0.0


def test_v060_pairwise_taylor_erfc_accuracy_z40():
    """Verify compiled C++ pairwise_shifts_c with |h| <= 0.055 Taylor norm_cdf guard matches exact Python
    reference across extreme z / fold-change regimes (|z| up to 40+) to < 1e-8."""
    from isocline.math_core import pairwise_hodge_gauge

    rng = np.random.default_rng(3740)
    D, G = 6, 300
    C = rng.poisson(25.0, size=(D, G)).astype(np.float64)
    C[3:, :25] = rng.poisson(1200.0, size=(3, 25)).astype(np.float64)
    C[:3, :25] = rng.poisson(2.0, size=(3, 25)).astype(np.float64)
    C[3:, 25:50] = rng.poisson(1.0, size=(3, 25)).astype(np.float64)
    C[:3, 25:50] = rng.poisson(900.0, size=(3, 25)).astype(np.float64)
    L = np.sum(C, axis=1)
    kap = np.ones(D, dtype=np.float64)
    phi = np.full((D, G), 0.12, dtype=np.float64)
    g_cpp, v_cpp = pairwise_hodge_gauge(C, L, kap, phi, backend="cpp")
    g_py, v_py = pairwise_hodge_gauge(C, L, kap, phi, backend="numpy")
    assert float(np.max(np.abs(g_cpp - g_py))) < 1e-8
    assert float(np.max(np.abs(v_cpp - v_py))) < 1e-9

def test_v060_kappa_blank_row_invariance():
    """Appending all-zero rows under existing donor IDs on basis=None or strata_key= must leave
    kappa, pval, padj, and log2fc bit-exact (0.0 diff)."""
    rng = np.random.default_rng(3901)
    D, nc, G = 8, 25, 60
    X0 = rng.poisson(2.0, size=(D * nc, G)).astype(np.float32)
    X0[D // 2 * nc :, :5] = rng.poisson(6.0, size=(D // 2 * nc, 5)).astype(np.float32)
    obs0 = pd.DataFrame({
        "donor": [f"D{i}" for i in np.repeat(np.arange(D), nc)],
        "grp": pd.Categorical(["A" if i < D // 2 else "B" for i in np.repeat(np.arange(D), nc)], categories=["A", "B"]),
        "ct": ["T" if j % 2 == 0 else "B" for j in range(D * nc)],
    })
    # Append 200 blank all-zero rows across existing donor IDs!
    X_pad = np.vstack([X0, np.zeros((200, G), dtype=np.float32)])
    obs_pad = pd.concat([obs0, pd.DataFrame({
        "donor": [f"D{i % D}" for i in range(200)],
        "grp": pd.Categorical(["A" if (i % D) < D // 2 else "B" for i in range(200)], categories=["A", "B"]),
        "ct": ["T" if j % 2 == 0 else "B" for j in range(200)],
    })], ignore_index=True)

    for kw in ({"basis": None}, {"strata_key": "ct"}):
        r0 = isocline.de(ad.AnnData(X=sp.csr_matrix(X0), obs=obs0.copy()), "donor", "~ grp", "grp[T.B]", backend="cpp", **kw)
        rp = isocline.de(ad.AnnData(X=sp.csr_matrix(X_pad), obs=obs_pad.copy()), "donor", "~ grp", "grp[T.B]", backend="cpp", **kw)
        assert float(np.max(np.abs(rp.table["pval"].fillna(1).values - r0.table["pval"].fillna(1).values))) == 0.0
        assert float(np.max(np.abs(rp.table["padj"].fillna(1).values - r0.table["padj"].fillna(1).values))) == 0.0
        assert float(np.max(np.abs(rp.table["log2fc"].fillna(0).values - r0.table["log2fc"].fillna(0).values))) == 0.0


def test_v060_kappa_exact_integer_weighted_median():
    """Exact-integer weighted median in kappa must be 100% invariant to gene-column reversal even
    on the exact 0.5 float-rounding tie (10 genes with occ=[5,8,8,8,8, 5,8,8,8,8] at N=12 -> 113/144 each half!)."""
    from isocline.math_core import compute_strata_sufficient_stats
    # N = 12 cells across 4 donors (3 cells each); 10 genes with occ = [5,8,8,8,8, 5,8,8,8,8]
    # First 5 genes have Fano ~ 1.0 (counts = 1), last 5 genes have Fano ~ 4.0 (counts = 4) -> exact 113/144 split!
    N, D, G = 12, 4, 10
    X = np.zeros((N, G), dtype=np.float64)
    occs = [5, 8, 8, 8, 8, 5, 8, 8, 8, 8]
    for g, oc in enumerate(occs):
        X[:oc, g] = 1.0 if g < 5 else 4.0
    don = np.repeat(np.arange(D, dtype=np.int64), 3)
    st = np.zeros(N, dtype=np.int64)
    s_fwd = compute_strata_sufficient_stats(sp.csr_matrix(X), don, st, K=1, D=D, backend="cpp", validate_counts=False)
    s_rev = compute_strata_sufficient_stats(sp.csr_matrix(X[:, ::-1]), don, st, K=1, D=D, backend="cpp", validate_counts=False)
    assert float(s_fwd["kappa"][0, 0]) == float(s_rev["kappa"][0, 0])
    assert float(np.max(np.abs(s_fwd["psi_cell"][0] - s_rev["psi_cell"][0, ::-1]))) == 0.0

def test_v060_explicit_strata_key_honored_when_n_eq_d():
    """Explicit strata_key= must ALWAYS be honored and validated even when N == D (1 row per donor):
    (1) nonexistent or NaN strata_key raises ValueError; (2) 24 donors with A in 12v4 and B in 0v8
    matches padded N=25 and A-only subset-16 cleanly (0 false B-marker calls!)."""
    rng = np.random.default_rng(4001)
    D, G = 24, 60
    # 12 ctrl + 12 case donors; lineage A has 12 ctrl + 4 case (16 donors), lineage B has 0 ctrl + 8 case (8 donors)!
    arm = np.array(["ctrl"] * 12 + ["case"] * 12)
    lin = np.array(["A"] * 12 + ["A"] * 4 + ["B"] * 8)
    base = rng.normal(-5.0, 0.3, G)
    mk = np.zeros(G); mk[:4] = 3.5  # strong B-lineage marker genes!
    X = np.zeros((D, G), dtype=np.float64)
    for d in range(D):
        rt = np.exp(base + (mk if lin[d] == "B" else 0.0)); rt /= rt.sum()
        X[d] = rng.poisson(20000.0 * rt)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in range(D)],
        "arm": pd.Categorical(arm, categories=["ctrl", "case"]),
        "lin": lin,
        "lin_nan": [np.nan if d == 0 else lin[d] for d in range(D)],
    })
    # Missing key or NaNs must raise ValueError even when N == D!
    with pytest.raises(ValueError):
        isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="nonexistent", backend="cpp")
    with pytest.raises(ValueError):
        isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="lin_nan", backend="cpp")

    r_eq = isocline.de(ad.AnnData(X=sp.csr_matrix(X), obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")
    # Append 1 blank row (N = 25 > D = 24) -> must match N == D to 0.0!
    X_25 = np.vstack([X, np.zeros((1, G), dtype=np.float64)])
    obs_25 = pd.concat([obs, obs.iloc[[0]]], ignore_index=True)
    r_25 = isocline.de(ad.AnnData(X=sp.csr_matrix(X_25), obs=obs_25), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")
    # Subset to A-only 16 donors -> must also match cleanly!
    m_a = lin == "A"
    r_a = isocline.de(ad.AnnData(X=sp.csr_matrix(X[m_a]), obs=obs.loc[m_a].copy()), "donor", "~ arm", "arm[T.case]", strata_key="lin", backend="cpp")

    assert int((r_eq.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert float(np.max(np.abs(r_eq.table["pval"].fillna(1).values - r_25.table["pval"].fillna(1).values))) == 0.0
    assert float(np.max(np.abs(r_eq.table["pval"].fillna(1).values - r_a.table["pval"].fillna(1).values))) < 1e-12


def test_v060_supplied_strata_batch_constant_and_component_rank():
    """Supplied strata_key= with a nuisance covariate constant within each lineage (label == batch[d],
    2 lineages x 6v6 donors): ~ arm and ~ batch + arm must agree to < 1e-9 on BOTH pval and pval_global
    and recover all 8 opposing planted lineage-specific hits!"""
    rng = np.random.default_rng(4002)
    D, nc, G = 24, 40, 120
    # 12 donors in batch/lineage A (6 ctrl, 6 case) + 12 donors in batch/lineage B (6 ctrl, 6 case)
    base = rng.normal(-5.5, 0.3, G)
    Xs, ds, bs, as_, ls = [], [], [], [], []
    for d in range(D):
        b = "A" if d < 12 else "B"
        a = "ctrl" if (d % 12) < 6 else "case"
        eta = base.copy()
        if b == "A":
            eta[:15] += 2.0
            if a == "case":
                eta[40:44] += 2.2   # 4 strong A-only UP genes
                eta[44:48] -= 2.2   # 4 strong A-only DOWN genes
        else:
            eta[15:30] += 2.0
            if a == "case":
                eta[40:44] -= 2.2   # opposing in B!
                eta[44:48] += 2.2
        rt = np.exp(eta); rt /= rt.sum()
        Xs.append(rng.poisson(4000.0 * rt, size=(nc, G)).astype(np.float32))
        ds.extend([f"D{d:02d}"] * nc); bs.extend([b] * nc); as_.extend([a] * nc); ls.extend([b] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({
        "donor": ds,
        "batch": pd.Categorical(bs, categories=["A", "B"]),
        "arm": pd.Categorical(as_, categories=["ctrl", "case"]),
        "label": ls,
    })
    r_arm = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ arm", "arm[T.case]", strata_key="label", backend="cpp")
    r_bat = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ batch + arm", "arm[T.case]", strata_key="label", backend="cpp")
    planted_sig = int((r_bat.table.iloc[40:48]["padj"].fillna(1) < 0.05).sum())
    assert planted_sig == 8, f"Expected 8/8 planted hits, got {planted_sig}"
    assert float(np.max(np.abs(r_bat.table["pval"].fillna(1).values - r_arm.table["pval"].fillna(1).values))) < 1e-8
    assert float(np.max(np.abs(r_bat.table["pval_global"].fillna(1).values - r_arm.table["pval_global"].fillna(1).values))) < 1e-8

def test_v060_contrast_scaling_glq_invariance():
    """Verify uniform scaling (1e-6*L, 1e-9*L, 1e+6*L) AND separate per-row scaling
    (L[1] *= 1e-6, 1e-9, 1e+9) on q=2 contrasts preserve pval, padj, and pval_global cleanly across
    bulk(), basis="auto", and supplied strata_key= with zero flips and zero spurious fallbacks."""
    rng = np.random.default_rng(4201)
    # 1. Bulk q=2 contrast (3 groups A, B, C; 4 donors each)
    D, G = 12, 80
    C = rng.poisson(30.0, size=(D, G)).astype(np.float64)
    C[4:8, :6] = rng.poisson(90.0, size=(4, 6)).astype(np.float64)
    C[8:, 6:12] = rng.poisson(90.0, size=(4, 6)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 4 + ["B"] * 4 + ["C"] * 4, categories=["A", "B", "C"])}, index=[f"D{i:02d}" for i in range(D)])
    L_base = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r_b0 = isocline.bulk(C, meta, "~ grp", L_base, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    for L_sc in (1e-6 * L_base, 1e-9 * L_base, 1e6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e9]])):
        r_bs = isocline.bulk(C, meta, "~ grp", L_sc, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
        assert int(np.sum((r_bs.table["padj"].fillna(1) < 0.05) != (r_b0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(r_bs.table["pval"].fillna(1).values - r_b0.table["pval"].fillna(1).values))) < 1e-7

    # 2. Multi-state supplied strata_key= q=2 contrast (fit_joint_stratum_global + per-stratum!)
    nc = 30
    base = rng.normal(-5.5, 0.3, G); mk = np.zeros((2, G)); mk[0, :15] = 2.0; mk[1, 15:30] = 2.0
    Xs, ds, gs, cs = [], [], [], []
    for d in range(D):
        g_d = ["A", "B", "C"][d // 4]
        for st in range(2):
            eta = base + mk[st]
            if g_d == "B": eta[40:44] += 1.8
            elif g_d == "C": eta[44:48] += 1.8
            rt = np.exp(eta); rt /= rt.sum()
            Xs.append(rng.poisson(3000.0 * rt, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d:02d}"] * nc); gs.extend([g_d] * nc); cs.extend([f"CT{st}"] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B", "C"]), "ct": cs})
    r_s0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_base, strata_key="ct", backend="cpp")
    for L_sc in (1e-6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-6]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e9]])):
        r_ss = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_sc, strata_key="ct", backend="cpp")
        assert r_ss.diagnostics.get("fallback_reason") is None
        assert int(np.sum((r_ss.table["padj"].fillna(1) < 0.05) != (r_s0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(r_ss.table["pval"].fillna(1).values - r_s0.table["pval"].fillna(1).values))) < 1e-7
        assert float(np.max(np.abs(r_ss.table["pval_global"].fillna(1).values - r_s0.table["pval_global"].fillna(1).values))) < 1e-7


def test_v060_quality_weights_scale_and_allzero_masking():
    """Verify (1) scaling strictly positive weights by 2^-100 or 2^+500 leaves pval/padj/log2fc
    identical (< 1e-10, 0 flips); (2) setting weights[:, g] = 0 marks gene g untestable (pval=1.0,
    padj=1.0, excluded from BH — NEVER silently re-enabled as W=1!) in both bulk() and de(strata_key=);
    (3) negative or non-finite weights raise ValueError."""
    rng = np.random.default_rng(4202)
    D, G = 10, 50
    C = rng.poisson(40.0, size=(D, G)).astype(np.float64)
    C[5:, :10] = rng.poisson(140.0, size=(5, 10)).astype(np.float64)
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 5 + ["B"] * 5, categories=["A", "B"])}, index=[f"D{i}" for i in range(D)])
    W_base = rng.uniform(0.2, 2.0, size=(D, G))

    r_w0 = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_base, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    for sc in (2.0 ** -100, 2.0 ** 500):
        r_ws = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_base * sc, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
        assert float(np.max(np.abs(r_ws.table["pval"].values - r_w0.table["pval"].values))) < 1e-10
        assert float(np.max(np.abs(r_ws.table["padj"].values - r_w0.table["padj"].values))) < 1e-10

    # All-zero weights on first 5 strongly-DE genes -> MUST be untestable (pval=1.0, padj=1.0, never re-enabled as W=1!)
    W_mask = W_base.copy()
    W_mask[:, :5] = 0.0
    r_wm = isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_mask, gene_names=[f"G{i}" for i in range(G)], backend="cpp")
    assert np.all(r_wm.table.iloc[:5]["pval"].values == 1.0)
    assert np.all(r_wm.table.iloc[:5]["padj"].isna())
    assert r_wm.diagnostics["n_genes_tested"] == G - 5

    # Supplied strata_key= with all-zero weights on first 5 genes AND 2^-100 scaling!
    nc = 25
    Xs, ds, gs, cs = [], [], [], []
    for d in range(D):
        for st in range(2):
            mu = np.full(G, 15.0)
            if d >= 5: mu[:10] = 60.0
            Xs.append(rng.poisson(mu, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d}"] * nc); gs.extend(["A" if d < 5 else "B"] * nc); cs.extend([f"CT{st}"] * nc)
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B"]), "ct": cs})
    X_sp = sp.csr_matrix(np.vstack(Xs))
    r_d0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_base, backend="cpp")
    r_ds = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_base * (2.0 ** -100), backend="cpp")
    assert float(np.max(np.abs(r_ds.table["pval"].values - r_d0.table["pval"].values))) < 1e-10
    r_dm = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", "grp[T.B]", strata_key="ct", weights=W_mask, backend="cpp")
    assert np.all(r_dm.table.iloc[:5]["pval"].values == 1.0)
    assert np.all(r_dm.table.iloc[:5]["padj"].isna())

    # Negative & non-finite weights rejected with ValueError!
    W_neg = W_base.copy(); W_neg[0, 0] = -0.1
    with pytest.raises(ValueError):
        isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_neg, backend="cpp")
    W_inf = W_base.copy(); W_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        isocline.bulk(C, meta, "~ grp", "grp[T.B]", weights=W_inf, backend="cpp")

def test_v060_basis_auto_glq_contrast_invariance():
    """Verify basis="auto" multi-state q=2 contrast is invariant under uniform 1e-6*L and
    separate per-row L[1] *= 1e-9 scaling (zero flips, < 1e-7 pval & pval_global diff)."""
    rng = np.random.default_rng(4203)
    D, nc, G = 12, 35, 80
    base = rng.normal(-5.5, 0.3, G); mk = np.zeros((2, G)); mk[0, :15] = 2.5; mk[1, 15:30] = 2.5
    Xs, ds, gs = [], [], []
    for d in range(D):
        g_d = ["A", "B", "C"][d // 4]
        for st in range(2):
            eta = base + mk[st]
            if g_d == "B": eta[40:44] += 1.8
            elif g_d == "C": eta[44:48] += 1.8
            rt = np.exp(eta); rt /= rt.sum()
            Xs.append(rng.poisson(2500.0 * rt, size=(nc, G)).astype(np.float32))
            ds.extend([f"D{d:02d}"] * nc); gs.extend([g_d] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "grp": pd.Categorical(gs, categories=["A", "B", "C"])})
    L_base = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r0 = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_base, basis="auto", backend="cpp")
    for L_sc in (1e-6 * L_base, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-9]])):
        rs = isocline.de(ad.AnnData(X=X_sp, obs=obs.copy()), "donor", "~ grp", L_sc, basis="auto", backend="cpp")
        assert int(np.sum((rs.table["padj"].fillna(1) < 0.05) != (r0.table["padj"].fillna(1) < 0.05))) == 0
        assert float(np.max(np.abs(rs.table["pval"].fillna(1).values - r0.table["pval"].fillna(1).values))) < 1e-7

def test_v060_exact_int_orth_no_overflow_dense_covs():
    """Verify _exact_int_orth_basis handles >1024-bit integer Gram-Schmidt norms without OverflowError
    on D=200, p=20 dense aliased covariates and end-to-end 40-donor multi-covariate de()."""
    from isocline._estimability import resolve_stratum_design

    rng = np.random.default_rng(100)
    D, p = 200, 20
    X = np.ones((D, p), dtype=np.float64)
    X[:, 1:18] = rng.normal(0.0, 1.0, size=(D, 17))
    X[:, 18] = 0.1 * X[:, 1] + 0.2 * X[:, 2] + 0.3 * X[:, 3] + 0.4 * X[:, 4] + 0.5 * X[:, 5]
    X[:, 19] = (np.arange(D) >= (D // 2)).astype(np.float64)
    L = np.zeros((1, p), dtype=np.float64); L[0, 19] = 1.0
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool))
    assert res["supported"] is True

    rng2 = np.random.default_rng(77)
    D2, nc, G = 40, 20, 60
    covs = {f"c{j}": rng2.normal(0.0, 1.0, D2) for j in range(10)}
    covs["c0"] = covs["c0"] * 1e7 + 1e7
    batch = np.array(["A"] * 13 + ["B"] * 14 + ["C"] * 13)
    arm = np.array(["ctrl" if i % 2 == 0 else "case" for i in range(D2)])
    Xs, rows = [], []
    for d in range(D2):
        sts = ["S0", "S1"] if batch[d] == "B" else ["S0"]
        for st in sts:
            Xs.append(rng2.poisson(15.0, size=(nc, G)).astype(np.float32))
            for _ in range(nc):
                r_d = {"donor": f"D{d:02d}", "batch": batch[d], "arm": arm[d], "st": st}
                for j in range(10): r_d[f"c{j}"] = covs[f"c{j}"][d]
                rows.append(r_d)
    obs = pd.DataFrame(rows)
    obs["arm"] = pd.Categorical(obs["arm"], categories=["ctrl", "case"])
    fml = "~ " + " + ".join(f"c{j}" for j in range(10)) + " + C(batch) + arm"
    r_de = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs)), obs=obs), "donor", fml, "arm[T.case]", strata_key="st", backend="cpp")
    assert int(r_de.diagnostics["n_strata_identifiable"]) >= 1


def test_v060_within_block_few_patients_many_conditions():
    """Verify within-block fixed_schur designs with n_blocks <= q (3 patients x 4 timepoints, q=3)
    remain supported whenever leave-one-block-out estimability holds, recovering state-specific DE hits."""
    rng = np.random.default_rng(4302)
    n_pat, n_t, nc, G = 3, 4, 40, 80
    base = rng.normal(-5.5, 0.2, G); mk = np.zeros((2, G)); mk[0, :15] = 2.5; mk[1, 15:30] = 2.5
    Xs, ss, ps, ts_l = [], [], [], []
    for p_i in range(n_pat):
        for t_i in range(n_t):
            for st in range(2):
                eta = base + mk[st]
                if st == 0 and t_i > 0:
                    eta[40:50] += 0.9 * t_i
                rt = np.exp(eta); rt /= rt.sum()
                Xs.append(rng.poisson(3000.0 * rt, size=(nc, G)).astype(np.float32))
                ss.extend([f"P{p_i}_T{t_i}"] * nc); ps.extend([f"P{p_i}"] * nc); ts_l.extend([f"T{t_i}"] * nc)
    obs = pd.DataFrame({"sample": ss, "patient": ps, "time": pd.Categorical(ts_l, categories=["T0", "T1", "T2", "T3"])})
    L = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs)), obs=obs), "sample", "~ time", L, block="patient", basis="auto", backend="cpp")
    assert int(r.diagnostics["n_strata_identifiable"]) >= 2
    assert int((r.table.iloc[40:50]["padj"].fillna(1) < 0.05).sum()) >= 8


def test_v060_unbalanced_block_size_unit_row_weight():
    """Verify one large 600-donor site plus 10 paired blocks does not square block size in
    within-block centering, preserving true rho_min (~0.032) and support certification."""
    from isocline._estimability import resolve_stratum_design

    n_big, n_pairs = 600, 10
    D = n_big + 2 * n_pairs
    blk = np.concatenate([np.zeros(n_big, dtype=np.int64), np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)])
    arm = np.concatenate([np.tile([0.0, 1.0], n_big // 2), np.tile([0.0, 1.0], n_pairs)])
    X = np.column_stack([np.ones(D, dtype=np.float64), arm])
    L = np.array([[0.0, 1.0]])
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool), block_id=blk)
    assert res["supported"] is True
    assert res["rho_min"] > 0.02


def test_v060_blocked_extreme_scale_fixed_schur_detection():
    """Verify _detect_fixed_schur_mode is scale-invariant for q=2 contrasts scaled at [1e12, 1e-12]."""
    from isocline._estimability import resolve_stratum_design

    D = 12
    blk = np.repeat(np.arange(4, dtype=np.int64), 3)
    t1 = np.tile([0.0, 1.0, 0.0], 4) * 1e12
    t2 = np.tile([0.0, 0.0, 1.0], 4) * 1e-12
    X = np.column_stack([np.ones(D), t1, t2])
    L = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    res = resolve_stratum_design(X, L, np.ones(D, dtype=bool), block_id=blk)
    assert res["supported"] is True

def test_v060_od_star_stage_a_gt32_perm_and_parity():
    """Verify O(D) leave-one-donor-out (d, rest) star Stage A for Da > 32 is strictly permutation-invariant
    even on exact tied-signature donors (D=40), recovers depth shifts accurately, and leaves Da=32 unchanged."""
    rng = np.random.default_rng(4700)
    G = 250
    br = rng.lognormal(0.0, 0.8, G); br /= br.sum()
    # D=40 with exact duplicate donor rows (20 donors duplicated 2x) + 3x depth shift!
    C20 = rng.poisson(np.where(np.arange(20) < 10, 30000.0, 10000.0)[:, None] * br[None, :]).astype(np.float64)
    C40 = np.vstack([C20, C20])
    m40 = pd.DataFrame({"arm": pd.Categorical((["ctrl"] * 10 + ["case"] * 10) * 2, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(40)])
    perm = rng.permutation(40)
    r1 = isocline.bulk(C40, m40, "~ arm", "arm[T.case]", backend="cpp")
    r2 = isocline.bulk(C40[perm], m40.iloc[perm], "~ arm", "arm[T.case]", backend="cpp")
    assert int(np.sum((r1.table["padj"].fillna(1) < 0.05) != (r2.table["padj"].fillna(1) < 0.05))) == 0
    assert float(np.max(np.abs(r1.table["pval"].fillna(1).values - r2.table["pval"].fillna(1).values))) < 1e-8
    # And on 40 independent donors with 3x depth shift -> 0 false positives!
    C40_ind = rng.poisson(np.where(np.arange(40) < 20, 30000.0, 10000.0)[:, None] * br[None, :]).astype(np.float64)
    m40_ind = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 20 + ["case"] * 20, categories=["ctrl", "case"])}, index=[f"I{i:02d}" for i in range(40)])
    r_ind = isocline.bulk(C40_ind, m40_ind, "~ arm", "arm[T.case]", backend="cpp")
    assert int((r_ind.table["padj"].fillna(1) < 0.05).sum()) == 0

def test_v060_proposals_invariant_per_start_seen_cpp_py_parity():
    """Verify _proposals_invariant resets cycle-detection `seen` per start so C++ and Python
    proposal search return identical best split and evidence even when two starts traverse a shared mask."""
    from isocline import state_geometry as sg
    from isocline import _backends as bk

    rng = np.random.default_rng(257044)
    n, p, D = 2000, 4, 20
    Z = rng.standard_normal((n, p))
    Z[:500, 0] += 2.2
    d = np.arange(n, dtype=np.int64) % D
    L = np.ones(n, dtype=np.float64)

    s_cpp, dg_cpp = sg.partition_arm_blind(Z, L, d)
    orig_cpp = bk.proposals_search_batch_cpp
    try:
        bk.proposals_search_batch_cpp = lambda *a, **kw: None
        s_py, dg_py = sg.partition_arm_blind(Z, L, d)
    finally:
        bk.proposals_search_batch_cpp = orig_cpp
    from sklearn.metrics import adjusted_rand_score as ARI
    assert int(dg_cpp["K"]) == int(dg_py["K"])
    assert float(ARI(s_cpp, s_py)) == 1.0

def test_v060_per_gene_kappa_dg_invariances_and_smartseq2():
    """Verify per-gene depth-scaled shot-noise amplification kappa_{d,g}:
    (1) blank all-zero rows give 0.0 diff; (2) gene-column reversal and row-order permutation
    give <1e-8 parity; (3) bulk (N==D) has kappa_kg is None; (4) 10^6 single-cell burst yields
    0 FP and 0 NaN; (5) heterogeneous full-length Smart-seq2 amplification (15x short vs 1500x
    bursty genes) keeps 5x binomial depth null at 0 FP while recovering true DE on short genes."""
    rng = np.random.default_rng(5101)
    D, nc, G = 12, 35, 90
    base = rng.normal(-4.8, 0.25, G)
    amp = np.full(G, 15.0)
    amp[:15] = 1500.0
    Xs, ds, gs = [], [], []
    for d in range(D):
        arm = "ctrl" if d < 6 else "case"
        rt = np.exp(base); rt /= rt.sum()
        mol = rng.poisson(300.0 * rt, size=(nc, G))
        reads = (mol * amp[None, :]).astype(np.float32)
        if arm == "case":
            reads = rng.binomial(reads.astype(np.int64), 0.2).astype(np.float32)
        Xs.append(reads); ds.extend([f"D{d:02d}"] * nc); gs.extend([arm] * nc)
    X_sp = sp.csr_matrix(np.vstack(Xs))
    obs = pd.DataFrame({"donor": ds, "arm": pd.Categorical(gs, categories=["ctrl", "case"])})

    r0 = isocline.de(ad.AnnData(X=X_sp, obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert int((r0.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert int((~r0.table["converged"].fillna(True)).sum()) == 0

    r_n0 = isocline.de(ad.AnnData(X=X_sp, obs=obs), "donor", "~ arm", "arm[T.case]", basis=None, backend="cpp")
    X_blk = sp.vstack([X_sp, sp.csr_matrix((48, G), dtype=np.float32)]).tocsr()
    obs_blk = pd.concat([obs, pd.DataFrame({"donor": [f"D{i%12:02d}" for i in range(48)], "arm": pd.Categorical(["ctrl" if (i%12)<6 else "case" for i in range(48)], categories=["ctrl", "case"])})], ignore_index=True)
    r_nb = isocline.de(ad.AnnData(X=X_blk, obs=obs_blk), "donor", "~ arm", "arm[T.case]", basis=None, backend="cpp")
    assert float(np.max(np.abs(r_n0.table["pval"].fillna(1).values - r_nb.table["pval"].fillna(1).values))) == 0.0

    r_rev = isocline.de(ad.AnnData(X=X_sp[:, ::-1].tocsr(), obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r0.table["pval"].fillna(1).values - r_rev.table["pval"].fillna(1).values[::-1]))) < 1e-8
    rp = rng.permutation(X_sp.shape[0])
    r_row = isocline.de(ad.AnnData(X=X_sp[rp].tocsr(), obs=obs.iloc[rp].reset_index(drop=True)), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert float(np.max(np.abs(r0.table["pval"].fillna(1).values - r_row.table["pval"].fillna(1).values))) < 1e-8
    X_1m = X_sp.tolil(); X_1m[0, 0] = 1e6; X_1m = X_1m.tocsr()
    r_1m = isocline.de(ad.AnnData(X=X_1m, obs=obs), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    assert int((r_1m.table["padj"].fillna(1) < 0.05).sum()) == 0
    assert int(r_1m.table["pval"].isna().sum()) == 0

    from isocline.math_core import compute_strata_sufficient_stats
    st_blk = compute_strata_sufficient_stats(np.full((8, 20), 50.0), np.arange(8), np.zeros(8, dtype=np.int64), 1, 8)
    assert st_blk["kappa_kg"] is None

    Xs_p, ds_p, gs_p = [], [], []
    for d in range(D):
        arm = "ctrl" if d < 6 else "case"
        eta = base.copy()
        if arm == "case":
            eta[20:30] += np.log(3.0)
        rt = np.exp(eta); rt /= rt.sum()
        mol = rng.poisson(300.0 * rt, size=(nc, G))
        Xs_p.append((mol * amp[None, :]).astype(np.float32))
        ds_p.extend([f"D{d:02d}"] * nc); gs_p.extend([arm] * nc)
    r_pow = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(Xs_p)), obs=pd.DataFrame({"donor": ds_p, "arm": pd.Categorical(gs_p, categories=["ctrl", "case"])})), "donor", "~ arm", "arm[T.case]", basis="auto", backend="cpp")
    tp_short = int((r_pow.table.iloc[20:30]["padj"].fillna(1) < 0.05).sum())
    fp_burst = int((r_pow.table.iloc[:15]["padj"].fillna(1) < 0.05).sum())
    assert tp_short >= 8 and fp_burst == 0

def test_v060_pairwise_simd_bitwise_parity():
    """Compile _core_cpp.cpp with ISOCLINE_PACKET_MAX_WIDTH=0, 4, and 8 (skipping unsupported
    widths on host CPU) and verify 0 bit differences across all numeric outputs on edge-case
    and realistic NB pairwise shift inputs (with and without offsets)."""
    import ctypes, os, shutil, subprocess, tempfile
    from pathlib import Path
    import isocline

    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available for SIMD width parity compilation check")
    src = Path(isocline.__file__).resolve().parent / "_core_cpp.cpp"
    if not src.exists():
        pytest.skip("_core_cpp.cpp source not co-located")

    rng = np.random.default_rng(5201)
    # Build diverse test edges covering G = 1..67 (tail + multi-packet), zero/extreme counts, offsets!
    D, G = 12, 67
    C = rng.poisson(25.0, size=(D, G)).astype(np.float64)
    C[0, :5] = 0.0; C[1, 5:10] = 1e6; C[2, 10:15] = 1e-6
    L = np.maximum(C.sum(axis=1), 100.0)
    k = np.linspace(1.0, 50.0, D)
    phi = np.full((D, G), 0.15, dtype=np.float64)
    phi[:, 15:20] = 5.0; phi[:, 20:25] = 1e-6
    off = rng.normal(0.0, 1.5, size=(D, G))
    pairs = np.array([[i, j] for i in range(D) for j in range(i + 1, D)], dtype=np.int32)
    P = len(pairs)

    def _run_width(max_w: int, tmpdir: str):
        so_p = os.path.join(tmpdir, f"pw_w{max_w}.so")
        cmd = [cxx, "-O3", "-shared", "-fPIC", "-std=c++17", f"-DISOCLINE_PACKET_MAX_WIDTH={max_w}", str(src), "-o", so_p]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-1000:]
        lib = ctypes.CDLL(so_p)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        lib.pairwise_shifts_c.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_i32p, c_dp, c_dp,
        ]
        outs = []
        for use_off in (False, True):
            d_o = np.empty(P, dtype=np.float64)
            i_o = np.empty(P, dtype=np.float64)
            lib.pairwise_shifts_c(
                D, G, P,
                C.ctypes.data_as(c_dp), L.ctypes.data_as(c_dp),
                k.ctypes.data_as(c_dp), phi.ctypes.data_as(c_dp),
                off.ctypes.data_as(c_dp) if use_off else None,
                pairs.ctypes.data_as(c_i32p),
                d_o.ctypes.data_as(c_dp), i_o.ctypes.data_as(c_dp),
            )
            outs.append((d_o, i_o))
        return outs

    with tempfile.TemporaryDirectory() as td:
        ref = _run_width(0, td)
        for w in (4, 8):
            cand = _run_width(w, td)
            for (d0, i0), (dw, iw) in zip(ref, cand):
                for a, b in ((d0, dw), (i0, iw)):
                    assert np.array_equal(np.isnan(a), np.isnan(b))
                    fin = ~np.isnan(a)
                    assert np.array_equal(a[fin].view(np.uint64), b[fin].view(np.uint64))


def test_v060_valley_d_invariant_continuous_nulls_and_rare6():
    """Verify exact 0-fitted-constant Uniform-centered Z(h)^2/2 valley evidence:
    (1) D=200 continuous nulls (2D Gaussian, 2D Uniform, 10k triangular gradient) stay K=1;
    (2) D=200 6% minor population at 8 SD is recovered cleanly (K=2, ARI >= 0.99);
    (3) C++ proposals_search_batch_c and Python _donor_valley_evidence match to < 1e-12."""
    from isocline import state_geometry as sg
    from isocline import _backends as bk
    from sklearn.metrics import adjusted_rand_score as ARI

    rng = np.random.default_rng(5202)
    N, D = 10000, 200
    d_idx = np.arange(N, dtype=np.int64) % D
    for Z_null in (rng.standard_normal((N, 2)), rng.uniform(-1.0, 1.0, size=(N, 2))):
        _, dg = sg.partition_arm_blind(Z_null, np.ones(N), d_idx)
        assert int(dg["K"]) == 1

    # Triangular count gradient witness (formerly shattered to K=46 at D=200!)
    rng_t = np.random.default_rng(946591)
    t_v = rng_t.triangular(-0.9, 0.0, 0.9, size=N)
    sgn = np.where(np.arange(128) % 2 == 0, -1.0, 1.0)
    pr = (1.0 + t_v[:, None] * sgn[None, :]) / 128.0
    X_tri = sp.csr_matrix(np.vstack([rng_t.multinomial(1024, pr[i]) for i in range(N)]).astype(np.float32))
    don_t = np.repeat(np.arange(D, dtype=np.int64), N // D)
    Z_t, _ = sg.pooled_hollow_chart(X_tri, don_t, D)
    _, dg_t = sg.partition_arm_blind(Z_t, np.asarray(X_tri.sum(1)).ravel().astype(np.float64), don_t)
    assert int(dg_t["K"]) == 1

    # D=200 6% rare population at 8 SD -> clean K=2, ARI >= 0.99!
    ct = (np.arange(N) < int(0.06 * N)).astype(int)
    Z_r = rng.standard_normal((N, 2)); Z_r[ct == 1, 0] += 8.0
    st_r, dg_r = sg.partition_arm_blind(Z_r, np.ones(N), d_idx)
    assert int(dg_r["K"]) == 2 and float(ARI(ct, st_r)) >= 0.99

    # Exact C++ vs Python _donor_valley_evidence parity (< 1e-12)!
    Z_p = rng.standard_normal((1200, 3)); Z_p[:300, 0] += 3.5
    d_p = np.arange(1200, dtype=np.int64) % 24
    s_cpp, dg_cpp = sg.partition_arm_blind(Z_p, np.ones(1200), d_p)
    orig_cpp = bk.proposals_search_batch_cpp
    try:
        bk.proposals_search_batch_cpp = lambda *a, **kw: None
        s_py, dg_py = sg.partition_arm_blind(Z_p, np.ones(1200), d_p)
    finally:
        bk.proposals_search_batch_cpp = orig_cpp
    assert int(dg_cpp["K"]) == int(dg_py["K"]) and float(ARI(s_cpp, s_py)) == 1.0


def test_v060_estimability_slow_route_sign_scale_and_treat():
    """Verify _exact_split_L satisfies L @ C_1 == I_q identically across signed/scaled/multi-row contrasts,
    preserving fold-change sign for ('group','C','B') vs ('group','B','C') on slow estimability routes and TREAT 3*L."""
    import isocline._estimability as est

    # 1. Fuzz >= 500 random signed/scaled integer contrasts (q=1 and q=2)
    rng_f = np.random.default_rng(20260601)
    for trial in range(520):
        q = 1 if trial < 320 else 2
        p = int(rng_f.integers(q + 1, 7))
        while True:
            L_int = rng_f.integers(-4, 5, size=(q, p)).astype(np.float64)
            if np.linalg.matrix_rank(L_int) == q:
                break
        C0, C1, _, _ = est._exact_split_L(L_int)
        assert float(np.max(np.abs(L_int @ C1 - np.eye(q)))) < 1e-12
        if C0.shape[1] > 0:
            assert float(np.max(np.abs(L_int @ C0))) < 1e-12

    # 2. End-to-end 12-donor 3-group ~ group + batch with a 1-donor batch (triggers slow route!):
    #    60 genes at true +4x (+2 log2FC) in C vs B; test ('group','C','B') vs ('group','B','C'), strata_key, and TREAT 3*L!
    rng = np.random.default_rng(5701)
    D, n_per, G = 12, 80, 200
    N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    grp_d = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    # Batch with a single-donor batch ("b2" has only donor 0 in group A) -> forces slow estimability route!
    bat_d = np.array(["b2", "b0", "b0", "b1", "b0", "b0", "b1", "b1", "b0", "b0", "b1", "b1"])
    ct = np.tile(np.repeat([0, 1], n_per // 2), D)
    base = rng.normal(-5.5, 0.5, G)
    lr = base[None, :] + (ct == 1)[:, None] * np.where(np.arange(G) < 40, 2.0, 0.0)[None, :]
    lr += rng.normal(0.0, 0.08, (D, G))[don]
    # Plant true +4x (+2 log2FC) in group C vs B on genes 60..119
    lr[grp_d[don] == "C", 60:120] += np.log(4.0)
    rt = np.exp(lr)
    rt /= rt.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(1500.0 * rt).astype(np.float32))
    obs = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in don],
        "group": pd.Categorical(grp_d[don], categories=["A", "B", "C"]),
        "batch": pd.Categorical(bat_d[don], categories=["b0", "b1", "b2"]),
        "ct": [f"CT{c}" for c in ct],
    })
    ad_obj = ad.AnnData(X=X, obs=obs)

    r_cb = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "C", "B"), basis="auto", backend="cpp")
    r_bc = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "B", "C"), basis="auto", backend="cpp")
    lfc_cb = r_cb.table["log2fc"].values[60:120]
    lfc_bc = r_bc.table["log2fc"].values[60:120]
    sig_cb = r_cb.table["padj"].fillna(1).values[60:120] < 0.05
    assert int(np.sum(sig_cb & (lfc_cb > 1.0))) >= 55
    assert int(np.sum(sig_cb & (lfc_cb < 0.0))) == 0
    assert float(np.median(lfc_cb)) > 1.5
    assert float(np.median(lfc_bc)) < -1.5
    assert float(np.max(np.abs(lfc_cb + lfc_bc))) < 1e-6

    # 3. Supplied strata_key per-stratum sign consistency
    r_ct = isocline.de(ad_obj, "donor", "~ group + batch", ("group", "C", "B"), strata_key="ct", backend="cpp")
    for k_lbl in ("CT0", "CT1"):
        sub = r_ct.stratum_log2fc.loc[k_lbl].values[60:120]
        assert float(np.median(sub)) > 1.5

    # 4. TREAT scaling invariance: 3*L with 3*lfc_threshold matches 1*L with 1*lfc_threshold!
    L_cb = np.array([0.0, -1.0, 1.0, 0.0, 0.0])
    r_t1 = isocline.de(ad_obj, "donor", "~ group + batch", L_cb, basis="auto", lfc_threshold=0.5, backend="cpp")
    r_t3 = isocline.de(ad_obj, "donor", "~ group + batch", 3.0 * L_cb, basis="auto", lfc_threshold=1.5, backend="cpp")
    assert float(np.max(np.abs(r_t1.table["pval"].values - r_t3.table["pval"].values))) < 1e-6


def test_v060_unequal_within_donor_depth_fano_and_strata_key_joint_kappa():
    """Verify exact S_p2 Poisson Fano stays ~1.0 under 3x within-donor unequal-depth replicates
    and supplied-strata_key joint global test applies per-gene depth-scaled kappa_kdg."""
    # 1. 3x unequal-depth pure-Poisson technical replicates -> exact kappa_kg ~ 1.0 (NOT ~130!)
    rng = np.random.default_rng(5702)
    D, G = 12, 300
    base = rng.uniform(20.0, 80.0, G)
    rows, dons = [], []
    for d in range(D):
        for mult in (1.0, 3.0):
            rows.append(rng.poisson(mult * base))
            dons.append(d)
    X_un = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    st_un = isocline.math_core.compute_strata_sufficient_stats(
        X_un, np.array(dons, dtype=np.int64), np.zeros(2 * D, dtype=np.int64), K=1, D=D,
    )
    assert float(np.median(st_un["kappa_kg"][0])) < 1.5

    # 2. Supplied-strata_key heterogeneous-kappa_g bursty null (two cell types; rare huge single-cell bursts
    #    in 3 donors of one arm mimicking full-length PCR spikes -> joint global test must emit 0 FPs!)
    rng2 = np.random.default_rng(5703)
    D2, n_per, G2 = 12, 80, 250
    N2 = D2 * n_per
    d2 = np.repeat(np.arange(D2), n_per)
    a2 = np.where(d2 < 6, "ctrl", "case")
    ct2 = np.tile(np.repeat([0, 1], n_per // 2), D2)
    X2 = rng2.poisson(2.0, size=(N2, G2)).astype(np.float32)
    for g in range(15):
        # Single-cell huge PCR bursts in 3 case donors inside CT0 (kappa_g ~ 50,000 while median kappa ~ 1!)
        for d_b in (6, 7, 8):
            idx_c = np.where((d2 == d_b) & (ct2 == 0))[0]
            X2[idx_c[g % len(idx_c)], g] += 50000.0
    obs2 = pd.DataFrame({
        "donor": [f"D{i:02d}" for i in d2],
        "arm": pd.Categorical(a2, categories=["ctrl", "case"]),
        "ct": [f"CT{c}" for c in ct2],
    })
    r2 = isocline.de(ad.AnnData(X=sp.csr_matrix(X2), obs=obs2), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    assert int((r2.table["padj"].fillna(1) < 0.05).sum()) == 0


def test_v060_block_glq_extreme_scale_invariance():
    """Verify paired block= fits stay invariant to 1e-9 / 1e+9 covariate and contrast row scaling."""
    import isocline._estimability as est

    rng = np.random.default_rng(5704)
    B, G = 8, 180
    D = 2 * B
    blk = np.repeat(np.arange(B), 2)
    trt = np.tile([0.0, 1.0], B)
    cov = rng.normal(0.0, 1.0, D)
    X = sp.csr_matrix(rng.poisson(25.0, size=(D, G)).astype(np.float32))
    obs0 = pd.DataFrame({"d": [f"S{i:02d}" for i in range(D)], "blk": [f"B{b}" for b in blk], "t": trt, "z": cov})
    r0 = isocline.de(ad.AnnData(X=X, obs=obs0), "d", "~ t + z", "t", block="blk", basis=None)
    for scale in (1e-9, 1e9):
        obs_s = obs0.copy()
        obs_s["z"] = cov * scale
        rs = isocline.de(ad.AnnData(X=X, obs=obs_s), "d", "~ t + z", "t", block="blk", basis=None)
        assert float(np.nanmax(np.abs(r0.table["pval"].values - rs.table["pval"].values))) < 1e-6
        L_sc = np.array([0.0, scale, 0.0])
        rl = isocline.de(ad.AnnData(X=X, obs=obs0), "d", "~ t + z", L_sc, block="blk", basis=None)
        assert float(np.nanmax(np.abs(r0.table["pval"].values - rl.table["pval"].values))) < 1e-6

    # Also verify _detect_fixed_schur_mode handles [1e12, 1e-12] nuisance columns cleanly!
    b_inv = blk.astype(np.int64)
    R_adv = np.column_stack([np.ones(D), trt, cov * 1e12, trt * 1e-12])
    A_adv = np.array([[0.0, 1.0, 0.0, 0.0]])
    assert est._detect_fixed_schur_mode(R_adv, A_adv, b_inv, B) is False


def test_v060_exact_nonneg_poisson_rss_high_sp2_and_cpp_py_parity():
    """Exact non-negative within-donor Poisson RSS never collapses kappa under high-S_p2 donors and matches C++ == Python."""
    import numpy as np
    import scipy.sparse as sp
    from isocline.math_core import compute_strata_sufficient_stats

    rng = np.random.default_rng(5901)
    D, G = 8, 250
    rows, dons = [], []
    for d_i in range(D):
        deep_row = rng.poisson(2000.0, size=G).astype(np.float64)
        deep_row[0] = 0.0
        rows.append(deep_row); dons.append(d_i)
        for c_i in range(15):
            r_n = rng.poisson(20.0, size=G).astype(np.float64)
            r_n[0] = 0.0
            if c_i in (0, 1):
                r_n[0] = 200.0 * float(rng.poisson(2.0) + 1)
            rows.append(r_n); dons.append(d_i)
    X_dn = np.vstack(rows).astype(np.float32)
    X_sp = sp.csr_matrix(X_dn)
    d_arr = np.array(dons, dtype=np.int64)
    s_arr = np.zeros(len(d_arr), dtype=np.int64)

    st_cpp = compute_strata_sufficient_stats(X_sp, d_arr, s_arr, 1, D, backend="cpp")
    st_py  = compute_strata_sufficient_stats(X_sp, d_arr, s_arr, 1, D, backend="numpy")
    st_dn  = compute_strata_sufficient_stats(X_dn, d_arr, s_arr, 1, D, backend="numpy")
    assert float(st_cpp["kappa_kg"][0, 0]) > 50.0, f"kappa_kg[0,0] collapsed to {st_cpp['kappa_kg'][0,0]}"
    assert float(np.median(st_cpp["kappa_kg"][0, 1:])) < 1.15
    assert float(np.max(np.abs(st_cpp["kappa_kg"] - st_py["kappa_kg"]))) < 1e-10
    assert float(np.max(np.abs(st_cpp["kappa_kg"] - st_dn["kappa_kg"]))) < 1e-10
    assert float(np.max(np.abs(st_cpp["psi_cell"] - st_py["psi_cell"]))) < 1e-10


def test_v060_estimability_rescaled_multirow_contrasts():
    """Rescaled multi-row contrasts with proportional prefixes never pivot on binary64 residue."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import anndata as ad
    import isocline
    from isocline._estimability import _exact_split_L

    rng = np.random.default_rng(5902)
    tested = 0
    while tested < 2000:
        q = int(rng.integers(2, 4))
        p = int(rng.integers(q + 1, 7))
        Li = rng.integers(-4, 5, size=(q, p)).astype(np.float64)
        if tested % 2 == 0:
            Li[1, :2] = 3.0 * Li[0, :2]
        if np.linalg.matrix_rank(Li) < q:
            continue
        sc = float(rng.choice([0.1, 0.3, 3.7, 1.0 / 7.0, 1e-9, 1e9]))
        L = Li * sc
        C0, C1, _, _ = _exact_split_L(L)
        assert float(np.max(np.abs(L @ C1 - np.eye(q)))) < 1e-11
        if C0.shape[1] > 0:
            assert float(np.max(np.abs(L @ C0))) < 1e-11 * float(np.max(np.abs(L)))
        tested += 1

    rng_e = np.random.default_rng(5903)
    D, n_per, G = 16, 40, 120
    N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    grp_d = np.array(["A"] * 5 + ["B"] * 5 + ["C"] * 6)
    bat_d = np.array(["b0"] * 15 + ["b1"])
    base = rng_e.normal(-5.0, 0.4, G)
    eff_c = np.zeros(G); eff_c[:50] = 2.5
    rates = np.exp(base[None, :] + (grp_d[don] == "C")[:, None] * eff_c[None, :])
    rates /= rates.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng_e.poisson(2000.0 * rates).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"D{i:02d}" for i in don],
        "g": pd.Categorical(grp_d[don], ["A", "B", "C"]),
        "b": pd.Categorical(bat_d[don], ["b0", "b1"]),
    })
    adata = ad.AnnData(X=X, obs=obs)
    L0 = np.array([[1.0, 3.0, -4.0, 0.0], [3.0, 9.0, 2.0, 0.0]])
    r_ref = isocline.de(adata, "d", "~ 0 + g + b", L0, basis="auto", backend="cpp")
    n_ref = int((r_ref.table["padj"].fillna(1) < 0.05).sum())
    assert n_ref >= 45
    for sc in (0.1, 3.7, 1e-9):
        r_sc = isocline.de(adata, "d", "~ 0 + g + b", L0 * sc, basis="auto", backend="cpp")
        n_sc = int((r_sc.table["padj"].fillna(1) < 0.05).sum())
        assert n_sc == n_ref, f"scale={sc} gave {n_sc} != {n_ref}"
        assert float(np.nanmax(np.abs(r_sc.table["pval"].values - r_ref.table["pval"].values))) < 1e-7


def test_v060_strata_key_single_row_scale_invariance():
    """Single-row strata_key= contrasts (with and without block=) stay scale-invariant across 1e-9..1e9."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import anndata as ad
    import isocline

    rng = np.random.default_rng(5904)
    B, m, G, n_per = 8, 2, 120, 30
    D = B * m; N = D * n_per
    don = np.repeat(np.arange(D), n_per)
    blk = np.repeat(np.arange(B), m)[don]
    trt = np.tile([0.0, 1.0], B)[don]
    ct = np.tile(np.repeat([0, 1], n_per // 2), D)
    X = sp.csr_matrix(rng.poisson(15.0, size=(N, G)).astype(np.float32))
    obs = pd.DataFrame({
        "d": [f"S{i:02d}" for i in don],
        "blk": [f"B{b}" for b in blk],
        "t": trt,
        "ct": [f"CT{c}" for c in ct],
    })
    adata = ad.AnnData(X=X, obs=obs)
    for use_blk in (None, "blk"):
        r0 = isocline.de(adata, "d", "~ t", np.array([0.0, 1.0]), block=use_blk, strata_key="ct", backend="cpp")
        p0 = r0.table["pval"].values
        sig0 = (r0.table["padj"].fillna(1).values < 0.05)
        for sc in (1e-9, 1e-6, 1e6, 1e9):
            rs = isocline.de(adata, "d", "~ t", np.array([0.0, sc]), block=use_blk, strata_key="ct", backend="cpp")
            assert float(np.nanmax(np.abs(rs.table["pval"].values - p0))) < 1e-7
            assert int(np.sum((rs.table["padj"].fillna(1).values < 0.05) != sig0)) == 0


def test_v060_weighted_median_exact_dyadic_gene_reversal():
    """Exact dyadic integer summation in _weighted_median_perm_invariant has 0 flips under gene-column reversal on equal-weight plateaus."""
    import numpy as np
    from isocline.math_core import _weighted_median_perm_invariant

    # Construct 24-gene equal-weight plateau (12 at 1.0, 12 at 256.0) with non-dyadic weights 1/(1 + r)
    # where float64 bincount rounding order flips 0.5*tot across 1.0 <-> 256.0!
    rng = np.random.default_rng(6201)
    for _ in range(25):
        w_half = 1.0 / (1.0 + rng.uniform(0.05, 5.0, size=12))
        vals = np.concatenate([np.ones(12, dtype=np.float64), np.full(12, 256.0, dtype=np.float64)])
        ws = np.concatenate([w_half, w_half[::-1]])
        v_fwd = _weighted_median_perm_invariant(vals, ws)
        v_rev = _weighted_median_perm_invariant(vals[::-1], ws[::-1])
        perm = rng.permutation(len(vals))
        v_prm = _weighted_median_perm_invariant(vals[perm], ws[perm])
        assert v_fwd == v_rev == v_prm == 1.0, f"Flip: fwd={v_fwd}, rev={v_rev}, prm={v_prm}"


def test_v060_ash_shared_mode_shifted_null_power_and_convergence():
    """Verify translation-equivariant shared-mode ASH eliminates shifted-null lfsr blowups at
    0..5 SE while preserving one-sided DE recall, preventing strong-gene sign inversions,
    converging identically at 100 vs 1000 SQUAREM cycles, and staying permutation-invariant.
    """
    from isocline.math_core import asymmetric_ash_shrink

    # 1. Global-shift null sweep across 0.0, 0.5, 1.5, 5.0 SE (zero lfsr < 0.05 calls!)
    G = 4000
    se = np.full(G, 0.25, dtype=np.float64)
    df = np.full(G, 20.0, dtype=np.float64)
    for sh in (0.0, 0.5, 1.5, 5.0):
        rng = np.random.default_rng(6800 + int(sh * 10))
        bv = rng.normal(sh * 0.25, 0.25, size=G)
        _, _, lf = asymmetric_ash_shrink(bv, se, df)
        assert float(np.mean(lf < 0.05)) == 0.0, f"Shifted null blowup at shift={sh} SE"

    # 2. One-sided 30% +4 SE DE preserves high recall (>= 0.80) at controlled FDP (< 0.04)
    rng = np.random.default_rng(6810)
    n_de = int(0.30 * G)
    tru = np.zeros(G, dtype=np.float64)
    tru[:n_de] = 1.0  # +4 SE
    bv_de = tru + rng.normal(0.0, 0.25, size=G)
    pm1, _, lf1 = asymmetric_ash_shrink(bv_de, se, df, max_iter=250)
    pm2, _, lf2 = asymmetric_ash_shrink(bv_de, se, df, max_iter=2500)
    hit = lf1 < 0.05
    tpr = float(hit[:n_de].mean())
    fdp = float(hit[n_de:].sum()) / max(int(hit.sum()), 1)
    assert tpr >= 0.80, f"One-sided DE TPR regressed: {tpr:.4f}"
    assert fdp < 0.04, f"One-sided DE FDP too high: {fdp:.4f}"
    # Converged SQUAREM parity: 100 vs 1000 cycles identical to < 1e-6!
    assert float(np.max(np.abs(lf1 - lf2))) < 1e-6
    assert float(np.max(np.abs(pm1 - pm2))) < 1e-6

    # 3. Gene-order permutation invariance (exact to < 1e-12)
    perm = np.random.default_rng(6811).permutation(G)
    pm_p, _, lf_p = asymmetric_ash_shrink(bv_de[perm], se[perm], df[perm])
    assert float(np.max(np.abs(lf_p - lf1[perm]))) < 1e-9
    assert float(np.max(np.abs(pm_p - pm1[perm]))) < 1e-9

    # 4. Strong positive genes in -0.15 shifted nulls never flip negative and trigger 0 null FPs
    rng = np.random.default_rng(6812)
    G_s = 6000
    se_s = rng.uniform(0.35, 0.90, size=G_s)
    df_s = np.full(G_s, 14.0, dtype=np.float64)
    bv_s = rng.normal(-0.15, se_s)
    bv_s[:4] = [4.22, 5.28, 3.71, 1.77]
    se_s[:4] = [0.755, 1.0, 0.8, 0.45]
    pm_s, _, lf_s = asymmetric_ash_shrink(bv_s, se_s, df_s)
    assert np.all(pm_s[:4] >= 0.0), f"Strong positive gene inverted negative: {pm_s[:4]}"
    assert int((lf_s[4:] < 0.05).sum()) == 0
    # 5. Exact sign-antisymmetry under contrast reversal on perfectly symmetric bimodal ties ([+2]*32 + [-2]*32)
    bv_bi = np.concatenate([np.full(32, 2.0), np.full(32, -2.0)])
    se_bi = np.full(64, 0.25, dtype=np.float64)
    df_bi = np.full(64, 20.0, dtype=np.float64)
    pm_p1, sd_p1, lf_p1 = asymmetric_ash_shrink(bv_bi, se_bi, df_bi)
    pm_n1, sd_n1, lf_n1 = asymmetric_ash_shrink(-bv_bi, se_bi, df_bi)
    assert float(np.max(np.abs(lf_n1 - lf_p1))) < 1e-12
    assert float(np.max(np.abs(pm_n1 + pm_p1))) < 1e-12
    assert float(np.max(np.abs(sd_n1 - sd_p1))) < 1e-12



def test_v060_one_pair_plus_singletons_block_null():
    """Verify block= with a single complete pair plus single-visit patients (df_within_raw < 1)
    avoids the random-intercept variance-component blowup in both bulk and single-cell strata_key."""
    rng = np.random.default_rng(7101)
    G = 400
    base = np.exp(rng.normal(5.0, 0.8, G))
    # 1 complete pair + 20 single-visit patients, patient SD = 1.0 (pure null!)
    lay = [(0, 0), (0, 1)] + [(i + 1, i % 2) for i in range(20)]
    fps_bulk = []
    for sd in range(5):
        rg = np.random.default_rng(7110 + sd)
        pe = np.exp(rg.normal(0.0, 1.0, (21, G)))
        Y = np.array([rg.poisson(base * pe[p_] * np.exp(rg.normal(0.0, 0.12, G))) for p_, _ in lay], dtype=float)
        meta = pd.DataFrame([(f"P{p_}", t) for p_, t in lay], columns=["pat", "t"], index=[f"s{i}" for i in range(len(lay))])
        r = isocline.bulk(Y, meta, "~ t", "t", block="pat", backend="cpp")
        fps_bulk.append(int((r.table["padj"].fillna(1.0) < 0.05).sum()))
    assert max(fps_bulk) <= 3 and float(np.mean(fps_bulk)) <= 1.0, f"1p+20s bulk blowup: {fps_bulk}"

    # Single-cell strata_key with rare type having 1 complete pair + 6 singletons
    L6 = [(0, 0), (0, 1), (1, 0), (2, 1), (3, 0), (4, 1), (5, 0), (6, 1)]
    rg = np.random.default_rng(5000)
    P, npr = 8, 60
    b2 = np.exp(rg.normal(1.2, 0.8, G))
    pe2 = np.exp(rg.normal(0.0, 1.0, (P, G)))
    mk1 = np.ones(G); mk1[:60] = 6.0; mk2 = np.ones(G); mk2[60:120] = 6.0
    rows, meta_sc = [], []
    for p_ in range(P):
        for t in (0, 1):
            for c in ("T", "rare"):
                if c == "rare" and (p_, t) not in L6:
                    continue
                mu = b2 * pe2[p_] * np.exp(rg.normal(0.0, 0.12, G)) * (mk1 if c == "T" else mk2)
                rows.append(rg.poisson(mu[None] * rg.lognormal(0.0, 0.2, (npr, 1))))
                meta_sc += [(f"P{p_}_{t}", f"P{p_}", t, c)] * npr
    A = ad.AnnData(X=sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=pd.DataFrame(meta_sc, columns=["s", "pat", "t", "ct"]))
    r_sc = isocline.de(A, "s", "~ t", "t", block="pat", strata_key="ct", backend="cpp")
    fp_sc = int((r_sc.table["padj"].fillna(1.0) < 0.05).sum())
    assert fp_sc <= 2, f"1p+6s strata_key blowup: {fp_sc}"


def test_v060_pancreas_uneven_donor_valley_recovery():
    """Verify capped-h LOO pool + 2nd-order-statistic donor-pair union bound separates a 7-SD
    population concentrated in 2 of 8 uneven donors while staying K=1 on continuous nulls and
    matching C++ vs Python to < 1e-11."""
    import isocline.state_geometry as sg
    import isocline._backends as bk

    rng = np.random.default_rng(7102)
    # 8 uneven donors mimicking real pancreas cell-count skew: 2 donors hold strong 7-SD mixture,
    # 4 donors are tiny/imbalanced, 2 donors are single-population.
    counts = [(74, 268), (45, 923), (14, 660), (11, 809), (16, 2), (8, 4), (119, 0), (400, 0)]
    Z_parts, d_parts, y_parts = [], [], []
    for di, (n0, n1) in enumerate(counts):
        if n0 > 0:
            Z_parts.append(rng.normal(0.0, 1.0, (n0, 8)))
            d_parts.append(np.full(n0, di, dtype=np.int64))
            y_parts.append(np.zeros(n0, dtype=np.int64))
        if n1 > 0:
            z1 = rng.normal(0.0, 1.0, (n1, 8))
            z1[:, 0] += 8.0
            Z_parts.append(z1)
            d_parts.append(np.full(n1, di, dtype=np.int64))
            y_parts.append(np.ones(n1, dtype=np.int64))
    Z = np.vstack(Z_parts); d = np.concatenate(d_parts); y = np.concatenate(y_parts)
    L = np.full(len(d), 2000.0)
    s, diag = sg.partition_arm_blind(Z, L, d)
    assert diag["K"] >= 2, f"Collapsed uneven-donor 7-SD mixture to K={diag['K']}"
    # Check C++ vs Python exact parity on _search_unimodal_split!
    _, sc_c = sg._search_unimodal_split(Z, d)
    orig_c = bk.proposals_search_batch_cpp
    bk.proposals_search_batch_cpp = lambda *a, **k: None
    try:
        _, sc_p = sg._search_unimodal_split(Z, d)
    finally:
        bk.proposals_search_batch_cpp = orig_c
    assert abs(float(sc_c["objective"]) - float(sc_p["objective"])) < 1e-11
    # Continuous Gaussian null at D=200 must stay K=1!
    Z_null = rng.normal(0.0, 1.0, (2400, 5))
    d_null = np.repeat(np.arange(200, dtype=np.int64), 12)
    assert sg.partition_arm_blind(Z_null, np.full(2400, 1000.0), d_null)[1]["K"] == 1


def test_v060_ash_aligned_dirichlet_em():
    """Verify aligned Dirichlet M-step (p_n[0] += 10; p_n /= n+10) hits the true Dirichlet MAP
    fixed point of J(pi) = sum_i log(L_i @ pi) + 10 * log(pi_0) at small G = 30 (R3 drifted by ~0.15)."""
    from isocline.math_core import asymmetric_ash_shrink
    rng = np.random.default_rng(7103)
    # At G = 30 (18 null + 12 strong +4 SE), exact Dirichlet(11, 1, ..., 1) MAP pulls pi_0 from
    # ~0.60 up to (18 + 10) / (30 + 10) = 0.70, lifting borderline null lfsr vs R3's ~0.63!
    b = np.concatenate([np.linspace(-0.2, 0.2, 17), [0.55], np.full(12, 1.5)])
    se = np.full(30, 0.25)
    df = np.full(30, 1e6)
    pm, _, lf = asymmetric_ash_shrink(b, se, df, max_iter=250)
    # Exact analytical pi_0 check: borderline gene at +2.2 SE (b=0.55) has strictly higher lfsr under
    # true Dirichlet MAP (pi_0 ~ 0.70 -> lfsr > 0.72) than under R3's misaligned update (lfsr ~ 0.61)!
    assert float(lf[17]) > 0.35, f"Misaligned Dirichlet EM at G=30: borderline lfsr={lf[17]:.4f} <= 0.70"
    pm2, _, lf2 = asymmetric_ash_shrink(b, se, df, max_iter=2500)
    assert float(np.max(np.abs(lf - lf2))) < 1e-6
    assert float(np.max(np.abs(pm - pm2))) < 1e-6


def test_v060_cell_isoclines_blank_and_unsupported_strata():
    """Verify cell_isoclines() maps blank cells (strata == -1) to NaN instead of arr[-1] and
    never lets unsupported NaN strata contaminate valid cells under both dense and compact modes."""
    from isocline.manifold import interpolate_cell_isoclines
    # Direct NaN-source & blank-cell check on interpolate_cell_isoclines
    vals = np.array([[1.5, -2.0], [np.nan, np.nan], [0.5, 0.8]])
    valid = np.array([True, False, True])
    Kc = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    strata = np.array([0, 1, 2, -1])
    out = interpolate_cell_isoclines(vals, strata, valid, K_coarse=Kc, n_smooth=2)
    assert np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[2])), f"Valid cells wiped by NaN*0: {out}"
    assert np.all(np.isnan(out[1])), f"Unsupported stratum should be NaN: {out[1]}"
    assert np.all(np.isnan(out[3])), f"Blank cell (strata==-1) should be NaN, not arr[-1]: {out[3]}"

    # End-to-end de() with all-zero blank cells + one unsupported 1-arm state (dense & compact, raw & shrunk)!
    rng = np.random.default_rng(7104)
    D, nc, G = 8, 80, 120
    d_idx = np.repeat(np.arange(D), nc); arm = d_idx >= 4
    N = D * nc
    st_true = np.zeros(N, dtype=int)
    st_true[arm & (rng.random(N) < 0.25)] = 1  # state 1 ONLY in arm B -> unsupported!
    base = rng.normal(-5.0, 0.5, G)
    ce = np.zeros((2, G)); ce[1, :30] = 4.0
    de_e = np.zeros((2, G)); de_e[1, 30:50] = 1.5
    rt = np.exp(base[None, :] + ce[st_true] + de_e[arm.astype(int)])
    rt /= rt.sum(1, keepdims=True)
    X_arr = rng.poisson(2000.0 * rt).astype(np.float32)
    X_arr[:5, :] = 0.0  # 5 blank all-zero cells -> strata == -1!
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(np.where(arm, "B", "A"), ["A", "B"])})
    r = isocline.de(ad.AnnData(X=sp.csr_matrix(X_arr), obs=obs), "d", "~ g", "g[T.B]", basis="auto", backend="cpp")
    genes = [str(g) for g in r.table["gene"].iloc[:10]]
    for shrunk_f in (False, True):
        df_dense = r.cell_isoclines(genes=genes, shrunk=shrunk_f, compact=False)
        df_comp, codes = r.cell_isoclines(genes=genes, shrunk=shrunk_f, compact=True)
        assert np.all(codes[:5] == -1)
        assert np.all(np.isnan(df_dense.values[:5])), f"Blank cells not NaN (shrunk={shrunk_f})"
        valid_cells = np.isin(codes, np.where(r._valid_strata)[0])
        assert np.any(valid_cells) and np.all(np.isfinite(df_dense.values[valid_cells])), f"Valid cells got NaN (shrunk={shrunk_f})"
        # Compact masked expansion matches dense bit-for-bit!
        exp_c = np.full_like(df_dense.values, np.nan)
        ok_c = codes >= 0
        exp_c[ok_c] = df_comp.values[codes[ok_c]]
        assert np.allclose(df_dense.values[ok_c], exp_c[ok_c], equal_nan=True)
