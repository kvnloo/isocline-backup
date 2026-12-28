"""Mutant-proof regression tests for all 7 Preemption Audit findings (ISO-P0-01..05, ISO-P1-01, ISO-P2-01)
plus unequal-cell & expression-shift UMI guardrails."""
import warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
import isocline
from isocline import evidence as _ev


def _auroc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def test_iso_p0_01_shortest_half_majority_null_resists_tight_minority_de():
    """ISO-P0-01: Tight 20% DE module must never hijack _zero (AUROC >= 0.99, FDP <= 0.08)."""
    rng = np.random.default_rng(11)
    D, G, n_de = 12, 2000, 400
    is_de = np.arange(G) < n_de
    cond = np.array(["ctrl"] * 6 + ["trt"] * 6)
    meta = pd.DataFrame({"cond": cond}, index=[f"d{i}" for i in range(D)])
    mu = np.empty((D, G), dtype=np.float64)
    mu[:, n_de:] = 50.0 * np.exp(rng.normal(0.0, 0.50, size=(D, G - n_de)))
    mu[:, :n_de] = 2000.0 * np.exp(rng.normal(0.0, 0.05, size=(D, n_de)) + (cond == "trt")[:, None] * (2.0 * np.log(2.0)))
    Y = rng.poisson(mu).astype(np.float64)
    tab = isocline.bulk(Y, meta, "~ cond", "cond[T.trt]").table
    sig = tab["padj"].to_numpy() < 0.05
    tp, fp = int(np.sum(sig & is_de)), int(np.sum(sig & ~is_de))
    auc = _auroc(-np.log10(np.maximum(tab["pval"].to_numpy(), 1e-300)), is_de)
    assert auc >= 0.99
    assert fp / max(tp + fp, 1) <= 0.08
    assert abs(float(np.median(tab["log2fc"].to_numpy()[~is_de]))) < 0.25


def test_iso_p0_02_heteroscedastic_arms_and_skewed_covariate_null_calibrated():
    """ISO-P0-02: Unbalanced 16v4 & skewed log_dose heteroscedastic pure nulls must stay <= 1% FP."""
    rng = np.random.default_rng(101)
    G = 1200
    cond = np.array(["ctrl"] * 16 + ["dis"] * 4)
    sd = np.where(cond == "ctrl", 0.15, 0.75)[:, None]
    Y = rng.poisson(200.0 * np.exp(rng.normal(0.0, sd, size=(20, G)))).astype(np.float64)
    r1 = isocline.bulk(Y, pd.DataFrame({"cond": cond}, index=[f"d{i}" for i in range(20)]), "~ cond", "cond[T.dis]")
    assert int(np.sum(r1.table["padj"] < 0.05)) <= int(0.015 * G)
    assert float(np.mean(r1.table["pval"] < 0.05)) <= 0.08
    x_cov = np.array([0.0] * 12 + [1.0, 2.0, 5.0, 10.0])
    sd_c = (0.15 + 0.65 * x_cov / 10.0)[:, None]
    Yc = rng.poisson(200.0 * np.exp(rng.normal(0.0, sd_c, size=(len(x_cov), G)))).astype(np.float64)
    r2 = isocline.bulk(Yc, pd.DataFrame({"x": x_cov}, index=[f"d{i}" for i in range(len(x_cov))]), "~ x", "x")
    assert int(np.sum(r2.table["padj"] < 0.05)) <= int(0.015 * G)


def test_iso_p0_03_unpooled_gene_own_and_stratum_pval_calibration():
    """ISO-P0-03: High-expr null genes & responding-CT stratum_pval must stay calibrated (~5% p<0.05)."""
    rng = np.random.default_rng(201)
    D, G, n_hi = 12, 2000, 100
    cond = np.array(["ctrl"] * 6 + ["trt"] * 6)
    base = np.concatenate([np.full(n_hi, 500.0), np.full(G - n_hi, 1.0)])
    Y = rng.poisson(base[None, :] * np.exp(rng.normal(0.0, 0.15, size=(D, G)))).astype(np.float64)
    p = isocline.bulk(Y, pd.DataFrame({"cond": cond}, index=[f"d{i}" for i in range(D)]), "~ cond", "cond[T.trt]").table["pval"].to_numpy()
    assert float(np.mean(p[:n_hi] < 0.05)) <= 0.12
    K, Gk, n_de = 10, 600, 180
    is_de = np.arange(Gk) < n_de
    rows_X, rows_d, rows_s, rows_c = [], [], [], []
    for k in range(K):
        for d in range(D):
            arm = "trt" if d >= 6 else "ctrl"
            mu_g = 150.0 * np.exp(rng.normal(0.0, 0.25, size=Gk))
            if k == 0 and arm == "trt":
                mu_g[:n_de] *= np.exp(1.5 * np.log(2.0))
            rows_X.append(rng.poisson(mu_g))
            rows_d.append(f"d{d}"); rows_s.append(f"ct{k}"); rows_c.append(arm)
    obs = pd.DataFrame({"donor": rows_d, "ct": rows_s, "cond": rows_c}, index=[f"c{i}" for i in range(len(rows_d))])
    ad = SimpleNamespace(X=sp.csr_matrix(np.vstack(rows_X).astype(np.float64)), obs=obs, var_names=pd.Index([f"g{i}" for i in range(Gk)]), obsm={}, layers={}, n_vars=Gk, obs_names=obs.index)
    res = isocline.de(ad, donor_key="donor", formula="~ cond", contrast="cond[T.trt]", strata_key="ct")
    p0 = res.stratum_pval.loc["ct0"].to_numpy()
    assert float(np.mean(p0[~is_de] < 0.05)) <= 0.10


def test_iso_p0_04_per_donor_pgf_copies_resists_dd_inversion_and_unequal_cells():
    """ISO-P0-04: Raw integer UMI differential dispersion must keep copies ~1.0, AUROC >= 0.95, and 40v280 UMI null clean."""
    rng = np.random.default_rng(301)
    D, n_per_d, G = 12, 150, 500
    is_dd = np.arange(G) < 300
    base_mu = np.exp(rng.normal(np.log(1.0), 1.1, size=G))
    rows, donors, conds = [], [], []
    for d in range(D):
        arm = "trt" if d >= 6 else "ctrl"
        gmu = base_mu * np.exp(rng.normal(0.0, 0.05, size=G))
        psi_d = np.where((arm == "trt") & is_dd, 2.0 * np.clip((1.0 / np.maximum(base_mu, 0.1)) ** 0.7, 0.3, 5.0), 0.10)
        sh = 1.0 / psi_d
        lam = rng.gamma(sh[None, :], (gmu / sh)[None, :], size=(n_per_d, G))
        lib = np.exp(rng.normal(0.0, 0.2, size=(n_per_d, 1)))
        rows.append(sp.csr_matrix(rng.poisson(lam * lib).astype(np.float32)))
        donors.extend([f"d{d}"] * n_per_d); conds.extend([arm] * n_per_d)
    X = sp.vstack(rows, format="csr")
    obs = pd.DataFrame({"donor": donors, "cond": conds}, index=[f"c{i}" for i in range(X.shape[0])])
    ad = SimpleNamespace(X=X, obs=obs, var_names=pd.Index([f"g{i}" for i in range(G)]), obsm={}, layers={}, n_vars=G, obs_names=obs.index)
    st = isocline.math_core.compute_strata_sufficient_stats(X, np.repeat(np.arange(D), n_per_d), np.zeros(X.shape[0], int), K=1, D=D)
    cp = _ev.copies_per_molecule(st, 0)
    assert cp.max() < 1.15
    tab = isocline.de(ad, donor_key="donor", formula="~ cond", contrast="cond[T.trt]", basis="auto").table
    ok = np.isfinite(tab["pval_disp"].to_numpy())
    auc = _auroc(-np.log10(np.maximum(tab["pval_disp"].to_numpy()[ok], 1e-300)), is_dd[ok])
    assert auc >= 0.95
    assert float(np.mean((tab["padj_disp"].to_numpy() < 0.05)[~is_dd])) <= 0.08
    rng2 = np.random.default_rng(909)
    Du, Gu = 20, 400
    armu = np.arange(Du) >= 10
    donu = np.repeat(np.arange(Du), np.where(armu, 280, 40))
    rateu = np.exp(rng2.uniform(np.log(0.05), np.log(2.5), Gu))
    Xu = sp.csr_matrix(rng2.poisson(np.exp(rng2.normal(0.0, 0.4, len(donu)))[:, None] * rateu[None, :] * np.exp(rng2.normal(0.0, 0.2, (Du, Gu)))[donu]).astype(np.float32))
    obsu = pd.DataFrame({"d": [f"D{i}" for i in donu], "g": pd.Categorical(["case" if armu[i] else "ctrl" for i in donu], ["ctrl", "case"]), "ct": "S0"}, index=[f"u{i}" for i in range(len(donu))])
    adu = SimpleNamespace(X=Xu, obs=obsu, var_names=pd.Index([f"g{i}" for i in range(Gu)]), obsm={}, layers={}, n_vars=Gu, obs_names=obsu.index)
    tu = isocline.de(adu, "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
    assert int((tu["padj_disp"].fillna(1.0) < 0.05).sum()) <= 2


def test_iso_p0_05_paired_interaction_within_and_longitudinal_covariate_null():
    """ISO-P0-05a/b: Paired ~ cond * sex uses block_mode='within' (TPR>=90%); ~ cond + rin longitudinal null <= 1% FP."""
    rng = np.random.default_rng(401)
    G, n_int = 500, 100
    is_int = np.arange(G) < n_int
    rows, pat, sex, cond = [], [], [], []
    for p_i in range(12):
        sx = "F" if p_i < 6 else "M"
        pe = rng.normal(0.0, 1.5, size=G)
        for cd in ("ctrl", "trt"):
            mu = 200.0 * np.exp(pe + rng.normal(0.0, 0.15, size=G))
            if cd == "trt" and sx == "M":
                mu[:n_int] *= 2.0
            rows.append(rng.poisson(mu)); pat.append(f"p{p_i}"); sex.append(sx); cond.append(cd)
    r_blk = isocline.bulk(np.vstack(rows).astype(float), pd.DataFrame({"patient": pat, "sex": sex, "cond": cond}, index=[f"s{i}" for i in range(len(pat))]), "~ cond * sex", "cond[T.trt]:sex[T.M]", block="patient")
    assert r_blk.diagnostics["block_mode"] == "within"
    assert float(np.mean((r_blk.table["padj"].to_numpy() < 0.05)[is_int])) >= 0.90
    rows2, pat2, cond2, rin2 = [], [], [], []
    for p_i in range(4):
        pe, ps = rng.normal(0.0, 0.5, size=G), rng.normal(0.0, 0.4, size=G)
        for cd in ("ctrl", "trt"):
            for _ in range(5):
                mu = 200.0 * np.exp(pe + (ps if cd == "trt" else 0.0) + rng.normal(0.0, 0.08, size=G))
                rows2.append(rng.poisson(mu)); pat2.append(f"p{p_i}"); cond2.append(cd); rin2.append(float(rng.uniform(7.0, 9.5)))
    r_lon = isocline.bulk(np.vstack(rows2).astype(float), pd.DataFrame({"patient": pat2, "cond": cond2, "rin": rin2}, index=[f"v{i}" for i in range(len(pat2))]), "~ cond + rin", "cond[T.trt]", block="patient")
    assert int(np.sum(r_lon.table["padj"] < 0.05)) <= 5


def test_iso_p1_01_and_p2_01_tuple_contrasts_and_constant_sum_log():
    """ISO-P1-01 & ISO-P2-01: Pairwise tuple contrast works on all Patsy codings; constant-sum dense log emits warning."""
    rng = np.random.default_rng(601)
    meta = pd.DataFrame({"cond": ["A"] * 4 + ["B"] * 4 + ["C"] * 4}, index=[f"d{i}" for i in range(12)])
    Y = rng.poisson(50.0, size=(12, 50)).astype(np.float64)
    for form in ("~ cond", "~ 0 + cond", "~ C(cond, Treatment('B'))", "~ C(cond, Sum)"):
        r = isocline.bulk(Y, meta, form, ("cond", "C", "A"))
        assert r.diagnostics["contrast_cols"] == ["cond:C_vs_A"]
    Y_log = np.log2(rng.gamma(10.0, 10.0, size=(200, 100)) + 1.0)
    Y_log = Y_log / Y_log.sum(axis=1, keepdims=True) * 100.0
    _, t_est, proof = isocline._scale._normalised(Y_log)
    assert proof is False and t_est == 0.0
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        isocline._scale.linear_scale(Y_log, native=True, single_cells=True)
    assert len(wrec) >= 1


def test_law_apart_wild_donor_information_weighted():
    """Information-weighted projection in law_apart_c: one wild 1M-count donor dominating gene 0 must NOT spread
    a spurious negative effect across all other donors (FAIL on v1.0.0 -> PASS on v1.1.0)."""
    rng = np.random.default_rng(707)
    D, G = 12, 200
    cond = np.array(["ctrl"] * 6 + ["trt"] * 6)
    C = rng.poisson(100.0, size=(D, G)).astype(np.float64)
    C[0, :] = rng.poisson(0.2, size=G).astype(np.float64)
    C[0, 0] = 1_000_000.0
    C[1:, 0] = rng.poisson(500.0, size=D - 1).astype(np.float64)
    meta = pd.DataFrame({"cond": cond}, index=[f"d{i}" for i in range(D)])
    r_cpp = isocline.bulk(C, meta, "~ cond", "cond[T.trt]", backend="cpp").table
    r_np  = isocline.bulk(C, meta, "~ cond", "cond[T.trt]", backend="numpy").table
    assert float(r_cpp["pval"].iloc[0]) > 0.10
    assert float(r_cpp["padj"].iloc[0]) > 0.20
    assert abs(float(r_cpp["log2fc"].iloc[0] - r_np["log2fc"].iloc[0])) < 1e-6


def test_v110_r2_b1_backed_strays_live_strata_parity(tmp_path):
    """Regression B1: _PrecomputedSquares must track live strata after strays() moves cells on clean backed .h5ad."""
    import anndata as ad
    from isocline import math_core as mc, state_geometry as sg
    from isocline._windows import row_windows

    rg = np.random.default_rng(123)
    N, G, D = 1200, 120, 8
    d_idx = np.repeat(np.arange(D, dtype=np.int64), N // D)
    st_init = np.tile(np.repeat([0, 1], N // (2 * D)), D).astype(np.int64)
    rates = np.exp(rg.normal(-0.5, 0.5, (2, G)))
    rates[0, :30] *= 8.0
    rates[1, 30:60] *= 8.0
    true_st = st_init.copy()
    true_st[: N // (2 * D)] = 1
    u = rg.poisson(rates[true_st])
    pos = u > 0
    Y = np.zeros_like(u)
    Y[pos] = u[pos] + rg.negative_binomial(u[pos], 0.5)
    Y = np.minimum(Y, 200).astype(np.float32)
    Y[Y.sum(axis=1) == 0, 0] = 1.0
    X = sp.csr_matrix(Y)
    obs = pd.DataFrame(
        {"d": [f"D{i}" for i in d_idx], "g": pd.Categorical(["a" if i < 4 else "b" for i in d_idx], ["a", "b"])},
        index=[f"c{i}" for i in range(N)],
    )
    h5p = tmp_path / "b1_strays.h5ad"
    ad.AnnData(X=X, obs=obs).write_h5ad(h5p, compression="gzip")
    b = ad.read_h5ad(h5p, backed="r")
    try:
        rw = row_windows(b.X, 100000, native=True)
        sm, sb = st_init.copy(), st_init.copy()
        st_m = mc.compute_strata_sufficient_stats(X, d_idx, sm, K=2, D=D, backend="cpp")
        st_b = mc.compute_strata_sufficient_stats(rw, d_idx, sb, K=2, D=D, backend="cpp")
        sg.strays(st_m, sm, d_idx)
        sg.strays(st_b, sb, d_idx)
        assert int(np.sum(sm != st_init)) > 0
        assert type(st_b["squares"]).__name__ == "_PrecomputedSquares"
        X0 = np.ones((D, 1))
        X1 = (np.arange(D) >= 4).astype(float)[:, None]
        gm = _ev.infer(st_m, [0, 1], X0, X1, spread=True, backend="cpp")["gene"]
        gb = _ev.infer(st_b, [0, 1], X0, X1, spread=True, backend="cpp")["gene"]
        assert float(np.nanmax(np.abs(gm["pval"] - gb["pval"]))) == 0.0
        rw.close()
    finally:
        b.file.close()


def test_v110_r2_b2_multistate_finite_cr2_df_gaussian_copula():
    """Regression B2: Multi-state omnibus null must stay calibrated under finite cr2_df (K=5 16v4 50%-het)."""
    import anndata as ad
    rg = np.random.default_rng(731)
    K, D, G, n_het = 5, 20, 1000, 500
    rows_X, rows_d, rows_s, rows_c = [], [], [], []
    for k in range(K):
        for d in range(D):
            arm = "dis" if d >= 16 else "ctrl"
            sd = np.where(np.arange(G) < n_het, 0.75 if arm == "dis" else 0.15, 0.15)
            rows_X.append(rg.poisson(150.0 * np.exp(rg.normal(0.0, sd))))
            rows_d.append(f"d{d}")
            rows_s.append(f"ct{k}")
            rows_c.append(arm)
    obs = pd.DataFrame({"donor": rows_d, "ct": rows_s, "cond": rows_c}, index=[f"c{i}" for i in range(len(rows_d))])
    res = isocline.de(
        ad.AnnData(X=sp.csr_matrix(np.vstack(rows_X).astype(float)), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(G)])),
        "donor", "~ cond", "cond[T.dis]", strata_key="ct", backend="cpp",
    )
    fp_rate = float((res.table["padj"] < 0.05).mean())
    assert fp_rate <= 0.015, f"Multi-state finite-df null exploded: FP={fp_rate:.4f}"
    # Mixed-df no-hijack power: 1 heavy-het finite-df state must never crush true DE power in normal states!
    rg_m = np.random.default_rng(77)
    Km, Dm, Gm = 6, 16, 600
    Cm = np.zeros((Km, Dm, Gm), dtype=float)
    for k in range(Km):
        for d in range(Dm):
            if k == 0:
                sdm = np.where(np.arange(Gm) < 150, 0.85 if d >= 12 else 0.15, 0.15)
                Cm[k, d] = rg_m.poisson(150.0 * np.exp(rg_m.normal(0.0, sdm)))
            else:
                eff = np.where((np.arange(Gm) >= 200) & (np.arange(Gm) < 250) & (k <= 3) & (d >= 12), 1.3, 0.0)
                Cm[k, d] = rg_m.poisson(150.0 * np.exp(eff + rg_m.normal(0.0, 0.18, Gm)))
    Lm = Cm.sum(axis=2)
    stm = {"C": Cm, "L": Lm, "S2": Lm**2, "S3": Lm**3, "S4": Lm**4, "count": np.ones((Km, Dm), int), "full": np.ones((Km, Dm), int), "squares": None}
    om = _ev.infer(stm, list(range(Km)), np.ones((Dm, 1)), (np.arange(Dm) >= 12).astype(float)[:, None], backend="cpp")["gene"]["pval"]
    _o = np.argsort(om); _q = np.empty_like(om); _q[_o] = np.minimum(1.0, np.minimum.accumulate((om[_o] * len(om) / np.arange(1, len(om) + 1))[::-1])[::-1])
    tp_m = int((_q[200:250] < 0.05).sum())
    assert tp_m >= 45, f"Mixed-df finite-df state hijacked omnibus DE power: TP={tp_m}/50"


def test_v110_r2_b3_bimodal_and_zip_raw_umi_copies_dispersion():
    """Regression B3: Bimodal and zero-inflated raw UMI 60% DD must keep copies ~ 1.0, AUROC >= 0.92, unchanged FP <= 5%."""
    import anndata as ad
    for kind in ("bimodal", "zip"):
        rg = np.random.default_rng(8001)
        D, n_per, G = 12, 150, 500
        is_dd = np.arange(G) < 300
        base_mu = np.exp(rg.normal(np.log(1.0), 1.0, G))
        rows, don, cond = [], [], []
        for d in range(D):
            arm = "trt" if d >= 6 else "ctrl"
            lib_c = np.exp(rg.normal(0.0, 0.3, (n_per, 1)))
            if arm == "trt":
                mult = np.where(is_dd[None, :], np.where(rg.random((n_per, G)) < 0.5, 0.2, 1.8) if kind == "bimodal" else (rg.random((n_per, G)) > 0.6) * 2.5, 1.0)
            else:
                mult = 1.0
            rows.append(sp.csr_matrix(rg.poisson(base_mu[None, :] * mult * lib_c).astype(np.float32)))
            don.extend([f"d{d}"] * n_per)
            cond.extend([arm] * n_per)
        X = sp.vstack(rows, format="csr")
        obs = pd.DataFrame({"d": don, "g": pd.Categorical(cond, ["ctrl", "trt"]), "ct": "S0"}, index=[f"c{i}" for i in range(X.shape[0])])
        t = isocline.de(ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(G)])), "d", "~ g", "g[T.trt]", strata_key="ct", backend="cpp").table
        pd_, qd_ = t["pval_disp"].to_numpy(), t["padj_disp"].fillna(1.0).to_numpy()
        ok = np.isfinite(pd_)
        auc = _auroc(-np.log10(np.maximum(pd_[ok], 1e-300)), is_dd[ok])
        unch_fp = float(np.mean((qd_ < 0.05)[~is_dd]))
        assert auc >= 0.92 and unch_fp <= 0.05, f"{kind}: AUROC={auc:.4f}, unch_fp={unch_fp:.4f}"


def test_v110_r2_b4_longitudinal_multi_covariate_no_cliff_gate():
    """Regression B4: Adding a second sample covariate (`~ cond + c0 + c1`, 2 visits/arm) must stay clustered and FP <= 1%."""
    rg = np.random.default_rng(404)
    G, n_pat, n_vis = 500, 8, 2
    rows_y, pat_id, cond_l, c0, c1 = [], [], [], [], []
    for pt in range(n_pat):
        p_eff = rg.normal(0.0, 0.5, G)
        for arm in ("ctrl", "trt"):
            arm_eff = rg.normal(0.0, 0.4, G)
            for _ in range(n_vis):
                rows_y.append(rg.poisson(100.0 * np.exp(p_eff + arm_eff + rg.normal(0.0, 0.05, G))))
                pat_id.append(f"P{pt}")
                cond_l.append(arm)
                c0.append(float(rg.normal()))
                c1.append(float(rg.normal()))
    meta = pd.DataFrame({"patient": pat_id, "cond": pd.Categorical(cond_l, ["ctrl", "trt"]), "c0": c0, "c1": c1})
    r = isocline.bulk(np.vstack(rows_y).astype(float), meta, "~ cond + c0 + c1", "cond[T.trt]", block="patient", backend="cpp")
    fp = int((r.table["padj"] < 0.05).sum())
    assert fp <= 5, f"Longitudinal ~ cond + c0 + c1 unclustered FP={fp}/500"


def test_v110_r2_m5_subset_heteroscedasticity_upper_half_chi2():
    """Regression M5: 10% subset heteroscedasticity (16v4 pure null) must activate finite d0 and keep het FP <= 2%."""
    rg = np.random.default_rng(501)
    G, n_het = 2000, 200
    sd = np.full((20, G), 0.15)
    sd[16:, :n_het] = 0.75
    Y = rg.poisson(200.0 * np.exp(rg.normal(0.0, sd))).astype(float)
    meta = pd.DataFrame({"cond": pd.Categorical(["ctrl"] * 16 + ["dis"] * 4, ["ctrl", "dis"])})
    t = isocline.bulk(Y, meta, "~ cond", "cond[T.dis]", backend="cpp").table
    het_fp = int((t["padj"].values[:n_het] < 0.05).sum())
    assert het_fp <= 4, f"10% subset het FP={het_fp}/{n_het}"


def test_v110_r3_continuous_longitudinal_day_and_scale_invariance():
    """Continuous longitudinal `~ day` and `~ day + rin` (block='patient') must stay clustered and exact under 1e-6/1e6 rescaling."""
    rg = np.random.default_rng(901)
    n_pat, n_vis, G = 8, 4, 500
    rows_y, pat_id, days, rins = [], [], [], []
    for pt in range(n_pat):
        p_int = rg.normal(0.0, 0.5, G)
        p_slp = rg.normal(0.0, 0.4, G)
        for v in range(n_vis):
            day = float(v) - 1.5
            rows_y.append(rg.poisson(100.0 * np.exp(p_int + day * p_slp + rg.normal(0.0, 0.05, G))))
            pat_id.append(f"P{pt}")
            days.append(day)
            rins.append(float(rg.normal()))
    Y = np.vstack(rows_y).astype(float)
    meta = pd.DataFrame({"patient": pat_id, "day": days, "rin": rins})
    r1 = isocline.bulk(Y, meta, "~ day", "day", block="patient", backend="cpp").table
    r2 = isocline.bulk(Y, meta, "~ day + rin", "day", block="patient", backend="cpp").table
    assert int((r1["padj"].fillna(1.0) < 0.05).sum()) <= 5, f"~ day unclustered FP={int((r1['padj'] < 0.05).sum())}"
    assert int((r2["padj"].fillna(1.0) < 0.05).sum()) <= 5, f"~ day + rin unclustered FP={int((r2['padj'] < 0.05).sum())}"
    for sc in (1e-6, 1e6):
        ms = meta.copy()
        ms["day"] = ms["day"] * sc
        rs = isocline.bulk(Y, ms, "~ day", "day", block="patient", backend="cpp").table
        assert float(np.nanmax(np.abs(r1["pval"].values - rs["pval"].values))) < 1e-12


def test_v110_r3_small_df_extreme_biomarker_no_zmax_floor():
    """Small cr2_df (~3-4) extreme 256x biomarkers must not hit a hard ZMAX=37 p-value floor (~3e-6)."""
    rg = np.random.default_rng(77)
    n_pat, G, n_de = 3, 20000, 5
    rows_y, pat_id, cond_l, rin_l = [], [], [], []
    for pt in range(n_pat):
        pe = rg.normal(0.0, 0.4, G)
        ps = np.where(np.arange(G) < n_de, rg.normal(0.0, 0.05, G),
                      np.where(np.arange(G) < 8000, rg.normal(0.0, 0.45, G), rg.normal(0.0, 0.05, G)))
        for arm in ("ctrl", "trt"):
            eff = np.where((np.arange(G) < n_de) & (arm == "trt"), 8.0 * np.log(2.0), 0.0)
            for _ in range(5):
                rows_y.append(rg.poisson(80.0 * np.exp(pe + (ps if arm == "trt" else 0.0) + eff + rg.normal(0.0, 0.05, G))))
                pat_id.append(f"P{pt}")
                cond_l.append(arm)
                rin_l.append(float(rg.normal()))
    meta = pd.DataFrame({"patient": pat_id, "cond": pd.Categorical(cond_l, ["ctrl", "trt"]), "rin": rin_l})
    t = isocline.bulk(np.vstack(rows_y).astype(float), meta, "~ cond + rin", "cond[T.trt]", block="patient", backend="cpp").table
    de_p = t["pval"].values[:n_de]
    de_q = t["padj"].values[:n_de]
    assert float(np.max(de_p)) < 1e-7, f"ZMAX floor hit: max_de_p={np.max(de_p):.3e}"
    assert int((de_q < 0.05).sum()) == n_de and float(np.min(de_q)) < 1e-3
    assert int((t["padj"].values[n_de:] < 0.05).sum()) == 0
