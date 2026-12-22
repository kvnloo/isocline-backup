"""Regression tests for Empirical-Bayes shrinkage sign preservation and lfsr calibration."""
from __future__ import annotations

import numpy as np

from isocline.math_core import asymmetric_ash_shrink, fit_joint_stratum_global, pairwise_hodge_gauge


def test_ash_no_lfsr_collapse_under_small_global_shift():
    """Small residual global offsets must not collapse half-normal mass onto one side of zero."""
    rng = np.random.default_rng(2026)
    n_genes = 20_000
    se_true = np.clip(np.exp(rng.normal(np.log(0.6), 0.9, n_genes)), 0.15, 5.0)
    df = np.full(n_genes, 12.0)

    # df-matched Student-t SE noise so the t-to-normal adjustment does not under-disperse z.
    for shift in (-0.10, -0.15, 0.15):
        beta = rng.normal(shift, se_true)
        se_hat = se_true * np.sqrt(rng.chisquare(df) / df)
        shrunk, post_sd, lfsr = asymmetric_ash_shrink(beta, se_hat, df)
        assert float((lfsr < 0.05).mean()) < 0.01, (
            f"lfsr collapsed under shift={shift}: {(lfsr < 0.05).sum()}/{n_genes} calls"
        )
        assert int((shrunk * beta < -1e-12).sum()) == 0
        assert np.all(np.isfinite(shrunk)) and np.all(np.isfinite(post_sd)) and np.all(np.isfinite(lfsr))

    # Constant SE shifted by 0.6 SE (df=12 matched and df=1000 asymptotic) stays well below collapse.
    for df_val in (12.0, 1000.0):
        se_c_true = np.full(5_000, 0.25)
        df_c = np.full(5_000, df_val)
        beta_c = rng.normal(-0.15, se_c_true)
        se_c_hat = se_c_true * np.sqrt(rng.chisquare(df_c) / df_c)
        shrunk_c, _, lfsr_c = asymmetric_ash_shrink(beta_c, se_c_hat, df_c)
        assert float((lfsr_c < 0.05).mean()) < 0.01
        assert int((shrunk_c * beta_c < -1e-12).sum()) == 0

    # At shift = 1.0 SE (asymptotic normal), document the bounded ~8% curve vs main's 100% collapse.
    se_1 = np.full(10_000, 0.25)
    beta_1 = rng.normal(-0.25, se_1)
    shrunk_1, _, lfsr_1 = asymmetric_ash_shrink(beta_1, se_1, np.full(10_000, 1000.0))
    assert float((lfsr_1 < 0.05).mean()) < 0.12
    assert int((shrunk_1 * beta_1 < -1e-12).sum()) == 0


def test_ash_sign_preservation_symmetry_and_zero_boundary():
    """Zero-centered symmetric shrinkage never flips signs, returns 0 at 0, and is odd/even symmetric."""
    rng = np.random.default_rng(7)
    n_genes = 2_000
    se = np.clip(np.exp(rng.normal(np.log(0.5), 0.7, n_genes)), 0.1, 4.0)
    df = np.full(n_genes, 15.0)
    beta = rng.normal(-0.08, se)
    beta[0] = 0.0
    beta[1] = 4.2
    se[1] = 0.75
    beta[2] = -4.2
    se[2] = 0.75

    shr_p, sd_p, lf_p = asymmetric_ash_shrink(beta, se, df)
    shr_n, sd_n, lf_n = asymmetric_ash_shrink(-beta, se, df)

    assert int((shr_p * beta < -1e-12).sum()) == 0
    assert shr_p[0] == 0.0
    assert lf_p[0] >= 0.5
    assert shr_p[1] > 0.0 and shr_p[2] < 0.0
    assert lf_p[1] == lf_p[2]
    np.testing.assert_allclose(shr_p, -shr_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sd_p, sd_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lf_p, lf_n, rtol=1e-12, atol=1e-12)

    # Gene-order permutation invariance (allow minor floating-point reduction drift across EM).
    perm = rng.permutation(n_genes)
    shr_q, sd_q, lf_q = asymmetric_ash_shrink(beta[perm], se[perm], df[perm])
    inv = np.argsort(perm)
    np.testing.assert_allclose(shr_p, shr_q[inv], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sd_p, sd_q[inv], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(lf_p, lf_q[inv], rtol=1e-9, atol=1e-9)


def test_ash_retains_power_on_asymmetric_signal_without_null_flips():
    """Strong one-sided signal retains high TPR and accurate magnitude with zero null sign flips."""
    rng = np.random.default_rng(101)
    n_genes = 6_000
    n_sig = 600
    se = np.full(n_genes, 0.25)
    df = np.full(n_genes, 20.0)
    beta = rng.normal(0.0, se)
    beta[:n_sig] += rng.uniform(1.5, 4.0, n_sig)

    shrunk, _, lfsr = asymmetric_ash_shrink(beta, se, df)
    assert float((lfsr[:n_sig] < 0.05).mean()) > 0.98
    assert int((lfsr[n_sig:] < 0.05).sum()) <= 2
    assert int((shrunk * beta < -1e-12).sum()) == 0
    assert float(np.median(shrunk[:n_sig] / beta[:n_sig])) > 0.95


def test_ash_edge_cases_extreme_z_zeros_small_n_and_invalid_se():
    """Extreme |z| > 27, all-zero effects, G < 10, and invalid SEs stay finite and well-ordered."""
    # Extreme |z| > 27 (tests log-space row-max likelihood without 700-clamp tie inversion).
    beta_ex = np.zeros(500)
    se_ex = np.full(500, 0.2)
    beta_ex[:10] = 10.0  # |z| = 50
    shr_ex, sd_ex, lf_ex = asymmetric_ash_shrink(beta_ex, se_ex, np.full(500, 100.0))
    assert np.all(np.isfinite(shr_ex)) and np.all(np.isfinite(sd_ex)) and np.all(np.isfinite(lf_ex))
    assert float(shr_ex[:10].mean()) > 9.0
    assert np.all(lf_ex[:10] < 0.01)
    assert int((lf_ex[10:] < 0.05).sum()) == 0

    # All-zero effects give exact zero shrinkage and lfsr >= 0.5.
    shr_z, _, lf_z = asymmetric_ash_shrink(np.zeros(100), np.full(100, 0.3), np.full(100, 12.0))
    assert np.all(shr_z == 0.0)
    assert np.all(lf_z >= 0.5)

    # G == 1 and n_valid < 10 pass through unchanged with lfsr = 0.5.
    b1, s1, d1 = np.array([1.5]), np.array([0.4]), np.array([10.0])
    sh1, sd1, lf1 = asymmetric_ash_shrink(b1, s1, d1)
    np.testing.assert_array_equal(sh1, b1)
    np.testing.assert_array_equal(sd1, s1)
    np.testing.assert_array_equal(lf1, [0.5])

    # Invalid SEs (NaN, zero, negative) receive shrunk=0.0 and lfsr=1.0 without polluting valid rows.
    b_inv = np.concatenate([np.zeros(50), [2.0, -2.0, 3.0]])
    s_inv = np.concatenate([np.full(50, 0.3), [np.nan, 0.0, -1.0]])
    d_inv = np.full(53, 12.0)
    sh_i, _, lf_i = asymmetric_ash_shrink(b_inv, s_inv, d_inv)
    np.testing.assert_array_equal(sh_i[-3:], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(lf_i[-3:], [1.0, 1.0, 1.0])
    assert np.all(np.isfinite(sh_i[:50])) and np.all(np.isfinite(lf_i[:50]))


def test_ash_unbalanced_3v5_unequal_depth_null_no_collapse():
    """End-to-end joint_stratum_global on unbalanced 3v5, 3x-depth pure NB null does not collapse lfsr."""
    rng = np.random.default_rng(2026)
    n_genes = 3_000
    n_strata = 20
    depth_d = np.array([400, 400, 400, 400, 400, 1200, 1200, 1200], dtype=np.float64)
    cond = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)
    rates = np.exp(rng.normal(-8.0, 2.0, n_genes))
    rates /= rates.sum()
    phi = 0.1
    r = 1.0 / phi

    counts = np.zeros((n_strata, 8, n_genes), dtype=np.float64)
    for k in range(n_strata):
        mu = (depth_d[:, None] * 10.0) * rates[None, :]
        counts[k] = rng.poisson(rng.gamma(r, mu / r))
    lib = counts.sum(axis=2)

    gamma_k = np.zeros((n_strata, 8), dtype=np.float64)
    v_k = np.zeros((n_strata, 8), dtype=np.float64)
    phi_dg = np.full((8, n_genes), phi, dtype=np.float64)
    k_ones = np.ones(8, dtype=np.float64)
    for k in range(n_strata):
        gamma_k[k], v_k[k] = pairwise_hodge_gauge(counts[k], lib[k], k_ones, phi_dg, backend="cpp")

    st_all = {
        "C": counts,
        "L": lib,
        "kappa": np.ones((n_strata, 8), dtype=np.float64),
        "rho": np.full((n_strata, 8), 0.01, dtype=np.float64),
        "psi_cell": np.zeros((n_strata, n_genes), dtype=np.float64),
    }
    X = np.column_stack([np.ones(8), cond])
    res = fit_joint_stratum_global(
        np.arange(n_strata),
        st_all,
        gamma_k,
        v_k,
        np.full((n_strata, n_genes), phi, dtype=np.float64),
        X,
        X[:, :1],
        X[:, 1:],
        backend="cpp",
    )
    tested = res["tested"]
    assert int(tested.sum()) >= 2_500
    assert np.all(np.isfinite(res["lfsr"][tested]))
    assert np.all(np.isfinite(res["log2fc_shrunk"][tested]))
    assert int((res["lfsr"][tested] < 0.05).sum()) == 0
    assert int((res["log2fc_shrunk"][tested] * res["log2fc"][tested] < -1e-12).sum()) == 0
