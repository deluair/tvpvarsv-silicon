"""Tests for hierarchical shrinkage priors (IG, Horseshoe, Triple-Gamma, SSVS) with ASIS."""

from __future__ import annotations

import numpy as np

from tvpvarsv_silicon.constants import SHRINKAGE_NAME_TO_CODE
from tvpvarsv_silicon.model import TVPVARConfig
from tvpvarsv_silicon.native import is_apple_silicon, run_tvpvar_fit_native
from tvpvarsv_silicon.reference import tvpvar_fit_scipy


def test_hierarchical_shrinkage_separates_drifting_vs_constant_coefficients() -> None:
    """Horseshoe, Triple-Gamma, and SSVS with ASIS should shrink constant regression
    coefficients' state variances q_j toward zero while allowing genuinely drifting
    coefficients to move freely.
    """
    rng = np.random.default_rng(2026)
    T = 180
    M = 1
    p = 1
    # 2 covariates in X_lags: intercept (col 0, constant 0.0) and lag (col 1, strong drift -0.6 -> +0.8)
    # Let's use M=2, p=1 -> eq 0 has 3 coeffs: [const=0, lag_y0(drifts +0.8 -> -0.5), lag_y1(const 0.0)]
    M = 2
    Y = np.zeros((T + 1, M), dtype=np.float64)
    beta_drift = np.linspace(0.85, -0.55, T)
    for t in range(T):
        Y[t + 1, 0] = beta_drift[t] * Y[t, 0] + 0.0 * Y[t, 1] + 0.25 * rng.standard_normal()
        Y[t + 1, 1] = 0.5 * Y[t, 1] + 0.35 * rng.standard_normal()

    Y_obs = Y[1:, :]
    X_lags = np.column_stack([np.ones(T), Y[:-1, :]])
    mu0_flat = np.zeros(3 + 4, dtype=np.float64)
    irf_dates = np.array([30, 150], dtype=np.uint64)

    for shrinkage in ("horseshoe", "triple_gamma", "ssvs"):
        cfg = TVPVARConfig(
            lags=1, n_draws=200, burn=150, shrinkage=shrinkage,
            ssvs_tau0=0.005, ssvs_tau1=0.2, seed=55,
        )
        runner = run_tvpvar_fit_native if is_apple_silicon() else tvpvar_fit_scipy
        raw = runner(
            Y_obs, X_lags, mu0_flat, p, cfg.n_draws, cfg.burn, 1,
            SHRINKAGE_NAME_TO_CODE[shrinkage], 0, 8, irf_dates, cfg.hyper_tuple(), cfg.seed,
        )
        q_eq0 = raw["q_mean"][:3]
        # Index 1 is the genuinely drifting lag_y0 coefficient; indices 0 and 2 are strictly constant!
        assert q_eq0[1] > 2.0 * q_eq0[0], f"{shrinkage}: drifting q[1]={q_eq0[1]} not > 2*q[0]={q_eq0[0]}"
        assert q_eq0[1] > 2.0 * q_eq0[2], f"{shrinkage}: drifting q[1]={q_eq0[1]} not > 2*q[2]={q_eq0[2]}"

        # Verify tracked drift trajectory correlates strongly with true beta_drift!
        th_eq0 = raw["theta_mean_flat"][: T * 3].reshape(T, 3)
        corr = float(np.corrcoef(th_eq0[:, 1], beta_drift)[0, 1])
        assert corr > 0.85, f"{shrinkage}: drift tracking corr={corr:.3f}"
        if shrinkage == "ssvs":
            # SSVS inclusion probability for drifting param > constant params
            g_eq0 = raw["gamma_mean"][:3]
            assert g_eq0[1] > g_eq0[0] and g_eq0[1] > g_eq0[2]


def test_all_four_shrinkage_modes_exact_arm64_vs_scipy_parity() -> None:
    if not is_apple_silicon():
        return
    rng = np.random.default_rng(13)
    T, M, p = 45, 3, 1
    Y_obs = rng.normal(scale=0.5, size=(T, M))
    X_lags = np.column_stack([np.ones(T), rng.normal(scale=0.5, size=(T, M * p))])
    k0 = 1 + M * p
    D_tot = M * k0 + M * (M - 1) // 2
    mu0_flat = np.zeros(D_tot, dtype=np.float64)
    irf_dates = np.array([10, 35], dtype=np.uint64)

    for sh in ("ig", "horseshoe", "triple_gamma", "ssvs"):
        cfg = TVPVARConfig(lags=p, n_draws=20, burn=10, shrinkage=sh, irf_horizon=6, seed=321)
        code = SHRINKAGE_NAME_TO_CODE[sh]
        r_arm = run_tvpvar_fit_native(
            Y_obs, X_lags, mu0_flat, p, 20, 10, 1, code, 0, 6, irf_dates, cfg.hyper_tuple(), 321
        )
        r_py = tvpvar_fit_scipy(
            Y_obs, X_lags, mu0_flat, p, 20, 10, 1, code, 0, 6, irf_dates, cfg.hyper_tuple(), 321
        )
        np.testing.assert_allclose(r_arm["theta_mean_flat"], r_py["theta_mean_flat"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(r_arm["h_mean"], r_py["h_mean"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(r_arm["q_draws"], r_py["q_draws"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(r_arm["irf_draws"], r_py["irf_draws"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(r_arm["pointwise_lppd"], r_py["pointwise_lppd"], rtol=1e-9, atol=1e-9)
