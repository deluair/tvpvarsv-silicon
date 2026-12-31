"""Tests for Omori et al. (2007) 10-comp & KSC (1998) 7-comp auxiliary-mixture SV smoothers."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma

from tvpvarsv_silicon.constants import KSC7_M, KSC7_P, KSC7_V, OMORI10_M, OMORI10_P, OMORI10_V
from tvpvarsv_silicon.diagnostics import integrated_sv_loglik
from tvpvarsv_silicon.native import is_apple_silicon, run_sv_omori_native
from tvpvarsv_silicon.reference import sv_omori_smooth_scipy


def test_mixture_table_moments_match_log_chi2_1() -> None:
    exact_mean = float(digamma(0.5) + math.log(2.0))
    exact_var = math.pi**2 / 2.0
    for p, m, v in [(OMORI10_P, OMORI10_M, OMORI10_V), (KSC7_P, KSC7_M, KSC7_V)]:
        p_a, m_a, v_a = np.array(p), np.array(m), np.array(v)
        assert abs(float(p_a.sum()) - 1.0) < 1e-5
        mean = float(np.sum(p_a * m_a))
        var = float(np.sum(p_a * (v_a + (m_a - mean) ** 2)))
        assert abs(mean - exact_mean) < 1e-3
        assert abs(var - exact_var) < 2e-3


def test_sv_omori10_and_ksc7_regime_tracking_and_parity() -> None:
    rng = np.random.default_rng(42)
    T = 180
    h_true = np.concatenate([np.full(60, -2.2), np.full(60, 1.4), np.full(60, -1.5)])
    u = np.exp(0.5 * h_true) * rng.standard_normal(T)

    for mix_type in (0, 1):
        res_py = sv_omori_smooth_scipy(u, n_draws=120, burn=80, mix_type=mix_type, seed=88)
        corr = float(np.corrcoef(res_py["h_mean"], h_true)[0, 1])
        assert corr > 0.90
        # Crisis regime clearly above tranquil regimes
        assert float(res_py["h_mean"][70:110].mean()) > float(res_py["h_mean"][:50].mean()) + 2.0
        assert float(res_py["h_mean"][70:110].mean()) > float(res_py["h_mean"][130:].mean()) + 1.5

        if is_apple_silicon():
            res_arm = run_sv_omori_native(u, n_draws=120, burn=80, mix_type=mix_type, seed=88)
            np.testing.assert_allclose(res_arm["h_mean"], res_py["h_mean"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(res_arm["h_var"], res_py["h_var"], rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(
                res_arm["sigma2_eta_draws"], res_py["sigma2_eta_draws"], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                res_arm["loglik_draws"], res_py["loglik_draws"], rtol=1e-12, atol=1e-12
            )


def test_chan_grant_integrated_sv_loglik_prefers_sv_over_homoscedastic() -> None:
    rng = np.random.default_rng(99)
    h_true = np.concatenate([np.full(60, -2.5), np.full(60, 1.5)])
    u = np.exp(0.5 * h_true) * rng.standard_normal(120)
    # Integrated SV log-likelihood with genuine volatility evolution vs near-zero volatility evolution
    ll_sv = integrated_sv_loglik(u, sigma2_eta=0.25, n_is=128, seed=7)
    ll_const = integrated_sv_loglik(u, sigma2_eta=1e-5, n_is=128, seed=7)
    assert np.isfinite(ll_sv) and np.isfinite(ll_const)
    assert ll_sv > ll_const + 10.0
