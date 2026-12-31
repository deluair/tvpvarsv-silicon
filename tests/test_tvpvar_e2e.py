"""End-to-end tests: TVP-VAR-SV fit, Primiceri 2-block mode, IRFs/FEVDs,
analytical Kalman vs precision marginal likelihood, model comparison, and CLI.
"""

from __future__ import annotations

import json

import numpy as np

from tvpvarsv_silicon import (
    TVPVARSV,
    TVPVARConfig,
    compare_models,
    exact_kalman_log_marginal_likelihood,
    exact_precision_log_marginal_likelihood,
    simulate_tvpvar_sv,
)
from tvpvarsv_silicon.cli import main as cli_main


def test_exact_kalman_vs_chan_eisenstat_precision_marginal_likelihood() -> None:
    """Analytical Kalman filter prediction-error decomposition and O(T) block-tridiagonal
    precision identity must agree to machine precision (<1e-11).
    """
    rng = np.random.default_rng(77)
    for T, d in [(25, 3), (60, 5), (100, 4)]:
        X = rng.normal(size=(T, d))
        mu0 = rng.normal(scale=0.5, size=d)
        V0 = np.diag(rng.uniform(0.5, 3.0, size=d))
        Q = np.diag(rng.uniform(0.005, 0.08, size=d))
        obs_var = np.exp(rng.normal(scale=0.6, size=T))
        # Generate y from the exact state-space model
        th = mu0.copy()
        y = np.empty(T)
        for t in range(T):
            th = th + rng.normal(size=d) * np.sqrt(np.diag(Q))
            y[t] = float(X[t] @ th) + rng.normal() * np.sqrt(obs_var[t])

        ll_kalman = exact_kalman_log_marginal_likelihood(y, X, mu0, V0, Q, obs_var)
        ll_prec = exact_precision_log_marginal_likelihood(y, X, mu0, V0, Q, obs_var)
        assert abs(ll_kalman - ll_prec) < 1e-11


def test_e2e_tvpvarsv_irf_fevd_invariants_and_ml() -> None:
    sim = simulate_tvpvar_sv(T=120, M=3, p=1, seed=21)
    cfg = TVPVARConfig(
        lags=1, n_draws=120, burn=80, shrinkage="horseshoe",
        sv_mix="omori10", irf_horizon=12, irf_dates=[20, 60, 100], seed=21,
    )
    res = TVPVARSV(cfg).fit(sim["Y"], compute_ml=True)

    # 1. IRF impact matrix at h=0 is strictly lower-triangular (Cholesky structural identification)
    impact = res.irf_draws[:, :, 0, :, :]  # (S, n_dates, M, M)
    for i in range(3):
        for j in range(i + 1, 3):
            np.testing.assert_allclose(impact[:, :, i, j], 0.0, atol=1e-12)
        assert np.all(impact[:, :, i, i] > 0.0)

    # 2. FEVD sums strictly to 1.0 over shocks for EVERY draw, date, horizon, and response
    fevd = res.fevd_summary["draws"]
    row_sums = np.sum(fevd, axis=-1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)
    assert np.all(fevd >= 0.0) and np.all(fevd <= 1.0 + 1e-12)

    # 3. Volatility tracking captures crisis spike at middle date
    h_early = float(res.h_mean[0, :30].mean())
    h_crisis = float(res.h_mean[0, 45:75].mean())
    assert h_crisis > h_early + 0.5

    # 4. DIC, WAIC, Integrated LogLik, and Chan-Eisenstat IS Marginal Likelihood are finite
    assert np.isfinite(res.model_criteria["dic"])
    assert np.isfinite(res.model_criteria["waic"])
    assert np.isfinite(res.model_criteria["integrated_loglik_at_mean"])
    assert np.isfinite(res.marginal_likelihood["log_ml"])
    assert res.marginal_likelihood["log_ml_se"] >= 0.0
    # Laplace cross-check in the same ballpark as IS log-ML
    assert abs(res.marginal_likelihood["log_ml"] - res.marginal_likelihood["laplace_log_ml"]) < 50.0


def test_primiceri_reduced_form_parameterization() -> None:
    sim = simulate_tvpvar_sv(T=65, M=3, p=1, seed=9)
    cfg = TVPVARConfig(
        lags=1, n_draws=30, burn=15, parameterization="primiceri",
        irf_horizon=8, irf_dates=[15, 45], backend="scipy", seed=9,
    )
    res = TVPVARSV(cfg).fit(sim["Y"], compute_ml=False)
    assert res.backend == "scipy-primiceri"
    np.testing.assert_allclose(np.sum(res.fevd_summary["draws"], axis=-1), 1.0, atol=1e-12)
    assert np.isfinite(res.model_criteria["waic"])


def test_compare_models_and_cli(capsys) -> None:
    sim = simulate_tvpvar_sv(T=90, M=3, p=1, seed=5)
    specs = {
        "ig": TVPVARConfig(lags=1, n_draws=60, burn=40, shrinkage="ig", seed=5),
        "horseshoe": TVPVARConfig(lags=1, n_draws=60, burn=40, shrinkage="horseshoe", seed=5),
    }
    rows = compare_models(sim["Y"], specs)
    assert len(rows) == 2
    assert rows[0]["waic"] <= rows[1]["waic"]

    rc = cli_main(["fit", "--T", "70", "--M", "3", "--lags", "1", "--draws", "40", "--burn", "20", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "dic" in out and "waic" in out and "log_ml" in out
