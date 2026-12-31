"""Tests for the O(T d^3) Chan-Jeliazkov (2009) / Chan-Eisenstat (2018) band-Cholesky precision sampler."""

from __future__ import annotations

import numpy as np

from tvpvarsv_silicon.native import is_apple_silicon, run_band_precision_native
from tvpvarsv_silicon.reference import band_precision_sample_scipy


def _build_block_tridiag(T: int, d: int, seed: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = np.zeros((T, d, d), dtype=np.float64)
    E = np.zeros((T - 1, d, d), dtype=np.float64)
    Q_inv = np.diag(rng.uniform(2.0, 5.0, size=d))
    for t in range(T):
        X = rng.normal(scale=0.4, size=(d, 2))
        D[t] = X @ X.T + (2.0 * Q_inv if t < T - 1 else Q_inv)
    for t in range(T - 1):
        E[t] = -Q_inv
    b = rng.normal(size=(T, d))

    K = np.zeros((T * d, T * d), dtype=np.float64)
    for t in range(T):
        K[t * d : (t + 1) * d, t * d : (t + 1) * d] = D[t]
        if t < T - 1:
            K[(t + 1) * d : (t + 2) * d, t * d : (t + 1) * d] = E[t]
            K[t * d : (t + 1) * d, (t + 1) * d : (t + 2) * d] = E[t].T
    return D, E, b, K


def test_band_precision_exact_dense_match_and_moments() -> None:
    T, d = 12, 5
    D, E, b, K = _build_block_tridiag(T, d, seed=101)
    exact_logdet = np.log(np.linalg.eigvalsh(K)).sum()
    exact_mean = np.linalg.solve(K, b.ravel()).reshape(T, d)
    exact_cov = np.linalg.inv(K)

    ld_py, mean_py, samp_py = band_precision_sample_scipy(D, E, b, n_samples=1500, seed=77)
    assert abs(ld_py - exact_logdet) < 1e-12
    np.testing.assert_allclose(mean_py, exact_mean, rtol=1e-12, atol=1e-12)

    flat = samp_py.reshape(1500, T * d)
    emp_cov = np.cov(flat, rowvar=False)
    # Monte Carlo covariance check (SE ~ sqrt(2/1500) * diag ~ 0.04 * diag)
    assert np.max(np.abs(emp_cov - exact_cov)) < 0.08 * np.max(np.diag(exact_cov))

    if is_apple_silicon():
        ld_arm, mean_arm, samp_arm = run_band_precision_native(D, E, b, n_samples=1500, seed=77)
        assert abs(ld_arm - ld_py) < 1e-12
        np.testing.assert_allclose(mean_arm, mean_py, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(samp_arm, samp_py, rtol=1e-12, atol=1e-12)


def test_band_precision_odd_and_even_dimensions() -> None:
    """Verify NEON 2-wide loops + scalar tail across odd and even state dimensions d=1..9."""
    for d in (1, 2, 3, 4, 7, 8, 9):
        D, E, b, K = _build_block_tridiag(T=8, d=d, seed=30 + d)
        exact_logdet = np.log(np.linalg.eigvalsh(K)).sum()
        exact_mean = np.linalg.solve(K, b.ravel()).reshape(8, d)
        ld_py, mean_py, samp_py = band_precision_sample_scipy(D, E, b, n_samples=5, seed=9)
        assert abs(ld_py - exact_logdet) < 1e-11
        np.testing.assert_allclose(mean_py, exact_mean, rtol=1e-12, atol=1e-12)
        if is_apple_silicon():
            ld_arm, mean_arm, samp_arm = run_band_precision_native(D, E, b, n_samples=5, seed=9)
            assert abs(ld_arm - ld_py) < 1e-12
            np.testing.assert_allclose(mean_arm, mean_py, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(samp_arm, samp_py, rtol=1e-12, atol=1e-12)
