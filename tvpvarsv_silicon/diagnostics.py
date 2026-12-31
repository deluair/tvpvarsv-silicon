"""Posterior diagnostics: time-varying IRFs/FEVDs, conditional & integrated DIC,
WAIC, Chan-Eisenstat (2018) importance-sampling marginal likelihood, and exact
analytical Kalman log marginal likelihood for closed-form conjugate validation.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp, roots_genlaguerre, roots_jacobi

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def summarize_irfs(irf_draws: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize posterior IRF draws (S, n_dates, H+1, M, M) into mean/median/credible bands."""
    return {
        "mean": np.mean(irf_draws, axis=0),
        "median": np.median(irf_draws, axis=0),
        "q05": np.quantile(irf_draws, 0.05, axis=0),
        "q16": np.quantile(irf_draws, 0.16, axis=0),
        "q84": np.quantile(irf_draws, 0.84, axis=0),
        "q95": np.quantile(irf_draws, 0.95, axis=0),
    }


def compute_fevd_from_irfs(irf_draws: np.ndarray) -> dict[str, np.ndarray]:
    """Compute time-varying Forecast Error Variance Decompositions (FEVDs) from posterior IRFs.

    For each draw s, date r, horizon h >= 0, response i, shock j:
        FEVD[s, r, h, i, j] = sum_{l=0}^h Theta_{l,ij}^2 / sum_{m=0}^{M-1} sum_{l=0}^h Theta_{l,im}^2.
    Guaranteed to sum to 1.0 over shocks j for every (s, r, h, i).
    """
    if not np.isfinite(irf_draws).all():
        raise FloatingPointError("Nonfinite impulse response")
    sq = irf_draws * irf_draws
    cum_sq = np.cumsum(sq, axis=2)  # (S, n_dates, H+1, M, M)
    denom = np.sum(cum_sq, axis=-1, keepdims=True)
    if (denom <= 0).any() or not np.isfinite(denom).all():
        raise FloatingPointError("Undefined forecast error variance")
    fevd_draws = cum_sq / denom
    return {
        "draws": fevd_draws,
        "mean": np.mean(fevd_draws, axis=0),
        "median": np.median(fevd_draws, axis=0),
        "q16": np.quantile(fevd_draws, 0.16, axis=0),
        "q84": np.quantile(fevd_draws, 0.84, axis=0),
    }


def companion_spectral_radius(B_rf: np.ndarray) -> float:
    """Compute spectral radius rho(F) of the Mp x Mp VAR companion matrix from B_rf (p, M, M)."""
    p, M, _ = B_rf.shape
    F = np.zeros((M * p, M * p), dtype=np.float64)
    for l_idx in range(p):
        F[:M, l_idx * M : (l_idx + 1) * M] = B_rf[l_idx]
    if p > 1:
        F[M:, : M * (p - 1)] = np.eye(M * (p - 1), dtype=np.float64)
    eigs = np.linalg.eigvals(F)
    return float(np.max(np.abs(eigs)))


def compute_dic_waic(
    loglik_draws: np.ndarray,
    loglik_at_mean: float,
    pointwise_ll_var: np.ndarray,
    pointwise_lppd: np.ndarray,
) -> dict[str, float]:
    """Compute Conditional DIC (Spiegelhalter et al. 2002) and WAIC (Watanabe 2010)."""
    D_bar = float(-2.0 * np.mean(loglik_draws))
    D_hat = float(-2.0 * loglik_at_mean)
    p_D = D_bar - D_hat
    dic = D_bar + p_D

    lppd = float(np.sum(pointwise_lppd))
    # Use sample variance correction n / (n - 1) for WAIC2
    n = len(loglik_draws)
    corr = n / max(n - 1, 1)
    p_waic = float(np.sum(pointwise_ll_var * corr))
    waic = -2.0 * (lppd - p_waic)
    return {
        "dic": dic,
        "p_d": p_D,
        "d_bar": D_bar,
        "d_hat": D_hat,
        "waic": waic,
        "p_waic": p_waic,
        "lppd": lppd,
    }


def integrated_sv_loglik(
    u: np.ndarray,
    sigma2_eta: float,
    mu_h0: float = -1.0,
    V_h0: float = 4.0,
    n_is: int = 128,
    seed: int = 42,
) -> float:
    """Chan & Grant (2016) Laplace-importance-sampling observed-data log-likelihood
    log p(u_{1:T} | sigma2_eta) integrating out latent log-volatility h_{1:T}.

    Finds exact mode h_hat of log p(u | h) + log p(h | sigma2_eta) via O(T) tridiagonal
    Newton-Raphson, then runs importance sampling from N(h_hat, K_hat^{-1}).
    """
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    u2 = u * u
    inv_s2 = 1.0 / max(sigma2_eta, 1e-8)
    # Prior precision on h_{1:T} integrating out h_0 ~ N(mu_h0, V_h0):
    # Var(h_1) = V_h0 + sigma2_eta, h_t - h_{t-1} ~ N(0, sigma2_eta)
    inv_v1 = 1.0 / (V_h0 + sigma2_eta)

    # Prior tridiagonal K_prior (T x T)
    K_diag_pr = np.full(T, 2.0 * inv_s2, dtype=np.float64)
    K_diag_pr[0] = inv_v1 + (inv_s2 if T > 1 else 0.0)
    if T > 1:
        K_diag_pr[-1] = inv_s2
    K_sub_pr = np.full(max(T - 1, 0), -inv_s2, dtype=np.float64)

    # Log prior normalizing constant: -T/2 log(2pi) - 0.5*log(V_h0+s2) - 0.5*(T-1)*log(s2)
    log_pr_const = (
        -T * HALF_LOG_2PI
        - 0.5 * math.log(V_h0 + sigma2_eta)
        - 0.5 * (T - 1) * math.log(max(sigma2_eta, 1e-12))
    )

    def log_prior(hv: np.ndarray) -> float:
        q0 = ((hv[0] - mu_h0) ** 2) * inv_v1
        qd = float(np.sum(np.diff(hv) ** 2)) * inv_s2 if T > 1 else 0.0
        return log_pr_const - 0.5 * (q0 + qd)

    def log_obs(hv: np.ndarray) -> float:
        return float(-T * HALF_LOG_2PI - 0.5 * np.sum(hv + u2 * np.exp(-hv)))

    # Newton-Raphson for exact posterior mode h_hat (5-8 iterations to <1e-10)
    h = np.clip(np.log(u2 + 1e-4), -12.0, 12.0)
    for _ in range(12):
        w = 0.5 * u2 * np.exp(-h)
        # Gradient of log p(u|h) + log p(h):
        # g_obs = -0.5 + 0.5 * u^2 * exp(-h)
        g_pr = np.empty(T, dtype=np.float64)
        g_pr[0] = -(h[0] - mu_h0) * inv_v1 + ((h[1] - h[0]) * inv_s2 if T > 1 else 0.0)
        for t in range(1, T - 1):
            g_pr[t] = (h[t + 1] - 2.0 * h[t] + h[t - 1]) * inv_s2
        if T > 1:
            g_pr[-1] = -(h[-1] - h[-2]) * inv_s2
        grad = (-0.5 + w) + g_pr
        # Negative Hessian = K_prior + diag(w) (strictly positive definite!)
        H_diag = K_diag_pr + np.maximum(w, 1e-12)
        step = _tridiag_solve(H_diag, K_sub_pr, grad)
        h = np.clip(h + step, -14.0, 14.0)
        if float(np.max(np.abs(step))) < 1e-9:
            break

    w_hat = np.maximum(0.5 * u2 * np.exp(-h), 1e-12)
    H_diag = K_diag_pr + w_hat
    l_diag, l_sub = _tridiag_chol(H_diag, K_sub_pr)
    log_det_H = 2.0 * float(np.sum(np.log(l_diag)))

    # Importance sampling from q(h) = N(h_hat, H^{-1})
    rng = np.random.default_rng(seed)
    log_weights = np.empty(n_is, dtype=np.float64)
    for s in range(n_is):
        z = rng.standard_normal(T)
        # Draw h_draw = h_hat + L^{-T} z
        delta = _tridiag_back_solve(l_diag, l_sub, z)
        hd = h + delta
        log_target = log_obs(hd) + log_prior(hd)
        log_prop = -T * HALF_LOG_2PI + 0.5 * log_det_H - 0.5 * float(np.dot(z, z))
        log_weights[s] = log_target - log_prop

    return float(logsumexp(log_weights) - math.log(n_is))


def _tridiag_chol(diag: np.ndarray, sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(diag)
    ld = np.empty(T, dtype=np.float64)
    ls = np.empty(max(T - 1, 0), dtype=np.float64)
    ld[0] = math.sqrt(max(diag[0], 1e-12))
    for t in range(1, T):
        e = sub[t - 1] / ld[t - 1]
        ls[t - 1] = e
        ld[t] = math.sqrt(max(diag[t] - e * e, 1e-12))
    return ld, ls


def _tridiag_back_solve(ld: np.ndarray, ls: np.ndarray, w: np.ndarray) -> np.ndarray:
    T = len(ld)
    x = np.empty(T, dtype=np.float64)
    x[-1] = w[-1] / ld[-1]
    for t in range(T - 2, -1, -1):
        x[t] = (w[t] - ls[t] * x[t + 1]) / ld[t]
    return x


def _tridiag_solve(diag: np.ndarray, sub: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    ld, ls = _tridiag_chol(diag, sub)
    T = len(diag)
    v = np.empty(T, dtype=np.float64)
    v[0] = rhs[0] / ld[0]
    for t in range(1, T):
        v[t] = (rhs[t] - ls[t - 1] * v[t - 1]) / ld[t]
    return _tridiag_back_solve(ld, ls, v)


def exact_kalman_log_marginal_likelihood(
    y: np.ndarray,
    X: np.ndarray,
    mu0: np.ndarray,
    V0: np.ndarray,
    Q: np.ndarray,
    obs_var: np.ndarray,
) -> float:
    """Exact analytical log marginal likelihood log p(y_{1:T} | Q, obs_var) for a
    linear-Gaussian TVP regression equation via Kalman filter prediction decomposition.

    State transition: theta_0 ~ N(mu0, V0), theta_t = theta_{t-1} + eta_t, eta_t ~ N(0, Q),
    Observation:      y_t = X_t' theta_t + eps_t, eps_t ~ N(0, obs_var[t]).

    Used both for exact marginal likelihood evaluation conditional on (Q, h) in
    Chan & Eisenstat (2018) importance sampling and as ground-truth validation!
    """
    T, _d = X.shape
    a_cur = np.asarray(mu0, dtype=np.float64).copy()
    P_cur = np.asarray(V0, dtype=np.float64).copy()
    Q_mat = np.asarray(Q, dtype=np.float64)
    ll = 0.0
    for t in range(T):
        # Predict theta_t | y_{1:t-1}
        a_pred = a_cur
        P_pred = P_cur + Q_mat
        x_t = X[t]
        Px = P_pred @ x_t
        f_t = float(x_t @ Px) + float(obs_var[t])
        v_t = float(y[t] - x_t @ a_pred)
        ll += -HALF_LOG_2PI - 0.5 * math.log(f_t) - 0.5 * (v_t * v_t) / f_t
        # Kalman update
        K_t = Px / f_t
        a_cur = a_pred + K_t * v_t
        P_cur = P_pred - np.outer(K_t, Px)
    return float(ll)


def exact_precision_log_marginal_likelihood(
    y: np.ndarray,
    X: np.ndarray,
    mu0: np.ndarray,
    V0: np.ndarray,
    Q: np.ndarray,
    obs_var: np.ndarray,
) -> float:
    """Exact log marginal likelihood via Chan & Jeliazkov (2009) / Chan & Eisenstat (2018)
    precision identity (proving exact algebraic equivalence with the Kalman filter):

        log p(y | Q, h) = log p(y | theta*, h) + log p(theta* | Q) - log p(theta* | y, Q, h)

    evaluated at theta* = 0 (integrating out theta_0 analytically via Var(theta_1) = V0 + Q).
    """
    T, d = X.shape
    Q_inv = np.linalg.inv(Q)
    V1 = V0 + Q
    V1_inv = np.linalg.inv(V1)

    # Prior precision K_pr on theta_{1:T}:
    D_pr = np.zeros((T, d, d), dtype=np.float64)
    E_pr = np.zeros((T - 1, d, d), dtype=np.float64)
    for t in range(T):
        if t == 0:
            D_pr[0] = V1_inv + (Q_inv if T > 1 else 0.0)
        elif t < T - 1:
            D_pr[t] = 2.0 * Q_inv
        else:
            D_pr[t] = Q_inv
        if t < T - 1:
            E_pr[t] = -Q_inv

    # Posterior precision K_post = K_pr + X' Omega^{-1} X
    D_post = D_pr.copy()
    b_post = np.zeros((T, d), dtype=np.float64)
    b_post[0] = V1_inv @ mu0
    for t in range(T):
        wt = 1.0 / float(obs_var[t])
        D_post[t] += wt * np.outer(X[t], X[t])
        b_post[t] += (wt * float(y[t])) * X[t]

    # Factor K_post via O(T d^3) block-tridiagonal Cholesky
    L_diag = np.zeros((T, d, d), dtype=np.float64)
    L_sub = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    L_diag[0] = np.linalg.cholesky(D_post[0])
    sum_log_post = float(np.sum(np.log(np.diag(L_diag[0]))))
    for t in range(1, T):
        L_sub[t - 1] = solve_triangular(L_diag[t - 1], E_pr[t - 1].T, lower=True).T
        L_diag[t] = np.linalg.cholesky(D_post[t] - L_sub[t - 1] @ L_sub[t - 1].T)
        sum_log_post += float(np.sum(np.log(np.diag(L_diag[t]))))
    log_det_post = 2.0 * sum_log_post

    # Solve L * v = b_post => b_post' K_post^{-1} b_post = ||v||^2
    v = np.zeros((T, d), dtype=np.float64)
    v[0] = solve_triangular(L_diag[0], b_post[0], lower=True)
    for t in range(1, T):
        v[t] = solve_triangular(L_diag[t], b_post[t] - L_sub[t - 1] @ v[t - 1], lower=True)
    quad_post = float(np.sum(v * v))

    # Prior log determinant: log|K_pr| = -log|V0 + Q| - (T - 1) log|Q|
    _, logdet_V1 = np.linalg.slogdet(V1)
    _, logdet_Q = np.linalg.slogdet(Q)
    log_det_pr = -(logdet_V1 + (T - 1) * logdet_Q)
    quad_pr = float(mu0 @ (V1_inv @ mu0))

    # Likelihood at theta = 0
    quad_y = float(np.sum((y * y) / obs_var))
    logdet_Om = float(np.sum(np.log(obs_var)))

    return float(
        -T * HALF_LOG_2PI
        - 0.5 * logdet_Om
        + 0.5 * log_det_pr
        - 0.5 * log_det_post
        - 0.5 * (quad_y + quad_pr - quad_post)
    )


def _log_prior_factory(
    shrinkage, a_q, b_q, tg_a, tg_c, tg_d1, tg_d2, ssvs_tau0, ssvs_tau1, ssvs_a_pi, ssvs_b_pi, dimension
):
    """Integrate the equation-wide latent scale after multiplying local densities."""
    if shrinkage == "ig":
        const = dimension * (a_q * math.log(b_q) - math.lgamma(a_q))
        return lambda x: const - np.sum(a_q * x + b_q * np.exp(-x))
    if shrinkage == "ssvs":
        # Product of d two-component densities is a degree-d polynomial in pi.
        nodes, weights = roots_jacobi(dimension // 2 + 1, ssvs_b_pi - 1, ssvs_a_pi - 1)
        pi = (nodes[:, None] + 1) / 2
        lw = np.log(weights / weights.sum())

        def spikes(x):
            q = np.exp(x)
            spike = np.log1p(-pi) - math.log(ssvs_tau0) - q / (2 * ssvs_tau0**2)
            slab = np.log(pi) - math.log(ssvs_tau1) - q / (2 * ssvs_tau1**2)
            return logsumexp(lw + np.sum(0.5 * x - HALF_LOG_2PI + np.logaddexp(spike, slab), axis=1))

        return spikes
    if shrinkage == "horseshoe":
        # Half-Cauchy squared has a beta-prime(1/2, 1/2) law.
        nodes, weights = roots_jacobi(48, -0.5, -0.5)
        scale = (1 + nodes) / (1 - nodes)
        a, c = 0.5, 0.5
    elif shrinkage == "triple_gamma":
        nodes, weights = roots_genlaguerre(48, tg_d1 - 1)
        scale = nodes / tg_d2
        a, c = tg_a, tg_c
    else:
        raise ValueError("Unknown prior")
    global_lw = np.log(weights / weights.sum())
    # Local beta-prime mixing via u = sin(theta)^2. The log q Jacobian
    # includes both signs of the Gaussian innovation standard deviation.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    theta = (nodes + 1) * math.pi / 4
    psi = scale[:, None] * np.tan(theta) ** 2
    local_lw = (
        math.lgamma(a + c)
        - math.lgamma(a)
        - math.lgamma(c)
        + (2 * a - 1) * np.log(np.sin(theta))
        + (2 * c - 1) * np.log(np.cos(theta))
        + np.log(weights * math.pi / 2)
        - 0.5 * np.log(psi)
    )

    def mixture(x):
        logp = (
            0.5 * x
            - HALF_LOG_2PI
            + logsumexp(local_lw[:, :, None] - np.exp(x) / (2 * psi[:, :, None]), axis=1)
        )
        return logsumexp(global_lw + logp.sum(axis=1))

    return mixture


def chan_eisenstat_marginal_likelihood(
    Y_obs: np.ndarray,
    X_lags: np.ndarray,
    mu0_flat: np.ndarray,
    q_draws: np.ndarray,
    h_mean: np.ndarray,
    sigma2_eta_draws: np.ndarray,
    p: int,
    v0_prior: float,
    shrinkage: str = "ig",
    a_q: float = 3.0,
    b_q: float = 0.01,
    tg_a: float = 0.5,
    tg_c: float = 0.5,
    ssvs_tau0: float = 0.005,
    ssvs_tau1: float = 0.25,
    n_is: int = 64,
    seed: int = 42,
    tg_d1: float = 1.0,
    tg_d2: float = 1.0,
    ssvs_a_pi: float = 1.0,
    ssvs_b_pi: float = 1.0,
    sv_a_eta: float = 3.0,
    sv_b_eta: float = 0.05,
    sv_mu_h0: float = -1.0,
    sv_v_h0: float = 4.0,
) -> dict[str, float]:
    """Conditional evidence at the posterior mean volatility path.

    Integrate coefficients by Kalman recursion and log q by Student-t IS.
    log_ml conditions on h. joint_log_ml integrates h and its innovation
    variance as well. The empirical prior center is fixed in both cases.
    Inspect the minimum equation weight ESS before interpreting either.
    """
    if n_is < 2 or len(q_draws) < 2:
        raise ValueError("Need at least two proposal samples and posterior draws")
    min_ess = joint_min_ess = float(n_is)
    joint_total = joint_var = 0.0
    sv_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    T_eff, M = Y_obs.shape
    k0 = 1 + M * p
    rng = np.random.default_rng(seed)

    log_ml_total = 0.0
    var_total = 0.0
    laplace_total = 0.0
    doff = 0

    for eq in range(M):
        d = k0 + eq
        X_i = np.empty((T_eff, d), dtype=np.float64)
        X_i[:, :k0] = X_lags
        if eq > 0:
            X_i[:, k0:] = -Y_obs[:, :eq]
        y_i = Y_obs[:, eq]
        mu0_i = mu0_flat[doff : doff + d]
        V0_i = np.eye(d, dtype=np.float64) * v0_prior
        q_eq = np.maximum(q_draws[:, doff : doff + d], 1e-12)
        obs_var_i = np.exp(h_mean[eq])
        doff += d

        # Fit Student-t(df=10) proposal in log(q) space to posterior draws
        log_q = np.log(q_eq)
        mu_lq = np.mean(log_q, axis=0)
        cov_lq = np.cov(log_q, rowvar=False) + np.eye(d) * 1e-3
        c_fac, lower = cho_factor(cov_lq)
        L_prop = np.tril(c_fac) if lower else np.triu(c_fac).T
        log_det_cov = 2.0 * float(np.sum(np.log(np.diag(L_prop))))
        logprior = _log_prior_factory(
            shrinkage, a_q, b_q, tg_a, tg_c, tg_d1, tg_d2, ssvs_tau0, ssvs_tau1, ssvs_a_pi, ssvs_b_pi, d
        )

        log_w = np.empty(n_is, dtype=np.float64)
        joint_w = np.empty(n_is)
        # Student proposal for log sigma_eta^2, fitted separately per equation.
        log_eta = np.log(sigma2_eta_draws[:, eq])
        eta_loc = log_eta.mean()
        eta_scale = math.sqrt(log_eta.var(ddof=1) + 1e-3)
        eta_const = (
            sv_a_eta * math.log(sv_b_eta)
            - math.lgamma(sv_a_eta)
            - math.lgamma(5.5)
            + math.lgamma(5.0)
            + 0.5 * math.log(10 * math.pi)
            + math.log(eta_scale)
        )
        for s in range(n_is):
            z = rng.standard_normal(d)
            chi_scale = math.sqrt(10.0 / rng.chisquare(10.0))
            lq_draw = mu_lq + (L_prop @ z) * chi_scale
            q_draw = np.exp(lq_draw)

            ll_exact = exact_kalman_log_marginal_likelihood(
                y_i, X_i, mu0_i, V0_i, np.diag(q_draw), obs_var_i
            )
            log_pr = logprior(lq_draw)

            diff = lq_draw - mu_lq
            quad = float(diff @ cho_solve((c_fac, lower), diff))
            nu = 10.0
            log_prop = (
                math.lgamma(0.5 * (nu + d))
                - math.lgamma(0.5 * nu)
                - 0.5 * d * math.log(nu * math.pi)
                - 0.5 * log_det_cov
                - 0.5 * (nu + d) * math.log(1.0 + quad / nu)
            )
            log_w[s] = ll_exact + log_pr - log_prop

            # Gaussian path proposal with random-walk precision plus the
            # expected information (1/2) of one Gaussian log variance.
            z_eta = sv_rng.standard_t(10)
            log_s2 = eta_loc + eta_scale * z_eta
            s2 = math.exp(log_s2)
            eta_ratio = eta_const - sv_a_eta * log_s2 - sv_b_eta / s2 + 5.5 * math.log1p(z_eta * z_eta / 10)
            v1 = sv_v_h0 + s2
            diag = np.full(T_eff, 0.5)
            diag[0] += 1 / v1
            diag[:-1] += 1 / s2
            diag[1:] += 1 / s2
            ld, ls = _tridiag_chol(diag, np.full(T_eff - 1, -1 / s2))
            z_h = sv_rng.standard_normal(T_eff)
            path = h_mean[eq] + _tridiag_back_solve(ld, ls, z_h)
            h_ratio = (
                0.5
                * (
                    z_h @ z_h
                    - math.log(v1)
                    - (T_eff - 1) * log_s2
                    - (path[0] - sv_mu_h0) ** 2 / v1
                    - np.sum(np.diff(path) ** 2) / s2
                )
                - np.log(ld).sum()
            )
            ll_joint = exact_kalman_log_marginal_likelihood(
                y_i, X_i, mu0_i, V0_i, np.diag(q_draw), np.exp(path)
            )
            joint_w[s] = ll_joint + log_pr - log_prop + eta_ratio + h_ratio

        joint_norm = logsumexp(joint_w)
        joint_total += joint_norm - math.log(n_is)
        joint_ess = 1 / np.sum(np.exp(2 * (joint_w - joint_norm)))
        joint_min_ess = min(joint_min_ess, float(joint_ess))
        joint_var += max(0.0, 1 / joint_ess - 1 / n_is)

        lml_eq = float(logsumexp(log_w) - math.log(n_is))
        w_norm = np.exp(log_w - logsumexp(log_w))
        ess = 1.0 / float(np.sum(w_norm * w_norm))
        min_ess = min(min_ess,ess)
        se_eq = math.sqrt(max((1.0 / max(ess, 1.0)) - (1.0 / n_is), 0.0))

        # Laplace-Metropolis cross-check at posterior mean log_q
        q_hat = np.exp(mu_lq)
        ll_hat = exact_kalman_log_marginal_likelihood(
            y_i, X_i, mu0_i, V0_i, np.diag(q_hat), obs_var_i
        )
        lp_hat = logprior(mu_lq)
        lap_eq = ll_hat + lp_hat + 0.5 * d * math.log(2.0 * math.pi) + 0.5 * log_det_cov

        log_ml_total += lml_eq
        var_total += se_eq * se_eq
        laplace_total += lap_eq

    return {
        "joint_log_ml": float(joint_total),
        "joint_log_ml_se": math.sqrt(joint_var),
        "joint_min_weight_ess": joint_min_ess,
        "log_ml": float(log_ml_total),
        "min_weight_ess": min_ess,
        "log_ml_se": float(math.sqrt(var_total)),
        "laplace_log_ml": float(laplace_total),
        "mean_sigma2_eta": float(np.mean(sigma2_eta_draws)),
    }


def chain_diagnostics(draws):
    """Geyer initial monotone sequence ESS and MCSE for scalar posterior means."""
    x = np.asarray(draws, dtype=float)
    if x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("Need at least four finite scalar draws")
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    ac = np.fft.irfft(f * f.conj(), n=2 * n)[:n]
    if ac[0] <= 0:
        raise ValueError("Constant chain")
    pairs = ac[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1) / ac[0]
    pairs = np.minimum.accumulate(pairs)
    tau = max(1.0, -1.0 + 2 * pairs[pairs > 0].sum())
    return {"ess": float(n / tau), "mcse": float(x.std(ddof=1) * np.sqrt(tau / n))}


def regression_diagnostic(
    X, y, method="HC3", *, clusters=None, bandwidth=None, block_size=1, draws=999, seed=42
):
    """Static OLS comparator. X includes any intercept. No posterior rescaling."""
    x, y = np.asarray(X, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not x.size
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite design and single response")
    n, d = x.shape
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(n, d) * np.finfo(float).eps))
    if rank != d or rank == n:
        raise ValueError("Static coefficient inference requires full rank and residual degrees of freedom")
    pinv = (vt.T / singular) @ u.T
    beta = pinv @ y
    e = y - x @ beta
    method = method.upper()
    if method in ("HC0", "HC1", "HC2", "HC3", "HAC"):
        if method in ("HC2", "HC3"):
            residual_leverage = 1 - (u * u).sum(axis=1)
            if np.min(residual_leverage) <= 1e-12:
                raise ValueError("Unit leverage prevents HC adjustment")
            e /= residual_leverage ** (0.5 if method == "HC2" else 1.0)
        influence = pinv * e
        cov = influence @ influence.T
        if method == "HC1":
            cov *= n / (n - d)
        if method == "HAC":
            if not isinstance(bandwidth, int) or not 0 <= bandwidth < n:
                raise ValueError("HAC requires integer bandwidth in [0,n)")
            for lag in range(1, bandwidth + 1):
                cross = influence[:, lag:] @ influence[:, :-lag].T
                cov += (1 - lag / (bandwidth + 1)) * (cross + cross.T)
    elif method in ("CRV1", "CRV2", "CRV3"):
        groups = np.asarray(clusters)
        if groups.shape != (n,) or any(
            g is None or (isinstance(g, (float, np.floating)) and not np.isfinite(g)) for g in groups
        ):
            raise ValueError("Supply one valid cluster label per row")
        ids, inv = np.unique(groups, return_inverse=True)
        g = len(ids)
        if g < 2:
            raise ValueError("Need at least two clusters")
        cov = np.zeros((d, d))
        for idx in range(g):
            mask = inv == idx
            resid = e[mask]
            if method != "CRV1":
                # Apply (I-H_gg)^(-p) only on the column space of U_g.
                left, vals, _ = np.linalg.svd(u[mask], full_matrices=False)
                gaps = 1 - vals**2
                if gaps.min() <= 1e-12:
                    raise ValueError("Deleting a cluster loses rank")
                power = -0.5 if method == "CRV2" else -1.0
                resid += left @ ((gaps**power - 1) * (left.T @ resid))
            score = pinv[:, mask] @ resid
            cov += np.outer(score, score)
        if method == "CRV1":
            cov *= g / (g - 1) * (n - 1) / (n - d)
        elif method == "CRV3":
            cov *= (g - 1) / g
    elif method == "BOOTSTRAP":
        if not 1 <= block_size < n or draws < 2:
            raise ValueError("Invalid circular block length or replicate count")
        rng = np.random.default_rng(seed)
        reps = np.empty((draws, d))
        for k in range(draws):
            starts = rng.integers(n, size=(math.ceil(n / block_size), 1))
            idx = ((starts + np.arange(block_size)) % n).ravel()[:n]
            est, _, r, _ = np.linalg.lstsq(x[idx], y[idx], rcond=None)
            if r != d:
                raise ValueError("Rank deficient bootstrap sample")
            reps[k] = est
        cov = np.atleast_2d(np.cov(reps, rowvar=False))
    else:
        raise ValueError(f"Unknown covariance method {method}")
    return {"beta": beta, "covariance": cov, "se": np.sqrt(np.diag(cov)), "rank": rank}
