"""Pure Python / NumPy / SciPy reference implementation of every algorithm in tvpvarsv-silicon.

Uses the exact same SplitMix64 + xoshiro256** PRNG, Marsaglia polar normal,
Marsaglia-Tsang Gamma, log-concave tangent GIG, Chan-Eisenstat band-Cholesky
precision sampler, Omori (10-comp) / KSC (7-comp) SV smoother, and ASIS
hierarchical shrinkage as the ARM64+NEON Mach-O kernel and Clang C reference,
enabling strict cross-backend numerical parity verification and portable execution.

Also provides the classic Primiceri (2005) / Del Negro-Primiceri (2015) reduced-form
2-block TVP-VAR-SV Gibbs sampler.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, solve_triangular

from .constants import (
    KSC7_INV_V,
    KSC7_LOG_CONST,
    KSC7_M,
    OMORI10_INV_V,
    OMORI10_LOG_CONST,
    OMORI10_M,
    SHRINKAGE_HORSESHOE,
    SHRINKAGE_IG,
    SHRINKAGE_TRIPLE_GAMMA,
)

MASK64 = (1 << 64) - 1
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


class Xoshiro256SS:
    """Exact bit-identical SplitMix64-seeded xoshiro256** PRNG matching ARM64 and C."""

    def __init__(self, seed: int) -> None:
        state = seed & MASK64
        s = []
        for _ in range(4):
            state = (state + 0x9E3779B97F4A7C15) & MASK64
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
            z = z ^ (z >> 31)
            s.append(z)
        self.s0, self.s1, self.s2, self.s3 = s
        self.has_spare = False
        self.spare = 0.0

    def next_u64(self) -> int:
        x = (self.s1 * 5) & MASK64
        rot = ((x << 7) | (x >> 57)) & MASK64
        res = (rot * 9) & MASK64
        t = (self.s1 << 17) & MASK64
        self.s2 ^= self.s0
        self.s3 ^= self.s1
        self.s1 ^= self.s2
        self.s0 ^= self.s3
        self.s2 ^= t
        self.s3 = ((self.s3 << 45) | (self.s3 >> 19)) & MASK64
        return res

    def uniform(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def normal(self) -> float:
        if self.has_spare:
            self.has_spare = False
            return self.spare
        while True:
            u = 2.0 * self.uniform() - 1.0
            v = 2.0 * self.uniform() - 1.0
            s = u * u + v * v
            if 0.0 < s < 1.0:
                mul = math.sqrt(-2.0 * math.log(s) / s)
                self.spare = v * mul
                self.has_spare = True
                return u * mul

    def gamma(self, shape: float, rate: float = 1.0) -> float:
        boost = shape < 1.0
        a = shape + 1.0 if boost else shape
        d = a - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal()
            v = 1.0 + c * x
            if v <= 0.0:
                continue
            v = v * v * v
            u = self.uniform()
            x2 = x * x
            if u < 1.0 - 0.0331 * x2 * x2:
                val = d * v
                break
            if math.log(max(u, 1e-300)) < 0.5 * x2 + d * (1.0 - v + math.log(v)):
                val = d * v
                break
        if boost:
            u = max(self.uniform(), 1e-300)
            val *= math.exp(math.log(u) / shape)
        return val / rate

    def beta(self, a: float, b: float) -> float:
        g1 = self.gamma(a, 1.0)
        g2 = self.gamma(b, 1.0)
        return g1 / (g1 + g2)

    def gig(self, p: float, a: float, b: float) -> float:
        a = max(a, 1e-18)
        b = max(b, 1e-18)
        flip = False
        if p < 0.0:
            flip = True
            p = -p
            a, b = b, a
        omega = math.sqrt(a * b)
        beta = math.sqrt(b / a)
        r = math.sqrt(p * p + omega * omega)
        z0 = (p + r) / omega
        a_c = 0.5 * omega * z0
        b_c = 0.5 * omega / z0

        def psi(t: float) -> float:
            et = math.exp(t)
            return a_c * (t - et + 1.0) + b_c * (-t - 1.0 / et + 1.0)

        def dpsi(t: float) -> float:
            et = math.exp(t)
            return a_c * (1.0 - et) + b_c * (1.0 / et - 1.0)

        t_R = math.sqrt(2.0 / r)
        if t_R > 1.0:
            t_R = math.log(1.0 + 1.0 / max(a_c, 1e-12))
        for _ in range(4):
            f = psi(t_R) + 1.0
            df = dpsi(t_R)
            if df < -1e-15:
                cand = t_R - f / df
                if cand > 0.1 * t_R:
                    t_R = cand
        s_R = dpsi(t_R)
        x_R = t_R - psi(t_R) / s_R

        t_L = -math.sqrt(2.0 / r)
        if t_L < -1.0:
            t_L = -math.log(1.0 + 1.0 / max(b_c, 1e-12))
        for _ in range(4):
            f = psi(t_L) + 1.0
            df = dpsi(t_L)
            if df > 1e-15:
                cand = t_L - f / df
                if cand < 0.1 * t_L:
                    t_L = cand
        s_L = dpsi(t_L)
        x_L = t_L - psi(t_L) / s_L

        A_L = 1.0 / s_L
        A_M = x_R - x_L
        A_R = -1.0 / s_R
        A_tot = A_L + A_M + A_R

        while True:
            u = self.uniform() * A_tot
            if u < A_L:
                q = max(u / A_L, 1e-300)
                lq = math.log(q)
                t = x_L + lq / s_L
                env = lq
            elif u < A_L + A_M:
                t = x_L + (u - A_L)
                env = 0.0
            else:
                q = max((u - A_L - A_M) / A_R, 1e-300)
                lq = math.log(q)
                t = x_R + lq / s_R
                env = lq
            if abs(t) > 500.0:
                continue
            et = math.exp(t)
            val_psi = a_c * (t - et + 1.0) + b_c * (-t - 1.0 / et + 1.0)
            v = max(self.uniform(), 1e-300)
            if math.log(v) <= val_psi - env:
                res = beta * z0 * et
                return (1.0 / res) if flip else res


def band_precision_sample_scipy(
    D: np.ndarray,
    E: np.ndarray,
    b: np.ndarray,
    n_samples: int = 1,
    seed: int = 42,
    rng: Xoshiro256SS | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """O(T d^3) Chan-Jeliazkov / Chan-Eisenstat band-Cholesky precision sampler in NumPy/SciPy."""
    T, d, _ = D.shape
    if (
        not T
        or not d
        or D.shape != (T, d, d)
        or E.shape != (T - 1, d, d)
        or b.shape != (T, d)
        or n_samples < 0
        or not np.isfinite(b).all()
        or not np.allclose(D, D.transpose(0, 2, 1), rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("Invalid block precision dimensions, symmetry or RHS")
    # Pack the lower triangle for LAPACK PBTRF. Avoid dense Td by Td allocation.
    n = T * d
    width = min(2 * d - 1, n - 1)
    band = np.zeros((width + 1, n))
    for j in range(d):
        band[: d - j, j::d] = D[:, j:, j].T
        if T > 1:
            band[d - j : 2 * d - j, j:-d:d] = E[:, :, j].T
    lower = cholesky_banded(band, lower=True, overwrite_ab=True)
    logdet = 2 * float(np.log(lower[0]).sum())
    if rng is None:
        rng = Xoshiro256SS(seed)
    z = np.fromiter((rng.normal() for _ in range(n_samples * n)), dtype=float, count=n_samples * n)
    if n == 1:
        v = b.ravel() / lower[0]
        solutions = (v + np.r_[0.0, z]) / lower[0]
    else:
        v = solve_banded((width, 0), lower, b.ravel(), check_finite=False)
        rhs = np.broadcast_to(v, (n_samples + 1, n)).copy()
        rhs[1:] += z.reshape(n_samples, n)
        # Transpose each band into LAPACK upper storage for all RHS at once.
        upper = np.zeros_like(lower)
        for k in range(width + 1):
            upper[width - k, k:] = lower[k, : n - k]
        solutions = solve_banded((0, width), upper, rhs.T, check_finite=False).T
    paths = solutions.reshape(n_samples + 1, T, d)
    return logdet, paths[0], paths[1:]


def _sv_tridiag_sample(
    D: np.ndarray, E: np.ndarray, b: np.ndarray, rng: Xoshiro256SS
) -> np.ndarray:
    T = len(D)
    l_diag = np.empty(T, dtype=np.float64)
    l_sub = np.empty(max(T - 1, 0), dtype=np.float64)
    v = np.empty(T, dtype=np.float64)
    l_diag[0] = math.sqrt(max(D[0], 1e-12))
    v[0] = b[0] / l_diag[0]
    for t in range(1, T):
        e = E[t - 1] / l_diag[t - 1]
        l_sub[t - 1] = e
        l_diag[t] = math.sqrt(max(D[t] - e * e, 1e-12))
        v[t] = (b[t] - e * v[t - 1]) / l_diag[t]
    w = v + np.array([rng.normal() for _ in range(T)], dtype=np.float64)
    h = np.empty(T, dtype=np.float64)
    h[T - 1] = w[T - 1] / l_diag[T - 1]
    for t in range(T - 2, -1, -1):
        h[t] = (w[t] - l_sub[t] * h[t + 1]) / l_diag[t]
    return h


def _sv_omori_step(
    u: np.ndarray,
    h: np.ndarray,
    h0: float,
    sigma2_eta: float,
    mix_type: int,
    mu_h0: float,
    V_h0: float,
    a_eta: float,
    b_eta: float,
    offset: float,
    rng: Xoshiro256SS,
) -> tuple[np.ndarray, float, float]:
    T = len(u)
    if mix_type == 0:
        m_tbl, inv_v_tbl, log_c_tbl = OMORI10_M, OMORI10_INV_V, OMORI10_LOG_CONST
    else:
        m_tbl, inv_v_tbl, log_c_tbl = KSC7_M, KSC7_INV_V, KSC7_LOG_CONST
    K = len(m_tbl)

    inv_s2 = 1.0 / max(sigma2_eta, 1e-8)
    y_star = np.log(u * u + offset)
    diff = (y_star - h)[:, None] - m_tbl
    logw = log_c_tbl - 0.5 * diff * diff * inv_v_tbl
    cdf = np.cumsum(np.exp(logw - logw.max(axis=1, keepdims=True)), axis=1)
    target = np.fromiter((rng.uniform() for _ in range(T)), float, count=T) * cdf[:, -1]
    chosen = np.sum(cdf[:, : K - 1] < target[:, None], axis=1)
    precision = np.asarray(inv_v_tbl)[chosen]
    D = precision + 2.0 * inv_s2
    D[-1] = precision[-1] + inv_s2
    E = np.full(T - 1, -inv_s2)
    b = (y_star - np.asarray(m_tbl)[chosen]) * precision
    b[0] += h0 * inv_s2

    h_new = np.clip(_sv_tridiag_sample(D, E, b, rng), -16.0, 16.0)

    inv_V0 = 1.0 / V_h0
    post_var = 1.0 / (inv_V0 + inv_s2)
    post_mean = post_var * (mu_h0 * inv_V0 + h_new[0] * inv_s2)
    h0_new = post_mean + math.sqrt(post_var) * rng.normal()

    S = (h_new[0] - h0_new) ** 2 + float(np.sum(np.diff(h_new) ** 2))
    s2_new = 1.0 / rng.gamma(a_eta + 0.5 * T, b_eta + 0.5 * S)
    s2_new = min(max(s2_new, 1e-6), 4.0)
    return h_new, h0_new, s2_new


def sv_omori_smooth_scipy(
    u: np.ndarray,
    n_draws: int = 500,
    burn: int = 200,
    mix_type: int = 0,
    seed: int = 42,
    mu_h0: float = -1.0,
    V_h0: float = 4.0,
    a_eta: float = 3.0,
    b_eta: float = 0.05,
    offset: float = 1e-4,
) -> dict[str, np.ndarray]:
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    rng = Xoshiro256SS(seed)
    h = np.log(u * u + offset)
    h0 = mu_h0
    s2 = 0.05

    h_sum = np.zeros(T, dtype=np.float64)
    h_sum2 = np.zeros(T, dtype=np.float64)
    s2_draws = np.empty(n_draws, dtype=np.float64)
    h0_draws = np.empty(n_draws, dtype=np.float64)
    ll_draws = np.empty(n_draws, dtype=np.float64)

    for it in range(burn + n_draws):
        h, h0, s2 = _sv_omori_step(u, h, h0, s2, mix_type, mu_h0, V_h0, a_eta, b_eta, offset, rng)
        if it >= burn:
            s = it - burn
            h_sum += h
            h_sum2 += h * h
            s2_draws[s] = s2
            h0_draws[s] = h0
            ll_draws[s] = float(np.sum(-HALF_LOG_2PI - 0.5 * (h + (u * u) * np.exp(-h))))

    h_mean = h_sum / n_draws
    h_var = np.maximum(h_sum2 / n_draws - h_mean * h_mean, 0.0)
    return {
        "h_mean": h_mean,
        "h_var": h_var,
        "sigma2_eta_draws": s2_draws,
        "h0_draws": h0_draws,
        "loglik_draws": ll_draws,
    }


def compute_irf_from_triangular(
    theta_slice: np.ndarray, h_slice: np.ndarray, M: int, p: int, H: int
) -> np.ndarray:
    """Recover B_l^RF = A^-1 B_l, P = A^-1 Sigma, and propagate structural IRFs Theta_{0..H}."""
    k0 = 1 + M * p
    A = np.eye(M, dtype=np.float64)
    B_struct = np.zeros((p, M, M), dtype=np.float64)
    off = 0
    for i in range(M):
        d_i = k0 + i
        th_i = theta_slice[off : off + d_i]
        off += d_i
        for j in range(i):
            A[i, j] = th_i[k0 + j]
        for l_idx in range(p):
            B_struct[l_idx, i, :] = th_i[1 + l_idx * M : 1 + (l_idx + 1) * M]

    Sigma = np.diag(np.exp(0.5 * h_slice))
    P = solve_triangular(A, Sigma, lower=True, unit_diagonal=True)
    B_rf = np.array(
        [solve_triangular(A, B_struct[l_idx], lower=True, unit_diagonal=True) for l_idx in range(p)],
        dtype=np.float64,
    )
    irf = np.zeros((H + 1, M, M), dtype=np.float64)
    irf[0] = P
    for h in range(1, H + 1):
        acc = np.zeros((M, M), dtype=np.float64)
        for l_idx in range(1, min(p, h) + 1):
            acc += B_rf[l_idx - 1] @ irf[h - l_idx]
        irf[h] = acc
    return irf


def tvpvar_fit_scipy(
    Y_obs: np.ndarray,
    X_lags: np.ndarray,
    mu0_flat: np.ndarray,
    p: int,
    n_draws: int,
    burn: int,
    thin: int,
    shrinkage_code: int,
    sv_mix_code: int,
    irf_horizon: int,
    irf_dates: np.ndarray,
    hyper: tuple[float, ...],
    seed: int,
) -> dict[str, np.ndarray]:
    """Pure NumPy/SciPy reference matching OP_TVPVAR_FIT in ARM64+NEON and C."""
    T_eff, M = Y_obs.shape
    k0 = 1 + M * p
    D_tot = M * k0 + (M * (M - 1)) // 2
    n_irf = len(irf_dates)
    rng = Xoshiro256SS(seed)

    (
        v0_prior, a_q, b_q, tg_a, tg_c, tg_d1, tg_d2,
        ssvs_tau0, ssvs_tau1, ssvs_a_pi, ssvs_b_pi,
        sv_a_eta, sv_b_eta, sv_mu_h0, sv_v_h0, sv_offset,
    ) = hyper

    theta_mean_flat = np.zeros(T_eff * D_tot, dtype=np.float64)
    theta_var_flat = np.zeros(T_eff * D_tot, dtype=np.float64)
    theta0_mean = np.zeros(D_tot, dtype=np.float64)
    q_mean = np.zeros(D_tot, dtype=np.float64)
    q_draws = np.zeros((n_draws, D_tot), dtype=np.float64)
    gamma_mean = np.zeros(D_tot, dtype=np.float64)
    h_mean = np.zeros((M, T_eff), dtype=np.float64)
    h_var = np.zeros((M, T_eff), dtype=np.float64)
    sigma2_eta_draws = np.zeros((n_draws, M), dtype=np.float64)
    ll_mat = np.zeros((n_draws, T_eff), dtype=np.float64)
    irf_theta = np.zeros((n_draws, n_irf, D_tot), dtype=np.float64)
    irf_h = np.zeros((n_draws, n_irf, M), dtype=np.float64)

    doff = 0
    total_iters = burn + n_draws * thin
    for eq in range(M):
        d = k0 + eq
        X_i = np.empty((T_eff, d), dtype=np.float64)
        X_i[:, :k0] = X_lags
        if eq > 0:
            X_i[:, k0:] = -Y_obs[:, :eq]
        y_i = Y_obs[:, eq]
        mu0_i = mu0_flat[doff : doff + d]

        theta0 = mu0_i.copy()
        theta = np.tile(mu0_i, (T_eff, 1))
        omega = np.full(d, 0.05, dtype=np.float64)
        q = np.full(d, 0.0025, dtype=np.float64)
        psi = np.full(d, 0.01, dtype=np.float64)
        aux1 = np.ones(d, dtype=np.float64)
        aux2 = np.ones(d, dtype=np.float64)
        if shrinkage_code == SHRINKAGE_HORSESHOE:
            glob1, glob2 = 0.01, 1.0
        elif shrinkage_code == SHRINKAGE_TRIPLE_GAMMA:
            glob1, glob2 = 1.0, 1.0
        else:
            glob1, glob2 = 0.5, 1.0

        h_i = np.full(T_eff, sv_mu_h0, dtype=np.float64)
        h0_i = sv_mu_h0
        s2_eta = 0.05

        tdoff = doff * T_eff
        for it in range(total_iters):
            # Step 1: O(T d^3) band-Cholesky precision sampler for theta_{1:T}
            inv_q = 1.0 / np.maximum(q, 1e-12)
            w_t = np.exp(-h_i)
            D_blk = w_t[:, None, None] * (X_i[:, :, None] * X_i[:, None, :])
            E_blk = np.broadcast_to(-np.diag(inv_q), (T_eff - 1, d, d))
            ix = np.arange(d)
            D_blk[:-1, ix, ix] += 2 * inv_q
            D_blk[-1, ix, ix] += inv_q
            b_vec = (w_t * y_i)[:, None] * X_i
            b_vec[0] += inv_q * theta0
            _, _, draws_th = band_precision_sample_scipy(D_blk, E_blk, b_vec, n_samples=1, rng=rng)
            theta = draws_th[0]

            # Step 2: Shrinkage & ASIS parameter update
            if shrinkage_code == SHRINKAGE_IG:
                inv_v0 = 1.0 / v0_prior
                for j in range(d):
                    iq = 1.0 / max(q[j], 1e-12)
                    pv = 1.0 / (inv_v0 + iq)
                    pm = pv * (mu0_i[j] * inv_v0 + theta[0, j] * iq)
                    theta0[j] = pm + math.sqrt(pv) * rng.normal()
                    S_j = (theta[0, j] - theta0[j]) ** 2 + float(np.sum(np.diff(theta[:, j]) ** 2))
                    qj = 1.0 / rng.gamma(a_q + 0.5 * T_eff, b_q + 0.5 * S_j)
                    qj = min(max(qj, 1e-12), 10.0)
                    q[j] = qj
                    psi[j] = qj
                    aux1[j] = qj
                    omega[j] = math.sqrt(qj)
            else:
                # NCP joint Gaussian draw of alpha = [theta0; omega]
                m = 2 * d
                P_a = np.zeros((m, m), dtype=np.float64)
                r_a = np.zeros(m, dtype=np.float64)
                inv_v0 = 1.0 / v0_prior
                for j in range(d):
                    P_a[j, j] = inv_v0
                    r_a[j] = mu0_i[j] * inv_v0
                    P_a[d + j, d + j] = 1.0 / max(psi[j], 1e-10)
                Z = np.hstack((X_i, X_i * ((theta - theta0) / omega)))
                P_a += Z.T @ (w_t[:, None] * Z)
                r_a += Z.T @ (w_t * y_i)
                L_a = np.linalg.cholesky(P_a)
                v_a = solve_triangular(L_a, r_a, lower=True)
                z_a = np.array([rng.normal() for _ in range(m)], dtype=np.float64)
                alpha_new = solve_triangular(L_a.T, v_a + z_a, lower=False)
                th0_new = alpha_new[:d]
                om_new = alpha_new[d:]
                for j in range(d):
                    ratio = om_new[j] / omega[j]
                    theta[:, j] = th0_new[j] + ratio * (theta[:, j] - theta0[j])
                    theta0[j] = th0_new[j]

                # CP GIG interweaving step
                p_gig = 0.5 * (1 - T_eff)
                for j in range(d):
                    S_j = (theta[0, j] - theta0[j]) ** 2 + float(np.sum(np.diff(theta[:, j]) ** 2))
                    qj = rng.gig(p_gig, 1.0 / max(psi[j], 1e-10), max(S_j, 1e-14))
                    qj = min(max(qj, 1e-12), 10.0)
                    q[j] = qj
                    sign = -1.0 if (rng.next_u64() & 1) else 1.0
                    omega[j] = sign * math.sqrt(qj)

                # Shrinkage hyperparameters
                if shrinkage_code == SHRINKAGE_HORSESHOE:
                    tau2, xi = glob1, glob2
                    sum_ql = 0.0
                    for j in range(d):
                        l2 = 1.0 / rng.gamma(1.0, 1.0 / aux2[j] + q[j] / (2.0 * tau2))
                        l2 = min(max(l2, 1e-10), 1e6)
                        aux1[j] = l2
                        aux2[j] = 1.0 / rng.gamma(1.0, 1.0 + 1.0 / l2)
                        sum_ql += q[j] / l2
                    tau2 = 1.0 / rng.gamma(0.5 * (d + 1), 1.0 / xi + 0.5 * sum_ql)
                    tau2 = min(max(tau2, 1e-10), 1e3)
                    xi = 1.0 / rng.gamma(1.0, 1.0 + 1.0 / tau2)
                    glob1, glob2 = tau2, xi
                    psi[:] = aux1 * tau2
                elif shrinkage_code == SHRINKAGE_TRIPLE_GAMMA:
                    phi = glob1
                    sum_tl = 0.0
                    for j in range(d):
                        pj = rng.gig(tg_a - 0.5, 2.0 * aux1[j], max(q[j], 1e-14))
                        pj = min(max(pj, 1e-10), 1e4)
                        psi[j] = pj
                        tl = max(rng.gamma(tg_a + tg_c, pj + phi), 1e-10)
                        aux1[j] = tl
                        sum_tl += tl
                    glob1 = max(rng.gamma(d * tg_c + tg_d1, tg_d2 + sum_tl), 1e-8)
                else:  # SSVS
                    tau0_2 = ssvs_tau0 * ssvs_tau0
                    tau1_2 = ssvs_tau1 * ssvs_tau1
                    pi_val = glob1
                    lo_base = math.log(pi_val / (1.0 - pi_val)) + 0.5 * math.log(tau0_2 / tau1_2)
                    lo_slope = 0.5 * (1.0 / tau0_2 - 1.0 / tau1_2)
                    sum_g = 0
                    for j in range(d):
                        lo = lo_base + q[j] * lo_slope
                        prob = 1.0 / (1.0 + math.exp(-max(min(lo, 700.0), -700.0)))
                        if rng.uniform() < prob:
                            aux1[j] = 1.0
                            psi[j] = tau1_2
                            sum_g += 1
                        else:
                            aux1[j] = 0.0
                            psi[j] = tau0_2
                    glob1 = min(max(rng.beta(ssvs_a_pi + sum_g, ssvs_b_pi + d - sum_g), 1e-4), 1.0 - 1e-4)

            # Step 3: Residuals & Del Negro-Primiceri Omori10/KSC7 SV update
            u_i = y_i - np.sum(X_i * theta, axis=1)
            h_i, h0_i, s2_eta = _sv_omori_step(
                u_i, h_i, h0_i, s2_eta, sv_mix_code,
                sv_mu_h0, sv_v_h0, sv_a_eta, sv_b_eta, sv_offset, rng,
            )

            # Step 4: Accumulate kept draw
            if it >= burn and (it - burn) % thin == 0:
                s = (it - burn) // thin
                th_r = theta.ravel()
                theta_mean_flat[tdoff : tdoff + T_eff * d] += th_r
                theta_var_flat[tdoff : tdoff + T_eff * d] += th_r * th_r
                theta0_mean[doff : doff + d] += theta0
                q_mean[doff : doff + d] += q
                q_draws[s, doff : doff + d] = q
                gamma_mean[doff : doff + d] += aux1
                h_mean[eq] += h_i
                h_var[eq] += h_i * h_i
                sigma2_eta_draws[s, eq] = s2_eta
                ll_mat[s] += -HALF_LOG_2PI - 0.5 * (h_i + (u_i * u_i) * np.exp(-h_i))
                for r_idx, t_r in enumerate(irf_dates):
                    irf_h[s, r_idx, eq] = h_i[int(t_r)]
                    irf_theta[s, r_idx, doff : doff + d] = theta[int(t_r)]

        doff += d

    theta_mean_flat /= n_draws
    theta_var_flat = np.maximum(theta_var_flat / n_draws - theta_mean_flat * theta_mean_flat, 0.0)
    theta0_mean /= n_draws
    q_mean /= n_draws
    gamma_mean /= n_draws
    h_mean /= n_draws
    h_var = np.maximum(h_var / n_draws - h_mean * h_mean, 0.0)

    loglik_draws = np.sum(ll_mat, axis=1)
    pw_ll_mean = np.mean(ll_mat, axis=0)
    pw_ll_var = np.maximum(np.mean(ll_mat * ll_mat, axis=0) - pw_ll_mean * pw_ll_mean, 0.0)
    mx = np.max(ll_mat, axis=0)
    pw_lppd = mx + np.log(np.mean(np.exp(ll_mat - mx), axis=0))

    irf_draws = np.empty((n_draws, n_irf, irf_horizon + 1, M, M), dtype=np.float64)
    for s in range(n_draws):
        for r_idx in range(n_irf):
            irf_draws[s, r_idx] = compute_irf_from_triangular(
                irf_theta[s, r_idx], irf_h[s, r_idx], M, p, irf_horizon
            )

    return {
        "theta_mean_flat": theta_mean_flat,
        "theta_var_flat": theta_var_flat,
        "theta0_mean": theta0_mean,
        "q_mean": q_mean,
        "q_draws": q_draws,
        "gamma_mean": gamma_mean,
        "h_mean": h_mean,
        "h_var": h_var,
        "sigma2_eta_draws": sigma2_eta_draws,
        "loglik_draws": loglik_draws,
        "pointwise_ll_mean": pw_ll_mean,
        "pointwise_ll_var": pw_ll_var,
        "pointwise_lppd": pw_lppd,
        "irf_draws": irf_draws,
    }


def tvpvar_fit_primiceri(
    Y_obs: np.ndarray,
    X_lags: np.ndarray,
    p: int,
    n_draws: int = 300,
    burn: int = 150,
    thin: int = 1,
    sv_mix_code: int = 0,
    irf_horizon: int = 16,
    irf_dates: np.ndarray | None = None,
    seed: int = 42,
    use_native_band: bool = False,
    a_q: float = 3.0,
    b_q: float = 0.01,
    sv_mu_h0: float = -1.0,
    sv_v_h0: float = 4.0,
    sv_a_eta: float = 3.0,
    sv_b_eta: float = 0.05,
    sv_offset: float = 1e-4,
    binary_path=None,
) -> dict[str, np.ndarray]:
    """Classic Primiceri (2005) / Del Negro-Primiceri (2015) reduced-form 2-block TVP-VAR-SV.

    Block 1: Joint reduced-form beta_{1:T} in R^{M*(1+Mp)} via O(T) band-Cholesky precision sampler.
    Block 2: Lower-triangular contemporaneous A_{1:T} equation-by-equation via O(T) band-Cholesky.
    Block 3: Del Negro & Primiceri (2015) corrected SV block (s_{1:T} | y*, h_{1:T} BEFORE h_{1:T}).
    """
    from .native import run_band_precision_native

    T_eff, M = Y_obs.shape
    k0 = 1 + M * p
    k_beta = M * k0
    if irf_dates is None:
        irf_dates = np.array([T_eff // 4, T_eff // 2, (3 * T_eff) // 4], dtype=np.uint64)
    n_irf = len(irf_dates)
    rng = Xoshiro256SS(seed)

    # OLS initialization
    B_ols, _, _, _ = np.linalg.lstsq(X_lags, Y_obs, rcond=None)  # (k0, M)
    beta0 = B_ols.T.ravel().copy()
    beta = np.tile(beta0, (T_eff, 1))
    q_beta = np.full(k_beta, 1e-3, dtype=np.float64)

    # Lower-triangular free parameters a_{i,t} for i = 1..M-1 (len i each)
    a_list = [np.zeros((T_eff, i), dtype=np.float64) for i in range(1, M)]
    a0_list = [np.zeros(i, dtype=np.float64) for i in range(1, M)]
    q_a_list = [np.full(i, 1e-3, dtype=np.float64) for i in range(1, M)]

    h = np.full((M, T_eff), sv_mu_h0, dtype=np.float64)
    h0 = np.full(M, sv_mu_h0, dtype=np.float64)
    s2_eta = np.full(M, 0.05, dtype=np.float64)

    beta_sum = np.zeros((T_eff, k_beta), dtype=np.float64)
    h_sum = np.zeros_like(h)
    h_sq = np.zeros_like(h)
    beta_sq = np.zeros_like(beta)
    a_sum = [np.zeros_like(x) for x in a_list]
    a_sq = [np.zeros_like(x) for x in a_list]
    q_draws = np.empty((n_draws, k_beta + M * (M - 1) // 2))
    eta_draws = np.empty((n_draws, M))
    ll_mat = np.zeros((n_draws, T_eff), dtype=np.float64)
    irf_draws = np.zeros((n_draws, n_irf, irf_horizon + 1, M, M), dtype=np.float64)

    for it in range(burn + n_draws * thin):
        # 1. Sample joint reduced-form beta_{1:T} | Y, A_{1:T}, h_{1:T}, Q_beta
        D_b = np.zeros((T_eff, k_beta, k_beta), dtype=np.float64)
        E_b = np.zeros((T_eff - 1, k_beta, k_beta), dtype=np.float64)
        rhs_b = np.zeros((T_eff, k_beta), dtype=np.float64)
        inv_qb = 1.0 / np.maximum(q_beta, 1e-12)
        for t in range(T_eff):
            A_t = np.eye(M, dtype=np.float64)
            for i in range(1, M):
                A_t[i, :i] = a_list[i - 1][t]
            inv_Om = A_t.T @ np.diag(np.exp(-h[:, t])) @ A_t
            Z_t = np.kron(np.eye(M), X_lags[t : t + 1, :])  # (M, k_beta)
            D_b[t] = Z_t.T @ inv_Om @ Z_t
            rhs_b[t] = Z_t.T @ (inv_Om @ Y_obs[t])
            if t < T_eff - 1:
                D_b[t][np.diag_indices(k_beta)] += 2.0 * inv_qb
                E_b[t][np.diag_indices(k_beta)] = -inv_qb
            else:
                D_b[t][np.diag_indices(k_beta)] += inv_qb
            if t == 0:
                rhs_b[0] += inv_qb * beta0

        if use_native_band:
            _, _, draws_b = run_band_precision_native(D_b, E_b, rhs_b, n_samples=1, seed=rng.next_u64(), binary_path=binary_path)
        else:
            _, _, draws_b = band_precision_sample_scipy(D_b, E_b, rhs_b, n_samples=1, rng=rng)
        beta = draws_b[0]

        for j in range(k_beta):
            S_j = (beta[0, j] - beta0[j]) ** 2 + float(np.sum(np.diff(beta[:, j]) ** 2))
            q_beta[j] = min(max(1.0 / rng.gamma(a_q + 0.5 * T_eff, b_q + 0.5 * S_j), 1e-10), 1.0)

        # Reduced-form residuals u_t = y_t - B_t x_t
        U = np.empty((T_eff, M), dtype=np.float64)
        for t in range(T_eff):
            B_t = beta[t].reshape(M, k0)
            U[t] = Y_obs[t] - B_t @ X_lags[t]

        # 2. Sample A_{1:T} equation by equation: u_{i,t} = -u_{0:i,t}' a_{i,t} + e^{h_{i,t}/2} eps_{i,t}
        for i in range(1, M):
            d_a = i
            D_a = np.zeros((T_eff, d_a, d_a), dtype=np.float64)
            E_a = np.zeros((T_eff - 1, d_a, d_a), dtype=np.float64)
            rhs_a = np.zeros((T_eff, d_a), dtype=np.float64)
            inv_qa = 1.0 / np.maximum(q_a_list[i - 1], 1e-12)
            for t in range(T_eff):
                wt = math.exp(-h[i, t])
                z_a = -U[t, :i]
                D_a[t] = wt * np.outer(z_a, z_a)
                rhs_a[t] = (wt * U[t, i]) * z_a
                if t < T_eff - 1:
                    D_a[t][np.diag_indices(d_a)] += 2.0 * inv_qa
                    E_a[t][np.diag_indices(d_a)] = -inv_qa
                else:
                    D_a[t][np.diag_indices(d_a)] += inv_qa
                if t == 0:
                    rhs_a[0] += inv_qa * a0_list[i - 1]
            _, _, draws_a = band_precision_sample_scipy(D_a, E_a, rhs_a, n_samples=1, rng=rng)
            a_list[i - 1] = draws_a[0]
            for j in range(d_a):
                S_j = (a_list[i - 1][0, j] - a0_list[i - 1][j]) ** 2 + float(
                    np.sum(np.diff(a_list[i - 1][:, j]) ** 2)
                )
                q_a_list[i - 1][j] = min(max(1.0 / rng.gamma(a_q + 0.5 * T_eff, b_q + 0.5 * S_j), 1e-10), 1.0)

        # Orthogonalized residuals u_tilde_t = A_t u_t
        U_orth = U.copy()
        for t in range(T_eff):
            for i in range(1, M):
                U_orth[t, i] += float(np.dot(a_list[i - 1][t], U[t, :i]))

        # 3. Del Negro & Primiceri (2015) SV step
        for i in range(M):
            h[i], h0[i], s2_eta[i] = _sv_omori_step(
                U_orth[:, i], h[i], h0[i], s2_eta[i], sv_mix_code, sv_mu_h0, sv_v_h0, sv_a_eta, sv_b_eta, sv_offset, rng
            )

        if it >= burn and (it - burn) % thin == 0:
            s = (it - burn) // thin
            beta_sum += beta
            h_sum += h
            h_sq += h * h
            beta_sq += beta * beta
            eta_draws[s] = s2_eta
            q_draws[s] = np.concatenate(
                [np.r_[q_beta[i * k0 : (i + 1) * k0], q_a_list[i - 1] if i else []] for i in range(M)]
            )
            for i, a in enumerate(a_list):
                a_sum[i] += a
                a_sq[i] += a * a
            for t in range(T_eff):
                ll_mat[s, t] = float(
                    np.sum(-HALF_LOG_2PI - 0.5 * (h[:, t] + (U_orth[t] ** 2) * np.exp(-h[:, t])))
                )
            for r_idx, t_r in enumerate(irf_dates):
                tr = int(t_r)
                A_t = np.eye(M, dtype=np.float64)
                for i in range(1, M):
                    A_t[i, :i] = a_list[i - 1][tr]
                P_t = solve_triangular(A_t, np.diag(np.exp(0.5 * h[:, tr])), lower=True, unit_diagonal=True)
                B_t = beta[tr].reshape(M, k0)
                B_rf = [B_t[:, 1 + l_idx * M : 1 + (l_idx + 1) * M] for l_idx in range(p)]
                irf_draws[s, r_idx, 0] = P_t
                for hor in range(1, irf_horizon + 1):
                    acc = np.zeros((M, M), dtype=np.float64)
                    for l_idx in range(1, min(p, hor) + 1):
                        acc += B_rf[l_idx - 1] @ irf_draws[s, r_idx, hor - l_idx]
                    irf_draws[s, r_idx, hor] = acc

    mx = np.max(ll_mat, axis=0)
    return {
        "beta_mean": beta_sum / n_draws,
        "beta0": beta0,
        "beta_var": np.maximum(beta_sq / n_draws - (beta_sum / n_draws) ** 2, 0),
        "a_mean": [x / n_draws for x in a_sum],
        "a_var": [np.maximum(x / n_draws - (y / n_draws) ** 2, 0) for x, y in zip(a_sq, a_sum)],
        "h_var": np.maximum(h_sq / n_draws - (h_sum / n_draws) ** 2, 0),
        "sigma2_eta_draws": eta_draws,
        "q_draws": q_draws,
        "h_mean": h_sum / n_draws,
        "loglik_draws": np.sum(ll_mat, axis=1),
        "pointwise_ll_mean": np.mean(ll_mat, axis=0),
        "pointwise_ll_var": np.var(ll_mat, axis=0),
        "pointwise_lppd": mx + np.log(np.mean(np.exp(ll_mat - mx), axis=0)),
        "irf_draws": irf_draws,
    }
