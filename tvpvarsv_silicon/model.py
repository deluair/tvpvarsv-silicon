"""High-level TVP-VAR-SV estimator, model comparison, and synthetic macro DGP generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    SHRINKAGE_NAME_TO_CODE,
    SV_MIX_NAME_TO_CODE,
    SV_OFFSET,
)
from .data import load_panel
from .diagnostics import (
    chan_eisenstat_marginal_likelihood,
    companion_spectral_radius,
    compute_dic_waic,
    compute_fevd_from_irfs,
    integrated_sv_loglik,
    summarize_irfs,
)
from .native import is_apple_silicon, run_tvpvar_fit_native
from .reference import tvpvar_fit_primiceri, tvpvar_fit_scipy


@dataclass
class TVPVARConfig:
    """Configuration for TVP-VAR-SV estimation."""

    lags: int = 2
    n_draws: int = 500
    burn: int = 250
    thin: int = 1
    shrinkage: str | None = None  # "ig" | "horseshoe" | "triple_gamma" | "ssvs"
    sv_mix: str = "omori10"       # "omori10" | "ksc7"
    parameterization: str = "triangular"  # "triangular" (Chan-Eisenstat/shrinkTVPVAR) | "primiceri"
    irf_horizon: int = 16
    irf_dates: list[int] | None = None
    seed: int = 42
    backend: str = "auto"         # "auto" | "arm64" | "scipy"
    binary_path: str | Path | None = None
    # Hyperparameters
    v0_prior: float = 4.0
    a_q: float = 3.0
    b_q: float = 0.01
    tg_a: float = 0.5
    tg_c: float = 0.5
    tg_d1: float = 1.0
    tg_d2: float = 1.0
    ssvs_tau0: float = 0.005
    ssvs_tau1: float = 0.25
    ssvs_a_pi: float = 1.0
    ssvs_b_pi: float = 1.0
    sv_a_eta: float = 3.0
    sv_b_eta: float = 0.05
    sv_mu_h0: float = -1.0
    sv_v_h0: float = 4.0
    sv_offset: float = SV_OFFSET
    n_is: int = 64

    def __post_init__(self):
        if self.shrinkage is None:
            self.shrinkage = "ig" if self.parameterization == "primiceri" else "horseshoe"

    def validate(self):
        if self.parameterization not in {"primiceri", "triangular"} or self.backend not in {
            "auto",
            "arm64",
            "scipy",
        }:
            raise ValueError("Unsupported parameterization or backend")
        if self.parameterization == "primiceri" and self.shrinkage != "ig":
            raise ValueError("Primiceri currently supports diagonal IG innovations only")
        for key, minimum in (
            ("lags", 1),
            ("n_draws", 2),
            ("burn", 0),
            ("thin", 1),
            ("irf_horizon", 0),
            ("seed", 0),
            ("n_is", 2),
        ):
            value = getattr(self, key)
            if not isinstance(value, (int, np.integer)) or value < minimum or value >= 2**64:
                raise ValueError(f"Invalid {key}, expected an integer >= {minimum} fitting uint64")
        h = self.hyper_tuple()
        if not np.isfinite(h).all() or any(x <= 0 for i, x in enumerate(h) if i != 13):
            raise ValueError("Hyperparameters must be finite and scales and shapes positive")
        if self.shrinkage == "ssvs" and self.ssvs_tau0 >= self.ssvs_tau1:
            raise ValueError("SSVS requires tau0 < tau1")

    def hyper_tuple(self) -> tuple[float, ...]:
        return (
            self.v0_prior, self.a_q, self.b_q,
            self.tg_a, self.tg_c, self.tg_d1, self.tg_d2,
            self.ssvs_tau0, self.ssvs_tau1, self.ssvs_a_pi, self.ssvs_b_pi,
            self.sv_a_eta, self.sv_b_eta, self.sv_mu_h0, self.sv_v_h0, self.sv_offset,
        )


@dataclass
class TVPVARResult:
    """Posterior summaries, time-varying IRFs/FEVDs, and model comparison metrics."""

    backend: str
    config: TVPVARConfig
    T_eff: int
    M: int
    p: int
    irf_dates: np.ndarray
    theta_mean: list[np.ndarray]  # per equation i: (T_eff, d_i)
    theta_std: list[np.ndarray]   # per equation i: (T_eff, d_i)
    theta0_mean: np.ndarray
    q_mean: np.ndarray
    q_draws: np.ndarray
    gamma_mean: np.ndarray
    h_mean: np.ndarray            # (M, T_eff)
    h_std: np.ndarray             # (M, T_eff)
    sigma2_eta_draws: np.ndarray  # (n_draws, M)
    loglik_draws: np.ndarray
    irf_draws: np.ndarray         # (n_draws, n_irf_dates, H+1, M, M)
    irf_summary: dict[str, np.ndarray]
    fevd_summary: dict[str, np.ndarray]
    model_criteria: dict[str, float]
    marginal_likelihood: dict[str, float] = field(default_factory=dict)
    raw: dict[str, np.ndarray] = field(default_factory=dict)

    def reduced_form_at(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Recover posterior-mean reduced-form (c_t, B_rf_t[p,M,M], A_t, Sigma_t) at date t."""
        M, p = self.M, self.p
        k0 = 1 + M * p
        A = np.eye(M, dtype=np.float64)
        c_s = np.zeros(M, dtype=np.float64)
        B_s = np.zeros((p, M, M), dtype=np.float64)
        for i in range(M):
            th = self.theta_mean[i][t]
            c_s[i] = th[0]
            for l_idx in range(p):
                B_s[l_idx, i, :] = th[1 + l_idx * M : 1 + (l_idx + 1) * M]
            for j in range(i):
                A[i, j] = th[k0 + j]
        if self.config.parameterization == "primiceri":
            return c_s, B_s, A, np.diag(np.exp(0.5 * self.h_mean[:, t]))
        A_inv = np.linalg.inv(A)
        c_rf = A_inv @ c_s
        B_rf = np.array([A_inv @ B_s[l_idx] for l_idx in range(p)], dtype=np.float64)
        Sigma = np.diag(np.exp(0.5 * self.h_mean[:, t]))
        return c_rf, B_rf, A, Sigma

    def spectral_radii(self) -> np.ndarray:
        """Posterior-mean VAR companion spectral radius at every date t = 0..T_eff-1."""
        return np.array(
            [companion_spectral_radius(self.reduced_form_at(t)[1]) for t in range(self.T_eff)],
            dtype=np.float64,
        )


def build_var_design(Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct VAR(p) design matrices (Y_obs, X_lags) and OLS prior mean mu0_flat."""
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"Expected 2D array (T, M), got shape {Y.shape}")
    T, M = Y.shape
    if not isinstance(p, (int, np.integer)) or p < 1 or not M or not np.isfinite(Y).all():
        raise ValueError("Expected positive lag order and nonempty finite series")
    if T <= p + 2:
        raise ValueError(f"Series too short (T={T}) for lags p={p}")
    T_eff = T - p
    Y_obs = np.ascontiguousarray(Y[p:, :], dtype=np.float64)
    cols = [np.ones((T_eff, 1), dtype=np.float64)]
    for lag in range(1, p + 1):
        cols.append(Y[p - lag : T - lag, :])
    X_lags = np.ascontiguousarray(np.hstack(cols), dtype=np.float64)

    # Ridge-stabilized OLS initialization for triangular equations
    mu0_parts = []
    for eq in range(M):
        X_i = X_lags if eq == 0 else np.hstack([X_lags, -Y_obs[:, :eq]])
        d_i = X_i.shape[1]
        # SVD on the augmented system preserves the 0.01 ridge without
        # squaring the condition number of a collinear lag design.
        design = np.vstack((X_i, 0.1 * np.eye(d_i)))
        response = np.r_[Y_obs[:, eq], np.zeros(d_i)]
        mu0_parts.append(np.linalg.lstsq(design, response, rcond=None)[0])
    mu0_flat = np.concatenate(mu0_parts).astype(np.float64)
    return Y_obs, X_lags, mu0_flat


class TVPVARSV:
    """Time-Varying Parameter VAR with Stochastic Volatility and Hierarchical Shrinkage."""

    def __init__(self, config: TVPVARConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            config = TVPVARConfig(**kwargs)
        elif kwargs:
            raise ValueError("Provide either config or keyword arguments, not both.")
        self.config = config

    def fit_file(self, path, *, columns=None, missing="raise", transform="levels", compute_ml=True):
        return self.fit(load_panel(path, columns, missing, transform), compute_ml=compute_ml)

    def fit(self, Y: np.ndarray, compute_ml: bool = True) -> TVPVARResult:
        cfg = self.config
        cfg.validate()
        if cfg.shrinkage not in SHRINKAGE_NAME_TO_CODE:
            raise ValueError(f"Unknown shrinkage: {cfg.shrinkage}")
        if cfg.sv_mix not in SV_MIX_NAME_TO_CODE:
            raise ValueError(f"Unknown sv_mix: {cfg.sv_mix}")

        Y_obs, X_lags, mu0_flat = build_var_design(Y, cfg.lags)
        T_eff, M = Y_obs.shape
        p = cfg.lags
        k0 = 1 + M * p

        if cfg.irf_dates is None:
            irf_dates = np.array(
                sorted({max(0, T_eff // 4), T_eff // 2, min(T_eff - 1, (3 * T_eff) // 4)}),
                dtype=np.uint64,
            )
        else:
            dates = np.asarray(cfg.irf_dates)
            if (
                dates.ndim != 1
                or not dates.size
                or dates.dtype.kind not in "iu"
                or np.any(dates < 0)
                or np.any(dates >= T_eff)
            ):
                raise ValueError("IRF dates must be integer indices within the effective sample")
            irf_dates = dates.astype(np.uint64)

        backend = cfg.backend
        if backend == "auto":
            backend = "arm64" if is_apple_silicon() else "scipy"

        if cfg.parameterization == "primiceri":
            raw = tvpvar_fit_primiceri(
                Y_obs,
                X_lags,
                p=p,
                n_draws=cfg.n_draws,
                burn=cfg.burn,
                thin=cfg.thin,
                sv_mix_code=SV_MIX_NAME_TO_CODE[cfg.sv_mix],
                irf_horizon=cfg.irf_horizon,
                irf_dates=irf_dates,
                seed=cfg.seed,
                use_native_band=(backend == "arm64"),
                binary_path=cfg.binary_path,
                a_q=cfg.a_q,
                b_q=cfg.b_q,
                sv_mu_h0=cfg.sv_mu_h0,
                sv_v_h0=cfg.sv_v_h0,
                sv_a_eta=cfg.sv_a_eta,
                sv_b_eta=cfg.sv_b_eta,
                sv_offset=cfg.sv_offset,
            )
            # Compute plug-in log-likelihood at posterior mean for DIC
            beta_m = raw["beta_mean"]
            means, stds, initial = [], [], []
            for i in range(M):
                sl = slice(i * k0, (i + 1) * k0)
                mean = beta_m[:, sl]
                var = raw["beta_var"][:, sl]
                if i:
                    mean = np.column_stack((mean, raw["a_mean"][i - 1]))
                    var = np.column_stack((var, raw["a_var"][i - 1]))
                means.append(mean)
                stds.append(np.sqrt(var))
                initial.extend([raw["beta0"][sl], np.zeros(i)])
            h_m = raw["h_mean"]
            ll_hat = 0.0
            for t in range(T_eff):
                B_t = beta_m[t].reshape(M, k0)
                u_t = Y_obs[t] - B_t @ X_lags[t]
                for i in range(M - 1, 0, -1):
                    u_t[i] += means[i][t, k0:] @ u_t[:i]
                ll_hat += float(np.sum(-0.5 * np.log(2.0 * np.pi) - 0.5 * (h_m[:, t] + (u_t ** 2) * np.exp(-h_m[:, t]))))
            criteria = compute_dic_waic(
                raw["loglik_draws"], ll_hat, raw["pointwise_ll_var"], raw["pointwise_lppd"]
            )
            return TVPVARResult(
                backend=f"{backend}-primiceri",
                config=cfg,
                T_eff=T_eff,
                M=M,
                p=p,
                irf_dates=irf_dates,
                theta_mean=means,
                theta_std=stds,
                theta0_mean=np.concatenate(initial),
                q_mean=raw["q_draws"].mean(axis=0),
                q_draws=raw["q_draws"],
                gamma_mean=np.empty(0),
                h_mean=h_m,
                h_std=np.sqrt(raw["h_var"]),
                sigma2_eta_draws=raw["sigma2_eta_draws"],
                loglik_draws=raw["loglik_draws"],
                irf_draws=raw["irf_draws"],
                irf_summary=summarize_irfs(raw["irf_draws"]),
                fevd_summary=compute_fevd_from_irfs(raw["irf_draws"]),
                model_criteria=criteria,
                raw=raw,
            )

        shrink_code = SHRINKAGE_NAME_TO_CODE[cfg.shrinkage]
        sv_code = SV_MIX_NAME_TO_CODE[cfg.sv_mix]
        hyper = cfg.hyper_tuple()

        if backend == "arm64":
            raw = run_tvpvar_fit_native(
                Y_obs, X_lags, mu0_flat, p, cfg.n_draws, cfg.burn, cfg.thin,
                shrink_code, sv_code, cfg.irf_horizon, irf_dates, hyper, cfg.seed,
                binary_path=cfg.binary_path,
            )
        elif backend == "scipy":
            raw = tvpvar_fit_scipy(
                Y_obs, X_lags, mu0_flat, p, cfg.n_draws, cfg.burn, cfg.thin,
                shrink_code, sv_code, cfg.irf_horizon, irf_dates, hyper, cfg.seed,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        if any(not np.isfinite(x).all() for x in raw.values()):
            raise FloatingPointError("Nonfinite posterior output. Check scale and conditioning")
        # Unpack per-equation theta_mean and theta_std
        theta_mean_list: list[np.ndarray] = []
        theta_std_list: list[np.ndarray] = []
        off = 0
        for eq in range(M):
            d_i = k0 + eq
            cnt = T_eff * d_i
            theta_mean_list.append(raw["theta_mean_flat"][off : off + cnt].reshape(T_eff, d_i))
            theta_std_list.append(np.sqrt(raw["theta_var_flat"][off : off + cnt]).reshape(T_eff, d_i))
            off += cnt

        # Compute plug-in log-likelihood at posterior mean (theta_mean, h_mean) for DIC
        ll_hat = 0.0
        int_ll = 0.0
        for eq in range(M):
            X_i = X_lags if eq == 0 else np.hstack([X_lags, -Y_obs[:, :eq]])
            u_hat = Y_obs[:, eq] - np.sum(X_i * theta_mean_list[eq], axis=1)
            h_m = raw["h_mean"][eq]
            ll_hat += float(
                np.sum(-0.5 * np.log(2.0 * np.pi) - 0.5 * (h_m + (u_hat * u_hat) * np.exp(-h_m)))
            )
            int_ll += integrated_sv_loglik(
                u_hat,
                float(np.mean(raw["sigma2_eta_draws"][:, eq])),
                mu_h0=cfg.sv_mu_h0,
                V_h0=cfg.sv_v_h0,
                n_is=cfg.n_is,
                seed=cfg.seed + eq,
            )

        criteria = compute_dic_waic(
            raw["loglik_draws"], ll_hat, raw["pointwise_ll_var"], raw["pointwise_lppd"]
        )
        criteria["integrated_loglik_at_mean"] = int_ll

        ml_info: dict[str, float] = {}
        if compute_ml:
            ml_info = chan_eisenstat_marginal_likelihood(
                Y_obs,
                X_lags,
                mu0_flat,
                raw["q_draws"],
                raw["h_mean"],
                raw["sigma2_eta_draws"],
                p=p,
                v0_prior=cfg.v0_prior,
                shrinkage=cfg.shrinkage,
                a_q=cfg.a_q,
                b_q=cfg.b_q,
                tg_a=cfg.tg_a,
                tg_c=cfg.tg_c,
                tg_d1=cfg.tg_d1,
                tg_d2=cfg.tg_d2,
                ssvs_a_pi=cfg.ssvs_a_pi,
                ssvs_b_pi=cfg.ssvs_b_pi,
                ssvs_tau0=cfg.ssvs_tau0,
                ssvs_tau1=cfg.ssvs_tau1,
                sv_a_eta=cfg.sv_a_eta,
                sv_b_eta=cfg.sv_b_eta,
                sv_mu_h0=cfg.sv_mu_h0,
                sv_v_h0=cfg.sv_v_h0,
                n_is=cfg.n_is,
                seed=cfg.seed,
            )

        irf_draws = raw["irf_draws"]
        return TVPVARResult(
            backend=backend,
            config=cfg,
            T_eff=T_eff,
            M=M,
            p=p,
            irf_dates=irf_dates,
            theta_mean=theta_mean_list,
            theta_std=theta_std_list,
            theta0_mean=raw["theta0_mean"],
            q_mean=raw["q_mean"],
            q_draws=raw["q_draws"],
            gamma_mean=raw["gamma_mean"],
            h_mean=raw["h_mean"],
            h_std=np.sqrt(raw["h_var"]),
            sigma2_eta_draws=raw["sigma2_eta_draws"],
            loglik_draws=raw["loglik_draws"],
            irf_draws=irf_draws,
            irf_summary=summarize_irfs(irf_draws),
            fevd_summary=compute_fevd_from_irfs(irf_draws),
            model_criteria=criteria,
            marginal_likelihood=ml_info,
            raw=raw,
        )


def compare_models(
    Y: np.ndarray,
    specs: dict[str, TVPVARConfig],
) -> list[dict[str, Any]]:
    """Fit multiple TVP-VAR-SV specifications and compare by DIC, WAIC, and log marginal likelihood."""
    if not specs:
        return []
    start = max(cfg.lags for cfg in specs.values())
    rows = []
    for name, cfg in specs.items():
        res = TVPVARSV(cfg).fit(Y[start-cfg.lags:], compute_ml=True)
        rows.append(
            {
                "model": name,
                "parameterization": cfg.parameterization,
                "T_eff": res.T_eff,
                "shrinkage": cfg.shrinkage,
                "lags": cfg.lags,
                "dic": res.model_criteria["dic"],
                "waic": res.model_criteria["waic"],
                "lppd": res.model_criteria["lppd"],
                "integrated_loglik": res.model_criteria.get("integrated_loglik_at_mean"),
                "joint_log_ml": res.marginal_likelihood.get("joint_log_ml"),
                "joint_log_ml_se": res.marginal_likelihood.get("joint_log_ml_se"),
                "joint_min_weight_ess": res.marginal_likelihood.get("joint_min_weight_ess"),
                "log_ml": res.marginal_likelihood.get("log_ml"),
                "min_weight_ess": res.marginal_likelihood.get("min_weight_ess"),
                "log_ml_se": res.marginal_likelihood.get("log_ml_se"),
            }
        )
    rows.sort(key=lambda r: r["waic"])
    return rows


def simulate_tvpvar_sv(
    T: int = 160,
    M: int = 3,
    p: int = 1,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    """Simulate a realistic macro TVP-VAR-SV dataset (inflation, unemployment, policy rate)
    featuring drifting monetary transmission, sparse constant zero lags, and a volatility regime jump.
    """
    rng = np.random.default_rng(seed)
    Y = np.zeros((T, M), dtype=np.float64)
    h_true = np.zeros((M, T), dtype=np.float64)
    b_drift = np.linspace(0.75, 0.25, T)
    a_drift = np.linspace(-0.15, -0.55, T)

    for t in range(T):
        # Volatility regime jump in the middle (crisis episode)
        crisis = 1.8 if (T // 3 <= t <= (2 * T) // 3) else 0.0
        h_true[0, t] = -2.2 + crisis
        if M >= 2:
            h_true[1, t] = -2.5 + 0.7 * crisis
        if M >= 3:
            h_true[2, t] = -2.0 + 1.2 * crisis
        for m in range(3, M):
            h_true[m, t] = -2.0 + 0.5 * crisis

    for t in range(p, T):
        B1 = np.zeros((M, M), dtype=np.float64)
        B1[0, 0] = b_drift[t]          # genuinely drifting own-persistence
        for m in range(1, M):
            B1[m, m] = 0.55            # constant persistence
        if M >= 3:
            B1[0, 2] = -0.20           # constant monetary policy transmission
        A_t = np.eye(M, dtype=np.float64)
        if M >= 2:
            A_t[1, 0] = a_drift[t]     # drifting contemporaneous response
        eps = rng.standard_normal(M) * np.exp(0.5 * h_true[:, t])
        rhs = B1 @ Y[t - 1]
        Y[t] = np.linalg.solve(A_t, rhs + eps)

    return {
        "Y": Y,
        "h_true": h_true,
        "b_drift": b_drift,
        "a_drift": a_drift,
    }
