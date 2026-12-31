"""tvpvarsv-silicon: Apple Silicon ARM64+NEON Mach-O TVP-VAR-SV engine."""

from __future__ import annotations

from .data import load_panel
from .diagnostics import (
    chain_diagnostics,
    chan_eisenstat_marginal_likelihood,
    companion_spectral_radius,
    compute_dic_waic,
    compute_fevd_from_irfs,
    exact_kalman_log_marginal_likelihood,
    exact_precision_log_marginal_likelihood,
    integrated_sv_loglik,
    regression_diagnostic,
    summarize_irfs,
)
from .kernel_emitter import build_macho_binary
from .model import (
    TVPVARSV,
    TVPVARConfig,
    TVPVARResult,
    build_var_design,
    compare_models,
    simulate_tvpvar_sv,
)
from .native import (
    ensure_binary,
    inspect_macho,
    run_band_precision_native,
    run_sv_omori_native,
    run_tvpvar_fit_native,
)
from .reference import (
    Xoshiro256SS,
    band_precision_sample_scipy,
    sv_omori_smooth_scipy,
    tvpvar_fit_primiceri,
    tvpvar_fit_scipy,
)

__version__ = "0.1.0"

__all__ = [
    "TVPVARSV",
    "TVPVARConfig",
    "TVPVARResult",
    "Xoshiro256SS",
    "__version__",
    "band_precision_sample_scipy",
    "build_macho_binary",
    "build_var_design",
    "chain_diagnostics",
    "chan_eisenstat_marginal_likelihood",
    "companion_spectral_radius",
    "compare_models",
    "compute_dic_waic",
    "compute_fevd_from_irfs",
    "ensure_binary",
    "exact_kalman_log_marginal_likelihood",
    "exact_precision_log_marginal_likelihood",
    "inspect_macho",
    "integrated_sv_loglik",
    "load_panel",
    "regression_diagnostic",
    "run_band_precision_native",
    "run_sv_omori_native",
    "run_tvpvar_fit_native",
    "simulate_tvpvar_sv",
    "summarize_irfs",
    "sv_omori_smooth_scipy",
    "tvpvar_fit_primiceri",
    "tvpvar_fit_scipy",
]
