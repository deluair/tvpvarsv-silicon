"""Native bridge for building, inspecting, and invoking the standalone ARM64+NEON Mach-O kernel."""

from __future__ import annotations

import platform
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    OP_BAND_PRECISION_SAMPLE,
    OP_MATH_SELFTEST,
    OP_SV_OMORI_SMOOTH,
    OP_TVPVAR_FIT,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
)
from .kernel_emitter import build_macho_binary

DEFAULT_BINARY_PATH = Path(__file__).resolve().parent.parent / "build" / "tvpvarsv-silicon-arm64"


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def ensure_binary(binary_path: str | Path | None = None, rebuild: bool = False) -> Path:
    """Ensure the standalone ARM64+NEON Mach-O executable exists and is codesigned."""
    path = Path(binary_path) if binary_path is not None else DEFAULT_BINARY_PATH
    stale = (
        binary_path is None
        and path.exists()
        and any(
            (Path(__file__).parent / name).stat().st_mtime_ns > path.stat().st_mtime_ns
            for name in (
                "arm64_asm.py",
                "kernel_emitter.py",
                "kernel_math.py",
                "kernel_linalg.py",
                "constants.py",
                "macho.py",
            )
        )
    )
    if rebuild or stale or not path.exists():
        build_macho_binary(path, sign=is_apple_silicon())
    return path


def inspect_macho(binary_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect Mach-O headers, dylib deps, codesign status, and NEON SIMD instructions."""
    path = ensure_binary(binary_path)
    otool_h = subprocess.check_output(["otool", "-hv", str(path)], text=True)
    otool_l = subprocess.check_output(["otool", "-L", str(path)], text=True)
    dis = subprocess.check_output(["otool", "-tv", str(path)], text=True)
    cs = subprocess.run(["codesign", "--verify", "--strict", str(path)], check=False, capture_output=True, text=True)

    neon_counts: dict[str, int] = {}
    for mnem in ("fmla.2d", "fmls.2d", "fadd.2d", "fmul.2d", "ld1", "st1", "dup.2d", "faddp"):
        neon_counts[mnem] = sum(
            1
            for ln in dis.splitlines()
            if f"\t{mnem}\t" in ln or f"\t{mnem} " in ln or f"\t{mnem}." in ln
        )
    illegal = [ln for ln in dis.splitlines() if ".long" in ln or "\tudf" in ln]
    dylibs = [ln.strip().split()[0] for ln in otool_l.splitlines()[1:] if ln.strip()]

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "arch_arm64": "ARM64" in otool_h and "EXECUTE" in otool_h,
        "codesign_valid": cs.returncode == 0,
        "dylibs": dylibs,
        "neon_instructions": neon_counts,
        "illegal_instruction_count": len(illegal),
    }


def _invoke_kernel(payload: bytes, binary_path: str | Path | None = None) -> bytes:
    path = ensure_binary(binary_path)
    proc = subprocess.run([str(path)], check=False, input=payload, capture_output=True)
    if proc.returncode == 23:
        raise np.linalg.LinAlgError("Nonpositive Cholesky pivot in precision matrix")
    if proc.returncode != 0:
        raise RuntimeError(
            f"ARM64+NEON kernel exited with code {proc.returncode}: {proc.stderr.decode(errors='replace')}"
        )
    return proc.stdout


def _result(payload, binary_path, count):
    buf = _invoke_kernel(payload, binary_path)
    if len(buf) != 8 * count:
        raise RuntimeError(f"Expected {8 * count} output bytes, received {len(buf)}")
    out = np.frombuffer(buf, dtype="<f8")
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite kernel result")
    return out


def run_math_selftest_native(
    exp_in: np.ndarray,
    log_in: np.ndarray,
    n_rng: int,
    seed: int,
    gamma_shape: float = 2.5,
    gamma_rate: float = 1.5,
    gig_p: float = -0.5,
    gig_a: float = 1.0,
    gig_b: float = 4.0,
    binary_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    e_arr = np.ascontiguousarray(exp_in, dtype=np.float64)
    l_arr = np.ascontiguousarray(log_in, dtype=np.float64)
    payload = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_MATH_SELFTEST, 0)
        + struct.pack("<QQQQ", len(e_arr), len(l_arr), n_rng, seed)
        + e_arr.tobytes()
        + l_arr.tobytes()
        + struct.pack("<ddddd", gamma_shape, gamma_rate, gig_p, gig_a, gig_b)
    )
    out = _result(payload,binary_path,len(e_arr)+len(l_arr)+4*n_rng)
    n_e, n_l = len(e_arr), len(l_arr)
    off = 0
    exp_out = out[off : off + n_e].copy(); off += n_e
    log_out = out[off : off + n_l].copy(); off += n_l
    u_out = out[off : off + n_rng].copy(); off += n_rng
    z_out = out[off : off + n_rng].copy(); off += n_rng
    g_out = out[off : off + n_rng].copy(); off += n_rng
    gig_out = out[off : off + n_rng].copy()
    return {
        "exp": exp_out,
        "log": log_out,
        "uniform": u_out,
        "normal": z_out,
        "gamma": g_out,
        "gig": gig_out,
    }


def run_band_precision_native(
    D: np.ndarray,
    E: np.ndarray,
    b: np.ndarray,
    n_samples: int = 1,
    seed: int = 42,
    binary_path: str | Path | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run O(T d^3) Chan-Eisenstat band-Cholesky precision sampler on the ARM64+NEON kernel."""
    D_c = np.ascontiguousarray(D, dtype=np.float64)
    E_c = np.ascontiguousarray(E, dtype=np.float64)
    b_c = np.ascontiguousarray(b, dtype=np.float64)
    T, d, _ = D_c.shape
    if (
        T < 1
        or d < 1
        or D_c.shape != (T, d, d)
        or E_c.shape != (T - 1, d, d)
        or b_c.shape != (T, d)
        or n_samples < 0
        or not all(np.isfinite(x).all() for x in (D_c, E_c, b_c))
        or not np.allclose(D_c, D_c.transpose(0, 2, 1), rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("Invalid precision blocks, symmetry or RHS")
    payload = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_BAND_PRECISION_SAMPLE, 0)
        + struct.pack("<QQQQ", T, d, n_samples, seed)
        + D_c.tobytes()
        + E_c.tobytes()
        + b_c.tobytes()
    )
    out = _result(payload,binary_path,1+T*d*(1+n_samples))
    log_det_K = float(out[0])
    Td = T * d
    mean = out[1 : 1 + Td].reshape(T, d).copy()
    samples = out[1 + Td : 1 + (1 + n_samples) * Td].reshape(n_samples, T, d).copy()
    return log_det_K, mean, samples


def run_sv_omori_native(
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
    binary_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Run O(T) Omori (10-comp) or KSC (7-comp) SV smoother on the ARM64+NEON kernel."""
    u_c = np.ascontiguousarray(u, dtype=np.float64)
    if (
        u_c.ndim != 1
        or not u_c.size
        or not np.isfinite(u_c).all()
        or mix_type not in (0, 1)
        or n_draws < 1
        or burn < 0
        or not np.isfinite([mu_h0, V_h0, a_eta, b_eta, offset]).all()
        or min(V_h0, a_eta, b_eta, offset) <= 0
    ):
        raise ValueError("Invalid SV observations or sampling parameters")
    T = len(u_c)
    payload = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_SV_OMORI_SMOOTH, 0)
        + struct.pack("<QQQQQ", T, n_draws, burn, mix_type, seed)
        + struct.pack("<ddddd", mu_h0, V_h0, a_eta, b_eta, offset)
        + u_c.tobytes()
    )
    out = _result(payload,binary_path,2*T+3*n_draws)
    off = 0
    h_mean = out[off : off + T].copy(); off += T
    h_var = out[off : off + T].copy(); off += T
    sigma2_eta = out[off : off + n_draws].copy(); off += n_draws
    h0_draws = out[off : off + n_draws].copy(); off += n_draws
    loglik_draws = out[off : off + n_draws].copy()
    return {
        "h_mean": h_mean,
        "h_var": h_var,
        "sigma2_eta_draws": sigma2_eta,
        "h0_draws": h0_draws,
        "loglik_draws": loglik_draws,
    }


def run_tvpvar_fit_native(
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
    binary_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Execute full TVP-VAR-SV Gibbs chain natively on the ARM64+NEON Mach-O kernel."""
    Y_c = np.ascontiguousarray(Y_obs, dtype=np.float64)
    X_c = np.ascontiguousarray(X_lags, dtype=np.float64)
    mu0_c = np.ascontiguousarray(mu0_flat, dtype=np.float64)
    dates_c = np.asarray(irf_dates)
    if dates_c.ndim != 1 or (
        dates_c.size
        and (dates_c.dtype.kind not in "iu" or (dates_c < 0).any() or (dates_c >= len(Y_c)).any())
    ):
        raise ValueError("Invalid IRF date indices")
    dates_c = np.ascontiguousarray(dates_c, dtype=np.uint64)
    T_eff, M = Y_c.shape
    k0 = 1 + M * p
    D_tot = M * k0 + (M * (M - 1)) // 2
    n_irf = len(dates_c)
    if (
        min(T_eff, M, p, n_draws, thin) < 1
        or min(burn, irf_horizon) < 0
        or shrinkage_code not in range(4)
        or sv_mix_code not in range(2)
        or X_c.shape != (T_eff, k0)
        or mu0_c.shape != (D_tot,)
        or len(hyper) != 16
        or not all(np.isfinite(x).all() for x in (Y_c, X_c, mu0_c, hyper))
        or any(v <= 0 for i, v in enumerate(hyper) if i != 13)
    ):
        raise ValueError("Invalid fit dimensions, data or hyperparameters")

    payload = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_TVPVAR_FIT, 0)
        + struct.pack(
            "<11Q",
            T_eff, M, p, n_draws, burn, thin,
            shrinkage_code, sv_mix_code, irf_horizon, n_irf, seed,
        )
        + struct.pack("<16d", *hyper)
        + dates_c.tobytes()
        + Y_c.tobytes()
        + X_c.tobytes()
        + mu0_c.tobytes()
    )
    out = _result(
        payload,
        binary_path,
        2 * T_eff * D_tot
        + (3 + n_draws) * D_tot
        + 2 * M * T_eff
        + n_draws * (M + 1)
        + 3 * T_eff
        + n_draws * n_irf * (irf_horizon + 1) * M * M,
    )

    off = 0
    n_th = T_eff * D_tot
    theta_mean_flat = out[off : off + n_th].copy(); off += n_th
    theta_var_flat = out[off : off + n_th].copy(); off += n_th
    theta0_mean = out[off : off + D_tot].copy(); off += D_tot
    q_mean = out[off : off + D_tot].copy(); off += D_tot
    q_draws = out[off : off + n_draws * D_tot].reshape(n_draws, D_tot).copy(); off += n_draws * D_tot
    gamma_mean = out[off : off + D_tot].copy(); off += D_tot
    h_mean = out[off : off + M * T_eff].reshape(M, T_eff).copy(); off += M * T_eff
    h_var = out[off : off + M * T_eff].reshape(M, T_eff).copy(); off += M * T_eff
    sigma2_eta_draws = out[off : off + n_draws * M].reshape(n_draws, M).copy(); off += n_draws * M
    loglik_draws = out[off : off + n_draws].copy(); off += n_draws
    pw_ll_mean = out[off : off + T_eff].copy(); off += T_eff
    pw_ll_var = out[off : off + T_eff].copy(); off += T_eff
    pw_lppd = out[off : off + T_eff].copy(); off += T_eff
    n_irf_vals = n_draws * n_irf * (irf_horizon + 1) * M * M
    if n_irf > 0:
        irf_draws = out[off : off + n_irf_vals].reshape(
            n_draws, n_irf, irf_horizon + 1, M, M
        ).copy()
    else:
        irf_draws = np.empty((n_draws, 0, irf_horizon + 1, M, M), dtype=np.float64)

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
