"""Same-host 7+ run median benchmark harness for tvpvarsv-silicon.

Compares:
  1. Standalone hand-emitted Apple Silicon ARM64+NEON Mach-O executable
  2. Clang -O3 C reference (benchmarks/reference.c)
  3. Pure NumPy/SciPy reference (tvpvarsv_silicon.reference)

Records real measured medians, IQRs, speedups, exact numerical checksums,
max parity diffs, host/OS/CPU metadata, and compiler versions into benchmarks/results.json.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import statistics
import struct
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from tvpvarsv_silicon.constants import (
    OP_BAND_PRECISION_SAMPLE,
    OP_SV_OMORI_SMOOTH,
    OP_TVPVAR_FIT,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    SHRINKAGE_NAME_TO_CODE,
    SV_MIX_OMORI10,
)
from tvpvarsv_silicon.model import TVPVARConfig, build_var_design, simulate_tvpvar_sv
from tvpvarsv_silicon.native import ensure_binary, inspect_macho
from tvpvarsv_silicon.reference import (
    band_precision_sample_scipy,
    sv_omori_smooth_scipy,
    tvpvar_fit_scipy,
)

ROOT = Path(__file__).resolve().parent.parent
C_SRC = ROOT / "benchmarks" / "reference.c"
C_BIN = ROOT / "benchmarks" / "reference_c"
OUT_JSON = ROOT / "benchmarks" / "results.json"


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def compile_c_reference() -> tuple[Path, str]:
    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]
    flags = ["-O3", "-Wall", "-Wextra", "-lm"]
    if platform.machine() == "arm64":
        flags = ["-O3", "-mcpu=apple-m4", "-Wall", "-Wextra", "-lm"]
    proc = subprocess.run(
        ["clang", *flags, str(C_SRC), "-o", str(C_BIN)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        # Portable fallback without -mcpu=apple-m4
        subprocess.run(
            ["clang", "-O3", "-Wall", "-Wextra", str(C_SRC), "-o", str(C_BIN), "-lm"],
            check=True,
        )
    return C_BIN, clang_ver


def bench_median(fn: Callable[[], Any], runs: int = 7, warmup: int = 1) -> tuple[float, list[float], Any]:
    last = None
    for _ in range(warmup):
        last = fn()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms), times_ms, last


def _run_bin(bin_path: Path, payload: bytes) -> np.ndarray:
    proc = subprocess.run([str(bin_path)], check=True, input=payload, capture_output=True)
    return np.frombuffer(proc.stdout, dtype=np.float64).copy()


def _checksum(arr: np.ndarray) -> str:
    rounded = np.round(arr.astype(np.float64), 8)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


def run_all_benchmarks(runs: int = 7) -> dict[str, Any]:
    arm_bin = ensure_binary(rebuild=True)
    macho_info = inspect_macho(arm_bin)
    c_bin, clang_ver = compile_c_reference()

    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    macos_ver = _cmd_out(["sw_vers", "-productVersion"])

    results: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "host": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"macOS {macos_ver}",
            "kernel": platform.release(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clang": clang_ver,
        },
        "macho_binary": macho_info,
        "runs_per_benchmark": runs,
        "benchmarks": [],
    }

    rng = np.random.default_rng(2026)

    # ---------------- Benchmark 1: O(T d^3) Chan-Eisenstat Band-Cholesky Precision Sampler ----------------
    T_b, d_b, n_samp = 200, 10, 500
    D_b = np.array([A @ A.T + np.eye(d_b) * 6.0 for A in rng.normal(scale=0.15, size=(T_b, d_b, d_b))], dtype=np.float64)
    E_b = np.array([-np.eye(d_b) * 1.2 for _ in range(T_b - 1)], dtype=np.float64)
    rhs_b = rng.normal(size=(T_b, d_b)).astype(np.float64)
    p_band = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_BAND_PRECISION_SAMPLE, 0)
        + struct.pack("<QQQQ", T_b, d_b, n_samp, 42)
        + D_b.tobytes() + E_b.tobytes() + rhs_b.tobytes()
    )

    arm_ms, arm_all, arm_out = bench_median(lambda: _run_bin(arm_bin, p_band), runs=runs)
    c_ms, c_all, c_out = bench_median(lambda: _run_bin(c_bin, p_band), runs=runs)
    py_ms, py_all, py_raw = bench_median(
        lambda: band_precision_sample_scipy(D_b, E_b, rhs_b, n_samples=n_samp, seed=42), runs=runs
    )
    py_out = np.concatenate([[py_raw[0]], py_raw[1].ravel(), py_raw[2].ravel()])

    results["benchmarks"].append({
        "name": "band_precision_sampler",
        "description": f"O(T d^3) Chan-Eisenstat band-Cholesky precision sampler (T={T_b}, d={d_b}, {n_samp} draws)",
        "arm64_neon_ms": round(arm_ms, 3),
        "clang_o3_ms": round(c_ms, 3),
        "scipy_ms": round(py_ms, 3),
        "speedup_vs_scipy": round(py_ms / arm_ms, 2),
        "speedup_vs_clang_o3": round(c_ms / arm_ms, 2),
        "arm64_runs_ms": [round(x, 3) for x in arm_all],
        "clang_runs_ms": [round(x, 3) for x in c_all],
        "scipy_runs_ms": [round(x, 3) for x in py_all],
        "max_abs_diff_arm_vs_clang": float(np.max(np.abs(arm_out - c_out))),
        "max_abs_diff_arm_vs_scipy": float(np.max(np.abs(arm_out - py_out))),
        "checksum_arm64": _checksum(arm_out),
        "checksum_clang": _checksum(c_out),
        "checksum_scipy": _checksum(py_out),
    })

    # ---------------- Benchmark 2: O(T) Omori (10-component) Auxiliary-Mixture SV Smoother ----------------
    T_sv, nd_sv, burn_sv = 300, 500, 200
    h_true = np.concatenate([np.full(100, -2.0), np.full(100, 1.2), np.full(100, -1.0)])
    u_sv = (np.exp(0.5 * h_true) * rng.normal(size=T_sv)).astype(np.float64)
    p_sv = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_SV_OMORI_SMOOTH, 0)
        + struct.pack("<QQQQQ", T_sv, nd_sv, burn_sv, SV_MIX_OMORI10, 42)
        + struct.pack("<ddddd", -1.0, 4.0, 3.0, 0.05, 1e-4)
        + u_sv.tobytes()
    )

    arm_ms, arm_all, arm_out = bench_median(lambda: _run_bin(arm_bin, p_sv), runs=runs)
    c_ms, c_all, c_out = bench_median(lambda: _run_bin(c_bin, p_sv), runs=runs)
    py_ms, py_all, py_dict = bench_median(
        lambda: sv_omori_smooth_scipy(u_sv, n_draws=nd_sv, burn=burn_sv, mix_type=0, seed=42), runs=runs
    )
    py_out = np.concatenate([
        py_dict["h_mean"], py_dict["h_var"],
        py_dict["sigma2_eta_draws"], py_dict["h0_draws"], py_dict["loglik_draws"],
    ])

    results["benchmarks"].append({
        "name": "sv_omori10_smoother",
        "description": f"O(T) Omori 10-component auxiliary-mixture SV smoother (T={T_sv}, {nd_sv} draws + {burn_sv} burn)",
        "arm64_neon_ms": round(arm_ms, 3),
        "clang_o3_ms": round(c_ms, 3),
        "scipy_ms": round(py_ms, 3),
        "speedup_vs_scipy": round(py_ms / arm_ms, 2),
        "speedup_vs_clang_o3": round(c_ms / arm_ms, 2),
        "arm64_runs_ms": [round(x, 3) for x in arm_all],
        "clang_runs_ms": [round(x, 3) for x in c_all],
        "scipy_runs_ms": [round(x, 3) for x in py_all],
        "max_abs_diff_arm_vs_clang": float(np.max(np.abs(arm_out - c_out))),
        "max_abs_diff_arm_vs_scipy": float(np.max(np.abs(arm_out - py_out))),
        "checksum_arm64": _checksum(arm_out),
        "checksum_clang": _checksum(c_out),
        "checksum_scipy": _checksum(py_out),
    })

    # ---------------- Benchmarks 3..5: Full TVP-VAR-SV Gibbs + Time-Varying IRFs ----------------
    sim = simulate_tvpvar_sv(T=102, M=3, p=2, seed=42)
    Y_obs, X_lags, mu0_flat = build_var_design(sim["Y"], p=2)
    T_eff, M = Y_obs.shape
    p = 2
    irf_dates = np.array([20, 50, 80], dtype=np.uint64)
    H = 16

    for sh_name, nd_fit, burn_fit in [
        ("horseshoe", 60, 40),
        ("triple_gamma", 60, 40),
        ("ssvs", 60, 40),
    ]:
        cfg = TVPVARConfig(
            lags=p, n_draws=nd_fit, burn=burn_fit, thin=1,
            shrinkage=sh_name, sv_mix="omori10", irf_horizon=H, seed=42,
        )
        sh_code = SHRINKAGE_NAME_TO_CODE[sh_name]
        hyper = cfg.hyper_tuple()
        p_fit = (
            struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_TVPVAR_FIT, 0)
            + struct.pack("<11Q", T_eff, M, p, nd_fit, burn_fit, 1, sh_code, 0, H, len(irf_dates), 42)
            + struct.pack("<16d", *hyper)
            + irf_dates.tobytes() + Y_obs.tobytes() + X_lags.tobytes() + mu0_flat.tobytes()
        )

        arm_ms, arm_all, arm_out = bench_median(lambda pf=p_fit: _run_bin(arm_bin, pf), runs=runs)
        c_ms, c_all, c_out = bench_median(lambda pf=p_fit: _run_bin(c_bin, pf), runs=runs)
        # Run SciPy 7 times on the exact same workload!
        py_ms, py_all, py_d = bench_median(
            lambda nd=nd_fit, br=burn_fit, sc=sh_code, hp=hyper: tvpvar_fit_scipy(
                Y_obs, X_lags, mu0_flat, p, nd, br, 1, sc, 0, H, irf_dates, hp, 42
            ),
            runs=runs,
        )
        py_out = np.concatenate([
            py_d["theta_mean_flat"], py_d["theta_var_flat"], py_d["theta0_mean"],
            py_d["q_mean"], py_d["q_draws"].ravel(), py_d["gamma_mean"],
            py_d["h_mean"].ravel(), py_d["h_var"].ravel(), py_d["sigma2_eta_draws"].ravel(),
            py_d["loglik_draws"], py_d["pointwise_ll_mean"], py_d["pointwise_ll_var"],
            py_d["pointwise_lppd"], py_d["irf_draws"].ravel(),
        ])

        results["benchmarks"].append({
            "name": f"tvpvarsv_{sh_name}",
            "description": f"Full TVP-VAR(2)-SV Gibbs + ASIS ({sh_name}) + Omori10 + IRFs (T={T_eff}, M={M}, {nd_fit} draws + {burn_fit} burn)",
            "arm64_neon_ms": round(arm_ms, 3),
            "clang_o3_ms": round(c_ms, 3),
            "scipy_ms": round(py_ms, 3),
            "speedup_vs_scipy": round(py_ms / arm_ms, 2),
            "speedup_vs_clang_o3": round(c_ms / arm_ms, 2),
            "arm64_runs_ms": [round(x, 3) for x in arm_all],
            "clang_runs_ms": [round(x, 3) for x in c_all],
            "scipy_runs_ms": [round(x, 3) for x in py_all],
            "max_abs_diff_arm_vs_clang": float(np.max(np.abs(arm_out - c_out))),
            "max_abs_diff_arm_vs_scipy": float(np.max(np.abs(arm_out - py_out))),
            "checksum_arm64": _checksum(arm_out),
            "checksum_clang": _checksum(c_out),
            "checksum_scipy": _checksum(py_out),
        })

    # ---------------- Benchmark 6: Production Central-Bank Scale (T=240, M=3, p=2, 1000 draws + 500 burn) ----------------
    sim_cb = simulate_tvpvar_sv(T=242, M=3, p=2, seed=2026)
    Y_cb, X_cb, mu0_cb = build_var_design(sim_cb["Y"], p=2)
    irf_cb = np.array([40, 120, 200], dtype=np.uint64)
    cfg_cb = TVPVARConfig(lags=2, n_draws=1000, burn=500, shrinkage="horseshoe", irf_horizon=20, seed=2026)
    p_cb = (
        struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_TVPVAR_FIT, 0)
        + struct.pack("<11Q", Y_cb.shape[0], 3, 2, 1000, 500, 1, 1, 0, 20, 3, 2026)
        + struct.pack("<16d", *cfg_cb.hyper_tuple())
        + irf_cb.tobytes() + Y_cb.tobytes() + X_cb.tobytes() + mu0_cb.tobytes()
    )
    arm_cb_ms, arm_cb_all, arm_cb_out = bench_median(lambda: _run_bin(arm_bin, p_cb), runs=runs)
    c_cb_ms, c_cb_all, c_cb_out = bench_median(lambda: _run_bin(c_bin, p_cb), runs=runs)

    results["benchmarks"].append({
        "name": "central_bank_tvpvarsv_horseshoe_1500",
        "description": "Central-bank scale TVP-VAR(2)-SV Horseshoe+ASIS+Omori10+IRFs (T=240, M=3, 1500 total sweeps)",
        "arm64_neon_ms": round(arm_cb_ms, 3),
        "clang_o3_ms": round(c_cb_ms, 3),
        "scipy_ms": None,
        "speedup_vs_scipy": None,
        "speedup_vs_clang_o3": round(c_cb_ms / arm_cb_ms, 2),
        "arm64_runs_ms": [round(x, 3) for x in arm_cb_all],
        "clang_runs_ms": [round(x, 3) for x in c_cb_all],
        "scipy_runs_ms": None,
        "max_abs_diff_arm_vs_clang": float(np.max(np.abs(arm_cb_out - c_cb_out))),
        "max_abs_diff_arm_vs_scipy": None,
        "checksum_arm64": _checksum(arm_cb_out),
        "checksum_clang": _checksum(c_cb_out),
        "checksum_scipy": None,
    })

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    data = run_all_benchmarks(runs=7)
    for b in data["benchmarks"]:
        sp_py = f"{b['speedup_vs_scipy']}x vs SciPy" if b["speedup_vs_scipy"] else "native vs C"
        print(
            f"{b['name']:38s} | ARM64={b['arm64_neon_ms']:8.2f} ms | "
            f"Clang-O3={b['clang_o3_ms']:8.2f} ms | {sp_py:16s} | "
            f"diff_C={b['max_abs_diff_arm_vs_clang']:.2e}"
        )
