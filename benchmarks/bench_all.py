"""Same-host empirical comparisons. Every timing includes returning all arrays."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy

from tvpvarsv_silicon import (
    TVPVARSV,
    TVPVARConfig,
    band_precision_sample_scipy,
    build_var_design,
    chain_diagnostics,
    ensure_binary,
    inspect_macho,
    load_panel,
    run_band_precision_native,
    run_sv_omori_native,
    run_tvpvar_fit_native,
    sv_omori_smooth_scipy,
    tvpvar_fit_scipy,
)
from tvpvarsv_silicon.constants import SHRINKAGE_NAME_TO_CODE

ROOT = Path(__file__).resolve().parents[1]
C_BIN = ROOT / "benchmarks/reference_c"
OUT = ROOT / "benchmarks/results.json"
MACRO = ROOT / "data/fred_kpsw1991.csv"
DAILY = ROOT / "data/ff49_daily_2000_2026.csv.gz"
SERIES = ["GDPC1", "PCECC96", "GPDIC1"]
FLAGS = ["-O3", "-mcpu=native", "-Wall", "-Wextra"]
RUNS = 7
ENGINES = ["arm64", "clang", "scipy"]
SEED = 42


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def flatten(result):
    values = result.values() if isinstance(result, dict) else result
    return np.concatenate([np.asarray(x, dtype="<f8").ravel() for x in values])


def compare(name, settings, fn, runs=RUNS):
    timings = {key: [] for key in ENGINES}
    checksums = {}
    errors = {}
    # Rotate the starting engine, with one untimed warm-up per engine.
    for trial in range(runs + 1):
        offset = trial % len(ENGINES)
        outputs = {}
        for key in ENGINES[offset:] + ENGINES[:offset]:
            start = time.perf_counter_ns()
            x = fn(key)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if trial:
                timings[key].append(elapsed)
            if not x.size or not np.isfinite(x).all():
                raise ValueError(f"Invalid output from {key} on {name}")
            checksum = digest(x.tobytes())
            if checksum != checksums.setdefault(key, checksum):
                raise ValueError(f"Nondeterministic result from {key} on {name}")
            outputs[key] = x
        arm = outputs["arm64"]
        for key in ENGINES[1:]:
            if outputs[key].shape != arm.shape:
                raise ValueError("Mismatched output dimensions")
            errors[key] = float(np.abs(arm - outputs[key]).max())
    entry = {
        "name": name,
        **settings,
        "output_doubles": arm.size,
        "sha256_float64_le": checksums,
        "max_abs_error": errors,
        "within_1e_10": max(errors.values()) <= 1e-10,
    }
    medians = {k: statistics.median(v) for k, v in timings.items()}
    speedup = {k: medians[k] / medians["arm64"] for k in ENGINES[1:]}
    entry.update(times_ms=timings, median_ms=medians, speedup=speedup)
    print(name, entry.get("median_ms"), errors, flush=True)
    return entry


def run_all_benchmarks():
    arm = ensure_binary(rebuild=True)
    subprocess.run(
        ["clang", *FLAGS, "benchmarks/reference.c", "-o", C_BIN, "-lm"],
        cwd=ROOT,
        check=True,
    )
    paths = {"arm64": arm, "clang": C_BIN}
    binary = inspect_macho()
    binary["path"] = str(arm.relative_to(ROOT))
    data = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "host": {
            "cpu": command("sysctl", "-n", "machdep.cpu.brand_string"),
            "physical_cores": int(command("sysctl", "-n", "hw.physicalcpu")),
            "memory_bytes": int(command("sysctl", "-n", "hw.memsize")),
            "arch": platform.machine(),
            "macos": command("sw_vers", "-productVersion"),
            "darwin": platform.release(),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clang": command("clang", "--version").splitlines()[0],
            "Rscript": command("Rscript", "--version")
            if shutil.which("Rscript")
            else None,
        },
        "clang_flags": FLAGS,
        "macho_binary": binary,
        "binary_sha256": {k: digest(v.read_bytes()) for k, v in paths.items()},
        "runs_per_benchmark": RUNS,
        "warmups": 1,
        "seed": SEED,
        "input_sha256": {p.name: digest(p.read_bytes()) for p in (MACRO, DAILY)},
        "series": SERIES,
        "transform": "100 * diff(log(level)), then standardize by population SD for macro kernels",
        "benchmarks": [],
        "long_chain_drift": [],
    }
    rows = data["benchmarks"]
    growth = load_panel(MACRO, SERIES, transform="log-growth")
    panel = load_panel(DAILY) * 100
    std = growth.std(axis=0)
    standardized = (growth - growth.mean(axis=0)) / std
    y, x, mu = build_var_design(standardized, 1)
    dates = np.array([0, len(y) // 2, len(y) - 1], dtype=np.uint64)
    # Conditional draw for the GDP equation, with unit observation variance.
    t, d = x.shape
    q_inv = np.eye(d) / 0.0025
    diag = x[:, :, None] * x[:, None, :] + 2 * q_inv
    diag[-1] -= q_inv
    sub = np.broadcast_to(-q_inv, (t - 1, d, d))
    rhs = x * y[:, :1]
    rhs[0] += q_inv @ mu[:d]

    def band(key):
        args = (diag, sub, rhs, 256, SEED)
        result = (
            band_precision_sample_scipy(*args)
            if key == "scipy"
            else run_band_precision_native(*args, binary_path=paths[key])
        )
        return flatten(result)

    rows.append(compare("GDP precision", {"T": t, "d": d, "paths": 256}, band))

    def fit(prior, draws, burn):
        args = (
            y,
            x,
            mu,
            1,
            draws,
            burn,
            1,
            SHRINKAGE_NAME_TO_CODE[prior],
            0,
            8,
            dates,
            TVPVARConfig().hyper_tuple(),
            SEED,
        )

        def run(key):
            result = (
                tvpvar_fit_scipy(*args)
                if key == "scipy"
                else run_tvpvar_fit_native(*args, binary_path=paths[key])
            )
            return flatten(result)

        return compare(
            prior,
            {
                "T": t,
                "M": y.shape[1],
                "lags": 1,
                "draws": draws,
                "burn": burn,
                "irf_dates": dates.tolist(),
                "irf_horizon": 8,
            },
            run,
            RUNS,
        )

    rows.append(fit("ig", 100, 50))
    for prior in ("horseshoe", "triple_gamma", "ssvs"):
        # Compare transitions at matched initial states. Also disclose the
        # drift after extended feedback separately from the parity gate.
        rows.append(fit(prior, 4, 0))
        data["long_chain_drift"].append(fit(prior, 100, 50))

    def sv(key):
        outputs = []
        for i, returns in enumerate(panel.T):
            args = (returns, 4, 2, 0, SEED + i)
            result = (
                sv_omori_smooth_scipy(*args)
                if key == "scipy"
                else run_sv_omori_native(*args, binary_path=paths[key])
            )
            outputs.append(flatten(result))
        return np.concatenate(outputs)

    rows.append(
        compare(
            "FF49 Omori",
            {
                "T": len(panel),
                "industries": panel.shape[1],
                "observations": panel.size,
                "draws": 4,
                "burn": 2,
                "seed_rule": "42 + column index",
            },
            sv,
        )
    )

    # Separate inferential run in original growth units.
    result = TVPVARSV(
        lags=1,
        n_draws=2000,
        burn=1000,
        shrinkage="horseshoe",
        irf_horizon=8,
        irf_dates=dates.tolist(),
        seed=SEED,
        backend="arm64",
    ).fit(growth, compute_ml=False)
    data["empirical"] = {
        "observations": len(growth),
        "mean": growth.mean(axis=0).tolist(),
        "sample_sd": growth.std(axis=0, ddof=1).tolist(),
        "min": growth.min(axis=0).tolist(),
        "max": growth.max(axis=0).tolist(),
        "fit": {
            "prior": "horseshoe",
            "lags": 1,
            "burn": 1000,
            "draws": 2000,
            "T_eff": result.T_eff,
            "criteria": result.model_criteria,
            "loglik_chain": chain_diagnostics(result.loglik_draws),
            "dates": dates.tolist(),
            "investment_fevd_h8": result.fevd_summary["mean"][:, -1, 2, :].tolist(),
            "gdp_impact_median": result.irf_summary["median"][:, 0, 0, 0].tolist(),
        },
    }
    return data


if __name__ == "__main__":
    result = run_all_benchmarks()
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
