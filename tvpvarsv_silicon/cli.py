"""Command-line interface for tvpvarsv-silicon."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .model import TVPVARSV, TVPVARConfig, compare_models, simulate_tvpvar_sv
from .native import ensure_binary, inspect_macho


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tvpvarsv",
        description="Apple Silicon ARM64+NEON TVP-VAR-SV engine (Primiceri / Del Negro-Primiceri / Chan-Eisenstat / shrinkTVPVAR).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_emit = sub.add_parser("emit", help="Emit and codesign the standalone ARM64+NEON Mach-O executable.")
    p_emit.add_argument("-o", "--output", default=None, help="Output binary path.")

    p_inspect = sub.add_parser("verify-macho", help="Inspect Mach-O headers, codesign, and NEON SIMD instructions.")
    p_inspect.add_argument("-b", "--binary", default=None, help="Binary path.")

    p_fit = sub.add_parser("fit", help="Fit TVP-VAR-SV on a CSV file or synthetic macro DGP.")
    p_fit.add_argument("--csv", default=None, help="Path to headerless or 1-header CSV of T x M series.")
    p_fit.add_argument("--T", type=int, default=160, help="Synthetic sample length when --csv is omitted.")
    p_fit.add_argument("--M", type=int, default=3, help="Number of variables when --csv is omitted.")
    p_fit.add_argument("--lags", type=int, default=2, help="VAR lag order p.")
    p_fit.add_argument("--draws", type=int, default=400, help="Kept posterior draws.")
    p_fit.add_argument("--burn", type=int, default=200, help="Burn-in draws.")
    p_fit.add_argument("--shrinkage", choices=["ig", "horseshoe", "triple_gamma", "ssvs"], default="horseshoe")
    p_fit.add_argument("--sv-mix", choices=["omori10", "ksc7"], default="omori10")
    p_fit.add_argument("--backend", choices=["auto", "arm64", "scipy"], default="auto")
    p_fit.add_argument("--seed", type=int, default=42)
    p_fit.add_argument("--json", action="store_true", help="Print JSON summary.")

    p_cmp = sub.add_parser("compare", help="Compare IG, Horseshoe, Triple-Gamma, and SSVS via DIC/WAIC/Log-ML.")
    p_cmp.add_argument("--T", type=int, default=140)
    p_cmp.add_argument("--M", type=int, default=3)
    p_cmp.add_argument("--lags", type=int, default=2)
    p_cmp.add_argument("--draws", type=int, default=300)
    p_cmp.add_argument("--burn", type=int, default=150)
    p_cmp.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.cmd == "emit":
        path = ensure_binary(args.output, rebuild=True)
        info = inspect_macho(path)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "verify-macho":
        info = inspect_macho(args.binary)
        print(json.dumps(info, indent=2))
        return 0 if (info["arch_arm64"] and info["codesign_valid"] and info["illegal_instruction_count"] == 0) else 1

    if args.cmd == "fit":
        if args.csv:
            try:
                Y = np.loadtxt(Path(args.csv), delimiter=",")
            except ValueError:
                Y = np.loadtxt(Path(args.csv), delimiter=",", skiprows=1)
        else:
            Y = simulate_tvpvar_sv(T=args.T, M=args.M, p=min(args.lags, 2), seed=args.seed)["Y"]

        cfg = TVPVARConfig(
            lags=args.lags, n_draws=args.draws, burn=args.burn,
            shrinkage=args.shrinkage, sv_mix=args.sv_mix,
            backend=args.backend, seed=args.seed,
        )
        t0 = time.perf_counter()
        res = TVPVARSV(cfg).fit(Y, compute_ml=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        summary = {
            "backend": res.backend,
            "elapsed_ms": round(dt_ms, 2),
            "T_eff": res.T_eff,
            "M": res.M,
            "lags": res.p,
            "shrinkage": cfg.shrinkage,
            "sv_mix": cfg.sv_mix,
            "dic": round(res.model_criteria["dic"], 3),
            "waic": round(res.model_criteria["waic"], 3),
            "log_ml": round(res.marginal_likelihood["log_ml"], 3),
            "log_ml_se": round(res.marginal_likelihood["log_ml_se"], 4),
            "max_spectral_radius": round(float(np.max(res.spectral_radii())), 4),
            "mean_q": [round(float(x), 6) for x in res.q_mean[:6]],
            "fevd_h16_row0_date0": [round(float(x), 4) for x in res.fevd_summary["mean"][0, -1, 0, :]],
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"tvpvarsv-silicon ({res.backend}) | {dt_ms:.1f} ms | T={res.T_eff}, M={res.M}, p={res.p}")
            print(f"  Shrinkage={cfg.shrinkage}, SV={cfg.sv_mix} | DIC={summary['dic']}, WAIC={summary['waic']}, logML={summary['log_ml']} (+/- {summary['log_ml_se']})")
            print(f"  Max companion spectral radius: {summary['max_spectral_radius']}")
        return 0

    if args.cmd == "compare":
        Y = simulate_tvpvar_sv(T=args.T, M=args.M, p=1, seed=args.seed)["Y"]
        specs = {
            s: TVPVARConfig(lags=args.lags, n_draws=args.draws, burn=args.burn, shrinkage=s, seed=args.seed)
            for s in ("ig", "horseshoe", "triple_gamma", "ssvs")
        }
        rows = compare_models(Y, specs)
        print(json.dumps(rows, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
