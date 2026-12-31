# Codebase Ledger — `tvpvarsv-silicon`

Concise architecture map, verified mathematical invariants, and local verification receipts.

## Module Map

| File | Responsibility |
|---|---|
| `tvpvarsv_silicon/constants.py` | Binary protocol codes (`OP_*`), shrinkage/SV mode constants, exact Omori et al. (2007) 10-comp & KSC (1998) 7-comp mixture tables |
| `tvpvarsv_silicon/arm64_asm.py` | Zero-dependency AArch64 + NEON SIMD (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fmul.2d`, `ld1`, `st1`, `dup.2d`, `faddp`) two-pass assembler with constant pool |
| `tvpvarsv_silicon/macho.py` | Direct 64-bit Apple Silicon Mach-O executable writer (`__PAGEZERO`, `__TEXT`, `__LINKEDIT`, `LC_MAIN`) + `codesign -s -` |
| `tvpvarsv_silicon/kernel_math.py` | Emitted Darwin ARM64 syscalls (`read`, `write`, `mmap`, `exit`), `<1e-15` FP64 Cody-Waite `exp` & `log`, inline `xoshiro256**`, Marsaglia polar normal, Marsaglia-Tsang Gamma, Beta, exact log-concave 3-piece tangent GIG |
| `tvpvarsv_silicon/kernel_linalg.py` | Emitted dual-accumulator 4-wide NEON dot/AXPY/outer-add/Cholesky/TRSM/SYRK-sub/TRSV/GEMV, $O(T d^3)$ Chan-Eisenstat band-Cholesky precision sampler, $O(T)$ tridiagonal SV precision sampler, Omori10/KSC7 SV Gibbs step |
| `tvpvarsv_silicon/kernel_emitter.py` | Emitted ASIS shrinkage updater (IG, Horseshoe, Triple-Gamma, SSVS), structural-to-reduced-form IRF propagator, top-level ops 1–4 (`OP_MATH_SELFTEST`, `OP_BAND_PRECISION_SAMPLE`, `OP_SV_OMORI_SMOOTH`, `OP_TVPVAR_FIT`), `build_macho_binary()` |
| `tvpvarsv_silicon/native.py` | Binary cache/rebuild, `otool`/`codesign` verifier (`inspect_macho`), zero-copy binary stdin/stdout protocol wrappers |
| `tvpvarsv_silicon/reference.py` | Bit/ULP-matched NumPy/SciPy reference for all 4 ops + classic Primiceri (2005) / Del Negro-Primiceri (2015) reduced-form 2-block sampler |
| `tvpvarsv_silicon/diagnostics.py` | IRF quantiles, exact unit-sum FEVDs, companion spectral radius, Conditional DIC, WAIC, Chan & Grant (2016) Laplace-IS integrated SV log-likelihood, Chan & Eisenstat (2018) IS marginal likelihood with exact shrinkage prior quadrature, analytical Kalman vs precision log marginal likelihood |
| `tvpvarsv_silicon/model.py` | Public `TVPVARConfig`, `TVPVARResult`, `TVPVARSV`, `compare_models`, `simulate_tvpvar_sv` |
| `tvpvarsv_silicon/cli.py` | CLI entrypoints: `emit`, `verify-macho`, `fit`, `compare` |
| `benchmarks/reference.c` | Clang `-O3` C reference speaking the exact same binary protocol & PRNG |
| `benchmarks/bench_all.py` | Same-host 7-run median benchmark & parity harness outputting `benchmarks/results.json` |
| `scripts/verify.sh` | Executable (`set -euo pipefail`) local CI gate covering all build, test, parity, benchmark, and zero-hosted-CI checks |

## Verified Invariants

1. **Mach-O & NEON integrity**: `build/tvpvarsv-silicon-arm64` (51,104 bytes) passes `otool -hv` (ARM64 EXECUTE), `codesign -dv`, zero illegal instructions in `otool -tv`, zero third-party dylibs in `otool -L`, and contains live NEON SIMD instructions (`21 fmla.2d`, `3 fmls.2d`, `7 fadd.2d`, `1 fmul.2d`, `53 ld1`, `10 st1`, `6 dup.2d`, `7 faddp`).
2. **FP64 Math & PRNG parity**: Emitted `fn_exp` (`max_rel_err < 1e-14`) and `fn_log` (`max_rel_err < 1e-14`); `xoshiro256**` uniform stream bit-identical across ARM64, Clang C, and Python; normal, Gamma, and GIG streams match to `< 1e-11`.
3. **Band-Cholesky exactness**: $O(T d^3)$ block-tridiagonal precision sampler matches dense `np.linalg.slogdet` and `np.linalg.solve` to `< 1e-12` across odd and even dimensions $d \in \{1..9\}$ and matches empirical covariance to $K^{-1}$.
4. **Mixture table moments**: Both Omori et al. (2007) 10-comp and KSC (1998) 7-comp weights sum to `1.00000` and match analytical $\log(\chi_1^2)$ mean (`-1.270363`) and variance (`4.934802`) within `2e-3`.
5. **Shrinkage discrimination**: On synthetic sparse-drift DGPs, Horseshoe, Triple-Gamma, and SSVS with ASIS shrink constant coefficients' $q_j$ by $> 2\times$ below drifting coefficients while tracking true drift with $r > 0.85$.
6. **IRF/FEVD & Marginal Likelihood invariants**: Horizon-0 structural impact matrix is strictly lower-triangular with positive diagonal; FEVDs sum to `1.0 ± 1e-12` across all draws, dates, horizons, and variables; exact analytical Kalman log marginal likelihood equals the Chan–Eisenstat $O(T)$ precision identity to `< 1e-11`.
7. **Zero Hosted CI**: No `.github/workflows/*.yml` files exist; all verification runs locally via `scripts/verify.sh`.

## Test & Verification Receipts

- `./scripts/verify.sh` (Apple M4, macOS 26.7.5, Python 3.11.15, Apple Clang 21.0.0):
  - **Exit code**: `0`
  - **Pytest**: `13 passed in 4.33s` (`tests/test_band_precision.py`, `tests/test_macho_neon.py`, `tests/test_shrinkage_priors.py`, `tests/test_sv_omori.py`, `tests/test_tvpvar_e2e.py`)
  - **Benchmarks (`benchmarks/results.json`)**: 7-run medians verified; ARM64+NEON 42.9x–47.2x faster than NumPy/SciPy; 1,500-sweep central-bank TVP-VAR(2)-SV completes in 1,465.59 ms (`max_abs_diff = 6.34e-07` vs Clang `-O3`).
