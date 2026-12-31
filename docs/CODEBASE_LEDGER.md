# Codebase ledger

## Architecture and conventions verified 2026-12-30

| Location | Responsibility |
|---|---|
| `tvpvarsv_silicon/data.py`, `cli.py` | CSV, JSON and gzip panels, structural column order and explicit interior interpolation. Observations retain file order. The caller supplies a regularly spaced calendar. |
| `model.py` | Configuration, augmented SVD ridge prior center, fit and model comparison. Effective indices start at zero after transformation and lag removal. Comparisons use a common response window. |
| `constants.py`, `arm64_asm.py`, `macho.py` | Binary protocol, mixture tables, AArch64 assembly, Mach-O layout and ad hoc signing. |
| `kernel_math.py` | Darwin I/O, scalar log and exp, xoshiro256**, paired Marsaglia polar perturbations, gamma, beta and GIG. |
| `kernel_linalg.py`, `kernel_emitter.py` | Block precision factorization and solves, SV draws, ASIS, IRFs and posterior accumulation. Only the triangular fit uses the specialized diagonal-innovation factor. The standalone factor accepts general subblocks. |
| `native.py` | Rebuild on emitter changes, validate inputs and output lengths, verify the signature and inspect the disassembly. Protocol operations are math, precision, SV and triangular fit. Use trusted inputs through the wrapper. |
| `reference.py` | SciPy banded Cholesky and triangular solves, vectorized mixture probabilities, triangular and reduced-form Gibbs samplers. |
| `diagnostics.py` | IRFs, FEVD, stability, conditional DIC and WAIC, integrated SV likelihood, conditional and joint evidence, ESS and static regression covariance estimators. |
| `benchmarks/reference.c`, `benchmarks/bench_all.py` | Independent C implementation, same-host harness, complete output hashes, drift diagnostics and empirical summaries. |
| `scripts/verify.sh` | Local gates, including tracked artifacts, no hosted workflows, inputs, build, tests, seven-run measurements and numerical validation. |

## Resolved 2026-12-30

* Replaced synthetic-only timings, rounded digests, architecture-specific compiler fallback and loose fit checks. The [manifest](../data/MANIFEST.md) identifies the FRED levels and French value-weighted daily returns, vintage, transformations and file hashes. The daily workload keeps all 49 time series separate.
* Replaced normal equations in the prior initialization. Corrected Primiceri uncertainty and innovation summaries, the structural residual in plug-in DIC, and reduced-form reconstruction. Unsupported hierarchical priors now fail explicitly in that parameterization.
* Removed importance proposal clipping. Integrated shared prior scales and inclusion probabilities before combining equation likelihoods. Exposed importance weight ESS. Conditional evidence and the joint importance estimate have separate keys.
* Added register-resident paired random draws and Omori mixture evaluation, specialized small triangular factors and solves, tiled ASIS normal equations, cached fixed-residual log squares, and compensated SV log-likelihood accumulation.
* Native block factorization rejects nonpositive pivots. Dense test log determinants use the sum of log eigenvalues after Accelerate-backed NumPy emitted arithmetic warnings for slogdet even on an identity matrix. The tolerances are unchanged.

## Local verification 2026-12-30 (New York)

* VERIFIED with `./scripts/verify.sh`, exit 0, 13 tests passed with warnings treated as errors. Ruff passed on the package and benchmark driver. The [recorded run](../benchmarks/results.json) uses an Apple M5 Max, macOS 27.3.1, Python 3.12.14 and Apple Clang 21.0.0. The 33,120-byte ARM64 executable passed strict signature verification and instruction inspection.
* VERIFIED across seven measured repetitions per engine after one warm-up. All nine ARM64 medians were below the matching C medians on this host. The six comparisons subject to the 1e-10 absolute gate had maximum error below 5.88e-11. Rscript was absent from PATH.
* VERIFIED by separate local checks on the FRED lag design. HC0–HC3, Bartlett HAC and CRV1 covariance matrices differed from statsmodels by less than 2.23e-16. CRV3 differed from explicit leave-one-cluster-out fits by less than 4.72e-16. JSON loading, interpolation, duplicated regressors, dense off-diagonal blocks, invalid pivots and Primiceri spectral radii were exercised.
* VERIFIED quarterly changes by a separate log-ratio calculation. The 318 growth rows yield 317 effective VAR(1) dates. FEVD index eight includes impact and eight lags. The three illustrated dates map to 1947 Q3, 1987 Q1 and 2026 Q3.

## Open issues 2026-12-30

* **High**. Full-path parity fails the requested 1e-10 bound after 150 sweeps for Horseshoe, Triple-Gamma and SSVS. The largest difference was about 1.313e-4 for Triple-Gamma against SciPy. The JSON records all three in `long_chain_drift`. The gate reports these separately. Four-sweep checks establish transition agreement only.
* **High**. The joint evidence proposal can concentrate on very few paths. Inspect `joint_min_weight_ess`. A low value precludes a reliable ranking. The empirical prior center, finite quadrature, mixture approximation and variance bounds also affect interpretation.
* **Medium**. The empirical posterior example is one chain. Its log-likelihood ESS is about 48.8 from 2,000 draws. No convergence claim follows. Recursive ordering and frozen coefficients condition the response analysis.
* **Medium**. Primiceri uses diagonal IG state variances and fixed initial coefficients. Only the joint beta draw can use the native sampler. Evidence is unavailable for this path.
